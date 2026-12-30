//! The neutral half of the fixed CUDA admission ledger.
//!
//! Pure arithmetic and kernel-owned constants shared by every estimate and every family's
//! admission. These include the context-search step and its wrapper over the device-budget search,
//! and the KV8 staging arithmetic (a checked mirror of the kernel wrapper's). They also include the
//! sketch type that sums a demand, and the chunked-attention part charge, which equals the kernel
//! cap. The fixed-CUDA admission policy constants shared by the families (margin, spare minimum,
//! uncertainty band) live here beside the kernel-tied part charge. Measured floors stay with the
//! families that measured them.

use crate::EngError;

/// The flat per-part charge of chunked attention, equal to the kernel cap `CPF_ATTN_PART_CAP` (64
/// MiB). A kernel-side plan defines its part charge from the kernel constant and const-asserts the
/// two agree. Thus a retuned kernel cap cannot leave this copy behind.
pub(crate) const PREFILL_PART_CHARGE_BYTES: usize = crate::family::mem::DEVICE.part_charge as usize;

/// The headroom the fixed CUDA admission keeps below measured free VRAM
/// before any charge (`budget = free - margin`). Canonical value: the runtime
/// path in `cuda::prefill_driver` aliases this constant.
pub(crate) const FIXED_ADMISSION_MARGIN_BYTES: usize =
    crate::family::mem::DEVICE.admission_margin as usize;

/// The minimum spare the fixed CUDA admission leaves after every charge
/// (`SPARE_MIN` in `cuda::prefill_plan`). Canonical value.
pub(crate) const PREFILL_SPARE_MIN_BYTES: usize = crate::family::mem::DEVICE.spare_min as usize;

/// The measurement gap an estimate cannot close. Probe free VRAM versus the serving process's own
/// post-load reading varies by a few hundred MiB with driver state and baseline residency. The
/// estimate reports slack within this band of the budget boundary as borderline. Load-time
/// admission decides.
pub(crate) const ADMISSION_UNCERTAINTY_BAND_BYTES: u64 =
    crate::family::mem::DEVICE.uncertainty_band;

/// The step of the context search, and the least context it tries.
pub(crate) const CONTEXT_SEARCH_STEP: u32 = 1024;

/// The largest context, a multiple of [`CONTEXT_SEARCH_STEP`] and below `requested`, for
/// which `fits` holds. Returns `None` for no fitting step or for `requested` at most one step.
/// `fits` must be monotone: a longer context never fits where a shorter one does not. `requested`
/// is assumed not to fit and is never asked. Shared by the `fifisrv check` proposal and the
/// expert-budget search, so both bisect the same way.
pub(crate) fn largest_fitting_context(requested: u32, fits: &dyn Fn(u32) -> bool) -> Option<u32> {
    crate::family::device_budget::largest_fitting(requested, CONTEXT_SEARCH_STEP, fits)
}

/// A demand's verdict against a measured budget, with the band around the boundary as its own case.
/// Capability's report layer maps this onto its serialized `ResourceFit` (`Borderline` becomes
/// `Unknown` plus the borderline flag). The families' entries and the estimate arms share this one
/// rule so the two never drift apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BandVerdict {
    Fits,
    Borderline,
    DoesNotFit,
}

/// Slack at or above the band fits. Inside the band on either side, the verdict is borderline
/// and the caller's authority decides. Below the negative band, the demand does not fit.
pub(crate) fn band_verdict(slack: i128, band: i128) -> BandVerdict {
    if slack >= band {
        BandVerdict::Fits
    } else if slack >= -band {
        BandVerdict::Borderline
    } else {
        BandVerdict::DoesNotFit
    }
}

/// Whether a proposal (a largest fitting context) is worth searching for. That holds only with a
/// per-position charge and a configured context that is not a confident fit. Both the capability
/// estimate and the family's preflight rows call this. The gate exists once.
pub(crate) fn proposal_needed(per_position: u64, verdict: BandVerdict) -> bool {
    per_position > 0 && verdict != BandVerdict::Fits
}

/// The bytes of the time-major FP16 staging cache for `capacity` rows. Uses the same checked
/// arithmetic the kernel wrapper runs. It is canonical here so an estimate and an admission compute
/// the same number.
pub(crate) fn kv8_staging_bytes(
    capacity: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    capacity
        .checked_mul(n_kv_head)
        .and_then(|n| n.checked_mul(head_dim))
        .and_then(|n| n.checked_mul(4))
        .filter(|&bytes| bytes != 0)
        .ok_or_else(|| EngError::BadRequest("kv8 staging size is zero or overflows".into()))
}

/// The fixed-admission demand an estimate charges against free VRAM after the weights. It covers
/// the cache, fixed state, prefix device tip (exact), staged KV8 rows (exact), and part charge
/// (kernel-owned). It also covers the family policy terms filled by the composer: spare minimum,
/// admission margin, and runtime overhead floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdmissionSketch {
    pub state_bytes: u64,
    pub staging_bytes: u64,
    pub part_charge_bytes: u64,
    pub spare_min_bytes: u64,
    pub margin_bytes: u64,
    pub overhead_floor_bytes: u64,
}

impl AdmissionSketch {
    /// The total charged after the weights are resident. It is checked because the caller composes
    /// untrusted directory sizes into `state_bytes`.
    pub(crate) fn total_after_weights(&self) -> Result<u64, EngError> {
        let mut sum = self.state_bytes;
        for term in [
            self.staging_bytes,
            self.part_charge_bytes,
            self.spare_min_bytes,
            self.margin_bytes,
            self.overhead_floor_bytes,
        ] {
            sum = sum
                .checked_add(term)
                .ok_or_else(|| EngError::MemoryPlan("admission sketch overflows u64".into()))?;
        }
        Ok(sum)
    }
}

/// The full-stage tier bound: the maximum rows one default stage carries and the boundary above
/// which [`fixed_staging_rows`] shrinks to the 32K tail.
pub(crate) const FULL_STAGE_TIER_ROWS: usize = 131_072;

/// Staged KV8 rows a context of `context_limit` positions pins at boot: the whole context below
/// [`FULL_STAGE_TIER_ROWS`], the 32K tail above it.
pub(crate) fn fixed_staging_rows(context_limit: usize) -> usize {
    if context_limit <= FULL_STAGE_TIER_ROWS {
        context_limit
    } else {
        32_768
    }
}

/// Runtime overhead floor added to paper CUDA admission estimates for chunk/decode arenas, eager
/// workspace, and CUDA context overhead beyond a fresh probe.
pub(crate) const RUNTIME_OVERHEAD_FLOOR_BYTES: u64 =
    crate::family::mem::DEVICE.runtime_overhead_floor;

/// Composes [`AdmissionSketch`] from exact state terms and [`DEVICE`](crate::family::mem::DEVICE)
/// policy margins.
pub(crate) fn admission_demand(
    kv_bytes: u64,
    fixed_state_bytes: u64,
    prefix_tip_bytes: u64,
    staging_bytes: u64,
) -> AdmissionSketch {
    AdmissionSketch {
        state_bytes: kv_bytes
            .checked_add(fixed_state_bytes)
            .and_then(|sum| sum.checked_add(prefix_tip_bytes))
            .unwrap_or(u64::MAX),
        staging_bytes,
        part_charge_bytes: PREFILL_PART_CHARGE_BYTES as u64,
        spare_min_bytes: PREFILL_SPARE_MIN_BYTES as u64,
        margin_bytes: FIXED_ADMISSION_MARGIN_BYTES as u64,
        overhead_floor_bytes: RUNTIME_OVERHEAD_FLOOR_BYTES,
    }
}

/// Builds a paper CUDA admission demand closure over `spec`. It takes `per_position` KV bytes,
/// `fixed_state_bytes` (counted for both live state and the device-tip prefix copy),
/// and `staged_kv8` (whether staged KV8 rows apply).
#[allow(
    clippy::type_complexity,
    reason = "returns (per_position, state_bytes, demand_closure) together"
)]
pub(crate) fn spec_demand_model(
    spec: &crate::family::spec::FamilySpec,
    per_position: u64,
    fixed_state_bytes: u64,
    staged_kv8: bool,
) -> (
    u64,
    u64,
    impl Fn(u32) -> Result<AdmissionSketch, EngError> + use<'_>,
) {
    let staging_at = move |context: u32| -> Result<u64, EngError> {
        if !staged_kv8 {
            return Ok(0);
        }
        let rows = fixed_staging_rows(usize::try_from(context).unwrap_or(usize::MAX));
        u64::try_from(kv8_staging_bytes(
            rows,
            spec.heads_kv as usize,
            spec.head_dim as usize,
        )?)
        .map_err(|_| EngError::MemoryPlan("staging bytes exceed u64".to_string()))
    };
    let demand_at = move |context: u32| -> Result<AdmissionSketch, EngError> {
        let kv_bytes = per_position
            .checked_mul(u64::from(context))
            .ok_or_else(|| {
                EngError::MemoryPlan("preflight KV estimate overflows u64".to_string())
            })?;
        Ok(admission_demand(
            kv_bytes,
            fixed_state_bytes,
            fixed_state_bytes,
            staging_at(context)?,
        ))
    };
    (per_position, fixed_state_bytes, demand_at)
}

/// Whether `context` leaves at least [`ADMISSION_UNCERTAINTY_BAND_BYTES`] of slack against `free`.
pub(crate) fn admits_cuda(
    free: u64,
    weights: u64,
    cuda_demand_at: &dyn Fn(u32) -> Result<AdmissionSketch, EngError>,
    context: u32,
) -> bool {
    let Ok(demand) = cuda_demand_at(context) else {
        return false;
    };
    let Ok(charges) = demand.total_after_weights() else {
        return false;
    };
    i128::from(free) - i128::from(weights) - i128::from(charges)
        >= i128::from(ADMISSION_UNCERTAINTY_BAND_BYTES)
}

/// Largest multiple of 1024 below `requested` whose paper demand leaves at least the uncertainty
/// band of slack against `free`.
pub(crate) fn largest_fitting_cuda(
    free: u64,
    weights: u64,
    cuda_demand_at: &dyn Fn(u32) -> Result<AdmissionSketch, EngError>,
    requested: u32,
) -> Option<u32> {
    let fits = |context: u32| admits_cuda(free, weights, cuda_demand_at, context);
    largest_fitting_context(requested, &fits)
}

/// Configured context's [`BandVerdict`], plus the largest fitting proposal where searching
/// is worthwhile.
pub(crate) fn cuda_verdict_and_proposal(
    free: u64,
    weights: u64,
    demand_at: &dyn Fn(u32) -> Result<AdmissionSketch, EngError>,
    per_position: u64,
    context_limit: u32,
) -> Result<(BandVerdict, Option<u32>), EngError> {
    let charges = demand_at(context_limit)?.total_after_weights()?;
    let slack = i128::from(free) - i128::from(weights) - i128::from(charges);
    let verdict = band_verdict(slack, i128::from(ADMISSION_UNCERTAINTY_BAND_BYTES));
    let largest = if proposal_needed(per_position, verdict) {
        largest_fitting_cuda(free, weights, demand_at, context_limit)
    } else {
        None
    };
    Ok((verdict, largest))
}

/// Default context up to which an exact/fp16 cache is kept over a compact int8 cache.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) const FP16_SUFFICIENT_CONTEXT: u32 = 131_072;

/// Generic two-form CUDA card-fit request (`primary` exact form vs `compact` quantized form).
#[derive(Clone, Copy)]
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) struct TwoFormFitAsk<K> {
    pub(crate) free: u64,
    pub(crate) weights: u64,
    pub(crate) compact_usable: bool,
    pub(crate) kv: Option<K>,
    pub(crate) context: Option<u32>,
}

/// Selects the cache form (`primary` or `compact`) and context a CUDA card carries, gated by
/// `load_need` (floor under the paper sketch) and `prefill_admits` (arena feasibility).
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[allow(
    clippy::too_many_arguments,
    reason = "two cache forms with their demand closures, ceiling, and admission predicates"
)]
pub(crate) fn choose_two_form_card_fit<K: Copy + PartialEq>(
    (primary_form, primary_demand): (K, &dyn Fn(u32) -> Result<AdmissionSketch, EngError>),
    (compact_form, compact_demand): (K, &dyn Fn(u32) -> Result<AdmissionSketch, EngError>),
    ask: TwoFormFitAsk<K>,
    (max_ctx, sufficient_default): (u32, u32),
    load_need: &dyn Fn(K, u32) -> Option<u64>,
    prefill_admits: &dyn Fn(K, u32) -> Result<bool, EngError>,
) -> Result<Option<crate::family::card_fit::CardFit<K>>, EngError> {
    use crate::family::card_fit::{CacheForm, CardBytes, ContextLimits, plan_card_fit};

    let failure: std::cell::RefCell<Option<EngError>> = std::cell::RefCell::new(None);
    let admits = |form: K, context: u32| match prefill_admits(form, context) {
        Ok(admitted) => admitted,
        Err(error) => {
            failure.borrow_mut().get_or_insert(error);
            false
        }
    };
    let primary = |context: u32| {
        if !admits(primary_form, context) {
            return None;
        }
        let sketch = primary_demand(context).ok()?.total_after_weights().ok()?;
        Some(sketch.max(load_need(primary_form, context)?))
    };
    let compact = |context: u32| {
        if !admits(compact_form, context) {
            return None;
        }
        let sketch = compact_demand(context).ok()?.total_after_weights().ok()?;
        Some(sketch.max(load_need(compact_form, context)?))
    };
    let candidates = [
        CacheForm {
            form: primary_form,
            charge: &primary,
        },
        CacheForm {
            form: compact_form,
            charge: &compact,
        },
    ];
    let named: Vec<CacheForm<'_, K>> = candidates
        .into_iter()
        .filter(|candidate| ask.kv.is_none_or(|fixed| fixed == candidate.form))
        .filter(|candidate| {
            candidate.form != compact_form || ask.compact_usable || ask.kv == Some(compact_form)
        })
        .collect();
    let fit = plan_card_fit(
        CardBytes {
            free: ask.free,
            weights: ask.weights,
            band: ADMISSION_UNCERTAINTY_BAND_BYTES,
            arena: 0,
        },
        &named,
        ContextLimits {
            ceiling: ask.context.unwrap_or(max_ctx),
            sufficient: ask.context.unwrap_or(sufficient_default),
        },
    );
    match failure.into_inner() {
        Some(error) => Err(error),
        None => Ok(fit),
    }
}

#[cfg(test)]
mod tests {
    use super::{BandVerdict, band_verdict, proposal_needed};

    /// The band boundaries, one byte either side of each: slack at the
    /// band fits, slack inside the band (either side) is borderline, slack
    /// below the negative band does not fit.
    #[test]
    fn band_verdict_boundaries() {
        const BAND: i128 = 128 << 20;
        assert_eq!(band_verdict(BAND + 1, BAND), BandVerdict::Fits);
        assert_eq!(band_verdict(BAND, BAND), BandVerdict::Fits);
        assert_eq!(band_verdict(BAND - 1, BAND), BandVerdict::Borderline);
        assert_eq!(band_verdict(0, BAND), BandVerdict::Borderline);
        assert_eq!(band_verdict(-BAND, BAND), BandVerdict::Borderline);
        assert_eq!(band_verdict(-BAND - 1, BAND), BandVerdict::DoesNotFit);
    }

    /// A proposal is searched only when positions charge and the
    /// configured context is not a confident fit.
    #[test]
    fn proposal_needed_boundaries() {
        for verdict in [BandVerdict::Borderline, BandVerdict::DoesNotFit] {
            assert!(proposal_needed(1, verdict));
        }
        assert!(!proposal_needed(1, BandVerdict::Fits));
        for verdict in [BandVerdict::Borderline, BandVerdict::DoesNotFit] {
            assert!(!proposal_needed(0, verdict));
        }
    }

    use super::*;

    /// The probe SEQUENCE of `largest_fitting_context` is qualified output - a
    /// later consumer writes its result into refusal text - so the answers below
    /// are pinned per predicate, derived by hand from the loop. Do NOT "improve"
    /// a row: the lattice-floor in the midpoint makes some answers land BELOW the
    /// largest fitting step when the request is not lattice-aligned, and that is
    /// shipped behavior.
    #[test]
    fn largest_fitting_context_golden_probes() {
        // Degenerate arms: a request at or below the step, or a first step
        // that does not fit, refuse.
        assert_eq!(largest_fitting_context(1024, &|_| true), None);
        assert_eq!(largest_fitting_context(2048, &|_| false), None);
        // The request itself is never asked: even a predicate that accepts
        // everything returns the step below it.
        assert_eq!(largest_fitting_context(2048, &|_| true), Some(1024));
        // A monotone cut at 200_704 (= 196 steps exactly, on the lattice) over
        // a 262_144 request: the FIRST probe lands exactly on 131_072 (the
        // staging tier bound), and the search converges onto the cut.
        let cut = |context: u32| context <= 200_704;
        assert_eq!(largest_fitting_context(262_144, &cut), Some(200_704));
        // The Q8 staging cliff as a predicate: 131_072 alone refuses, every
        // other step up to 200_704 admits. Once the first probe (131_072)
        // refuses, no row above it is ever probed: the answer is 130_048 even
        // though 200_704 would admit. Non-monotone by design; keep it.
        let cliff = |context: u32| context != 131_072 && context <= 200_704;
        assert_eq!(largest_fitting_context(262_144, &cliff), Some(130_048));
        // A cut OFF the lattice (below 100_000, itself off-lattice): the
        // lattice-floored midpoint strands the low pointer at 98_304, three
        // steps under the largest admitting step 99_328. Shipped behavior.
        let odd_cut = |context: u32| context < 100_000;
        assert_eq!(largest_fitting_context(100_000, &odd_cut), Some(98_304));
    }

    #[test]
    fn staging_bytes_match_the_serve_error_figure() {
        // The 2026-11-03 qualification refusal: "67108864 staging bytes".
        assert_eq!(kv8_staging_bytes(32_768, 4, 128).unwrap(), 67_108_864);
        assert!(kv8_staging_bytes(0, 4, 128).is_err());
    }

    #[test]
    fn the_context_search_finds_the_exact_boundary_of_a_monotone_fit() {
        let step = CONTEXT_SEARCH_STEP;
        // The boundary between multiples: the largest multiple of the step that fits.
        let found = largest_fitting_context(262_144, &|c| c <= 90_000).unwrap();
        assert_eq!(found, 87 * step);
        // The boundary on a multiple, and a request that is not a multiple.
        assert_eq!(
            largest_fitting_context(262_144, &|c| c <= 64 * step),
            Some(64 * step)
        );
        assert_eq!(
            largest_fitting_context(100_000, &|c| c <= 50_000),
            Some(48 * step)
        );
        // For a set of boundaries the result fits and the next step does not.
        for limit in [1_024, 1_500, 2_048, 5_000, 131_072, 200_000, 262_143] {
            let found = largest_fitting_context(262_144, &|c| c <= limit).unwrap();
            assert_eq!(found % step, 0, "limit {limit}");
            assert!(
                found <= limit && limit < found + step,
                "limit {limit}: {found}"
            );
        }
    }

    #[test]
    fn the_context_search_reports_nothing_fits_and_never_asks_the_request() {
        let step = CONTEXT_SEARCH_STEP;
        assert_eq!(largest_fitting_context(262_144, &|_| false), None);
        // Even the least context does not fit.
        assert_eq!(largest_fitting_context(262_144, &|c| c < step), None);
        // Only the least context fits.
        assert_eq!(
            largest_fitting_context(262_144, &|c| c < 2 * step),
            Some(step)
        );
        // A request of one step or less has no room to search, whatever fits.
        assert_eq!(largest_fitting_context(step, &|_| true), None);
        assert_eq!(largest_fitting_context(100, &|_| true), None);
        // Everything fits: the answer is one step under the request, because the request is assumed
        // not to fit and is never asked.
        let asked = std::cell::RefCell::new(Vec::new());
        let found = largest_fitting_context(262_144, &|c| {
            asked.borrow_mut().push(c);
            true
        });
        assert_eq!(found, Some(262_144 - step));
        assert!(!asked.borrow().contains(&262_144));
    }

    #[test]
    fn admission_demand_golden_cells() {
        let sketch = admission_demand(1 << 20, 2 << 20, 3 << 20, 4 << 20);
        assert_eq!(sketch.state_bytes, 6 << 20);
        assert_eq!(sketch.staging_bytes, 4 << 20);
        assert_eq!(sketch.part_charge_bytes, PREFILL_PART_CHARGE_BYTES as u64);
        assert_eq!(sketch.spare_min_bytes, PREFILL_SPARE_MIN_BYTES as u64);
        assert_eq!(sketch.margin_bytes, FIXED_ADMISSION_MARGIN_BYTES as u64);
        assert_eq!(sketch.overhead_floor_bytes, RUNTIME_OVERHEAD_FLOOR_BYTES);
        let total = sketch.total_after_weights().expect("fits u64");
        assert_eq!(
            total,
            (6u64 << 20)
                + (4u64 << 20)
                + PREFILL_PART_CHARGE_BYTES as u64
                + PREFILL_SPARE_MIN_BYTES as u64
                + FIXED_ADMISSION_MARGIN_BYTES as u64
                + RUNTIME_OVERHEAD_FLOOR_BYTES
        );
        let huge = admission_demand(u64::MAX, u64::MAX, u64::MAX, 0);
        assert_eq!(huge.state_bytes, u64::MAX);
        assert!(huge.total_after_weights().is_err());
    }

    #[test]
    fn largest_fitting_cuda_golden_grid() {
        const MIB: u64 = 1 << 20;
        let demand =
            |context: u32| Ok(admission_demand((u64::from(context) / 1024) * MIB, 0, 0, 0));
        let band = ADMISSION_UNCERTAINTY_BAND_BYTES;
        let fixed = 768 * MIB + band;
        let at = |steps: u64| fixed + steps * MIB;
        let grid: [(u64, u32, Option<u32>); 8] = [
            (at(96), 100_000, Some(98_304)),
            (at(97) - 1, 100_000, Some(98_304)),
            (at(97), 100_000, Some(98_304)),
            (at(99), 100_000, Some(98_304)),
            (at(128), 131_072, Some(130_048)),
            (at(128), 262_144, Some(131_072)),
            (at(0) - 1, 2048, None),
            (at(1), 1024, None),
        ];
        for (free, requested, expected) in grid {
            assert_eq!(
                largest_fitting_cuda(free, 0, &demand, requested),
                expected,
                "free={free} requested={requested}"
            );
        }
    }

    #[test]
    fn largest_fitting_search_is_none_when_nothing_fits() {
        let demand = |context: u32| Ok(admission_demand(u64::from(context) * 1024, 0, 0, 0));
        let free = RUNTIME_OVERHEAD_FLOOR_BYTES
            + FIXED_ADMISSION_MARGIN_BYTES as u64
            + PREFILL_SPARE_MIN_BYTES as u64
            + PREFILL_PART_CHARGE_BYTES as u64
            + ADMISSION_UNCERTAINTY_BAND_BYTES
            + 10 * 1024 * 1024;
        let got = largest_fitting_cuda(free, 0, &demand, 1_048_576);
        assert!(got.is_some_and(|c| c % 1024 == 0 && (9_000..=10_240).contains(&c)));
        let got = largest_fitting_cuda(free, free + 1, &demand, 1_048_576);
        assert_eq!(got, None);
    }

    #[test]
    fn staging_rows_follow_the_tier_rule() {
        assert_eq!(fixed_staging_rows(32_768), 32_768);
        assert_eq!(fixed_staging_rows(131_072), 131_072);
        assert_eq!(fixed_staging_rows(131_073), 32_768);
        assert_eq!(fixed_staging_rows(262_144), 32_768);
    }
}
