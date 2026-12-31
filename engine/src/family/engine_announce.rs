//! What an engine thread tells its `start` before the weights finish loading, plus the shared
//! planned-context sizing and worker-start seam.
//!
//! A start that leaves the context (or another figure) to the card cannot know it until the engine
//! thread has read the free memory. Yet the server's request bound needs it before the engine is
//! ready. The thread sends the choice once through a one-slot channel and `start` waits for it. A
//! failure before the choice travels the same way, so the start fails with the cause instead of
//! hanging or reporting a closed channel.

use crate::EngError;
use crate::family::executor::ExecutorOps;
use crate::sched::worker::spawn_engine_noted;
use crate::sched::worker::{Engine, ReadyNote, Stages};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

/// The choice an engine thread announces, or the failure that ended the start before it.
pub(crate) type Announcement<T> = Result<T, String>;

/// Waits for the announcement. A closed channel means the thread ended without one. `failure` then
/// supplies the cause the engine recorded. `what` names the engine in the refusal.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code, reason = "legacy announcement callers are CUDA-only")
)]
pub(crate) fn await_announced<T>(
    receiver: &Receiver<Announcement<T>>,
    what: &str,
    failure: impl FnOnce() -> Option<String>,
) -> Result<T, EngError> {
    let failed = |cause: String| {
        EngError::Checkpoint(format!(
            "{what} start failed before the memory plan: {cause}"
        ))
    };
    match receiver.recv() {
        Ok(Ok(choice)) => Ok(choice),
        Ok(Err(cause)) => Err(failed(cause)),
        Err(_) => Err(failed(failure().unwrap_or_else(|| {
            "the engine thread ended without a cause".to_string()
        }))),
    }
}

/// Sends the failure of a build that ended before the announcement. After the announcement the
/// slot is taken (or the receiver has left) and the failure reaches the engine state instead.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code, reason = "legacy announcement callers are CUDA-only")
)]
pub(crate) fn announce_failure<T, R>(
    built: &Result<R, EngError>,
    announce: Option<&SyncSender<Announcement<T>>>,
) {
    if let (Err(error), Some(announce)) = (built, announce) {
        let _ = announce.try_send(Err(error.describe()));
    }
}

/// Pure inputs to the shared planned-context calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ContextBudget {
    /// Free bytes available before allocating the context cache.
    pub(crate) free: u64,
    /// Fixed bytes that must remain reserved (or allocated before the cache).
    pub(crate) fixed: u64,
    /// Cache bytes per context position (`0` means cache does not grow with context).
    pub(crate) per_position: u64,
    /// Model's maximum supported context (e.g. GGUF `context_length` or `model_max_length`).
    pub(crate) trained: usize,
    /// Optional explicit operator override (`config.context_limit`).
    pub(crate) requested: Option<usize>,
    /// Minimum acceptable context.
    pub(crate) floor: usize,
    /// Alignment granularity for auto-sized contexts (`1` for exact, `256` for block-aligned).
    pub(crate) align: usize,
}

/// Computes the longest context admitted by `budget` (up to `trained`, aligned to `align`), or
/// validates an explicit `requested` context against available memory and `floor`.
pub(crate) fn plan_context(family: &str, budget: ContextBudget) -> Result<usize, EngError> {
    if budget.trained == 0 || budget.align == 0 {
        return Err(EngError::BadRequest(format!(
            "{family}: trained context and alignment must be positive"
        )));
    }
    if let Some(wanted) = budget.requested {
        if wanted == 0 {
            return Err(EngError::BadRequest(format!(
                "{family}: requested context length must be at least 1"
            )));
        }
        if wanted > budget.trained {
            return Err(EngError::BadRequest(format!(
                "{family}: requested context {wanted} exceeds model maximum {}",
                budget.trained
            )));
        }
    }
    let room = budget.free.checked_sub(budget.fixed).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{family}: weights, scratch and headroom need {} bytes, available memory has {} free",
            budget.fixed, budget.free
        ))
    })?;
    let raw_affordable = room
        .checked_div(budget.per_position)
        .map_or(budget.trained, |n| {
            usize::try_from(n).unwrap_or(usize::MAX).min(budget.trained)
        });
    let affordable = if raw_affordable >= budget.align {
        raw_affordable / budget.align * budget.align
    } else {
        raw_affordable
    };
    let cells = match budget.requested {
        Some(wanted) if wanted < budget.floor => {
            return Err(EngError::BadRequest(format!(
                "{family}: requested context {wanted} is below the minimum of {}",
                budget.floor
            )));
        }
        Some(wanted) if wanted > raw_affordable => {
            return Err(EngError::MemoryPlan(format!(
                "{family}: a context of {wanted} positions needs {} bytes of cache, available \
                 memory has room for {raw_affordable} positions ({} free, {} reserved, {} bytes/pos)",
                (wanted as u64).saturating_mul(budget.per_position),
                budget.free,
                budget.fixed,
                budget.per_position,
            )));
        }
        Some(wanted) => wanted,
        None if affordable < budget.floor => {
            return Err(EngError::MemoryPlan(format!(
                "{family}: available memory has room for {affordable} cached positions ({} free, \
                 {} reserved, {} bytes/pos), below the minimum of {}",
                budget.free, budget.fixed, budget.per_position, budget.floor,
            )));
        }
        None => affordable,
    };
    Ok(cells)
}

/// Computes the context with [`plan_context`] for a budget whose fixed part may carry an extra
/// `reserve`. The reserve is tried first, so a card with room for it keeps the larger reserve. A
/// card that cannot fund the requested or the minimum context with it plans without it. An error
/// that does not depend on the fixed part fails both attempts and surfaces from the second.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn plan_context_with_reserve(
    family: &str,
    budget: ContextBudget,
    reserve: u64,
) -> Result<usize, EngError> {
    if reserve == 0 {
        return plan_context(family, budget);
    }
    match budget.fixed.checked_add(reserve) {
        Some(fixed) => plan_context(family, ContextBudget { fixed, ..budget })
            .or_else(|_| plan_context(family, budget)),
        None => plan_context(family, budget),
    }
}

/// Validates an optional explicit context limit against `1..=cap`. Returns `cap` for an
/// unset limit.
pub(crate) fn bounded_context(
    family: &str,
    requested: Option<u32>,
    cap: u32,
) -> Result<u32, EngError> {
    if cap == 0 {
        return Err(EngError::BadRequest(format!(
            "{family}: maximum context length must be at least 1"
        )));
    }
    match requested {
        Some(0) => Err(EngError::BadRequest(format!(
            "{family}: requested context length must be at least 1"
        ))),
        Some(limit) if limit > cap => Err(EngError::BadRequest(format!(
            "{family}: context limit supports at most {cap} positions, got {limit}"
        ))),
        Some(limit) => Ok(limit),
        None => Ok(cap),
    }
}

/// Probes free CUDA device bytes using the served admission policy. Returns `None` with no compiled
/// or available CUDA device.
pub(crate) fn probe_card_free() -> Option<u64> {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    {
        crate::kernels::cuda::CudaContext::with_admission(
            &crate::family::project::cuda::served_admission(),
        )
        .ok()
        .and_then(|ctx| ctx.memory_info().ok())
        .map(|info| info.free as u64)
    }
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    {
        None
    }
}

/// Probes available host payload bytes via `HostFacts` on Linux, returning `None` otherwise.
pub(crate) fn probe_host_free(label: &'static str, family: &'static str) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        crate::family::mem::HostFacts::read(label, family)
            .ok()
            .map(|facts| facts.payload_spare())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (label, family);
        None
    }
}

/// Geometry of a model whose KV lives in both host F32 state and a compact Int8 device ring.
#[derive(Clone, Copy)]
pub(crate) struct DualKvShape {
    pub(crate) trained: u32,
    pub(crate) default_ctx: u32,
    pub(crate) global_visits: u64,
    pub(crate) local_visits: u64,
    pub(crate) total_visits: u64,
    pub(crate) kv_heads: u64,
    pub(crate) head_dim: u64,
    pub(crate) swa_kv_heads: u64,
    pub(crate) swa_head_dim: u64,
    pub(crate) window: u64,
    pub(crate) copies: u64,
    pub(crate) extra_host_fixed_bytes: u64,
    pub(crate) weight_bytes: u64,
}

fn int8_kv_bytes_per_head(head_dim: u64) -> u64 {
    // Int8 codes (1 B/elem) + 1 FP16 scale per 32 elements (2 B per 32 elems).
    head_dim.saturating_add((head_dim / 32).saturating_mul(2))
}

/// Plans served context across optional host and device free-byte readings for a dual-tier KV
/// model, aligned to 256 positions via [`plan_dual_context`]. Requires the card probe
/// before extending past `default_ctx.min(trained)` so an unavailable card probe cannot over-commit
/// VRAM from host RAM alone. Requires the host probe for every `s.copies > 0`.
pub(crate) fn plan_dual_kv_context(
    family: &str,
    s: DualKvShape,
    host_free: Option<u64>,
    card_free: Option<u64>,
) -> u32 {
    let Some(card_free) = card_free else {
        return s.default_ctx.min(s.trained);
    };
    let host_required = s.copies > 0 || s.extra_host_fixed_bytes > 0;
    let host_free = match (host_required, host_free) {
        (false, _) => 0,
        (true, Some(free)) => free,
        (true, None) => return s.default_ctx.min(s.trained),
    };
    let per_kv = s
        .global_visits
        .saturating_mul(8)
        .saturating_mul(s.kv_heads)
        .saturating_mul(s.head_dim);
    let local_host_kv = s
        .local_visits
        .saturating_mul(8)
        .saturating_mul(s.swa_kv_heads)
        .saturating_mul(s.swa_head_dim)
        .saturating_mul(s.window);
    let host_fixed = local_host_kv
        .saturating_add(local_host_kv / 64)
        .saturating_add(s.total_visits.saturating_mul(256 * 1024))
        .saturating_mul(s.copies)
        .saturating_add(s.extra_host_fixed_bytes);
    let host_per_pos = per_kv.saturating_add(per_kv / 64).saturating_mul(s.copies);

    let card_per_pos = s
        .global_visits
        .saturating_mul(2)
        .saturating_mul(s.kv_heads)
        .saturating_mul(int8_kv_bytes_per_head(s.head_dim));
    let local_card_kv = s
        .local_visits
        .saturating_mul(2)
        .saturating_mul(s.swa_kv_heads)
        .saturating_mul(int8_kv_bytes_per_head(s.swa_head_dim))
        .saturating_mul(s.window);
    let headroom = crate::expert_tier::VRAM_HEADROOM_BYTES;
    let base_card_fixed = headroom.saturating_add(local_card_kv);
    let card_fixed = if s.weight_bytes.saturating_add(base_card_fixed) < card_free {
        s.weight_bytes.saturating_add(base_card_fixed)
    } else {
        (card_free / 2).max(base_card_fixed)
    };
    plan_dual_context(
        family,
        s.trained,
        s.default_ctx,
        host_required.then_some((host_free, host_fixed, host_per_pos)),
        Some((card_free, card_fixed, card_per_pos)),
    )
}

/// Probes host and card free memory and plans a dual-tier KV context via [`plan_dual_kv_context`].
pub(crate) fn plan_dual_kv_probed(
    family: &str,
    s: DualKvShape,
    host_label: &'static str,
    host_subject: &'static str,
) -> u32 {
    plan_dual_kv_context(
        family,
        s,
        probe_host_free(host_label, host_subject),
        probe_card_free(),
    )
}

/// Host prefill and speculation admission result for a planned worker start.
pub(crate) struct HostPrefillPlan {
    pub(crate) prefill_rows: usize,
    pub(crate) host_reserve: u64,
    pub(crate) grouped_verify: bool,
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) host_base: u64,
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) bytes_per_row: u64,
}

impl HostPrefillPlan {
    /// Fits grouped prefill rows into `capacity` above `self.host_reserve + fixed` and records
    /// the base/per-row figures for optional post-load upscaling.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn admit_prefill(
        &mut self,
        requested: usize,
        context: usize,
        fixed: u64,
        per_row: u64,
        capacity: u64,
    ) {
        let base = self.host_reserve.saturating_add(fixed);
        let (rows, reserve) = fit_prefill(requested, context, base, per_row, capacity);
        self.host_base = base;
        self.bytes_per_row = per_row;
        if rows > 1 {
            self.prefill_rows = rows;
            self.host_reserve = reserve;
        }
    }

    /// Effective host reserve bytes for the final admitted `rows`.
    pub(crate) fn host_reserve_for(&self, rows: usize) -> u64 {
        #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
        if rows > self.prefill_rows && self.bytes_per_row > 0 {
            return self
                .host_base
                .saturating_add((rows as u64).saturating_mul(self.bytes_per_row));
        }
        let _ = rows;
        self.host_reserve
    }

    /// Fits optional grouped-verification workspace and upscaled prefill rows into `capacity`.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_verify_and_prefill(
        mut self,
        state_bytes: u64,
        draft_workspace: u64,
        verify_bytes: u64,
        grouped_verify_extra: Option<u64>,
        requested_rows: usize,
        context: usize,
        prefill_fixed: u64,
        prefill_per_row: u64,
        capacity: Option<u64>,
    ) -> Self {
        if let Some(capacity) = capacity {
            if let Some(extra) = grouped_verify_extra
                && let Some(host_reserve) =
                    fit_grouped_verify(state_bytes, draft_workspace, verify_bytes, extra, capacity)
            {
                self.grouped_verify = true;
                self.host_reserve = host_reserve;
            }
            if requested_rows > 1 {
                self.admit_prefill(
                    requested_rows,
                    context,
                    prefill_fixed,
                    prefill_per_row,
                    capacity,
                );
            }
        }
        self
    }
}

/// Parses an optional positive `usize` environment override, returning `BadRequest` on invalid text.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "read by CUDA prefill row overrides")
)]
pub(crate) fn env_positive_usize(name: &str) -> Result<Option<usize>, EngError> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|text| text.parse::<usize>().ok())
        .filter(|&rows| rows != 0)
        .map(Some)
        .ok_or_else(|| EngError::BadRequest(format!("{name} must be a positive row count")))
}

/// Validates host state reservation against `HostFacts` on Linux. Returns the baseline plan plus
/// optional remaining payload capacity.
pub(crate) fn admit_host_state(
    label: &'static str,
    subject: &'static str,
    state_bytes: u64,
    window_bytes: u64,
    state_needs_admission: bool,
    want_capacity: bool,
) -> Result<(HostPrefillPlan, Option<u64>), EngError> {
    let host_reserve = state_bytes
        .checked_add(window_bytes)
        .ok_or_else(|| EngError::MemoryPlan(format!("{subject} host state size overflows")))?;
    let plan = HostPrefillPlan {
        prefill_rows: 1,
        host_reserve,
        grouped_verify: false,
        #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
        host_base: host_reserve,
        #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
        bytes_per_row: 0,
    };
    #[cfg(target_os = "linux")]
    if state_needs_admission || want_capacity {
        let admission = match crate::family::mem::HostFacts::read(label, subject) {
            Ok(admission) => admission,
            Err(error) if !state_needs_admission => {
                eprintln!("{subject} grouped prefill unavailable: {error:?}");
                return Ok((plan, None));
            }
            Err(error) => return Err(error),
        };
        if state_needs_admission {
            admission.admit_payload(host_reserve, label)?;
        }
        return Ok((plan, Some(admission.payload_spare())));
    }
    let _ = (label, state_needs_admission, want_capacity);
    Ok((plan, None))
}

/// Fits a grouped speculation verification workspace alongside host state and draft workspace.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn fit_grouped_verify(
    state: u64,
    draft: u64,
    verify: u64,
    extra: u64,
    capacity: u64,
) -> Option<u64> {
    let reserve = state.checked_add(verify.checked_add(extra)?.max(draft))?;
    (reserve <= capacity).then_some(reserve)
}

/// Resolves dual-tier host copy count and extra fixed Honeycomb bytes for context planning.
pub(crate) fn dual_kv_host_copies_for_park(
    resident_working_kv: bool,
    native_prefix: bool,
    prefix_copies: u64,
    scaled_prefix_copies: u64,
    park_demand: &crate::family::session_park::SessionParkHostDemand,
) -> (u64, u64) {
    let working_copy = u64::from(!resident_working_kv);
    if park_demand.replaces_legacy_prefix_store {
        (working_copy, park_demand.total_host_bytes)
    } else {
        let prefix = if native_prefix {
            scaled_prefix_copies
        } else {
            prefix_copies
        };
        (working_copy + prefix, 0)
    }
}

/// Computes host state reserve from working state plus either Honeycomb demand or legacy prefix
/// snapshot copies of `prefix_entry_bytes`.
pub(crate) fn host_state_budget_for_kv(
    subject: &'static str,
    working_state_bytes: u64,
    prefix_entry_bytes: u64,
    prefix_copies: u64,
    park_demand: &crate::family::session_park::SessionParkHostDemand,
) -> Result<u64, EngError> {
    if park_demand.replaces_legacy_prefix_store {
        working_state_bytes
            .checked_add(park_demand.total_host_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!("{subject} Honeycomb host reserve overflows"))
            })
    } else {
        let prefix_bytes = prefix_entry_bytes
            .checked_mul(prefix_copies)
            .ok_or_else(|| EngError::MemoryPlan(format!("{subject} host state size overflows")))?;
        working_state_bytes
            .checked_add(prefix_bytes)
            .ok_or_else(|| EngError::MemoryPlan(format!("{subject} host state size overflows")))
    }
}

/// Outcome of bounded host-state admission, carrying effective Honeycomb demand and prefill plan.
pub(crate) struct BoundedHostStateAdmission {
    pub(crate) demand: crate::family::session_park::SessionParkHostDemand,
    pub(crate) state_bytes: u64,
    pub(crate) plan: HostPrefillPlan,
    pub(crate) capacity: Option<u64>,
}

impl BoundedHostStateAdmission {
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn into_plan_ignoring_cuda(
        self,
    ) -> (
        HostPrefillPlan,
        crate::family::session_park::SessionParkHostDemand,
    ) {
        let _ = (self.state_bytes, self.capacity);
        (self.plan, self.demand)
    }
}

/// Admits host state against `prefix_bounds = (min_entry, max_entry)` and Honeycomb auto-fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_host_state_with_bounds(
    label: &'static str,
    subject: &'static str,
    working_state_bytes: u64,
    prefix_bounds: (u64, u64),
    prefix_copies: u64,
    window_bytes: u64,
    park_demand: &crate::family::session_park::SessionParkHostDemand,
    state_needs_admission: bool,
    want_capacity: bool,
) -> Result<BoundedHostStateAdmission, EngError> {
    let admit_with_demand = |demand: &crate::family::session_park::SessionParkHostDemand| {
        let max_state = host_state_budget_for_kv(
            subject,
            working_state_bytes,
            prefix_bounds.1,
            prefix_copies,
            demand,
        )?;
        match admit_host_state(
            label,
            subject,
            max_state,
            window_bytes,
            state_needs_admission,
            want_capacity,
        ) {
            Ok(admitted) => Ok((max_state, admitted)),
            Err(EngError::MemoryPlan(_))
                if prefix_bounds.0 < prefix_bounds.1
                    && !demand.replaces_legacy_prefix_store
                    && prefix_copies > 0 =>
            {
                let min_state = host_state_budget_for_kv(
                    subject,
                    working_state_bytes,
                    prefix_bounds.0,
                    prefix_copies,
                    demand,
                )?;
                let admitted = admit_host_state(
                    label,
                    subject,
                    min_state,
                    window_bytes,
                    state_needs_admission,
                    want_capacity,
                )?;
                Ok((min_state, admitted))
            }
            Err(err) => Err(err),
        }
    };
    match admit_with_demand(park_demand) {
        Ok((state_bytes, (plan, capacity))) => Ok(BoundedHostStateAdmission {
            demand: *park_demand,
            state_bytes,
            plan,
            capacity,
        }),
        Err(EngError::MemoryPlan(reason)) if park_demand.auto_fallback_eligible() => {
            eprintln!(
                "{subject}: Honeycomb auto host admission deferred ({reason}); falling back to legacy PrefixStore"
            );
            let fallback = crate::family::session_park::SessionParkHostDemand::disabled();
            let (fallback_bytes, (plan, capacity)) = admit_with_demand(&fallback)?;
            Ok(BoundedHostStateAdmission {
                demand: fallback,
                state_bytes: fallback_bytes,
                plan,
                capacity,
            })
        }
        Err(err) => Err(err),
    }
}

/// Fits a grouped prefill row width into the remaining host payload capacity.
///
/// Preserves the exact `requested.min(context)` geometry where host memory can afford it. On
/// host-memory constraint below that target, quantizes down to the largest power-of-two bucket
/// (`<= fit`). This prevents small host/cgroup memory fluctuations across restarts from shifting
/// GEMM chunk boundaries row-by-row. Never rounds upward beyond `fit`.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn fit_prefill(
    requested: usize,
    context: usize,
    state_bytes: u64,
    bytes_per_row: u64,
    capacity: u64,
) -> (usize, u64) {
    let target = requested.min(context);
    let fit = usize::try_from(
        capacity
            .saturating_sub(state_bytes)
            .checked_div(bytes_per_row)
            .unwrap_or(0),
    )
    .unwrap_or(usize::MAX);
    let rows = if fit >= target {
        target
    } else if fit < 2 {
        1
    } else {
        1usize << (usize::BITS - 1 - fit.leading_zeros())
    };
    if rows < 2 {
        return (1, state_bytes);
    }
    (rows, state_bytes + rows as u64 * bytes_per_row)
}

/// Post-KV device and host constraints for automatic grouped-prefill row upscaling.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AutoPrefillShape {
    /// Baseline row count preserved when larger chunks cannot fit.
    pub(crate) floor_rows: usize,
    /// Upper bound for automatic upscaling (power-of-two ceiling, e.g. 2,048).
    pub(crate) max_rows: usize,
    /// Maximum rows permitted by post-load host memory and model context.
    pub(crate) host_cap: usize,
    /// Model hidden width in elements.
    pub(crate) hidden: usize,
    /// Widest projection input width (max of hidden and attention output width).
    pub(crate) proj_width: usize,
    /// Peak sealed depth-attention blocks held simultaneously during banked passes.
    pub(crate) peak_blocks: usize,
    /// Lazy post-startup persistent GPU allocations (decode TokenWorkspace + attention prefill
    /// arena + PlaneGemm fixups) that stay resident alongside later prefill requests.
    pub(crate) post_startup_persistent: u64,
    /// Minimum post-alloc free VRAM required so lazy TokenWorkspace::fits still admits resident
    /// decode after the first prefill populates conv_pool and prefill arenas.
    pub(crate) decode_admission_floor: u64,
    /// Minimum free VRAM to preserve beyond peak chunk allocations.
    pub(crate) headroom: u64,
}

/// Conservative upper bound on transient GPU bytes live during one grouped prefill chunk of `rows`
/// rows beyond the persistent expert prefill scratch. Includes device prompt streams (active,
/// prelude, bank), attention/MLP/controller staging, and pooled output convolutions (four pooled
/// plus two open on a distinct tail length). Also includes the resident MLP controller
/// and quantized projection activation planes.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn transient_prefill_device_bytes(
    rows: usize,
    hidden: usize,
    proj_width: usize,
    peak_blocks: usize,
) -> Option<u64> {
    const F32_BYTES: u64 = 4;
    const Q8_1_BLOCK_ELEMS: u64 = 32;
    const Q8_1_BLOCK_BYTES: u64 = 36;
    const CONTROLLER_TILE_BYTES: u64 = 8 << 20;

    let rows = u64::try_from(rows).ok()?;
    let hidden = u64::try_from(hidden).ok()?;
    let proj_width = u64::try_from(proj_width.max(hidden as usize)).ok()?;
    let peak_blocks = u64::try_from(peak_blocks).ok()?;
    // 3 * (1 + peak_blocks) prompt stream slabs + 10 (inputs/mlp/controls)
    // + 12 (4 pooled conv sets + 2 open sets) + 3 (resident MLP controller input/output).
    let slabs = peak_blocks
        .checked_add(1)?
        .checked_mul(3)?
        .checked_add(25)?;
    let slab_bytes = slabs
        .checked_mul(rows)?
        .checked_mul(hidden)?
        .checked_mul(F32_BYTES)?;
    // Up to 3 Q8_1 Q/K/V planes plus one output-projection plane at proj_width.
    let q8_planes = proj_width
        .div_ceil(Q8_1_BLOCK_ELEMS)
        .checked_mul(Q8_1_BLOCK_BYTES)?
        .checked_mul(rows)?
        .checked_mul(4)?;
    slab_bytes
        .checked_add(q8_planes)?
        .checked_add(CONTROLLER_TILE_BYTES)
}

/// Computes `(post_startup_persistent, decode_admission_floor)` for lazy GPU allocations made
/// during the first prefill and first decode token. Covers the `attention::prefill` 32 MiB arena
/// and up to three `PlaneGemm` fixup buffers at 16 MiB cap each. Also covers `TokenWorkspace`
/// embedding, per-visit arenas, and `token_growth_reserve` for enabled resident decode
/// (`embed_bytes > 0`).
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn post_startup_gpu_reserves(
    embed_bytes: u64,
    unpadded_vocab: usize,
    hidden: usize,
    visits: usize,
    token_growth_reserve: u64,
) -> (u64, u64) {
    const ATTN_PREFILL_ARENA: u64 = 32 << 20;
    const PLANE_GEMM_FIXUPS: u64 = 3 * (16 << 20);
    const PER_VISIT_DECODE_ARENA: u64 = 2 << 20;
    let lazy_prefill = ATTN_PREFILL_ARENA + PLANE_GEMM_FIXUPS;
    if embed_bytes == 0 {
        return (lazy_prefill, lazy_prefill);
    }
    let logits_and_rows = (unpadded_vocab as u64)
        .saturating_add((hidden as u64).saturating_mul(6))
        .saturating_mul(4);
    let token_arenas = logits_and_rows
        .saturating_add((visits as u64).saturating_mul(PER_VISIT_DECODE_ARENA))
        .saturating_add(4 << 20);
    let persistent = embed_bytes
        .saturating_add(token_arenas)
        .saturating_add(lazy_prefill);
    let decode_floor = persistent.saturating_add(token_growth_reserve);
    (persistent, decode_floor)
}

/// Descending power-of-two upscale candidates strictly above `floor_rows` and at most
/// `max_rows.min(host_cap)`.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn auto_prefill_candidates(shape: AutoPrefillShape) -> Vec<usize> {
    let cap = shape.max_rows.min(shape.host_cap);
    if cap <= shape.floor_rows || shape.floor_rows == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut candidate = 1usize << (usize::BITS - 1 - cap.leading_zeros());
    while candidate > shape.floor_rows {
        out.push(candidate);
        candidate >>= 1;
    }
    out
}

/// Selects the widest automatic prefill row count in `floor_rows..=max_rows` that fits the VRAM
/// and reservation constraints. Its persistent workspace, transient chunk allocations,
/// and post-startup persistent reserves must leave at least `shape.headroom` free VRAM. Those
/// allocations must also preserve `shape.decode_admission_floor` for lazy resident decode
/// admission. A candidate qualifies only after `reserve(rows, post_alloc_floor)`
/// succeeds with a true result. Falls back to `shape.floor_rows` under constraint.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn plan_auto_prefill_rows(
    shape: AutoPrefillShape,
    free_vram: u64,
    persistent_bytes: impl Fn(usize) -> Option<u64>,
    mut reserve: impl FnMut(usize, u64) -> Result<bool, EngError>,
) -> Result<usize, EngError> {
    for rows in auto_prefill_candidates(shape) {
        let Some(persistent) = persistent_bytes(rows) else {
            continue;
        };
        let Some(transient) =
            transient_prefill_device_bytes(rows, shape.hidden, shape.proj_width, shape.peak_blocks)
        else {
            continue;
        };
        let Some(prefill_floor) = transient
            .checked_add(shape.post_startup_persistent)
            .and_then(|b| b.checked_add(shape.headroom))
        else {
            continue;
        };
        // Four pooled conv sets (8 hidden slabs) remain resident before the first decode token.
        let Some(conv_retained) = u64::try_from(rows)
            .ok()
            .and_then(|r| r.checked_mul(u64::try_from(shape.hidden).ok()?))
            .and_then(|n| n.checked_mul(8 * 4))
        else {
            continue;
        };
        let Some(decode_floor) = shape.decode_admission_floor.checked_add(conv_retained) else {
            continue;
        };
        let post_alloc_floor = prefill_floor.max(decode_floor);
        let Some(total_needed) = persistent.checked_add(post_alloc_floor) else {
            continue;
        };
        if total_needed <= free_vram && reserve(rows, post_alloc_floor)? {
            return Ok(rows);
        }
    }
    Ok(shape.floor_rows)
}

/// Inputs passed from startup to the CUDA backend for optional post-KV prefill-row upscaling.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) struct AutoPrefillRequest<'a> {
    pub(crate) floor_rows: usize,
    pub(crate) max_rows: usize,
    pub(crate) plan: &'a HostPrefillPlan,
}

/// Computes the post-load host row cap for automatic upscaling against live free host memory.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn post_load_host_prefill_cap(
    plan: &HostPrefillPlan,
    max_rows: usize,
    context: usize,
    label: &'static str,
    subject: &'static str,
) -> usize {
    if plan.bytes_per_row == 0 {
        return plan.prefill_rows;
    }
    let Some(live_free) = probe_host_free(label, subject) else {
        return plan.prefill_rows;
    };
    let (rows, _) = fit_prefill(
        max_rows,
        context,
        plan.host_base,
        plan.bytes_per_row,
        live_free,
    );
    rows.max(plan.prefill_rows)
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
impl AutoPrefillRequest<'_> {
    /// Plans and reserves an upscaled prefill row count on device, bounded by live host RAM,
    /// `context`, `row_cap`, post-startup lazy reserves, and post-KV `free_vram`.
    pub(crate) fn plan_on_device(
        &self,
        [context, row_cap, hidden, proj_width, peak_blocks]: [usize; 5],
        [
            free_vram,
            post_startup_persistent,
            decode_admission_floor,
            headroom,
        ]: [u64; 4],
        persistent_bytes: impl Fn(usize) -> Option<u64>,
        reserve: impl FnMut(usize, u64) -> Result<bool, EngError>,
    ) -> Result<usize, EngError> {
        let host_cap = post_load_host_prefill_cap(
            self.plan,
            self.max_rows,
            context,
            "Inkling prefill rows",
            "Inkling",
        )
        .min(row_cap);
        let shape = AutoPrefillShape {
            floor_rows: self.floor_rows,
            max_rows: self.max_rows,
            host_cap,
            hidden,
            proj_width,
            peak_blocks,
            post_startup_persistent,
            decode_admission_floor,
            headroom,
        };
        plan_auto_prefill_rows(shape, free_vram, persistent_bytes, reserve)
    }
}

/// Plans the served context across optional host and device memory budgets `(free, fixed, per_pos)`
/// using [`plan_context`] aligned to 256 positions. Falls back to `default_ctx.min(trained)` with
/// no probed memory tier, or for a tier admitting less than the floor.
pub(crate) fn plan_dual_context(
    family: &str,
    trained: u32,
    default_ctx: u32,
    host: Option<(u64, u64, u64)>,
    card: Option<(u64, u64, u64)>,
) -> u32 {
    let trained_us = trained as usize;
    let floor = (default_ctx as usize).min(trained_us);
    let mut best = trained_us;
    let mut probed = false;
    for (free, fixed, per_position) in [host, card].into_iter().flatten() {
        probed = true;
        let fit = plan_context(
            family,
            ContextBudget {
                free,
                fixed,
                per_position,
                trained: trained_us,
                requested: None,
                floor,
                align: 256,
            },
        )
        .unwrap_or(floor);
        best = best.min(fit);
    }
    let chosen = if probed { best } else { floor };
    u32::try_from(chosen).unwrap_or(trained)
}

/// Waits for the planned context announcement, shutting the engine down cleanly on startup failure.
fn await_planned_ready(
    engine: Engine,
    resolved: &Receiver<Announcement<u32>>,
    what: &str,
) -> Result<(Engine, u32), EngError> {
    match resolved.recv() {
        Ok(Ok(context)) => Ok((engine, context)),
        Ok(Err(cause)) => {
            let _ = engine.shutdown();
            Err(EngError::Checkpoint(format!(
                "{what} start failed before the model was ready: {cause}"
            )))
        }
        Err(_) => {
            let report = engine.shutdown();
            Err(EngError::Checkpoint(format!(
                "{what} start failed before the model was ready: {}",
                report
                    .failure
                    .unwrap_or_else(|| "the engine thread ended without a cause".into())
            )))
        }
    }
}

/// Like [`spawn_planned_engine`], letting `make` choose between two concrete [`ExecutorOps`]
/// implementations after post-weight device admission without loading weights twice.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn spawn_planned_either<A, B, F>(
    prefill_chunk: usize,
    ready_note: ReadyNote,
    what: &str,
    make: F,
) -> Result<(Engine, u32), EngError>
where
    A: ExecutorOps + 'static,
    B: ExecutorOps + 'static,
    F: FnOnce(
            &Stages<'_>,
            &mut dyn FnMut(u32),
        ) -> Result<crate::sched::worker::BuiltExecutor<A, B>, EngError>
        + Send
        + 'static,
{
    let (announce, resolved) = sync_channel::<Announcement<u32>>(1);
    let engine = crate::sched::worker::spawn_engine_noted_either(
        prefill_chunk,
        ready_note,
        move |stages| {
            let mut announced = false;
            let mut send_context = |context: u32| {
                if !announced {
                    announced = true;
                    let _ = announce.try_send(Ok(context));
                }
            };
            let built = make(stages, &mut send_context);
            if let Err(ref error) = built
                && !announced
            {
                let _ = announce.try_send(Err(error.describe()));
            }
            built
        },
    )?;
    await_planned_ready(engine, &resolved, what)
}

/// Spawns an engine worker whose `make` closure plans the served context on the worker thread,
/// announces that `u32` context via the provided callback, and builds `(executor, session)`.
/// On any startup error or worker panic before the context is announced, joins the worker cleanly
/// via `Engine::shutdown` and returns the cause.
pub(crate) fn spawn_planned_engine<E, F>(
    prefill_chunk: usize,
    ready_note: ReadyNote,
    what: &str,
    make: F,
) -> Result<(Engine, u32), EngError>
where
    E: ExecutorOps + 'static,
    F: FnOnce(&Stages<'_>, &mut dyn FnMut(u32)) -> Result<(E, E::Session), EngError>
        + Send
        + 'static,
{
    let (announce, resolved) = sync_channel::<Announcement<u32>>(1);
    let engine = spawn_engine_noted(prefill_chunk, ready_note, move |stages| {
        let mut announced = false;
        let mut send_context = |context: u32| {
            if !announced {
                announced = true;
                let _ = announce.try_send(Ok(context));
            }
        };
        let built = make(stages, &mut send_context);
        if let Err(ref error) = built
            && !announced
        {
            let _ = announce.try_send(Err(error.describe()));
        }
        built
    })?;
    await_planned_ready(engine, &resolved, what)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::executor::GenerationState;
    use crate::tokenizer::DecodeBatch;
    use std::sync::mpsc::sync_channel;

    struct DummyExec;
    impl ExecutorOps for DummyExec {
        type Session = ();
        fn history<'s>(&self, _st: &'s ()) -> &'s [u32] {
            &[]
        }
        fn reset(&mut self, _st: &mut ()) -> Result<(), EngError> {
            Ok(())
        }
        fn prefill(&mut self, _st: &mut (), _toks: &[u32]) -> Result<(), EngError> {
            Ok(())
        }
        fn decode(
            &mut self,
            _session: &mut (),
            _generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            Ok(DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: None,
            })
        }
        fn boundary(&mut self, _st: &mut ()) {}
    }

    #[test]
    fn the_start_takes_what_the_engine_thread_announced() {
        let (sender, receiver) = sync_channel::<Announcement<u32>>(1);
        sender.send(Ok(75_776)).expect("send");
        let got = await_announced(&receiver, "x", || panic!("no failure is asked for"));
        assert_eq!(got.expect("choice"), 75_776);
    }

    #[test]
    fn a_failure_before_the_choice_is_the_start_failure() {
        let (sender, receiver) = sync_channel::<Announcement<u32>>(1);
        sender
            .send(Err("no CUDA device".to_string()))
            .expect("send");
        let error = await_announced(&receiver, "Bolt", || None)
            .expect_err("failure")
            .describe();
        assert_eq!(
            error,
            "Bolt start failed before the memory plan: no CUDA device"
        );
        // The thread ended and dropped the sender: the engine's recorded cause is used.
        let (sender, receiver) = sync_channel::<Announcement<u32>>(1);
        drop(sender);
        let error = await_announced(&receiver, "Bolt", || Some("unreadable".to_string()))
            .expect_err("failure")
            .describe();
        assert!(
            error.ends_with("before the memory plan: unreadable"),
            "{error}"
        );
        // No cause recorded: the text still says what happened.
        let (sender, receiver) = sync_channel::<Announcement<u32>>(1);
        drop(sender);
        let error = await_announced(&receiver, "Bolt", || None)
            .expect_err("failure")
            .describe();
        assert!(error.contains("ended without a cause"), "{error}");
    }

    #[test]
    fn an_error_is_announced_once_and_a_taken_slot_is_left_alone() {
        let (sender, receiver) = sync_channel::<Announcement<u32>>(1);
        let failed: Result<(), EngError> = Err(EngError::BadRequest("boom".into()));
        announce_failure(&failed, Some(&sender));
        // A second failure finds the slot full and is dropped without blocking.
        announce_failure(&failed, Some(&sender));
        announce_failure::<u32, ()>(&Ok(()), Some(&sender));
        assert!(matches!(receiver.try_recv(), Ok(Err(_))));
        assert!(receiver.try_recv().is_err());
        announce_failure::<u32, ()>(&failed, None);
    }

    #[test]
    fn plan_context_with_reserve_tries_the_reserve_first() {
        let base = ContextBudget {
            free: 10_000,
            fixed: 2_000,
            per_position: 10,
            trained: 1_024,
            requested: None,
            floor: 256,
            align: 256,
        };
        // Room for the reserve: (8000 - 1000) / 10 = 700 positions, aligned down to 512.
        assert_eq!(plan_context_with_reserve("test", base, 1_000).unwrap(), 512);
        // No reserve plans the plain ceiling.
        assert_eq!(plan_context_with_reserve("test", base, 0).unwrap(), 768);
        // A reserve that leaves exactly the floor is kept: (8000 - 5440) / 10 = 256 positions.
        assert_eq!(plan_context_with_reserve("test", base, 5_440).unwrap(), 256);
        // One byte more of reserve cannot fund the floor, so the plain ceiling is planned.
        assert_eq!(plan_context_with_reserve("test", base, 5_441).unwrap(), 768);
        // An explicit request is served the same way: 768 positions fit without the reserve only.
        let wanted = ContextBudget {
            requested: Some(768),
            ..base
        };
        assert_eq!(
            plan_context_with_reserve("test", wanted, 5_441).unwrap(),
            768
        );
        // An error that does not depend on the fixed part surfaces from the second attempt.
        let above = ContextBudget {
            requested: Some(2_048),
            ..base
        };
        assert!(plan_context_with_reserve("test", above, 1_000).is_err());
        // A reserve that overflows the fixed part is not tried.
        let huge = ContextBudget {
            fixed: u64::MAX,
            ..base
        };
        assert!(plan_context_with_reserve("test", huge, 1).is_err());
    }

    #[test]
    fn plan_context_sizes_aligns_and_refuses_cleanly() {
        let base = ContextBudget {
            free: 10_000,
            fixed: 2_000,
            per_position: 10,
            trained: 1_024,
            requested: None,
            floor: 256,
            align: 256,
        };
        // 8000 / 10 = 800 -> aligned down to 768.
        assert_eq!(plan_context("test", base).unwrap(), 768);
        // Exact alignment (align = 1) keeps all 800.
        assert_eq!(
            plan_context("test", ContextBudget { align: 1, ..base }).unwrap(),
            800
        );
        // Clamped to trained when memory exceeds trained.
        assert_eq!(
            plan_context(
                "test",
                ContextBudget {
                    free: 1_000_000,
                    ..base
                }
            )
            .unwrap(),
            1_024
        );
        // Explicit request within raw_affordable (even if unaligned) succeeds; above refuses MemoryPlan.
        assert_eq!(
            plan_context(
                "test",
                ContextBudget {
                    requested: Some(800),
                    ..base
                }
            )
            .unwrap(),
            800
        );
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    requested: Some(801),
                    ..base
                }
            ),
            Err(EngError::MemoryPlan(_))
        ));
        // Explicit request below floor returns BadRequest (not MemoryPlan).
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    requested: Some(128),
                    ..base
                }
            ),
            Err(EngError::BadRequest(_))
        ));
        // Trained smaller than align keeps raw_affordable instead of rounding to 0.
        assert_eq!(
            plan_context(
                "test",
                ContextBudget {
                    trained: 128,
                    floor: 64,
                    ..base
                }
            )
            .unwrap(),
            128
        );
        // Above trained or zero is BadRequest.
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    requested: Some(0),
                    ..base
                }
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    requested: Some(2_048),
                    ..base
                }
            ),
            Err(EngError::BadRequest(_))
        ));
        // Insufficient free memory or below floor refuses MemoryPlan.
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    free: 1_000,
                    ..base
                }
            ),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(matches!(
            plan_context(
                "test",
                ContextBudget {
                    free: 3_000,
                    ..base
                }
            ),
            Err(EngError::MemoryPlan(_))
        ));
        // Zero per_position fits up to trained whenever free >= fixed.
        assert_eq!(
            plan_context(
                "test",
                ContextBudget {
                    per_position: 0,
                    ..base
                }
            )
            .unwrap(),
            1_024
        );
    }

    #[test]
    fn spawn_planned_engine_announces_and_cleans_up_on_error_or_panic() {
        let (engine, ctx) = spawn_planned_engine(16, None, "dummy", |_stages, announce| {
            announce(4_096);
            Ok((DummyExec, ()))
        })
        .expect("happy path");
        assert_eq!(ctx, 4_096);
        let _ = engine.shutdown();

        let err = spawn_planned_engine::<DummyExec, _>(16, None, "dummy", |_stages, _announce| {
            Err(EngError::MemoryPlan("no room".into()))
        })
        .err()
        .expect("early error");
        assert!(err.describe().contains("no room"), "{err:?}");

        let err = spawn_planned_engine::<DummyExec, _>(16, None, "dummy", |_stages, _announce| {
            panic!("boom before announce");
        })
        .err()
        .expect("panic before announce");
        assert!(err.describe().contains("dummy start failed"), "{err:?}");
    }

    #[test]
    fn plan_dual_kv_context_respects_host_and_card_budgets() {
        let shape = DualKvShape {
            trained: 262_144,
            default_ctx: 8_192,
            global_visits: 3,
            local_visits: 3,
            total_visits: 6,
            kv_heads: 2,
            head_dim: 64,
            swa_kv_heads: 2,
            swa_head_dim: 64,
            window: 512,
            copies: 1,
            extra_host_fixed_bytes: 0,
            weight_bytes: 1 << 30,
        };
        assert_eq!(plan_dual_kv_context("dual_kv", shape, None, None), 8_192);
        // Missing card probe stays at default_ctx instead of over-planning from host RAM alone.
        assert_eq!(
            plan_dual_kv_context("dual_kv", shape, Some(64 << 30), None),
            8_192
        );
        assert_eq!(
            plan_dual_kv_context("dual_kv", shape, Some(64 << 30), Some(24 << 30)),
            262_144
        );
        let tight = plan_dual_kv_context(
            "dual_kv",
            shape,
            Some(64 << 30),
            Some((1 << 30) + crate::expert_tier::VRAM_HEADROOM_BYTES + (20 << 20)),
        );
        assert!(
            (8_192..262_144).contains(&tight) && tight.is_multiple_of(256),
            "{tight}"
        );
        // Device-only KV (`copies = 0`) plans 512K from card VRAM even on a 16 GiB host.
        let inkling_512k = DualKvShape {
            trained: 1_048_576,
            default_ctx: 8_192,
            global_visits: 8,
            local_visits: 40,
            total_visits: 48,
            kv_heads: 8,
            head_dim: 128,
            swa_kv_heads: 8,
            swa_head_dim: 128,
            window: 1_024,
            copies: 0,
            extra_host_fixed_bytes: 0,
            weight_bytes: 8 << 30,
        };
        let planned = plan_dual_kv_context("dual_kv", inkling_512k, Some(16 << 30), Some(24 << 30));
        assert!(planned >= 524_288, "expected >= 524288, got {planned}");
        let planned_no_host = plan_dual_kv_context("dual_kv", inkling_512k, None, Some(24 << 30));
        assert!(
            planned_no_host >= 524_288,
            "expected >= 524288 without host probe, got {planned_no_host}"
        );
        // Honeycomb host admission (`copies = 1` + bounded `extra_host_fixed_bytes`) unlocks
        // significantly higher context than legacy 4-copy host-F32 `PrefixStore` on a 16 GiB host.
        let legacy_4copy = DualKvShape {
            copies: 4,
            extra_host_fixed_bytes: 0,
            ..inkling_512k
        };
        let honeycomb_1copy = DualKvShape {
            copies: 1,
            extra_host_fixed_bytes: 2 << 30,
            ..inkling_512k
        };
        let legacy_ctx =
            plan_dual_kv_context("dual_kv", legacy_4copy, Some(16 << 30), Some(24 << 30));
        let honeycomb_ctx =
            plan_dual_kv_context("dual_kv", honeycomb_1copy, Some(16 << 30), Some(24 << 30));
        assert!(
            honeycomb_ctx > legacy_ctx,
            "expected Honeycomb 1-copy + 2 GiB budget ({honeycomb_ctx}) > legacy 4-copy ({legacy_ctx})"
        );
    }

    #[test]
    fn grouped_prefill_fits_requested_width_and_context() {
        assert_eq!(fit_prefill(512, 768, 100, 20, 20_000), (512, 10_340));
        assert_eq!(fit_prefill(usize::MAX, 128, 100, 20, 20_000), (128, 2_660));
        // Explicit non-power-of-two user request is preserved verbatim when affordable.
        assert_eq!(fit_prefill(300, 8_192, 100, 20, 20_000), (300, 6_100));
    }

    #[test]
    fn grouped_prefill_reserves_workspace_and_quantizes_under_pressure() {
        // 2,799 / 80 = 34 affordable rows (< 512 requested) -> quantized down to 32 (never up).
        assert_eq!(fit_prefill(512, 768, 200, 80, 2_999), (32, 2_760));
        assert_eq!(fit_prefill(512, 768, 200, 80, 359), (1, 200));
        assert_eq!(fit_prefill(512, 768, 200, 80, 199), (1, 200));
        // Canonical power-of-two ladder across host-constrained boundaries (never exceeds budget).
        let state = 1_000u64;
        let per_row = 100u64;
        for (affordable, expected) in [
            (513usize, 512usize),
            (512, 512),
            (511, 256),
            (281, 256),
            (257, 256),
            (256, 256),
            (255, 128),
            (240, 128),
            (128, 128),
            (127, 64),
            (3, 2),
            (2, 2),
            (1, 1),
        ] {
            let cap = state + (affordable as u64) * per_row;
            let (rows, reserve) = fit_prefill(1_024, 8_192, state, per_row, cap);
            assert_eq!(rows, expected, "affordable={affordable}");
            assert!(reserve <= cap, "reserve {reserve} exceeded budget {cap}");
        }
        // Constrained below an explicit non-power-of-two request quantizes down without exceeding.
        assert_eq!(
            fit_prefill(300, 8_192, state, per_row, state + 280 * per_row),
            (256, state + 256 * per_row)
        );
    }

    #[test]
    fn grouped_verify_uses_only_the_larger_speculation_workspace() {
        assert_eq!(fit_grouped_verify(200, 80, 60, 40, 300), Some(300));
        assert_eq!(fit_grouped_verify(200, 80, 60, 40, 299), None);
        assert_eq!(fit_grouped_verify(200, 150, 60, 40, 350), Some(350));
        assert_eq!(fit_grouped_verify(200, 0, u64::MAX, 40, u64::MAX), None);
    }

    #[test]
    fn host_state_budget_for_kv_honors_native_prefix_and_honeycomb() {
        use crate::family::session_park::{SessionParkHostDemand, SessionParkMode};

        let legacy = SessionParkHostDemand::disabled();
        // 128K (131,072 pos) Inkling-2 Int8G32 native rings: 12.0 MiB non-KV working state
        // + 3 * 2,374,664,192 B (conv 3,833,856 + 1,089,536 * 2,176) = 7,136,575,488 B (< 7 GiB).
        let working_resident = 12_582_912u64;
        let native_entry = 2_374_664_192u64;
        let total = host_state_budget_for_kv("Inkling", working_resident, native_entry, 3, &legacy)
            .expect("native prefix budget");
        assert_eq!(total, 7_136_575_488);

        let honeycomb = SessionParkHostDemand {
            mode: SessionParkMode::Auto,
            park_budget_bytes: 16 << 30,
            gdn_budget_bytes: 0,
            staging_bytes: 64 << 20,
            total_host_bytes: (16 << 30) + (64 << 20),
            replaces_legacy_prefix_store: true,
            explicit_env_override: false,
        };
        let hc_total =
            host_state_budget_for_kv("Inkling", working_resident, native_entry, 3, &honeycomb)
                .expect("honeycomb budget");
        assert_eq!(hc_total, working_resident + honeycomb.total_host_bytes);
        assert_eq!(
            dual_kv_host_copies_for_park(true, true, 3, 1, &honeycomb),
            (0, honeycomb.total_host_bytes)
        );
        assert_eq!(
            dual_kv_host_copies_for_park(false, false, 3, 1, &legacy),
            (4, 0)
        );
        let base_plan = HostPrefillPlan {
            prefill_rows: 1,
            host_reserve: 200,
            grouped_verify: false,
            host_base: 200,
            bytes_per_row: 0,
        };
        let uncapped =
            base_plan.with_verify_and_prefill(200, 80, 60, Some(40), 512, 262_144, 500, 100, None);
        assert!(
            !uncapped.grouped_verify && uncapped.prefill_rows == 1 && uncapped.host_reserve == 200
        );
        let capped = uncapped.with_verify_and_prefill(
            200,
            80,
            60,
            Some(40),
            512,
            262_144,
            500,
            100,
            Some(100_000),
        );
        assert!(capped.grouped_verify);
        assert_eq!(capped.prefill_rows, 512);
        assert_eq!(capped.host_reserve_for(512), 52_000);
    }

    #[test]
    fn auto_prefill_planner_scales_up_when_free_vram_allows_and_falls_back_under_pressure() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        // Realistic Inkling-2-Mini post-startup lazy reserves (Q6_K embed ~362 MiB, 48 visits,
        // ~558 MiB token_growth_reserve, 32 MiB attn prefill arena, 48 MiB PlaneGemm fixups).
        let (post_persistent, decode_floor) =
            post_startup_gpu_reserves(362 * mib, 200_058, 2_304, 48, 558 * mib);
        let shape = AutoPrefillShape {
            floor_rows: 512,
            max_rows: 2_048,
            host_cap: 2_048,
            hidden: 2_304,
            proj_width: 3_072,
            peak_blocks: 12,
            post_startup_persistent: post_persistent,
            decode_admission_floor: decode_floor,
            headroom: 320 * mib,
        };
        // Persistent arena + gemm_q scratch scales linearly with rows (~583 MiB at 2048).
        let persistent = |rows: usize| Some((rows as u64) * 298_000);
        let transient_2048 = transient_prefill_device_bytes(2_048, 2_304, 3_072, 12).unwrap();
        let transient_1024 = transient_prefill_device_bytes(1_024, 2_304, 3_072, 12).unwrap();
        assert!(transient_2048 > 1_100 * mib && transient_2048 < 1_300 * mib);
        assert!(transient_1024 < transient_2048);

        // 256K (~7.8 GiB free) and 512K (~3.6 GiB free) on 24 GiB card both admit 2048.
        let floor_2048 = (transient_2048 + post_persistent + shape.headroom)
            .max(decode_floor + 2_048 * 2_304 * 32);
        for free in [7_800 * mib, 3_600 * mib] {
            let mut reserved = Vec::new();
            let chosen = plan_auto_prefill_rows(shape, free, persistent, |rows, floor| {
                reserved.push((rows, floor));
                Ok(true)
            })
            .unwrap();
            assert_eq!(chosen, 2_048);
            assert_eq!(reserved, [(2_048, floor_2048)]);
        }

        // Mid-range card (~2.05 GiB free): 2048 would risk Request-2 OOM after TokenWorkspace,
        // so planner steps down to 1024.
        let chosen =
            plan_auto_prefill_rows(shape, 2_050 * mib, persistent, |_, _| Ok(true)).unwrap();
        assert_eq!(chosen, 1_024);

        // Tight card (~1.2 GiB free): even 1024 would jeopardize TokenWorkspace::fits -> 512 floor.
        let mut tried = Vec::new();
        let chosen = plan_auto_prefill_rows(shape, 1_200 * mib, persistent, |rows, _| {
            tried.push(rows);
            Ok(true)
        })
        .unwrap();
        assert_eq!(chosen, 512);
        assert!(tried.is_empty());

        // Exact boundary for 1024 and 1 byte below it.
        let floor_1024 = (transient_1024 + post_persistent + shape.headroom)
            .max(decode_floor + 1_024 * 2_304 * 32);
        let exact_1024 = persistent(1_024).unwrap() + floor_1024;
        assert_eq!(
            plan_auto_prefill_rows(shape, exact_1024, persistent, |_, _| Ok(true)).unwrap(),
            1_024
        );
        assert_eq!(
            plan_auto_prefill_rows(shape, exact_1024 - 1, persistent, |_, _| Ok(true)).unwrap(),
            512
        );

        // Driver granularity declines 2048 reservation -> steps down to 1024, then 512.
        let mut tried = Vec::new();
        let chosen = plan_auto_prefill_rows(shape, 8 * gib, persistent, |rows, _| {
            tried.push(rows);
            Ok(rows <= 1_024)
        })
        .unwrap();
        assert_eq!(chosen, 1_024);
        assert_eq!(tried, [2_048, 1_024]);

        let mut tried = Vec::new();
        let chosen = plan_auto_prefill_rows(shape, 8 * gib, persistent, |rows, _| {
            tried.push(rows);
            Ok(false)
        })
        .unwrap();
        assert_eq!(chosen, 512);
        assert_eq!(tried, [2_048, 1_024]);

        // Host RAM / context cap bounds upscale candidates, and usize::MAX does not overflow.
        assert_eq!(
            auto_prefill_candidates(AutoPrefillShape {
                host_cap: 1_536,
                ..shape
            }),
            [1_024]
        );
        assert!(
            auto_prefill_candidates(AutoPrefillShape {
                host_cap: 512,
                ..shape
            })
            .is_empty()
        );
        assert!(
            !auto_prefill_candidates(AutoPrefillShape {
                max_rows: usize::MAX,
                host_cap: usize::MAX,
                ..shape
            })
            .is_empty()
        );

        // Overflow safety: pathological headroom safely returns floor_rows.
        let chosen = plan_auto_prefill_rows(
            AutoPrefillShape {
                headroom: u64::MAX,
                ..shape
            },
            u64::MAX,
            persistent,
            |_, _| Ok(true),
        )
        .unwrap();
        assert_eq!(chosen, 512);

        // HostPrefillPlan::admit_prefill and host_reserve_for track effective host reserve.
        let mut host_plan = HostPrefillPlan {
            prefill_rows: 1,
            host_reserve: 1_000,
            grouped_verify: false,
            host_base: 1_000,
            bytes_per_row: 0,
        };
        host_plan.admit_prefill(512, 262_144, 500, 100, 100_000);
        assert_eq!(host_plan.prefill_rows, 512);
        assert_eq!(host_plan.host_reserve_for(512), 1_500 + 512 * 100);
        assert_eq!(host_plan.host_reserve_for(2_048), 1_500 + 2_048 * 100);
        let req = AutoPrefillRequest {
            floor_rows: host_plan.prefill_rows,
            max_rows: 2_048,
            plan: &host_plan,
        };
        let chosen = req
            .plan_on_device(
                [262_144, 1_024, 2_304, 3_072, 12],
                [8 * gib, post_persistent, decode_floor, 320 * mib],
                persistent,
                |_, _| Ok(true),
            )
            .unwrap();
        assert!(chosen == 1_024 || chosen == 512);
    }
}
