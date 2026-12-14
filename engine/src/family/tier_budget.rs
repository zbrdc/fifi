//! The admission arithmetic of the tiered offload.
//!
//! WHAT: a pure planner that decides, in bytes, how the card is split at
//! load. [`plan_vram`] gives the KV cache of the configured context VRAM first
//! and the per-layer expert bank the rest, spilling KV positions to the host
//! only when they do not fit or when the minimum bank needs the room. The host
//! side is planned from the shared host facts (`family::mem`) by each
//! family's host plan. WHY (REV4 c.4, north
//! star = coding agents with long context): a 6 GiB card cannot hold the
//! model's experts, so the split must be settled before the first token, and a
//! context that cannot fit is refused with a typed error that names the budget
//! instead of dying mid-decode. Every number is an input measured by the
//! caller; no model constant lives here. All sizes are bytes (`u64`), every
//! operation is checked (an absurd input is refused as [`BudgetError`] — never
//! wrapped, never a panic), and the split is deterministic: no I/O, no clocks,
//! no randomness, no threads. The tiered load uses its VRAM plan.

/// The default stall window of the tiered host pool, in milliseconds: the wait for one layer's
/// CPU experts fails only when no expert job has answered for this long, so a slow disk that
/// keeps answering never trips it. The one default every start path and the plan read.
pub const TIERED_STALL_WINDOW_MS: u32 = 60_000;

/// What the card has and what is already spoken for (the caller measures these
/// at load; none of them is guessed here). All fields are bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudget {
    pub usable: u64,
    pub non_expert: u64,
    /// Engine state resident in VRAM (samplers, logits, graphs).
    pub state: u64,
    /// The kernel scratch arena.
    pub arena: u64,
    pub desktop_reserve: u64,
}

use crate::EngError;
use crate::family::device_budget::KvPlan;

/// The expert geometry: one expert size shared by every MoE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSize {
    pub bytes: u64,
    pub layers: usize,
}

/// Why a plan was refused. Every variant names the budget that lost, with all
/// numbers in bytes, so the caller can report the shortfall or retry with a
/// smaller context.
#[derive(Debug, PartialEq, Eq)]
pub enum BudgetError {
    Overcommitted {
        what: &'static str,
        needed: u64,
        available: u64,
    },
    /// The KV cache did not fit: it wants `kv_bytes`, VRAM grants
    /// `vram_for_kv` of them and the host is allowed `host_allowed`, so the
    /// remainder `kv_bytes - vram_for_kv` exceeds what the host may take.
    KvDoesNotFit {
        /// Total KV bytes the configured context wants.
        kv_bytes: u64,
        /// KV bytes VRAM grants after the minimum bank took its room.
        vram_for_kv: u64,
        host_allowed: u64,
    },
    /// A structurally invalid input (a zero size or dimension, or a sum that
    /// overflows `u64`); nothing was computed.
    BadInput(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramPlan {
    pub kv_vram_positions: u64,
    /// KV positions spilled to host RAM. Invariant:
    /// `kv_vram_positions + kv_host_positions == KvPlan::positions` when `nvme_kv_allowed == 0`;
    /// with local NVMe spill enabled via [`plan_vram_tiered_kv`], [`KvTierPlacement`] records all
    /// three tiers with `vram_positions + host_positions + nvme_positions == KvPlan::positions`.
    pub kv_host_positions: u64,
    /// Bank slots per layer, uniform over the layers; at least the requested
    /// minimum whenever the plan is `Ok`.
    pub bank_slots_per_layer: usize,
    pub bank_bytes: u64,
    /// VRAM left after KV and the bank: the floor remainder, always less than
    /// one bank slot (`layers * expert bytes`).
    pub vram_left: u64,
}

/// The shared whole-position KV division between the device and their remaining backing tier.
///
/// `vram_for_kv` is the device bytes the caller has already reserved for KV after every fixed
/// commitment and the expert bank minimum. The split takes the largest whole number of positions
/// that fit in that device budget and assigns the remainder to the spill tier, failing with
/// [`BudgetError::KvDoesNotFit`] when the remainder exceeds `spill_allowed`. This is the one
/// arithmetic [`plan_vram`], [`plan_vram_tiered_kv`], and step admission use; no second split
/// planner exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTierSplit {
    /// Total KV bytes the configured positions require.
    pub kv_bytes: u64,
    /// Whole KV positions backed on the device.
    pub vram_positions: u64,
    /// Whole KV positions backed on the spill tier(s).
    pub spill_positions: u64,
    /// Device KV bytes (`vram_positions * bytes_per_position`).
    pub vram_bytes: u64,
    /// Spill KV bytes (`spill_positions * bytes_per_position`).
    pub spill_bytes: u64,
}

/// Splits a whole-position KV requirement across device bytes and spill backing.
///
/// `spill_allowed` is the total bytes the caller has authorized on the spill tiers (host RAM,
/// local NVMe, or their sum when the caller has a whole-position split between them). Unknown or
/// unavailable spill capacity must be passed as `0`, never assumed.
pub fn split_kv_tiers(
    vram_for_kv: u64,
    kv: &KvPlan,
    spill_allowed: u64,
) -> Result<KvTierSplit, BudgetError> {
    if kv.bytes_per_position == 0 {
        return Err(bad_input("budget: kv bytes_per_position must be nonzero"));
    }
    let kv_bytes = kv
        .positions
        .checked_mul(kv.bytes_per_position)
        .ok_or_else(|| bad_input("budget: kv positions * bytes_per_position overflows u64"))?;
    let vram_positions = (vram_for_kv / kv.bytes_per_position).min(kv.positions);
    let vram_bytes = vram_positions
        .checked_mul(kv.bytes_per_position)
        .ok_or_else(|| bad_input("budget: vram kv bytes overflow u64"))?;
    let spill_positions = kv.positions - vram_positions;
    let spill_bytes = spill_positions
        .checked_mul(kv.bytes_per_position)
        .ok_or_else(|| bad_input("budget: spill kv bytes overflow u64"))?;
    if spill_bytes > spill_allowed {
        return Err(BudgetError::KvDoesNotFit {
            kv_bytes,
            vram_for_kv: vram_bytes,
            host_allowed: spill_allowed,
        });
    }
    Ok(KvTierSplit {
        kv_bytes,
        vram_positions,
        spill_positions,
        vram_bytes,
        spill_bytes,
    })
}

/// Tier-aware physical KV admission constraints across VRAM, Host RAM, and Local NVMe.
///
/// [`KvTierSpec::vram_only`] preserves dense GPU-only KV admission (`host_kv_allowed = 0`,
/// `nvme_kv_allowed = 0`, `vram_kv_cap_bytes = None`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvTierSpec {
    /// Optional cap on KV bytes placed in VRAM so long-context workloads can bound the resident
    /// VRAM KV window and preserve hot expert-bank capacity when active host or NVMe KV tiers are
    /// configured. `None` lets VRAM hold as much KV as fits above `min_bank_slots_per_layer`.
    pub vram_kv_cap_bytes: Option<u64>,
    /// Maximum KV bytes allowed to reside in Host RAM.
    pub host_kv_allowed: u64,
    /// Maximum KV bytes allowed to spill to Local NVMe (bounded by `SharedDiskBudget`).
    pub nvme_kv_allowed: u64,
}

impl KvTierSpec {
    pub const fn vram_only() -> Self {
        Self {
            vram_kv_cap_bytes: None,
            host_kv_allowed: 0,
            nvme_kv_allowed: 0,
        }
    }
}

/// Settled physical KV position and byte split across VRAM, Host RAM, and Local NVMe.
///
/// Invariants enforced by [`plan_vram_tiered_kv`]:
/// - `vram_positions + host_positions + nvme_positions == KvPlan::positions`
/// - `vram_bytes == vram_positions * bytes_per_position`
/// - `host_bytes == host_positions * bytes_per_position <= spec.host_kv_allowed`
/// - `nvme_bytes == nvme_positions * bytes_per_position <= spec.nvme_kv_allowed`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvTierPlacement {
    pub vram_positions: u64,
    pub vram_bytes: u64,
    pub host_positions: u64,
    pub host_bytes: u64,
    pub nvme_positions: u64,
    pub nvme_bytes: u64,
}

impl KvTierPlacement {
    pub const fn total_positions(self) -> u64 {
        self.vram_positions + self.host_positions + self.nvme_positions
    }

    pub const fn total_bytes(self) -> u64 {
        self.vram_bytes + self.host_bytes + self.nvme_bytes
    }
}

/// WHY: REV4 c.4 orders the tiers exactly this way — KV is 8-bit on every
/// backend and takes VRAM first, the expert bank gets the remainder, and KV
/// spills to host RAM only when it does not fit; a decode that started without
/// its minimum bank would fall through to the CPU from the first token.
pub fn plan_vram(
    v: &VramBudget,
    kv: &KvPlan,
    e: &ExpertSize,
    min_bank_slots_per_layer: usize,
    host_kv_allowed: u64,
) -> Result<VramPlan, BudgetError> {
    let (plan, _placement) = plan_vram_tiered_kv(
        v,
        kv,
        e,
        min_bank_slots_per_layer,
        KvTierSpec {
            vram_kv_cap_bytes: None,
            host_kv_allowed,
            nvme_kv_allowed: 0,
        },
    )?;
    Ok(plan)
}

/// Tier-aware extension of [`plan_vram`] solving physical KV placement across VRAM, Host RAM,
/// and Local NVMe alongside the VRAM expert bank without silent context truncation.
pub fn plan_vram_tiered_kv(
    v: &VramBudget,
    kv: &KvPlan,
    e: &ExpertSize,
    min_bank_slots_per_layer: usize,
    kv_tiers: KvTierSpec,
) -> Result<(VramPlan, KvTierPlacement), BudgetError> {
    if kv.bytes_per_position == 0 {
        return Err(bad_input("budget: kv bytes_per_position must be nonzero"));
    }
    if e.bytes == 0 {
        return Err(bad_input("budget: expert bytes must be nonzero"));
    }
    if e.layers == 0 {
        return Err(bad_input("budget: expert layers must be nonzero"));
    }
    let layers =
        u64::try_from(e.layers).map_err(|_| bad_input("budget: expert layers does not fit u64"))?;
    let slot_cost = layers
        .checked_mul(e.bytes)
        .ok_or_else(|| bad_input("budget: expert bytes * layers overflows u64"))?;
    let min_bank_bytes = u64::try_from(min_bank_slots_per_layer)
        .map_err(|_| bad_input("budget: min_bank_slots_per_layer does not fit u64"))?
        .checked_mul(slot_cost)
        .ok_or_else(|| bad_input("budget: minimum bank bytes overflow u64"))?;
    let commitments = v
        .non_expert
        .checked_add(v.state)
        .and_then(|sum| sum.checked_add(v.arena))
        .and_then(|sum| sum.checked_add(v.desktop_reserve))
        .ok_or_else(|| bad_input("budget: vram commitments overflow u64"))?;
    let free_vram = v
        .usable
        .checked_sub(commitments)
        .ok_or(BudgetError::Overcommitted {
            what: "vram (non-expert weights + state + arena + desktop reserve)",
            needed: commitments,
            available: v.usable,
        })?;
    if min_bank_bytes > free_vram {
        return Err(BudgetError::Overcommitted {
            what: "minimum expert bank",
            needed: min_bank_bytes,
            available: free_vram,
        });
    }

    // KV takes VRAM first up to `free_vram - min_bank_bytes` (optionally clamped by
    // `kv_tiers.vram_kv_cap_bytes`), spilling excess whole positions to Host RAM and then Local
    // NVMe through the shared `split_kv_tiers` arithmetic.
    let vram_kv_room = match kv_tiers.vram_kv_cap_bytes {
        Some(cap) => (free_vram - min_bank_bytes).min(cap),
        None => free_vram - min_bank_bytes,
    };
    let spill_allowed = kv_tiers
        .host_kv_allowed
        .saturating_add(kv_tiers.nvme_kv_allowed);
    let vram_split = split_kv_tiers(vram_kv_room, kv, spill_allowed)?;
    let spill_kv = KvPlan {
        positions: vram_split.spill_positions,
        bytes_per_position: kv.bytes_per_position,
    };
    let host_split = split_kv_tiers(
        kv_tiers.host_kv_allowed,
        &spill_kv,
        kv_tiers.nvme_kv_allowed,
    )
    .map_err(|err| match err {
        BudgetError::KvDoesNotFit { .. } => BudgetError::KvDoesNotFit {
            kv_bytes: vram_split.kv_bytes,
            vram_for_kv: vram_split.vram_bytes,
            host_allowed: spill_allowed,
        },
        other => other,
    })?;
    let kv_vram_positions = vram_split.vram_positions;
    let kv_vram_bytes = vram_split.vram_bytes;
    let kv_host_positions = host_split.vram_positions;
    let host_kv_bytes = host_split.vram_bytes;
    let kv_nvme_positions = host_split.spill_positions;
    let nvme_kv_bytes = host_split.spill_bytes;

    // The bank gets what is left, floored to whole slots, uniform over the
    // layers; `bank_free >= min_bank_bytes` holds by construction above.
    let bank_free = free_vram - kv_vram_bytes;
    let bank_slots = bank_free / slot_cost;
    let bank_bytes = bank_slots
        .checked_mul(slot_cost)
        .ok_or_else(|| bad_input("budget: bank bytes overflow u64"))?;
    let bank_slots_per_layer = usize::try_from(bank_slots)
        .map_err(|_| bad_input("budget: bank slots does not fit usize"))?;
    let plan = VramPlan {
        kv_vram_positions,
        kv_host_positions,
        bank_slots_per_layer,
        bank_bytes,
        vram_left: bank_free - bank_bytes,
    };
    let placement = KvTierPlacement {
        vram_positions: kv_vram_positions,
        vram_bytes: kv_vram_bytes,
        host_positions: kv_host_positions,
        host_bytes: host_kv_bytes,
        nvme_positions: kv_nvme_positions,
        nvme_bytes: nvme_kv_bytes,
    };
    Ok((plan, placement))
}

/// Environment switch selecting opt-in joint hot-bank / cold-staging sizing (`hot_first`,
/// `cold_target`, or default `legacy`/`0`).
pub const TIERED_JOINT_FIT_VAR: &str = "FIFI_TIERED_JOINT_FIT";

/// Optional MiB override replacing the post-arena load reserve when attaching tiered banks
/// after weights, state, KV, and prefill scratch are already allocated.
pub const TIERED_RESERVE_MIB_VAR: &str = "FIFI_TIERED_RESERVE_MIB";

/// Policy for joint hot-bank and cold-staging allocation under constrained VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JointTieredMode {
    /// Existing behavior: sizes `cold_slots` from `min_slots` (`top_k`) spare first.
    #[default]
    Legacy,
    /// Fits maximum hot expert slots per layer first, then sizes cold staging purely from
    /// remaining fractional slack.
    HotFirst,
    /// Reserves `cold_target_slots` only when `min_slots` fit (stepping cold down before failing),
    /// then packs all remaining room with hot slots without capping against `top_k`.
    ColdTarget,
}

/// Resolves [`TIERED_JOINT_FIT_VAR`] with unset -> `Legacy` (default-off), `0`/`legacy`/`off` ->
/// `Legacy`, `1`/`hot_first` -> `HotFirst`, `cold_target` -> `ColdTarget`, refusing invalid inputs.
pub fn parse_joint_tiered_mode(raw: Option<&str>) -> Result<JointTieredMode, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(JointTieredMode::Legacy),
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("legacy")
                || v.eq_ignore_ascii_case("off") =>
        {
            Ok(JointTieredMode::Legacy)
        }
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("hot_first")
                || v.eq_ignore_ascii_case("hot-first") =>
        {
            Ok(JointTieredMode::HotFirst)
        }
        Some(v)
            if v.eq_ignore_ascii_case("cold_target") || v.eq_ignore_ascii_case("cold-target") =>
        {
            Ok(JointTieredMode::ColdTarget)
        }
        Some(other) => Err(format!(
            "invalid {TIERED_JOINT_FIT_VAR}={other:?} (expected legacy|off|0, hot_first|1, or cold_target)"
        )),
    }
}

/// Parses an optional MiB reserve override replacing `default_reserve` on the base headroom.
pub fn parse_tiered_reserve_override(
    default_reserve: u64,
    raw: Option<&str>,
) -> Result<u64, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default_reserve);
    };
    let mib = trimmed
        .parse::<u64>()
        .map_err(|e| format!("invalid {TIERED_RESERVE_MIB_VAR}={trimmed:?}: {e}"))?;
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("{TIERED_RESERVE_MIB_VAR}={trimmed:?} overflows u64"))
}

fn decode_opt_utf8(
    name: &str,
    raw: Option<std::ffi::OsString>,
) -> Result<Option<String>, BudgetError> {
    match raw {
        None => Ok(None),
        Some(val) => val
            .into_string()
            .map(Some)
            .map_err(|_| bad_input(&format!("{name} is not valid UTF-8"))),
    }
}

/// Resolves [`TIERED_JOINT_FIT_VAR`] from the environment with default-off (`Legacy`) when unset.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "used by TierPlan::new_joint_from_env and tiered CUDA loaders"
    )
)]
pub fn joint_tiered_mode_from_env() -> Result<JointTieredMode, BudgetError> {
    let raw = decode_opt_utf8(TIERED_JOINT_FIT_VAR, std::env::var_os(TIERED_JOINT_FIT_VAR))?;
    parse_joint_tiered_mode(raw.as_deref()).map_err(|msg| bad_input(&msg))
}

/// Resolves [`TIERED_RESERVE_MIB_VAR`] from the environment with `default_reserve` fallback.
pub fn tiered_reserve_from_env(default_reserve: u64) -> Result<u64, BudgetError> {
    let raw = decode_opt_utf8(
        TIERED_RESERVE_MIB_VAR,
        std::env::var_os(TIERED_RESERVE_MIB_VAR),
    )?;
    parse_tiered_reserve_override(default_reserve, raw.as_deref()).map_err(|msg| bad_input(&msg))
}

/// Resolves [`TIERED_JOINT_FIT_VAR`] and [`TIERED_RESERVE_MIB_VAR`] from the environment and
/// delegates to [`plan_tiered_banks_and_staging`]. Returns `(plan, mode, reserve_overridden)`.
pub fn plan_tiered_banks_and_staging_from_env(
    input: &TieredFitInput,
    default_base_reserve: u64,
    extra_reserve: u64,
) -> Result<(TieredFitPlan, JointTieredMode, bool), BudgetError> {
    let mode = joint_tiered_mode_from_env()?;
    let headroom = tiered_reserve_from_env(default_base_reserve)?;
    let resolved = TieredFitInput {
        reserve_bytes: headroom.saturating_add(extra_reserve),
        ..*input
    };
    let plan = plan_tiered_banks_and_staging(&resolved, mode)?;
    Ok((plan, mode, headroom != default_base_reserve))
}

/// Inputs for joint hot-bank and cold-staging admission after KV/state/arena are allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredFitInput {
    pub free_bytes: u64,
    pub reserve_bytes: u64,
    pub slot_bytes_per_layer: u64,
    pub layers: usize,
    pub min_slots: usize,
    pub max_experts: usize,
    pub exact_slots: bool,
    /// Bytes of 1 cold-staging slot summed across all distinct expert quant triples.
    pub cold_unit_bytes: u64,
    /// Conservative legacy unit (`widest_per_expert * stagings`), used only in `Legacy` mode to
    /// preserve exact compatibility when distinct quant triples differ.
    pub legacy_cold_unit_bytes: u64,
    pub cold_min_slots: usize,
    /// Desired cold staging depth (`0` disables cold staging).
    pub cold_target_slots: usize,
}

/// Resolved tiered hot-bank and cold-staging plan plus exact VRAM accounting breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredFitPlan {
    pub slots_per_layer: usize,
    pub bank_bytes: u64,
    pub cold_slots: usize,
    pub cold_bytes: u64,
    pub reserve_bytes: u64,
    pub unallocated_vram_bytes: u64,
}

/// Shared host + device demand summary produced by [`plan_gguf_tiered_demand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TieredDemandSummary {
    pub(crate) hot_slots_per_layer: usize,
    pub(crate) hot_bank_bytes: u64,
    pub(crate) cold_slots: usize,
    pub(crate) cold_staging_bytes: u64,
    pub(crate) host_cold_bytes: u64,
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(
            dead_code,
            reason = "joint fit plan breakdown used by CUDA tiered loader and unit tests"
        )
    )]
    pub(crate) mode: JointTieredMode,
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(
            dead_code,
            reason = "joint fit plan breakdown used by CUDA tiered loader and unit tests"
        )
    )]
    pub(crate) fit_plan: TieredFitPlan,
}

/// Plans joint hot-bank and cold-staging allocation directly from a GGUF header without CUDA.
/// Passing `None` for `free_bytes_after_fixed` sizes a synthetic budget matching the minimum (or
/// exact) slot request beside the active reserve.
pub(crate) fn plan_gguf_tiered_demand(
    header: &crate::weights::GgufHeader,
    names: &crate::weights::ExpertTensorNames,
    (layers, experts, top_k, hidden, inter): (usize, usize, usize, usize, usize),
    slot_request: Option<usize>,
    (cold_target_slots, free_bytes_after_fixed): (usize, Option<u64>),
    (default_base_reserve, extra_reserve): (u64, u64),
) -> Result<TieredDemandSummary, EngError> {
    use crate::weights::{GgufExpertIndex, GgufType, LocatorError};

    let idx_err = |e: LocatorError| EngError::Checkpoint(format!("tiered: {e:?}"));
    let index = GgufExpertIndex::new(
        header,
        &[header.file_len()],
        names,
        layers,
        experts,
        (hidden, inter),
        None,
    )
    .map_err(idx_err)?;
    index.require_native_rows(hidden, inter).map_err(idx_err)?;
    let (min_slots, exact_slots) = match slot_request {
        None => (top_k, false),
        Some(count) => (count, true),
    };
    if min_slots < top_k || min_slots > experts {
        return Err(EngError::MemoryPlan(format!(
            "tiered: {min_slots} slots per layer is outside the model range {top_k}..={experts}",
        )));
    }
    let mut seen: Vec<[GgufType; 3]> = Vec::new();
    let mut cold_unit_bytes = 0u64;
    let mut per_layer_total = 0u64;
    let mut max_layer_expert = 0u64;
    for layer in 0..layers {
        let q = index.three_types(layer).map_err(idx_err)?;
        let rec = index.record_bytes(layer).map_err(idx_err)?;
        max_layer_expert = max_layer_expert.max(rec);
        per_layer_total = per_layer_total.saturating_add(rec);
        if !seen.contains(&q) {
            seen.push(q);
            cold_unit_bytes = cold_unit_bytes.saturating_add(rec);
        }
    }
    let legacy_cold_unit_bytes = max_layer_expert.saturating_mul(seen.len().max(1) as u64);
    let free_bytes = match free_bytes_after_fixed {
        Some(free) => free,
        None => {
            let reserve = tiered_reserve_from_env(default_base_reserve)
                .map_err(|e| EngError::MemoryPlan(format!("tiered: {e:?}")))?
                .saturating_add(extra_reserve);
            let slot_cost = (layers as u64).saturating_mul(max_layer_expert);
            let min_bank = (min_slots as u64).saturating_mul(slot_cost);
            let stage_need = if exact_slots {
                (cold_target_slots as u64).saturating_mul(cold_unit_bytes)
            } else {
                0
            };
            reserve.saturating_add(min_bank).saturating_add(stage_need)
        }
    };
    let (fit_plan, mode, _) = plan_tiered_banks_and_staging_from_env(
        &TieredFitInput {
            free_bytes,
            reserve_bytes: default_base_reserve.saturating_add(extra_reserve),
            slot_bytes_per_layer: max_layer_expert,
            layers,
            min_slots,
            max_experts: experts,
            exact_slots,
            cold_unit_bytes,
            legacy_cold_unit_bytes,
            cold_min_slots: top_k,
            cold_target_slots,
        },
        default_base_reserve,
        extra_reserve,
    )
    .map_err(|e| {
        EngError::MemoryPlan(format!(
            "tiered: {min_slots} slots per layer of {layers} layers do not fit {free_bytes} free device bytes with {default_base_reserve}+{extra_reserve} reserved: {e:?}"
        ))
    })?;
    let host_cold_bytes =
        per_layer_total.saturating_mul((experts - fit_plan.slots_per_layer) as u64);
    Ok(TieredDemandSummary {
        hot_slots_per_layer: fit_plan.slots_per_layer,
        hot_bank_bytes: fit_plan.bank_bytes,
        cold_slots: fit_plan.cold_slots,
        cold_staging_bytes: fit_plan.cold_bytes,
        host_cold_bytes,
        mode,
        fit_plan,
    })
}

impl TieredFitPlan {
    /// Formats a structured summary line for tiered load diagnostics.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(
            dead_code,
            reason = "diagnostic receipt formatted by CUDA tiered loader and unit tests"
        )
    )]
    pub fn format_receipt(&self, free_before_bytes: u64, mode: JointTieredMode) -> String {
        format!(
            "mode={mode:?} free_before={} reserve={} hot_slots={} hot_bank={} cold_slots={} cold_bank={} unallocated_left={}",
            free_before_bytes,
            self.reserve_bytes,
            self.slots_per_layer,
            self.bank_bytes,
            self.cold_slots,
            self.cold_bytes,
            self.unallocated_vram_bytes
        )
    }
}

fn cold_fit_from_spare(
    spare: u64,
    cold_unit_bytes: u64,
    cold_min_slots: usize,
    cold_target_slots: usize,
) -> Result<(usize, u64), BudgetError> {
    if cold_target_slots < cold_min_slots || cold_unit_bytes == 0 || spare == 0 {
        return Ok((0, 0));
    }
    let slots = usize::try_from((spare / cold_unit_bytes).min(cold_target_slots as u64))
        .unwrap_or(cold_target_slots);
    if slots < cold_min_slots {
        return Ok((0, 0));
    }
    let bytes = (slots as u64)
        .checked_mul(cold_unit_bytes)
        .ok_or_else(|| bad_input("budget: cold staging bytes overflow u64"))?;
    Ok((slots, bytes))
}

/// Solves hot per-layer bank depth and shared cold-staging depth jointly against `free_bytes`.
pub fn plan_tiered_banks_and_staging(
    input: &TieredFitInput,
    mode: JointTieredMode,
) -> Result<TieredFitPlan, BudgetError> {
    if input.min_slots == 0 || input.min_slots > input.max_experts {
        return Err(bad_input("budget: min_slots must be in 1..=max_experts"));
    }
    let layers_u64 = u64::try_from(input.layers)
        .map_err(|_| bad_input("budget: expert layers overflows u64"))?;
    let slot_cost = layers_u64
        .checked_mul(input.slot_bytes_per_layer)
        .ok_or_else(|| bad_input("budget: slot_bytes_per_layer * layers overflows u64"))?;
    let fit_hot = |non_expert: u64| -> Result<usize, BudgetError> {
        let budget = VramBudget {
            usable: input.free_bytes,
            non_expert,
            state: 0,
            arena: 0,
            desktop_reserve: input.reserve_bytes,
        };
        let kv = KvPlan {
            positions: 0,
            bytes_per_position: 1,
        };
        let expert = ExpertSize {
            bytes: input.slot_bytes_per_layer,
            layers: input.layers,
        };
        let plan = plan_vram(&budget, &kv, &expert, input.min_slots, 0)?;
        Ok(if input.exact_slots {
            input.min_slots
        } else {
            plan.bank_slots_per_layer.min(input.max_experts)
        })
    };

    let (slots_per_layer, cold_slots, cold_bytes) = match mode {
        JointTieredMode::Legacy => {
            let min_bank_bytes = (input.min_slots as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad_input("budget: minimum bank bytes overflow u64"))?;
            let spare = input
                .free_bytes
                .saturating_sub(input.reserve_bytes)
                .saturating_sub(min_bank_bytes);
            let selector_unit = input.legacy_cold_unit_bytes.max(1);
            let (selected_cold, _) = cold_fit_from_spare(
                spare,
                selector_unit,
                input.cold_min_slots,
                input.cold_target_slots,
            )?;
            let cold_bytes = if selected_cold >= input.cold_min_slots {
                (selected_cold as u64)
                    .checked_mul(input.cold_unit_bytes)
                    .ok_or_else(|| bad_input("budget: cold staging bytes overflow u64"))?
            } else {
                0
            };
            let hot_slots = fit_hot(cold_bytes)?;
            (
                hot_slots,
                if hot_slots >= input.min_slots {
                    selected_cold
                } else {
                    0
                },
                cold_bytes,
            )
        }
        JointTieredMode::HotFirst => {
            let hot_slots = fit_hot(0)?;
            let hot_bytes = (hot_slots as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad_input("budget: hot bank bytes overflow u64"))?;
            let spare = input
                .free_bytes
                .saturating_sub(input.reserve_bytes)
                .saturating_sub(hot_bytes);
            let (cold_slots, cold_bytes) = cold_fit_from_spare(
                spare,
                input.cold_unit_bytes,
                input.cold_min_slots,
                input.cold_target_slots,
            )?;
            (hot_slots, cold_slots, cold_bytes)
        }
        JointTieredMode::ColdTarget => {
            let full_hot = fit_hot(0)?;
            let full_hot_bytes = (full_hot as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad_input("budget: hot bank bytes overflow u64"))?;
            if input.exact_slots || full_hot == input.max_experts {
                let spare = input
                    .free_bytes
                    .saturating_sub(input.reserve_bytes)
                    .saturating_sub(full_hot_bytes);
                let (cold_slots, cold_bytes) = cold_fit_from_spare(
                    spare,
                    input.cold_unit_bytes,
                    input.cold_min_slots,
                    input.cold_target_slots,
                )?;
                (full_hot, cold_slots, cold_bytes)
            } else {
                let min_bank_bytes = (input.min_slots as u64)
                    .checked_mul(slot_cost)
                    .ok_or_else(|| bad_input("budget: minimum bank bytes overflow u64"))?;
                let room_above_min = input
                    .free_bytes
                    .saturating_sub(input.reserve_bytes)
                    .saturating_sub(min_bank_bytes);
                let (cold_slots, cold_bytes) = cold_fit_from_spare(
                    room_above_min,
                    input.cold_unit_bytes,
                    input.cold_min_slots,
                    input.cold_target_slots,
                )?;
                let hot_slots = fit_hot(cold_bytes)?;
                (hot_slots, cold_slots, cold_bytes)
            }
        }
    };

    let bank_bytes = (slots_per_layer as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| bad_input("budget: hot bank bytes overflow u64"))?;
    let unallocated_vram_bytes = input
        .free_bytes
        .saturating_sub(input.reserve_bytes)
        .saturating_sub(bank_bytes)
        .saturating_sub(cold_bytes);
    Ok(TieredFitPlan {
        slots_per_layer,
        bank_bytes,
        cold_slots,
        cold_bytes,
        reserve_bytes: input.reserve_bytes,
        unallocated_vram_bytes,
    })
}

fn bad_input(what: &str) -> BudgetError {
    BudgetError::BadInput(String::from(what))
}

#[cfg(test)]
mod tests {
    //! The 35B-A3B-shape numbers live here and only here; production code
    //! takes every number as an input. GiB = 2^30 bytes throughout.

    use super::{BudgetError, ExpertSize, KvPlan, VramBudget, bad_input, plan_vram};
    /// One GiB (2^30 bytes); 8-bit KV bytes of one position (10 attention
    /// layers x 1,088 bytes); one quantized expert; the MoE layer count; and the
    /// VRAM one slot per layer costs (`EXPERT_BYTES * LAYERS`).
    const GIB: u64 = 1 << 30;
    const BYTES_PER_POSITION: u64 = 10_880;
    const EXPERT_BYTES: u64 = 1_769_472;
    const LAYERS: usize = 40;
    const SLOT_COST: u64 = EXPERT_BYTES * 40;

    /// The 6 GiB card fixture: measured weights, state, arena and a reserve.
    fn vram(desktop_reserve: u64) -> VramBudget {
        VramBudget {
            usable: 6 * GIB,
            non_expert: 2_316_995_072,
            state: 62_914_560 + 2_949_120,
            arena: 107_374_182,
            desktop_reserve,
        }
    }

    fn vbudget(usable: u64, non_expert: u64) -> VramBudget {
        VramBudget {
            usable,
            non_expert,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
        }
    }

    fn kv(positions: u64) -> KvPlan {
        kvz(positions, BYTES_PER_POSITION)
    }

    fn kvz(positions: u64, bpp: u64) -> KvPlan {
        KvPlan {
            positions,
            bytes_per_position: bpp,
        }
    }

    fn geom(bytes: u64, layers: usize) -> ExpertSize {
        ExpertSize { bytes, layers }
    }

    fn experts() -> ExpertSize {
        geom(EXPERT_BYTES, LAYERS)
    }

    #[test]
    fn the_32k_8bit_kv_leaves_about_39_slots_per_layer() {
        let plan = plan_vram(&vram(3 * GIB / 4), &kv(32_768), &experts(), 0, 0).unwrap();
        assert_eq!(
            (plan.kv_vram_positions, plan.kv_host_positions),
            (32_768, 0)
        );
        assert!((38..=40).contains(&plan.bank_slots_per_layer), "{plan:?}");
    }

    #[test]
    fn the_128k_leaves_about_24() {
        let plan = plan_vram(&vram(3 * GIB / 4), &kv(131_072), &experts(), 0, 0).unwrap();
        assert_eq!(
            (plan.kv_vram_positions, plan.kv_host_positions),
            (131_072, 0)
        );
        assert!((23..=25).contains(&plan.bank_slots_per_layer), "{plan:?}");
    }

    #[test]
    fn the_262k_in_vram_leaves_a_handful() {
        assert_eq!(262_144 * BYTES_PER_POSITION, 2_852_126_720);
        let plan = plan_vram(&vram(3 * GIB / 4), &kv(262_144), &experts(), 0, 0).unwrap();
        assert_eq!(
            (plan.kv_vram_positions, plan.kv_host_positions),
            (262_144, 0)
        );
        assert!((1..=6).contains(&plan.bank_slots_per_layer), "{plan:?}");
    }

    #[test]
    fn a_desktop_reserve_of_one_gib_at_262k_spills_kv_to_the_host_when_a_minimum_bank_is_required()
    {
        let plan = plan_vram(&vram(GIB), &kv(262_144), &experts(), 1, GIB).unwrap();
        assert_eq!(plan.kv_vram_positions + plan.kv_host_positions, 262_144);
        assert!(plan.kv_host_positions > 0, "{plan:?}");
        assert!(plan.bank_slots_per_layer >= 1, "{plan:?}");
        match plan_vram(&vram(GIB), &kv(262_144), &experts(), 1, 0) {
            Err(BudgetError::KvDoesNotFit {
                kv_bytes,
                vram_for_kv,
                host_allowed,
            }) => {
                assert_eq!((kv_bytes, host_allowed), (2_852_126_720, 0));
                assert!(vram_for_kv < kv_bytes);
            }
            other => panic!("expected KvDoesNotFit, got {other:?}"),
        }
    }

    #[test]
    fn kv_positions_split_exactly() {
        let geometry = experts();
        let mut fitted = 0;
        let mut spilled = 0;
        for reserve in [0, GIB / 2, GIB, 3 * GIB / 2] {
            let budget = vram(reserve);
            let fixed = budget.non_expert + budget.state + budget.arena + budget.desktop_reserve;
            for step in 0..64u64 {
                for min_slots in [0, 1, 4] {
                    for host_allowed in [0, 4 * GIB] {
                        let positions = step * 4_099;
                        let Ok(plan) =
                            plan_vram(&budget, &kv(positions), &geometry, min_slots, host_allowed)
                        else {
                            continue;
                        };
                        assert_eq!(plan.kv_vram_positions + plan.kv_host_positions, positions);
                        assert_eq!(
                            plan.bank_bytes,
                            u64::try_from(plan.bank_slots_per_layer).unwrap() * SLOT_COST
                        );
                        assert!(plan.bank_slots_per_layer >= min_slots);
                        assert!(plan.vram_left < SLOT_COST, "{plan:?}");
                        assert_eq!(
                            budget.usable,
                            fixed
                                + plan.kv_vram_positions * BYTES_PER_POSITION
                                + plan.bank_bytes
                                + plan.vram_left
                        );
                        assert!(plan.kv_host_positions * BYTES_PER_POSITION <= host_allowed);
                        if plan.kv_host_positions > 0 {
                            spilled += 1;
                        } else {
                            fitted += 1;
                        }
                    }
                }
            }
        }
        assert!(fitted > 0 && spilled > 0, "the sweep must cover both sides");
    }

    #[test]
    fn overflowing_inputs_are_refused_not_wrapped() {
        let max = u64::MAX;
        let e = experts();
        // A commitment sum that overflows u64 is BadInput, not a wrapped fit.
        let over = VramBudget {
            usable: max,
            non_expert: max / 2 + 1,
            state: max / 2 + 1,
            arena: 1,
            desktop_reserve: 1,
        };
        assert!(matches!(
            plan_vram(&over, &kv(1), &e, 0, 0),
            Err(BudgetError::BadInput(_))
        ));
        match plan_vram(&vbudget(GIB, 2 * GIB), &kv(1), &e, 0, 0) {
            Err(BudgetError::Overcommitted {
                needed, available, ..
            }) => {
                assert_eq!((needed, available), (2 * GIB, GIB));
            }
            other => panic!("expected Overcommitted, got {other:?}"),
        }
        let zero_card = vbudget(max, 0);
        assert!(matches!(
            plan_vram(&zero_card, &kvz(max, 2), &e, 0, 0),
            Err(BudgetError::BadInput(_))
        ));
        assert_eq!(
            plan_vram(&zero_card, &kvz(4, 0), &e, 0, 0),
            Err(bad_input("budget: kv bytes_per_position must be nonzero"))
        );
        assert_eq!(
            plan_vram(
                &zero_card,
                &kvz(4, BYTES_PER_POSITION),
                &geom(0, LAYERS),
                0,
                0
            ),
            Err(bad_input("budget: expert bytes must be nonzero"))
        );
        assert_eq!(
            plan_vram(&zero_card, &kvz(4, BYTES_PER_POSITION), &geom(8, 0), 0, 0),
            Err(bad_input("budget: expert layers must be nonzero"))
        );
        match plan_vram(&vbudget(2 * GIB, 0), &kv(0), &e, 41, max) {
            Err(BudgetError::Overcommitted {
                needed, available, ..
            }) => {
                assert_eq!((needed, available), (41 * SLOT_COST, 2 * GIB));
            }
            other => panic!("expected Overcommitted, got {other:?}"),
        }
    }

    #[test]
    fn joint_tiered_mode_and_reserve_parsers_validate_inputs() {
        use super::{JointTieredMode, parse_joint_tiered_mode, parse_tiered_reserve_override};

        assert_eq!(
            parse_joint_tiered_mode(None).unwrap(),
            JointTieredMode::Legacy
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("")).unwrap(),
            JointTieredMode::Legacy
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("0")).unwrap(),
            JointTieredMode::Legacy
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("legacy")).unwrap(),
            JointTieredMode::Legacy
        );
        assert_eq!(
            parse_joint_tiered_mode(Some(" OFF ")).unwrap(),
            JointTieredMode::Legacy
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("1")).unwrap(),
            JointTieredMode::HotFirst
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("hot_first")).unwrap(),
            JointTieredMode::HotFirst
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("cold-target")).unwrap(),
            JointTieredMode::ColdTarget
        );
        assert_eq!(
            parse_joint_tiered_mode(Some("cold_target")).unwrap(),
            JointTieredMode::ColdTarget
        );
        assert!(parse_joint_tiered_mode(Some("invalid")).is_err());

        let default_res = 1 << 30;
        assert_eq!(
            parse_tiered_reserve_override(default_res, None).unwrap(),
            default_res
        );
        assert_eq!(
            parse_tiered_reserve_override(default_res, Some(" 256 ")).unwrap(),
            256 * 1024 * 1024
        );
        assert_eq!(
            parse_tiered_reserve_override(default_res, Some("0")).unwrap(),
            0
        );
        assert!(parse_tiered_reserve_override(default_res, Some("nope")).is_err());
        assert!(parse_tiered_reserve_override(default_res, Some("18446744073709551615")).is_err());
    }

    #[test]
    fn joint_tiered_solver_eliminates_top_k_cold_starvation_under_hot_first() {
        use super::{JointTieredMode, TieredFitInput, plan_tiered_banks_and_staging};

        // Constrained 6 GB card post-KV/state/arena budget: ~1,000 MiB above reserve across 40 layers
        // with 3 mixed expert quant triples (~5.31 MiB per shared cold channel across triples).
        let reserve = 1_073_741_824u64;
        let cold_unit = EXPERT_BYTES * 3;
        let headroom_above_reserve = 14 * SLOT_COST + 10_000_000;
        let input = TieredFitInput {
            free_bytes: reserve + headroom_above_reserve,
            reserve_bytes: reserve,
            slot_bytes_per_layer: EXPERT_BYTES,
            layers: LAYERS,
            min_slots: 8,
            max_experts: 256,
            exact_slots: false,
            cold_unit_bytes: cold_unit,
            legacy_cold_unit_bytes: cold_unit,
            cold_min_slots: 8,
            cold_target_slots: 78,
        };

        // Legacy sizes cold_bytes against min_slots=8, reserving all 78 cold slots (~414 MiB) and
        // cutting hot bank slots down from 14 to 8.
        let legacy = plan_tiered_banks_and_staging(&input, JointTieredMode::Legacy).unwrap();
        assert_eq!(legacy.slots_per_layer, 8);
        assert_eq!(legacy.cold_slots, 78);

        // HotFirst admits all 14 hot slots first and spends only leftover slack.
        let hot_first = plan_tiered_banks_and_staging(&input, JointTieredMode::HotFirst).unwrap();
        assert_eq!(hot_first.slots_per_layer, 14);
        assert!(
            hot_first.slots_per_layer > legacy.slots_per_layer,
            "hot_first should recover hot bank slots lost to top_k-seeded cold reservation"
        );
        assert_eq!(hot_first.cold_slots, 0);
        assert_eq!(
            hot_first.bank_bytes
                + hot_first.cold_bytes
                + hot_first.reserve_bytes
                + hot_first.unallocated_vram_bytes,
            input.free_bytes
        );

        // When all model experts fit with spare, ColdTarget does not withhold hot slots either.
        let fit_all_input = TieredFitInput {
            free_bytes: reserve + 64 * SLOT_COST + 30 * cold_unit,
            max_experts: 64,
            ..input
        };
        let cold_all =
            plan_tiered_banks_and_staging(&fit_all_input, JointTieredMode::ColdTarget).unwrap();
        assert_eq!(cold_all.slots_per_layer, 64);
        assert_eq!(cold_all.cold_slots, 30);
        assert!(
            cold_all
                .format_receipt(fit_all_input.free_bytes, JointTieredMode::ColdTarget)
                .contains("hot_slots=64")
        );

        // Under ColdTarget when hot < max_experts, reserve full cold_target (78) and give the rest
        // to hot slots; under very tight memory above min_slots, degrade cold before failing.
        let cold_partial =
            plan_tiered_banks_and_staging(&input, JointTieredMode::ColdTarget).unwrap();
        assert_eq!(cold_partial.cold_slots, 78);
        assert_eq!(cold_partial.slots_per_layer, 8);
        let tiny_input = TieredFitInput {
            free_bytes: reserve + 8 * SLOT_COST + 10 * cold_unit,
            ..input
        };
        let cold_degraded =
            plan_tiered_banks_and_staging(&tiny_input, JointTieredMode::ColdTarget).unwrap();
        assert_eq!(cold_degraded.slots_per_layer, 8);
        assert_eq!(cold_degraded.cold_slots, 10);

        // Exact slot counts preserve explicit requests across all modes.
        let exact_input = TieredFitInput {
            min_slots: 10,
            exact_slots: true,
            ..input
        };
        let exact_hot =
            plan_tiered_banks_and_staging(&exact_input, JointTieredMode::HotFirst).unwrap();
        let expected_cold = ((exact_input.free_bytes - exact_input.reserve_bytes - 10 * SLOT_COST)
            / cold_unit)
            .min(78) as usize;
        assert_eq!(exact_hot.slots_per_layer, 10);
        assert_eq!(exact_hot.cold_slots, expected_cold);

        // Insufficient VRAM below min_slots * slot_cost fails cleanly with Overcommitted.
        let starved = TieredFitInput {
            free_bytes: reserve + 8 * SLOT_COST - 1,
            ..input
        };
        assert!(matches!(
            plan_tiered_banks_and_staging(&starved, JointTieredMode::HotFirst),
            Err(BudgetError::Overcommitted { .. })
        ));
    }

    #[test]
    fn plan_vram_tiered_kv_conserves_positions_across_vram_host_and_nvme() {
        use super::{KvTierSpec, plan_vram_tiered_kv};

        let budget = vram(2 * GIB);
        // 512K context @ 16 KiB/pos = 8 GiB total KV; exceeds the ~2 GiB free VRAM.
        let long_kv = KvPlan {
            positions: 524_288,
            bytes_per_position: 16 * 1024,
        };
        let geom = experts();

        // VRAM-only admission fails closed with KvDoesNotFit (no silent truncation).
        assert!(matches!(
            plan_vram_tiered_kv(&budget, &long_kv, &geom, 1, KvTierSpec::vram_only()),
            Err(BudgetError::KvDoesNotFit { .. })
        ));

        // Capped VRAM window (512 MiB) + 4 GiB host RAM + 8 GiB local NVMe admits all 512K
        // positions while preserving extra VRAM expert-bank slots.
        let spec = KvTierSpec {
            vram_kv_cap_bytes: Some(512 * 1024 * 1024),
            host_kv_allowed: 4 * GIB,
            nvme_kv_allowed: 8 * GIB,
        };
        let (plan, placement) = plan_vram_tiered_kv(&budget, &long_kv, &geom, 1, spec).unwrap();
        assert_eq!(placement.total_positions(), long_kv.positions);
        assert_eq!(
            placement.total_bytes(),
            long_kv.positions * long_kv.bytes_per_position
        );
        assert_eq!(placement.vram_bytes, 512 * 1024 * 1024);
        assert_eq!(placement.host_bytes, 4 * GIB);
        assert_eq!(placement.nvme_bytes, 8 * GIB - 4 * GIB - 512 * 1024 * 1024);
        assert_eq!(plan.kv_vram_positions, placement.vram_positions);
        assert_eq!(plan.kv_host_positions, placement.host_positions);
        assert!(plan.bank_slots_per_layer > 1);

        // Tight NVMe budget (1 byte short) fails closed without dropping positions.
        let short_nvme = KvTierSpec {
            nvme_kv_allowed: placement.nvme_bytes - 1,
            ..spec
        };
        assert!(matches!(
            plan_vram_tiered_kv(&budget, &long_kv, &geom, 1, short_nvme),
            Err(BudgetError::KvDoesNotFit { .. })
        ));

        // Fractional-position non-splitting negative control: 24 KiB host + 24 KiB NVMe = 48 KiB
        // aggregate, but each tier holds only 1 whole 16 KiB position, so 3 positions must fail
        // closed instead of splitting a position across Host RAM and Local NVMe.
        let three_pos = KvPlan {
            positions: 3,
            bytes_per_position: 16 * 1024,
        };
        let fractional_spill = KvTierSpec {
            vram_kv_cap_bytes: Some(0),
            host_kv_allowed: 24 * 1024,
            nvme_kv_allowed: 24 * 1024,
        };
        assert!(matches!(
            plan_vram_tiered_kv(&budget, &three_pos, &geom, 1, fractional_spill),
            Err(BudgetError::KvDoesNotFit {
                kv_bytes: 49_152,
                vram_for_kv: 0,
                host_allowed: 49_152,
            })
        ));
    }
}
