//! The routed feed-forward block of a chunk.
//!
//! A router scores every expert for every token row and keeps the best few with their weights. A
//! shared expert runs on every row. Each kept expert runs the gated feed-forward on its row: its
//! gate and up projections, the activation, its down projection. The block's output is the shared
//! expert's rows plus the weighted rows of the kept experts. A few rows go through the experts
//! token by token. A chunk goes grouped by expert where the backend and stacks allow it, so every
//! expert's weights are read once.

use std::sync::OnceLock;

use super::EXACT_BATCH_ROWS;
#[cfg(feature = "native-cuda")]
use super::experts::Picks;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::ffn;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::rows::{DefaultBuffer, DefaultDevice, Device};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::rows::{Out, Rows, StepIo, q8};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::scratch::Alloc;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::gemm_q::gemm_q_grouped_act_bytes;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::dense_gemv::{
    DenseDtype, GgufMoeCall, GgufMoePicks, GgufMoeSchedule, GgufMoeShape, GgufMoeWeights,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::router::{
    RouterLogitsCall, RouterShape, RouterSigmoidBias, RouterSigmoidCall,
};
#[cfg(all(test, feature = "native-cuda"))]
use crate::kernels::cuda::resident::step_params::StepStatus;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream, NativeWeight};
use crate::weights::{GgufType, MoeQuantClass};
use crate::{EngError, env_switch};

/// Rows from which the experts run grouped by default on backends that support grouped execution.
/// Starts one row above the proven exact-batch contract. Raising it or grouping inside the exact
/// width requires a row-invariance conformance test for the grouped kernels.
pub(super) const GROUPED_FROM: usize = EXACT_BATCH_ROWS + 1;

/// Minimum row count override (`>= 1`) for grouped MoE execution.
pub(crate) const ENV_MOE_GROUPED_FROM: &str = "FIFI_MOE_GROUPED_FROM";

/// Policy selector override (`0`/`legacy`/`off`, `fixed`, `1`/`adaptive`, `loop`, `grouped`).
pub(crate) const ENV_MOE_GROUPED_POLICY: &str = "FIFI_MOE_GROUPED_POLICY";

/// Weight-stack execution capability and quantization storage metadata for one MoE projection
/// (`gate`, `up`, or `down`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StackDispatchProfile {
    pub(crate) quant_class: MoeQuantClass,
    pub(crate) gguf_type: Option<GgufType>,
    pub(crate) bytes_per_elem: f64,
    pub(crate) grouped_supported: bool,
    pub(crate) uses_gemm_q: bool,
    pub(crate) fused_swiglu_capable: bool,
}

impl StackDispatchProfile {
    /// Fallback capability profile for a backend stack not backed by GGUF metadata.
    pub(crate) fn generic(grouped_supported: bool) -> Self {
        Self {
            quant_class: MoeQuantClass::Other,
            gguf_type: None,
            bytes_per_elem: 0.5625,
            grouped_supported,
            uses_gemm_q: grouped_supported,
            fused_swiglu_capable: false,
        }
    }

    /// Builds a profile from GGUF storage type and backend execution support flags.
    pub(crate) fn from_gguf(
        ty: GgufType,
        grouped_supported: bool,
        uses_gemm_q: bool,
        fused_swiglu_capable: bool,
    ) -> Self {
        Self {
            quant_class: ty.moe_quant_class(),
            gguf_type: Some(ty),
            bytes_per_elem: ty.moe_bytes_per_elem().max(0.125),
            grouped_supported,
            uses_gemm_q,
            fused_swiglu_capable,
        }
    }
}

fn stack_pair_fused_capable(gate: StackDispatchProfile, up: StackDispatchProfile) -> bool {
    gate.fused_swiglu_capable && up.fused_swiglu_capable && gate.gguf_type == up.gguf_type
}

fn pair_pad_metrics(
    gate: StackDispatchProfile,
    up: StackDispatchProfile,
    slots_per_exp: f64,
) -> (f64, f64, f64) {
    let (g_eff, g_tiles, g_waste) = stack_pad_metrics(gate, slots_per_exp);
    let (u_eff, u_tiles, u_waste) = stack_pad_metrics(up, slots_per_exp);
    (
        0.5 * (g_eff + u_eff),
        0.5 * (g_tiles + u_tiles),
        0.5 * (g_waste + u_waste),
    )
}

/// Inspects a CUDA native expert stack to populate its [`StackDispatchProfile`].
#[cfg(feature = "native-cuda")]
pub(crate) fn cuda_stack_profile(ctx: &CudaContext, weight: &NativeWeight) -> StackDispatchProfile {
    use crate::kernels::cuda::prefill::grouped::{routed_serves, routed_uses_gemm_q};

    let grouped = routed_serves(weight);
    let uses_gemm_q = grouped && routed_uses_gemm_q(ctx, weight);
    // Both `ExpertKernel::InHouse` (`matvec_expert_q.cu`) and `ExpertKernel::Window`
    // (`matvec_gguf.cu`) support fused `glu_gate` SwiGLU across all `QuantType` formats.
    let fused_cap = fused_moe_swiglu_enabled();
    StackDispatchProfile::from_gguf(weight.quant().gguf(), grouped, uses_gemm_q, fused_cap)
}

/// How active `(token, slot)` picks scatter across the `n_experts` expert tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RoutingSpread {
    /// Uniform routing choosing `used` distinct experts per token row.
    ExpectedUniform,
    /// Skewed routing where `concentration` (`0.0..=1.0`) collapses picks onto `used` hot experts.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "skewed spread estimator exercised by unit tests and upcoming telemetry wiring"
        )
    )]
    ExpectedSkewed { concentration: f64 },
    /// Exact count of distinct active experts observed on the host.
    #[cfg_attr(
        not(any(feature = "native-cuda", test)),
        allow(
            dead_code,
            reason = "populated by host-observed CUDA expert paths and unit tests"
        )
    )]
    Observed { unique_experts: usize },
}

/// Device vs host-staged residency state of active experts evaluated by a routed block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertResidency {
    /// Full resident stacks in device memory.
    Resident,
    /// Resident hot bank plus host-staged cold experts uploaded in bounded chunks.
    #[cfg_attr(
        not(any(feature = "native-cuda", test)),
        allow(
            dead_code,
            reason = "constructed by CUDA CompactedExpertStore and unit tests"
        )
    )]
    CompactedStaged {
        #[allow(
            dead_code,
            reason = "diagnostic capacity field retained for future adaptive residency modeling"
        )]
        resident_slots: usize,
        cold_unique: usize,
        cold_hits: usize,
        max_staged_per_batch: usize,
    },
}

/// Analytical hardware and kernel-overhead parameters for [`GroupedPolicy::Adaptive`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AdaptiveModelParams {
    pub(crate) launch_overhead_us: f64,
    pub(crate) dram_bytes_per_us: f64,
    pub(crate) l2_bytes_per_us: f64,
    pub(crate) l2_capacity_bytes: f64,
    pub(crate) grouped_sort_base_us: f64,
    pub(crate) grouped_sort_per_slot_us: f64,
    pub(crate) grouped_sort_per_expert_us: f64,
    pub(crate) workspace_alloc_base_us: f64,
    pub(crate) cold_stage_batch_us: f64,
    pub(crate) cold_loop_per_hit_us: f64,
}

impl AdaptiveModelParams {
    /// Baseline parameters calibrated for Ampere discrete GPUs (RTX 3090, 6 MiB L2, ~750 GB/s DRAM).
    pub(crate) const fn rtx3090_default() -> Self {
        Self {
            launch_overhead_us: 3.5,
            dram_bytes_per_us: 750_000.0,
            l2_bytes_per_us: 2_200_000.0,
            l2_capacity_bytes: 6.0 * 1024.0 * 1024.0,
            grouped_sort_base_us: 18.0,
            grouped_sort_per_slot_us: 0.08,
            grouped_sort_per_expert_us: 0.04,
            workspace_alloc_base_us: 25.0,
            cold_stage_batch_us: 30.0,
            cold_loop_per_hit_us: 9.0,
        }
    }
}

/// MoE grouped-vs-loop dispatch policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GroupedPolicy {
    /// Legacy fixed-threshold policy (`m >= grouped_from`), preserving `GROUPED_FROM = 9` by default.
    Fixed { grouped_from: usize },
    /// Analytical shape-, quant-, spread-, residency-, and workspace-aware policy (opt-in).
    Adaptive {
        min_rows: usize,
        params: AdaptiveModelParams,
    },
    /// Force per-token loop execution even for large chunks.
    AlwaysLoop,
    /// Force grouped execution for all cases allowed by weights and `!exact`.
    AlwaysGrouped,
}

/// Shape, quant, spread, residency, and scratch state inputs for [`GroupedPolicy::decide`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeDispatchQuery {
    pub(crate) exact: bool,
    pub(crate) m: usize,
    pub(crate) hidden: usize,
    pub(crate) inner: usize,
    pub(crate) n_experts: usize,
    pub(crate) used: usize,
    pub(crate) fused_swiglu_join: bool,
    pub(crate) gate: StackDispatchProfile,
    pub(crate) up: StackDispatchProfile,
    pub(crate) down: StackDispatchProfile,
    pub(crate) spread: RoutingSpread,
    pub(crate) residency: ExpertResidency,
    pub(crate) workspace_preallocated: bool,
}

/// Machine-readable reason a [`MoeDispatchDecision`] was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeDispatchReason {
    ExactMode,
    ZeroWork,
    UnsupportedWeights,
    BelowMinRows,
    FixedThreshold,
    ForcedLoop,
    ForcedGrouped,
    AdaptiveCostModel,
}

impl MoeDispatchReason {
    /// Returns the stable machine-readable identifier for tracing and diagnostics.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ExactMode => "exact_mode",
            Self::ZeroWork => "zero_work",
            Self::UnsupportedWeights => "unsupported_weights",
            Self::BelowMinRows => "below_min_rows",
            Self::FixedThreshold => "fixed_threshold",
            Self::ForcedLoop => "operator_override_loop",
            Self::ForcedGrouped => "operator_override_grouped",
            Self::AdaptiveCostModel => "measured_cost_model",
        }
    }
}

/// The execution path one routed-expert dispatch actually takes, named for the
/// execution-path trace tag. The dispatch branch in `expert_store::forward_routed` matches on this
/// same decision, so a trace tag cannot name a path the dispatch did not take. Pure and
/// host-testable: it reads no device state and changes no routing, placement, or precision.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "used by CUDA expert_store dispatch tracing and tests"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertExecPath {
    /// This layer is full-resident: shared + expert CUDA kernels, no cold staging.
    FullGpu,
    /// Compacted single-token decode through the armed mailbox: GPU resident experts plus
    /// CPU-pool cold experts added on device (`tiered_wait_add`).
    MailboxCpuCold,
    /// Compacted host-classified GPU staging (prefill, batched decode, exact f32, or a
    /// disarmed/failed mailbox): cold experts staged over PCIe and run on the GPU.
    StagedGpu,
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "used by CUDA expert_store dispatch tracing and tests"
    )
)]
impl ExpertExecPath {
    /// Stable machine-readable identifier for the trace tag (same convention as
    /// [`MoeDispatchReason::as_str`]).
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::FullGpu => "full_gpu",
            Self::MailboxCpuCold => "mailbox_cpu_cold",
            Self::StagedGpu => "staged_gpu",
        }
    }

    /// The compacted-layer path decision: the exact predicate the dispatch branch matches on.
    /// `FullGpu` is chosen by the residency match, not here.
    pub(crate) fn compacted(
        n: usize,
        allow_mailbox_graph: bool,
        exact: bool,
        slot_row_sync_failed: bool,
        mailbox_armed: bool,
        mailbox_present: bool,
    ) -> Self {
        if n == 1
            && allow_mailbox_graph
            && !exact
            && !slot_row_sync_failed
            && mailbox_armed
            && mailbox_present
        {
            Self::MailboxCpuCold
        } else {
            Self::StagedGpu
        }
    }
}

/// Grouped-vs-loop dispatch outcome and analytical diagnostics for one MoE block evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeDispatchDecision {
    pub(crate) gate_up: bool,
    pub(crate) down: bool,
    pub(crate) reason: MoeDispatchReason,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) effective_unique_experts: f64,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) cost_loop_us: f64,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) cost_grouped_us: f64,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) gate_up_pad_efficiency: f64,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) down_pad_efficiency: f64,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "analytical dispatch diagnostics inspected by policy unit tests and GPU microbench"
        )
    )]
    pub(crate) uses_fused_swiglu_in_loop: bool,
}

impl MoeDispatchDecision {
    /// True for grouped execution of both `(gate, up)` and `down`.
    #[cfg_attr(
        not(any(feature = "native-cuda", test)),
        allow(dead_code, reason = "queried by compacted CUDA store and tests")
    )]
    pub(crate) const fn all_grouped(&self) -> bool {
        self.gate_up && self.down
    }

    /// Modeled cost (microseconds) of the chosen dispatch regime.
    #[cfg_attr(not(test), allow(dead_code, reason = "inspected by policy unit tests"))]
    pub(crate) fn chosen_cost_us(&self) -> f64 {
        if self.gate_up || self.down {
            self.cost_grouped_us
        } else {
            self.cost_loop_us
        }
    }
}

/// Grouped `mmid` column tile width (`BN=16` for narrow `gemm_q_mmid`, `BN=64` for `gemm_dq_mmid`).
pub(crate) const fn grouped_column_tile_width(
    quant_class: MoeQuantClass,
    uses_gemm_q: bool,
) -> usize {
    match (quant_class, uses_gemm_q) {
        (MoeQuantClass::DequantOnly, _) | (_, false) => 64,
        _ => 16,
    }
}

/// Estimates distinct active experts touched by `m` tokens picking `used` experts from `n_experts`.
pub(crate) fn expected_unique_experts(
    m: usize,
    used: usize,
    n_experts: usize,
    spread: RoutingSpread,
) -> f64 {
    if m == 0 || used == 0 || n_experts == 0 {
        return 0.0;
    }
    let slots = m.saturating_mul(used);
    let min_u = used.min(n_experts).min(slots) as f64;
    let max_u = slots.min(n_experts) as f64;
    match spread {
        RoutingSpread::Observed { unique_experts } => {
            (unique_experts as f64).clamp(1.0_f64.min(max_u), max_u)
        }
        RoutingSpread::ExpectedUniform => uniform_unique_experts(m, used, n_experts),
        RoutingSpread::ExpectedSkewed { concentration } => {
            let c = if concentration.is_finite() {
                concentration.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let u_uni = uniform_unique_experts(m, used, n_experts);
            let u = min_u + (1.0 - c) * (u_uni - min_u).max(0.0);
            u.clamp(min_u, max_u)
        }
    }
}

fn uniform_unique_experts(m: usize, used: usize, n_experts: usize) -> f64 {
    let k_eff = used.min(n_experts) as f64;
    let e = n_experts as f64;
    let p_miss = (e - k_eff) / e;
    let u = e * (1.0 - p_miss.powi(m.min(i32::MAX as usize) as i32));
    u.clamp(k_eff, (m.saturating_mul(used).min(n_experts)) as f64)
}

fn stack_quant_factors(profile: StackDispatchProfile) -> (f64, f64) {
    // Returns `(loop_bandwidth_penalty, grouped_unpack_penalty)`.
    match profile.quant_class {
        MoeQuantClass::StandardInHouse => (1.04, 1.00),
        MoeQuantClass::CodebookInHouse => (1.22, 1.12),
        MoeQuantClass::StandardWindow => (1.42, 1.04),
        MoeQuantClass::CodebookWindow => (1.65, 1.15),
        MoeQuantClass::DequantOnly => (1.58, 1.24),
        MoeQuantClass::Mxfp4 | MoeQuantClass::Nvfp4 | MoeQuantClass::Other => {
            if profile.uses_gemm_q {
                (1.25, 1.15)
            } else {
                (1.40, 1.25)
            }
        }
    }
}

fn stack_pad_metrics(profile: StackDispatchProfile, slots_per_expert: f64) -> (f64, f64, f64) {
    let bn = grouped_column_tile_width(profile.quant_class, profile.uses_gemm_q) as f64;
    let tiles = 1.0 + ((slots_per_expert - bn).max(0.0)) / bn;
    let eff = (slots_per_expert / (tiles * bn)).clamp(0.0, 1.0);
    let pad_waste = (bn - slots_per_expert.min(bn)) / bn;
    (eff, tiles, pad_waste)
}

fn loop_l2_reuse_fraction(working_set: f64, unique: f64, slots: f64, l2_cap: f64) -> f64 {
    let raw_reuse = (1.0 - unique / slots.max(1.0)).max(0.0);
    if working_set <= l2_cap {
        raw_reuse
    } else {
        ((l2_cap / working_set) * raw_reuse).clamp(0.0, 1.0)
    }
}

fn can_use_fused_swiglu(
    q: &MoeDispatchQuery,
    fused_cap_gu: bool,
    gu_grouped: bool,
    dn_grouped: bool,
) -> bool {
    !gu_grouped
        && !dn_grouped
        && !q.exact
        && q.fused_swiglu_join
        && fused_cap_gu
        && q.m <= EXACT_BATCH_ROWS
        && q.m.saturating_mul(q.used) <= 64
        && q.inner >= 32
        && q.inner.is_multiple_of(32)
}

fn estimate_regime_launches(
    m: usize,
    gu_grouped: bool,
    dn_grouped: bool,
    can_fused_swiglu: bool,
    has_cold: bool,
    staged_batches: f64,
) -> f64 {
    // 1. Kernel launches (`build_ids`, quantize/gather, matvec/mmid, join, combine).
    let mut launches = 0.0;
    if gu_grouped || dn_grouped {
        // One `build_ids` + `quantize_gather` setup if resident; compacted uses host bounds.
        launches += if !has_cold { 2.0 } else { 1.0 + staged_batches };
    }
    if gu_grouped {
        // `gate` + `up` grouped + `ffn::joined`
        launches += if !has_cold {
            3.0
        } else {
            3.0 + 2.0 * staged_batches
        };
    } else if can_fused_swiglu {
        launches += (m as f64) + if dn_grouped { 0.0 } else { 1.0 };
    } else {
        launches += 2.0 * (m as f64) + 1.0;
    }
    if dn_grouped {
        launches += if !has_cold { 2.0 } else { 1.0 + staged_batches };
    } else {
        launches += m as f64;
    }
    launches
}

fn estimate_grouped_setup_us(
    q: &MoeDispatchQuery,
    params: &AdaptiveModelParams,
    slots: f64,
    has_cold: bool,
) -> f64 {
    let sort_us = if has_cold {
        slots * params.grouped_sort_per_slot_us + (q.n_experts as f64) * 0.01
    } else {
        params.grouped_sort_base_us
            + slots * params.grouped_sort_per_slot_us
            + (q.n_experts as f64) * params.grouped_sort_per_expert_us
    };
    let ws_us = if q.workspace_preallocated {
        0.0
    } else {
        params.workspace_alloc_base_us
    };
    sort_us + ws_us
}

fn estimate_cold_diff_us(
    params: &AdaptiveModelParams,
    gu_grouped: bool,
    dn_grouped: bool,
    staged_batches: f64,
    cold_hits: usize,
) -> f64 {
    if gu_grouped && dn_grouped {
        staged_batches * params.cold_stage_batch_us
    } else {
        staged_batches * (params.cold_stage_batch_us * 0.4)
            + (cold_hits as f64) * params.cold_loop_per_hit_us
    }
}

fn score_dispatch_regime(
    q: &MoeDispatchQuery,
    params: &AdaptiveModelParams,
    gu_grouped: bool,
    dn_grouped: bool,
    u: f64,
    fused_cap_gu: bool,
) -> f64 {
    let slots = (q.m as f64) * (q.used as f64);
    let slots_per_exp = slots / u.max(1.0);
    let (gate_l_pen, gate_g_pen) = stack_quant_factors(q.gate);
    let (up_l_pen, up_g_pen) = stack_quant_factors(q.up);
    let (dn_l_pen, dn_g_pen) = stack_quant_factors(q.down);
    let gu_l_pen = 0.5 * (gate_l_pen + up_l_pen);
    let gu_g_pen = 0.5 * (gate_g_pen + up_g_pen);

    let gu_exp_bytes =
        (q.hidden as f64) * (q.inner as f64) * (q.gate.bytes_per_elem + q.up.bytes_per_elem);
    let dn_exp_bytes = (q.inner as f64) * (q.hidden as f64) * q.down.bytes_per_elem;
    let working_set = u
        * (if gu_grouped { 0.0 } else { gu_exp_bytes }
            + if dn_grouped { 0.0 } else { dn_exp_bytes });

    let l2_reuse = loop_l2_reuse_fraction(working_set, u, slots, params.l2_capacity_bytes);
    let (_, gu_tiles, gu_pad_waste) = pair_pad_metrics(q.gate, q.up, slots_per_exp);
    let (_, dn_tiles, dn_pad_waste) = stack_pad_metrics(q.down, slots_per_exp);

    let can_fused_swiglu = can_use_fused_swiglu(q, fused_cap_gu, gu_grouped, dn_grouped);

    let (staged_batches, staged_cold_u, cold_hits) = match q.residency {
        ExpertResidency::Resident => (0.0, 0usize, 0usize),
        ExpertResidency::CompactedStaged {
            cold_unique,
            cold_hits,
            max_staged_per_batch,
            ..
        } => {
            let b = if cold_unique == 0 {
                0
            } else {
                cold_unique.div_ceil(max_staged_per_batch.max(1))
            };
            (b as f64, cold_unique, cold_hits)
        }
    };
    let has_cold = staged_cold_u > 0;

    let launches = estimate_regime_launches(
        q.m,
        gu_grouped,
        dn_grouped,
        can_fused_swiglu,
        has_cold,
        staged_batches,
    );

    // 2. Gate/Up weight & activation traffic cost (us).
    let gu_cost_us = if gu_grouped {
        let dram_bytes = u * gu_tiles * gu_exp_bytes;
        let tile_us = u * gu_tiles * (0.20 + 0.37 * gu_pad_waste) * gu_g_pen;
        (dram_bytes * gu_g_pen) / params.dram_bytes_per_us + tile_us
    } else {
        let dram_bytes = (slots * gu_exp_bytes) * (1.0 - l2_reuse);
        let l2_bytes = (slots * gu_exp_bytes) * l2_reuse;
        let act_bytes =
            slots * (2.0 * (q.inner as f64) * 4.0) * if can_fused_swiglu { 0.45 } else { 1.0 };
        (dram_bytes * gu_l_pen) / params.dram_bytes_per_us
            + (l2_bytes * gu_l_pen + act_bytes) / params.l2_bytes_per_us
    };

    // 3. Down projection traffic cost (us).
    let dn_cost_us = if dn_grouped {
        let dram_bytes = u * dn_tiles * dn_exp_bytes;
        let tile_us = u * dn_tiles * (0.10 + 0.18 * dn_pad_waste) * dn_g_pen;
        (dram_bytes * dn_g_pen) / params.dram_bytes_per_us + tile_us
    } else {
        let dram_bytes = (slots * dn_exp_bytes) * (1.0 - l2_reuse);
        let l2_bytes = (slots * dn_exp_bytes) * l2_reuse;
        let act_bytes =
            slots * ((q.hidden as f64) * 4.0) * if can_fused_swiglu { 0.45 } else { 1.0 };
        (dram_bytes * dn_l_pen) / params.dram_bytes_per_us
            + (l2_bytes * dn_l_pen + act_bytes) / params.l2_bytes_per_us
    };

    // 4. Shared sort/scatter/workspace setup when either side runs grouped.
    let setup_us = if gu_grouped || dn_grouped {
        estimate_grouped_setup_us(q, params, slots, has_cold)
    } else {
        0.0
    };

    // 5. Cold staging & scatter differential for `CompactedStaged`.
    let cold_diff_us = if has_cold {
        estimate_cold_diff_us(params, gu_grouped, dn_grouped, staged_batches, cold_hits)
    } else {
        0.0
    };

    launches * params.launch_overhead_us + gu_cost_us + dn_cost_us + setup_us + cold_diff_us
}

impl GroupedPolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fixed { .. } => "fixed",
            Self::Adaptive { .. } => "adaptive",
            Self::AlwaysLoop => "loop",
            Self::AlwaysGrouped => "grouped",
        }
    }

    /// Parses policy settings from the provided environment-variable lookup function.
    ///
    /// Keeps the experimental shape-aware adaptive policy off by default (`Fixed { grouped_from: 9 }`)
    /// and honors explicit `0` / `legacy` / `off` / `false` / `no` rollback to legacy fixed-threshold
    /// execution (`GROUPED_FROM = 9`).
    pub(crate) fn from_lookup<F>(lookup: F) -> Result<Self, EngError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let raw_from = lookup(ENV_MOE_GROUPED_FROM);
        let grouped_from_opt = match raw_from {
            None => None,
            Some(v) => {
                let t = v.trim();
                let n = t.parse::<usize>().map_err(|_| {
                    EngError::BadRequest(format!(
                        "{ENV_MOE_GROUPED_FROM}: expected positive integer, got '{v}'"
                    ))
                })?;
                if n == 0 {
                    return Err(EngError::BadRequest(format!(
                        "{ENV_MOE_GROUPED_FROM}: must be >= 1, got 0"
                    )));
                }
                Some(n)
            }
        };

        let raw_policy = lookup(ENV_MOE_GROUPED_POLICY);
        match raw_policy.as_deref().map(str::trim) {
            None => Ok(Self::Fixed {
                grouped_from: grouped_from_opt.unwrap_or(GROUPED_FROM),
            }),
            Some(s)
                if s == "0"
                    || s.eq_ignore_ascii_case("legacy")
                    || s.eq_ignore_ascii_case("off")
                    || s.eq_ignore_ascii_case("false")
                    || s.eq_ignore_ascii_case("no") =>
            {
                Ok(Self::Fixed {
                    grouped_from: GROUPED_FROM,
                })
            }
            Some(s) if s.eq_ignore_ascii_case("fixed") || s.eq_ignore_ascii_case("threshold") => {
                Ok(Self::Fixed {
                    grouped_from: grouped_from_opt.unwrap_or(GROUPED_FROM),
                })
            }
            Some(s) if s == "1" || s.eq_ignore_ascii_case("adaptive") => Ok(Self::Adaptive {
                min_rows: grouped_from_opt.unwrap_or(2),
                params: AdaptiveModelParams::rtx3090_default(),
            }),
            Some(s) if s.eq_ignore_ascii_case("loop") || s.eq_ignore_ascii_case("never") => {
                Ok(Self::AlwaysLoop)
            }
            Some(s) if s.eq_ignore_ascii_case("grouped") || s.eq_ignore_ascii_case("always") => {
                Ok(Self::AlwaysGrouped)
            }
            Some(other) => Err(EngError::BadRequest(format!(
                "{ENV_MOE_GROUPED_POLICY}: expected one of '0', 'legacy', 'off', 'fixed', 'threshold', '1', 'adaptive', 'loop', 'never', 'grouped', 'always', got '{other}'"
            ))),
        }
    }

    fn from_env() -> Result<Self, EngError> {
        let env_from =
            env_switch::read_env_opt(ENV_MOE_GROUPED_FROM, std::env::var("FIFI_MOE_GROUPED_FROM"))
                .map_err(EngError::BadRequest)?;
        let env_policy = env_switch::read_env_opt(
            ENV_MOE_GROUPED_POLICY,
            std::env::var("FIFI_MOE_GROUPED_POLICY"),
        )
        .map_err(EngError::BadRequest)?;
        Self::from_lookup(|key| match key {
            ENV_MOE_GROUPED_FROM => env_from.clone(),
            ENV_MOE_GROUPED_POLICY => env_policy.clone(),
            _ => None,
        })
    }

    /// Evaluates grouped-vs-loop dispatch for `(gate, up)` and `down` stacks.
    pub(crate) fn decide(&self, q: &MoeDispatchQuery) -> MoeDispatchDecision {
        let has_work = q.m > 0 && q.used > 0 && q.hidden > 0 && q.inner > 0 && q.n_experts > 0;
        // Exact batches stay on the loop path. Only explicit diagnostic overrides may select
        // grouped kernels inside the exact row width; adaptive/default policy must not.
        let explicit_diagnostic_override = matches!(*self, Self::AlwaysGrouped)
            || matches!(*self, Self::Fixed { grouped_from } if grouped_from <= EXACT_BATCH_ROWS);
        let exact_allows_group = explicit_diagnostic_override || q.m > EXACT_BATCH_ROWS;
        let m = DispatchMetrics::new(q, has_work);

        if q.exact {
            return m.build(
                q,
                false,
                false,
                MoeDispatchReason::ExactMode,
                (m.cost_loop, m.cost_grouped),
            );
        }
        if !has_work {
            return m.build(q, false, false, MoeDispatchReason::ZeroWork, (0.0, 0.0));
        }
        if !m.gu_supported && !m.dn_supported {
            return m.build(
                q,
                false,
                false,
                MoeDispatchReason::UnsupportedWeights,
                (m.cost_loop, m.cost_grouped),
            );
        }

        match *self {
            Self::AlwaysLoop => m.build(
                q,
                false,
                false,
                MoeDispatchReason::ForcedLoop,
                (m.cost_loop, m.cost_grouped),
            ),
            Self::AlwaysGrouped => m.build(
                q,
                m.gu_supported,
                m.dn_supported,
                MoeDispatchReason::ForcedGrouped,
                (m.cost_loop, m.cost_grouped),
            ),
            Self::Fixed { grouped_from } => {
                let over = q.m >= grouped_from;
                m.build(
                    q,
                    over && m.gu_supported,
                    over && m.dn_supported,
                    MoeDispatchReason::FixedThreshold,
                    (m.cost_loop, m.cost_grouped),
                )
            }
            Self::Adaptive { min_rows, params } => {
                m.decide_adaptive(q, min_rows, &params, exact_allows_group)
            }
        }
    }
}

struct DispatchMetrics {
    u: f64,
    gu_eff: f64,
    dn_eff: f64,
    fused_cap_gu: bool,
    gu_supported: bool,
    dn_supported: bool,
    cost_loop: f64,
    cost_grouped: f64,
}

impl DispatchMetrics {
    fn new(q: &MoeDispatchQuery, has_work: bool) -> Self {
        let grouped_shape_ok = has_work && !q.exact && q.n_experts >= q.used;
        // Support is a property of the weights and dispatch shape; the exact-row bound is an
        // execution-placement gate applied to the chosen regime, not a "weights unsupported" outcome.
        let gu_supported = grouped_shape_ok && q.gate.grouped_supported && q.up.grouped_supported;
        let dn_supported = grouped_shape_ok && q.down.grouped_supported;
        let u = expected_unique_experts(q.m, q.used, q.n_experts, q.spread);
        let slots_per_exp = if u > 0.0 {
            ((q.m as f64) * (q.used as f64)) / u
        } else {
            0.0
        };
        let (gu_eff, _, _) = pair_pad_metrics(q.gate, q.up, slots_per_exp);
        let (dn_eff, _, _) = stack_pad_metrics(q.down, slots_per_exp);
        let fused_cap_gu = stack_pair_fused_capable(q.gate, q.up);
        let default_params = AdaptiveModelParams::rtx3090_default();
        let cost_loop = if has_work {
            score_dispatch_regime(q, &default_params, false, false, u, fused_cap_gu)
        } else {
            0.0
        };
        let cost_grouped = if gu_supported || dn_supported {
            score_dispatch_regime(
                q,
                &default_params,
                gu_supported,
                dn_supported,
                u,
                fused_cap_gu,
            )
        } else {
            f64::INFINITY
        };
        Self {
            u,
            gu_eff,
            dn_eff,
            fused_cap_gu,
            gu_supported,
            dn_supported,
            cost_loop,
            cost_grouped,
        }
    }

    fn build(
        &self,
        q: &MoeDispatchQuery,
        gu: bool,
        dn: bool,
        reason: MoeDispatchReason,
        costs: (f64, f64),
    ) -> MoeDispatchDecision {
        let uses_fused = can_use_fused_swiglu(q, self.fused_cap_gu, gu, dn);
        MoeDispatchDecision {
            gate_up: gu,
            down: dn,
            reason,
            effective_unique_experts: self.u,
            cost_loop_us: costs.0,
            cost_grouped_us: costs.1,
            gate_up_pad_efficiency: self.gu_eff,
            down_pad_efficiency: self.dn_eff,
            uses_fused_swiglu_in_loop: uses_fused,
        }
    }

    fn decide_adaptive(
        &self,
        q: &MoeDispatchQuery,
        min_rows: usize,
        params: &AdaptiveModelParams,
        exact_allows_group: bool,
    ) -> MoeDispatchDecision {
        let cl = score_dispatch_regime(q, params, false, false, self.u, self.fused_cap_gu);
        let cg_full = score_dispatch_regime(
            q,
            params,
            self.gu_supported,
            self.dn_supported,
            self.u,
            self.fused_cap_gu,
        );
        if q.m < min_rows {
            return self.build(
                q,
                false,
                false,
                MoeDispatchReason::BelowMinRows,
                (cl, cg_full),
            );
        }
        let mut best = (false, false, cl);
        for (cand_gu, cand_dn) in [
            (self.gu_supported, self.dn_supported),
            (self.gu_supported, false),
            (false, self.dn_supported),
        ] {
            if !cand_gu && !cand_dn {
                continue;
            }
            let c = score_dispatch_regime(q, params, cand_gu, cand_dn, self.u, self.fused_cap_gu);
            // Small tie-break (0.25 us) preserves deterministic Loop when equal.
            if c + 0.25 < best.2 {
                best = (cand_gu, cand_dn, c);
            }
        }
        let cg = if best.0 || best.1 { best.2 } else { cg_full };
        self.build(
            q,
            best.0 && exact_allows_group,
            best.1 && exact_allows_group,
            MoeDispatchReason::AdaptiveCostModel,
            (cl, cg),
        )
    }
}

/// Active process-wide MoE grouped-vs-loop dispatch policy (default-off legacy `Fixed { grouped_from: 9 }`).
pub(crate) fn grouped_policy() -> Result<GroupedPolicy, EngError> {
    static POLICY: OnceLock<Result<GroupedPolicy, EngError>> = OnceLock::new();
    match POLICY.get_or_init(|| {
        let res = GroupedPolicy::from_env();
        if let Ok(policy) = res {
            tracing::info!(
                operation = "moe_grouped_policy_resolve",
                resource = "moe_ffn",
                switch = ENV_MOE_GROUPED_POLICY,
                strategy = policy.as_str(),
                mode = match policy {
                    GroupedPolicy::Fixed { .. } => "legacy",
                    GroupedPolicy::Adaptive { .. } => "adaptive",
                    GroupedPolicy::AlwaysLoop | GroupedPolicy::AlwaysGrouped => "override",
                },
                "resolved MoE grouped-vs-loop dispatch policy"
            );
        }
        res
    }) {
        Ok(p) => Ok(*p),
        Err(e) => Err(e.clone()),
    }
}

#[cfg(feature = "native-cuda")]
pub(super) fn product_q8_bytes(k: usize, cols: usize) -> Result<usize, EngError> {
    let k = k
        .checked_next_multiple_of(256)
        .ok_or_else(|| EngError::BadRequest("routed q8_1 width overflows".to_owned()))?;
    gemm_q_grouped_act_bytes(k, cols)
}

/// The tensors of one routed block by their names in the weight map.
pub(crate) struct Names {
    pub(crate) router: String,
    pub(crate) rule: Router,
    /// The gate, up and down stacks of the experts.
    pub(crate) stacks: [String; 3],
    /// The gate, up and down matrices of the shared expert.
    pub(crate) shared: [String; 3],
}

/// How a sigmoid router rounds its scores and scales its kept weights.
#[derive(Clone, Copy)]
pub(crate) enum SigmoidRule {
    /// The kernel's own f32 sigmoid, ties by expert index. The weights are the kept scores over
    /// their sum. The profile Raon-1 serves with.
    Device,
    /// Scores rounded as the Rust host rounds them, ties like `total_cmp`. A weight is `scale`
    /// times its score over the greater of the kept sum and `floor`.
    Host { floor: f32, scale: f32 },
}

/// How a router turns its logits into the kept experts and their weights.
pub(crate) enum Router {
    /// A sigmoid per expert. `bias` optionally names what is added to every expert's probability
    /// before the choice. The shared expert's output enters whole.
    Sigmoid {
        bias: Option<String>,
        rule: SigmoidRule,
    },
    /// A softmax over the experts, renormalized over the kept ones. The shared expert's output
    /// enters scaled by the sigmoid of the row's product with the vector `shared_gate`.
    Softmax { shared_gate: String },
    /// A softmax over the experts, renormalized over the kept ones, with no shared expert
    /// (e.g. Mellum 2.1).
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos")),
        allow(dead_code)
    )]
    SoftmaxOnly,
}

impl Router {
    fn gates_shared(&self) -> bool {
        matches!(self, Self::Softmax { .. })
    }

    pub(crate) fn has_shared(&self) -> bool {
        !matches!(self, Self::SoftmaxOnly)
    }

    /// The f32 tensor the rule reads beside the router matrix.
    pub(crate) fn side(&self) -> Option<&str> {
        match self {
            Self::Sigmoid { bias, .. } => bias.as_deref(),
            Self::Softmax { shared_gate } => Some(shared_gate),
            Self::SoftmaxOnly => None,
        }
    }
}

/// The widths of a routed block.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    /// The inner width of an expert.
    pub(crate) inner: usize,
    pub(crate) experts: usize,
    pub(crate) used: usize,
    /// Whether the router gates the shared expert ([`Router::Softmax`]).
    pub(crate) gated_shared: bool,
}

/// Backend-neutral router geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct RouteShape {
    pub(crate) m: usize,
    pub(crate) hidden: usize,
    pub(crate) n_expert: usize,
    pub(crate) top_k: usize,
}

/// Backend-neutral per-token routed-expert projection geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct ExpertStep {
    pub(crate) x_per_slot: bool,
    pub(crate) y_slot_stride: usize,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
}

/// Backend-neutral weighted expert combine geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct CombineDims {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) top_k: usize,
    pub(crate) ld_down: usize,
}

/// The rows a per-token expert product reads.
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) enum ExpertInput<'a, D: Device = DefaultDevice> {
    Q8(D::Range<'a>),
    F32(D::Range<'a>),
}

#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl<D: Device> Clone for ExpertInput<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl<D: Device> Copy for ExpertInput<'_, D> {}

/// The rows of a routed block, for chunks of up to `rows` token rows.
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) struct Scratch<B = DefaultBuffer> {
    logits: B,
    pub(crate) status: B,
    /// The kept experts of every row, i32 `[rows][used]`, and their weights.
    pub(crate) ids: B,
    pub(crate) weights: B,
    /// The `[gate | up]` rows of every kept expert.
    pub(super) gate_up: B,
    pub(super) act: B,
    pub(super) act_q8: B,
    pub(super) down: B,
    /// The shared expert's output rows.
    pub(super) shared: B,
    /// The shared expert's gate of every row and the zero rows its sum starts from, for a
    /// router that gates it.
    pub(super) gated: Option<(B, B)>,
    #[cfg(feature = "native-cuda")]
    pub(super) routed_q8: B,
    #[cfg(feature = "native-cuda")]
    pub(super) act_product_q8: B,
    #[cfg(feature = "native-cuda")]
    pub(super) ids_g: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) ids_src1: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) ids_dst: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) expert_bounds: B,
    #[cfg(all(
        feature = "native-metal",
        feature = "native-ane",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(crate) ane_shared: Option<super::metal_ane::MetalAneShared>,
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl<B> Scratch<B> {
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, d: Dims, rows: usize) -> Result<Self, EngError> {
        let slots = rows * d.used;
        #[cfg(all(
            not(feature = "native-cuda"),
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        let (dst_ints, bounds_ints) = (
            slots,
            crate::kernels::metal::moe_bounds_u32_len(d.experts, slots)?,
        );
        #[cfg(feature = "native-cuda")]
        let (dst_ints, bounds_ints) = (Picks::dst_ints(d.used, rows)?, d.experts + 1);
        Ok(Self {
            logits: a.floats(rows * (d.experts + 1))?,
            gated: if d.gated_shared {
                Some((a.floats(rows)?, a.zeroed(rows * d.hidden * 4)?))
            } else {
                None
            },
            status: a.zeroed(4)?,
            ids: a.floats(slots)?,
            weights: a.floats(slots)?,
            gate_up: a.floats(slots * 2 * d.inner)?,
            act: a.floats(slots * d.inner)?,
            act_q8: a.q8(d.inner, slots)?,
            down: a.floats(slots * d.hidden)?,
            shared: a.zeroed(rows * d.hidden * 4)?,
            #[cfg(feature = "native-cuda")]
            routed_q8: a.bytes(product_q8_bytes(d.hidden, slots)?)?,
            #[cfg(feature = "native-cuda")]
            act_product_q8: a.bytes(product_q8_bytes(d.inner, slots)?)?,
            #[cfg(feature = "native-cuda")]
            ids_g: a.floats(slots)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            ids_src1: a.floats(slots)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            ids_dst: a.floats(dst_ints)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            expert_bounds: a.floats(bounds_ints)?,
            #[cfg(all(
                feature = "native-metal",
                feature = "native-ane",
                target_os = "macos",
                target_arch = "aarch64"
            ))]
            ane_shared: None,
        })
    }
}

/// The router faults of the chunks run since the last read, mapped through the status masks. Every
/// read clears the word for the next chunk, so a fault is read once. A step that resumes after one
/// is not refused for it again. The read waits for the chunk's kernels.
#[cfg(all(test, feature = "native-cuda"))]
impl Scratch {
    pub(crate) fn take_router_fault(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let mut bytes = [0_u8; 4];
        self.status.read_at(stream, 0, &mut bytes)?;
        self.status.write_at_enqueue(stream, 0, &[0_u8; 4])?;
        scratch_word_error(StepStatus(i32::from_le_bytes(bytes)))
    }
}

/// The fault a routed block's own status word carries: a mapped one, or else a bit no mask names.
/// That bit is a fault too because the read of that word clears it. An unread bit would read
/// as clean on every later chunk.
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn scratch_word_error(status: StepStatus) -> Result<(), EngError> {
    if let Some(error) = status.error() {
        return Err(error);
    }
    let unmapped = status.unknown_bits();
    if unmapped == 0 {
        return Ok(());
    }
    Err(EngError::Backend {
        operation: "route_experts",
        message: format!("the routed block's status word holds an unmapped mask {unmapped:#x}"),
    })
}

/// The block over `n` normed rows `x` into `out`, rows back to back, on device `D`. `join` is the
/// activation of every expert, `shared` the scratch of the shared expert's feed-forward (omitted
/// for [`Router::SoftmaxOnly`]).
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_on<D: Device>(
    io: &StepIo<'_, D>,
    names: &Names,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch<D::Buffer>,
    shared: Option<ffn::Scratch<'_, D>>,
    x: Rows<'_, D>,
    n: usize,
    out: &D::Buffer,
) -> Result<(), EngError> {
    let policy = grouped_policy()?;
    forward_on_with_policy(io, names, (d, join), sc, shared, x, n, out, policy)
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_on_with_policy<D: Device>(
    io: &StepIo<'_, D>,
    names: &Names,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch<D::Buffer>,
    shared: Option<ffn::Scratch<'_, D>>,
    x: Rows<'_, D>,
    n: usize,
    out: &D::Buffer,
    policy: GroupedPolicy,
) -> Result<(), EngError> {
    let (hidden, inner, used) = (d.hidden, d.inner, d.used);
    let Some(x_f32) = x.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the router needs f32 rows",
            io.family
        )));
    };
    let shape = RouteShape {
        m: n,
        hidden,
        n_expert: d.experts,
        top_k: used,
    };
    if names.rule.gates_shared() != d.gated_shared {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block's widths and its router rule disagree on the shared expert's gate",
            io.family
        )));
    }
    // Opt-in concurrent ANE shared expert: launched before the router so ANE executes in parallel
    // with Metal's router and routed experts, then joined immediately before moe_combine.
    let ane_pending = if names.rule.has_shared() {
        D::ane_shared_begin(
            io,
            sc,
            &names.shared[0],
            D::buffer_range(x_f32, 0, n * hidden * 4)?,
            n,
        )?
    } else {
        None
    };
    let status = D::buffer_range(&sc.status, 0, D::buffer_bytes(&sc.status))?;
    let can_overlap = names.rule.has_shared()
        && ane_pending.is_none()
        && n <= 16
        && !io.exact
        && shared.is_some();
    let mut shared = shared;
    let [gate, up, down] = &names.stacks;
    type SoftmaxGate<'a, D> = Option<(<D as Device>::Range<'a>, <D as Device>::Range<'a>)>;
    let run_routed = |exec_io: &StepIo<'_, D>| -> Result<SoftmaxGate<'_, D>, EngError> {
        let gated = match (&names.rule, &sc.gated) {
            (Router::Sigmoid { bias, rule }, _) => {
                D::router_sigmoid(
                    exec_io,
                    shape,
                    D::buffer_range(x_f32, 0, n * hidden * 4)?,
                    exec_io.raw(&names.router)?,
                    bias.as_deref().map(|b| exec_io.raw(b)).transpose()?,
                    *rule,
                    D::buffer_range(&sc.logits, 0, n * d.experts * 4)?,
                    D::buffer_range(&sc.ids, 0, n * used * 4)?,
                    D::buffer_range(&sc.weights, 0, n * used * 4)?,
                    status,
                )?;
                None
            }
            (Router::Softmax { shared_gate }, Some((gate, zero))) => {
                let gate = D::buffer_range(gate, 0, n * 4)?;
                D::router_softmax(
                    exec_io,
                    shape,
                    D::buffer_range(x_f32, 0, n * hidden * 4)?,
                    exec_io.raw(&names.router)?,
                    Some(exec_io.raw(shared_gate)?),
                    D::buffer_range(&sc.logits, 0, n * (d.experts + 1) * 4)?,
                    D::buffer_range(&sc.ids, 0, n * used * 4)?,
                    D::buffer_range(&sc.weights, 0, n * used * 4)?,
                    Some(gate),
                    status,
                )?;
                Some((gate, D::buffer_range(zero, 0, n * hidden * 4)?))
            }
            (Router::Softmax { .. }, None) => {
                return Err(EngError::BadRequest(format!(
                    "{}: the routed block has no rows for the shared expert's gate",
                    exec_io.family
                )));
            }
            (Router::SoftmaxOnly, _) => {
                D::router_softmax(
                    exec_io,
                    shape,
                    D::buffer_range(x_f32, 0, n * hidden * 4)?,
                    exec_io.raw(&names.router)?,
                    None,
                    D::buffer_range(&sc.logits, 0, n * (d.experts + 1) * 4)?,
                    D::buffer_range(&sc.ids, 0, n * used * 4)?,
                    D::buffer_range(&sc.weights, 0, n * used * 4)?,
                    None,
                    status,
                )?;
                None
            }
        };
        let gu_row = used * 2 * inner * 4;
        let stride = 2 * inner;
        let decision = policy.decide(&MoeDispatchQuery {
            exact: exec_io.exact,
            m: n,
            hidden,
            inner,
            n_experts: d.experts,
            used,
            fused_swiglu_join: matches!(join, ffn::Join::Swiglu),
            gate: D::moe_stack_profile(exec_io, gate),
            up: D::moe_stack_profile(exec_io, up),
            down: D::moe_stack_profile(exec_io, down),
            spread: RoutingSpread::ExpectedUniform,
            residency: ExpertResidency::Resident,
            workspace_preallocated: true,
        });
        let gate_up = decision.gate_up;
        let down_grouped = decision.down;
        tracing::trace!(
            operation = "moe_grouped_dispatch",
            resource = "moe_ffn",
            mode = if gate_up && down_grouped {
                "grouped"
            } else if gate_up || down_grouped {
                "mixed"
            } else {
                "loop"
            },
            reason = decision.reason.as_str(),
            rows = n,
            "resolved MoE chunk dispatch"
        );
        let ids = if gate_up || down_grouped {
            Some(D::moe_grouped_picks(exec_io, d, sc, n)?)
        } else {
            None
        };
        let expert_f32 = exec_io.exact || D::EXPERT_READS_F32;
        let fused_swiglu = !gate_up
            && !exec_io.exact
            && matches!(join, ffn::Join::Swiglu)
            && (expert_f32
                || (n <= EXACT_BATCH_ROWS
                    && !down_grouped
                    && n * used <= 64
                    && inner >= 32
                    && inner.is_multiple_of(32)))
            && D::moe_fused_swiglu_serves(exec_io, gate, up);
        if fused_swiglu {
            let act_row = used * inner * 4;
            let x_stride = q8(hidden, 1);
            for t in 0..n {
                let slot_ids = D::buffer_range(&sc.ids, t * used * 4, used * 4)?;
                let x_row = if expert_f32 {
                    D::buffer_range(x_f32, t * hidden * 4, hidden * 4)?
                } else {
                    D::buffer_range(x.q8, t * x_stride, x_stride)?
                };
                let act_out = D::buffer_range(&sc.act, t * act_row, act_row)?;
                D::matvec_expert_swiglu(
                    exec_io,
                    exec_io.native(gate)?,
                    exec_io.native(up)?,
                    x_row,
                    slot_ids,
                    act_out,
                    ExpertStep {
                        x_per_slot: false,
                        y_slot_stride: inner,
                        rows: inner,
                        k: hidden,
                        n_expert: d.experts,
                        n_used: used,
                    },
                )?;
            }
            if !expert_f32 && !down_grouped {
                D::quantize_rows(
                    exec_io,
                    D::buffer_range(&sc.act, 0, n * act_row)?,
                    D::buffer_range(&sc.act_q8, 0, q8(inner, n * used))?,
                    inner,
                    n * used,
                )?;
            }
        } else {
            if let Some(ids) = ids.as_ref().filter(|_| gate_up) {
                D::moe_grouped_gate_up(
                    exec_io,
                    [gate.as_str(), up.as_str()],
                    d,
                    ids,
                    D::buffer_range(x_f32, 0, n * hidden * 4)?,
                    sc,
                    n,
                )?;
            } else {
                let gu_span = ((used - 1) * stride + inner) * 4;
                let x_stride = q8(hidden, 1);
                for t in 0..n {
                    let slot_ids = D::buffer_range(&sc.ids, t * used * 4, used * 4)?;
                    let row = if expert_f32 {
                        ExpertInput::F32(D::buffer_range(x_f32, t * hidden * 4, hidden * 4)?)
                    } else {
                        ExpertInput::Q8(D::buffer_range(x.q8, t * x_stride, x_stride)?)
                    };
                    for (name, offset) in [(gate, 0), (up, inner * 4)] {
                        let y = D::buffer_range(&sc.gate_up, t * gu_row + offset, gu_span)?;
                        D::matvec_expert(
                            exec_io,
                            exec_io.native(name)?,
                            row,
                            slot_ids,
                            y,
                            ExpertStep {
                                x_per_slot: false,
                                y_slot_stride: stride,
                                rows: inner,
                                k: hidden,
                                n_expert: d.experts,
                                n_used: used,
                            },
                        )?;
                    }
                }
            }
            let gu = D::buffer_range(&sc.gate_up, 0, n * gu_row)?;
            let scratch = ffn::Scratch {
                gate: Out {
                    dst: gu,
                    ld: stride,
                    col_off: 0,
                },
                up: Out {
                    dst: gu,
                    ld: stride,
                    col_off: inner,
                },
                // A swiglu writes its f32 rows first; the grouped down product, the exact route and
                // f32-input backends read them too.
                act: if down_grouped || expert_f32 || matches!(join, ffn::Join::Swiglu) {
                    Rows::both(&sc.act_q8, &sc.act)
                } else {
                    Rows::q8(&sc.act_q8)
                },
            };
            // Only the per-token q8_1 route needs quantized expert activations.
            ffn::joined(
                exec_io,
                join,
                (n * used, inner),
                scratch,
                !down_grouped && !expert_f32,
            )?;
        }
        let e_stride = q8(inner, 1);
        if let Some(ids) = ids.as_ref().filter(|_| down_grouped) {
            D::moe_grouped_down(exec_io, down, d, ids, sc, n)?;
        } else {
            for t in 0..n {
                let input = if expert_f32 {
                    ExpertInput::F32(D::buffer_range(
                        &sc.act,
                        t * used * inner * 4,
                        used * inner * 4,
                    )?)
                } else {
                    ExpertInput::Q8(D::buffer_range(
                        &sc.act_q8,
                        t * used * e_stride,
                        used * e_stride,
                    )?)
                };
                D::matvec_expert(
                    exec_io,
                    exec_io.native(down)?,
                    input,
                    D::buffer_range(&sc.ids, t * used * 4, used * 4)?,
                    D::buffer_range(&sc.down, t * used * hidden * 4, used * hidden * 4)?,
                    ExpertStep {
                        x_per_slot: true,
                        y_slot_stride: hidden,
                        rows: hidden,
                        k: inner,
                        n_expert: d.experts,
                        n_used: used,
                    },
                )?;
            }
        }
        Ok(gated)
    };
    let gated = if can_overlap {
        let shared_sc = shared.take().expect("checked");
        let [shared_gate, shared_up, shared_down] = &names.shared;
        let shared_weights = ffn::Weights::named(io, shared_gate, shared_up, shared_down)?;
        D::fork_join(
            io,
            |aux_io| ffn::gated(aux_io, shared_weights, join, x, n, shared_sc, &sc.shared),
            run_routed,
        )?
    } else {
        if names.rule.has_shared() && ane_pending.is_none() {
            let Some(shared_sc) = shared.take() else {
                return Err(EngError::BadRequest(format!(
                    "{}: the routed block requires shared expert scratch",
                    io.family
                )));
            };
            let [shared_gate, shared_up, shared_down] = &names.shared;
            ffn::gated(
                io,
                ffn::Weights::named(io, shared_gate, shared_up, shared_down)?,
                join,
                x,
                n,
                shared_sc,
                &sc.shared,
            )?;
        }
        run_routed(io)?
    };
    let shared_rows = D::buffer_range(&sc.shared, 0, n * hidden * 4)?;
    if let Some(pending) = ane_pending {
        D::ane_shared_finish(io, sc, pending, shared_rows)?;
    }
    D::moe_combine(
        io,
        CombineDims {
            m: n,
            n: hidden,
            top_k: used,
            ld_down: hidden,
        },
        // A gated shared expert is a term of the sum; an ungated one is what the sum starts from.
        match gated {
            Some((_, zero)) => zero,
            None => shared_rows,
        },
        D::buffer_range(&sc.down, 0, n * used * hidden * 4)?,
        D::buffer_range(&sc.weights, 0, n * used * 4)?,
        gated.map(|(gate, _)| (gate, shared_rows)),
        D::buffer_range(out, 0, n * hidden * 4)?,
    )
}

/// Scratch rows for an optional 2-matrix ReLU² shared expert (`up -> relu² -> down`).
#[cfg(feature = "native-cuda")]
#[allow(
    dead_code,
    reason = "shared ungated ReLU² MoE entry staged for Walk/LoopStep wiring"
)]
pub(crate) struct UngatedShared<'a> {
    pub(crate) up_out: &'a crate::kernels::cuda::DeviceBuffer,
    pub(crate) act_f32: &'a crate::kernels::cuda::DeviceBuffer,
    pub(crate) act_q8: &'a crate::kernels::cuda::DeviceBuffer,
    pub(crate) inner: usize,
}

/// Runs a non-gated 2-matrix ReLU² MoE block on CUDA (`up -> relu² -> down`). It reuses the shared
/// `router_sigmoid`, `matvec_expert_q`, `relu_squared`, `quantize_q8_1`, and `moe_combine` kernels.
/// This adds zero new CUDA kernels and works across `IQ4_NL`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`, etc.
///
/// The `matvec_expert_q` path keeps Q8_1 activations with F32 scales and dot products, so ReLU²
/// intermediates stay free of F16 overflow. For a grouped Tensor Core `gemm_q_mmid` path wired for
/// `n > GROUPED_FROM`, wrap the activation with `resident::row_scale::row_pow2`.
#[cfg(feature = "native-cuda")]
#[allow(
    dead_code,
    clippy::too_many_arguments,
    reason = "shared ungated ReLU² MoE entry staged for Walk/LoopStep wiring"
)]
pub(crate) fn forward_ungated_relu2_cuda(
    io: &StepIo<'_, super::rows::Cuda>,
    router: &str,
    bias: Option<&str>,
    rule: SigmoidRule,
    stacks: &[String; 2],
    shared: Option<(&[String; 2], UngatedShared<'_>)>,
    d: Dims,
    sc: &Scratch,
    x: Rows<'_, super::rows::Cuda>,
    n: usize,
    out: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;
    use crate::kernels::cuda::resident::expert_activation::ReluSquaredCall;

    if n == 0 || d.used == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: ungated MoE requires positive rows and used experts",
            io.family
        )));
    }
    let (hidden, inner, used) = (d.hidden, d.inner, d.used);
    let x_f32 = x.f32.ok_or_else(|| {
        EngError::BadRequest(format!("{}: ungated MoE router needs f32 rows", io.family))
    })?;
    let shape = RouteShape {
        m: n,
        hidden,
        n_expert: d.experts,
        top_k: used,
    };
    let status = CudaDev::buffer_range(&sc.status, 0, CudaDev::buffer_bytes(&sc.status))?;
    CudaDev::router_sigmoid(
        io,
        shape,
        CudaDev::buffer_range(x_f32, 0, n * hidden * 4)?,
        io.raw(router)?,
        bias.map(|b| io.raw(b)).transpose()?,
        rule,
        CudaDev::buffer_range(&sc.logits, 0, n * d.experts * 4)?,
        CudaDev::buffer_range(&sc.ids, 0, n * used * 4)?,
        CudaDev::buffer_range(&sc.weights, 0, n * used * 4)?,
        status,
    )?;

    // Optional 2-matrix ReLU² shared expert: up -> relu² -> down into sc.shared.
    let base_term = if let Some(([sh_up, sh_down], sh)) = shared {
        let up_w = io.native(sh_up)?;
        let down_w = io.native(sh_down)?;
        io.project_into(up_w, x, n, Out::packed(sh.up_out, n, sh.inner)?)?;
        let sh_vals = n * sh.inner;
        io.ctx.relu_squared(
            io.stream,
            ReluSquaredCall {
                out: CudaDev::buffer_range(sh.act_f32, 0, sh_vals * 4)?,
                x: CudaDev::buffer_range(sh.up_out, 0, sh_vals * 4)?,
                values: sh_vals,
            },
        )?;
        let sh_act = Rows::both(sh.act_q8, sh.act_f32);
        if io.reads_q8(down_w, sh_act, n) {
            CudaDev::quantize_q8_1_rows(
                io,
                CudaDev::buffer_range(sh.act_f32, 0, sh_vals * 4)?,
                sh.act_q8,
                sh.inner,
                n,
            )?;
        }
        io.project(down_w, sh_act, &sc.shared, n)?;
        CudaDev::buffer_range(&sc.shared, 0, n * hidden * 4)?
    } else {
        let Some((_, zero)) = &sc.gated else {
            return Err(EngError::BadRequest(format!(
                "{}: ungated MoE without shared expert needs a zero base buffer",
                io.family
            )));
        };
        CudaDev::buffer_range(zero, 0, n * hidden * 4)?
    };

    // Routed experts: grouped Tensor Core GEMM (gemm_q_mmid / gemm_dq_mmid) when n > 1 and the
    // shared cost policy approves it; exact/decode keeps the per-token matvec_expert loop.
    // ReLU² stays in F32 and quantizes directly to Q8_1 (F32 scale) so gemm_q_mmid avoids F16 overflow.
    let [up, down] = stacks;
    let up_w = io.native(up)?;
    let down_w = io.native(down)?;
    let expert_f32 = io.exact || CudaDev::EXPERT_READS_F32;
    let slots = n * used;
    let grouped_ok = n > 1 && !expert_f32 && d.experts >= used;
    let (up_grouped, down_grouped) = if grouped_ok {
        let decision = grouped_policy()?.decide(&MoeDispatchQuery {
            exact: io.exact,
            m: n,
            hidden,
            inner,
            n_experts: d.experts,
            used,
            fused_swiglu_join: false,
            gate: cuda_stack_profile(io.ctx, up_w),
            up: cuda_stack_profile(io.ctx, up_w),
            down: cuda_stack_profile(io.ctx, down_w),
            spread: RoutingSpread::ExpectedUniform,
            residency: ExpertResidency::Resident,
            workspace_preallocated: true,
        });
        (decision.gate_up, decision.down)
    } else {
        (false, false)
    };
    let ids = if up_grouped || down_grouped {
        Some(
            super::experts::Picks {
                experts: d.experts,
                used,
                ids: &sc.ids,
                ids_g: &sc.ids_g,
                ids_src1: &sc.ids_src1,
                ids_dst: &sc.ids_dst,
                expert_bounds: &sc.expert_bounds,
            }
            .ids_with_weights(io, n, Some(&sc.weights))?,
        )
    } else {
        None
    };

    if let Some(ids) = ids.as_ref().filter(|_| up_grouped) {
        let x_routed = super::experts::token_rows(
            ids,
            x_f32.range(0, n * hidden * 4)?,
            hidden,
            sc.routed_q8.range(0, product_q8_bytes(hidden, slots)?)?,
        );
        let dst = sc.gate_up.range(0, slots * inner * 4)?;
        crate::kernels::cuda::prefill::grouped::routed_gemm(
            io.ctx, io.stream, up_w, ids, &x_routed, inner, dst,
        )?;
        if let Some(ids_g) = ids.inactive_ids_g() {
            io.ctx.gemm_q_zero_inactive(
                io.stream,
                crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall {
                    total_cols: slots,
                    rows: inner,
                    ld: inner,
                    ids_g,
                    dst,
                },
            )?;
        }
    } else {
        let x_stride = q8(hidden, 1);
        let up_row_bytes = used * inner * 4;
        for t in 0..n {
            let slot_ids = CudaDev::buffer_range(&sc.ids, t * used * 4, used * 4)?;
            let row = if expert_f32 {
                ExpertInput::F32(CudaDev::buffer_range(x_f32, t * hidden * 4, hidden * 4)?)
            } else {
                ExpertInput::Q8(CudaDev::buffer_range(x.q8, t * x_stride, x_stride)?)
            };
            let y = CudaDev::buffer_range(&sc.gate_up, t * up_row_bytes, up_row_bytes)?;
            CudaDev::matvec_expert(
                io,
                up_w,
                row,
                slot_ids,
                y,
                ExpertStep {
                    x_per_slot: false,
                    y_slot_stride: inner,
                    rows: inner,
                    k: hidden,
                    n_expert: d.experts,
                    n_used: used,
                },
            )?;
        }
    }

    let total_act = slots * inner;
    io.ctx.relu_squared(
        io.stream,
        ReluSquaredCall {
            out: CudaDev::buffer_range(&sc.act, 0, total_act * 4)?,
            x: CudaDev::buffer_range(&sc.gate_up, 0, total_act * 4)?,
            values: total_act,
        },
    )?;

    if let Some(ids) = ids.as_ref().filter(|_| down_grouped) {
        let act_routed = super::experts::slot_rows(
            ids,
            sc.act.range(0, total_act * 4)?,
            inner,
            sc.act_product_q8
                .range(0, product_q8_bytes(inner, slots)?)?,
        );
        let dst = sc.down.range(0, slots * hidden * 4)?;
        crate::kernels::cuda::prefill::grouped::routed_gemm(
            io.ctx,
            io.stream,
            down_w,
            ids,
            &act_routed,
            hidden,
            dst,
        )?;
        if let Some(ids_g) = ids.inactive_ids_g() {
            io.ctx.gemm_q_zero_inactive(
                io.stream,
                crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall {
                    total_cols: slots,
                    rows: hidden,
                    ld: hidden,
                    ids_g,
                    dst,
                },
            )?;
        }
    } else {
        if !expert_f32 {
            CudaDev::quantize_rows(
                io,
                CudaDev::buffer_range(&sc.act, 0, total_act * 4)?,
                CudaDev::buffer_range(&sc.act_q8, 0, q8(inner, slots))?,
                inner,
                slots,
            )?;
        }
        let e_stride = q8(inner, 1);
        for t in 0..n {
            let input = if expert_f32 {
                ExpertInput::F32(CudaDev::buffer_range(
                    &sc.act,
                    t * used * inner * 4,
                    used * inner * 4,
                )?)
            } else {
                ExpertInput::Q8(CudaDev::buffer_range(
                    &sc.act_q8,
                    t * used * e_stride,
                    used * e_stride,
                )?)
            };
            CudaDev::matvec_expert(
                io,
                down_w,
                input,
                CudaDev::buffer_range(&sc.ids, t * used * 4, used * 4)?,
                CudaDev::buffer_range(&sc.down, t * used * hidden * 4, used * hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert: d.experts,
                    n_used: used,
                },
            )?;
        }
    }

    CudaDev::moe_combine(
        io,
        CombineDims {
            m: n,
            n: hidden,
            top_k: used,
            ld_down: hidden,
        },
        base_term,
        CudaDev::buffer_range(&sc.down, 0, n * used * hidden * 4)?,
        CudaDev::buffer_range(&sc.weights, 0, n * used * 4)?,
        None,
        CudaDev::buffer_range(out, 0, n * hidden * 4)?,
    )
}

/// Runs only the CUDA router stage of a routed block into `sc.ids` and `sc.weights`, returning
/// `(shared_gate, zero_base)` for [`Router::Softmax`] or `None` otherwise.
#[cfg(feature = "native-cuda")]
pub(super) fn run_router_cuda<'a>(
    io: &StepIo<'a>,
    names: &Names,
    d: Dims,
    sc: &'a Scratch,
    x_f32: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<Option<(DeviceRange<'a>, DeviceRange<'a>)>, EngError> {
    use super::rows::Cuda as CudaDev;
    let shape = RouteShape {
        m: n,
        hidden: d.hidden,
        n_expert: d.experts,
        top_k: d.used,
    };
    if names.rule.gates_shared() != d.gated_shared {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block's widths and its router rule disagree on the shared expert's gate",
            io.family
        )));
    }
    let status = sc.status.range(0, sc.status.bytes())?;
    let x_range = x_f32.range(0, n * d.hidden * 4)?;
    let ids_range = sc.ids.range(0, n * d.used * 4)?;
    let weights_range = sc.weights.range(0, n * d.used * 4)?;
    match (&names.rule, &sc.gated) {
        (Router::Sigmoid { bias, rule }, _) => {
            CudaDev::router_sigmoid(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                bias.as_deref().map(|b| io.raw(b)).transpose()?,
                *rule,
                sc.logits.range(0, n * d.experts * 4)?,
                ids_range,
                weights_range,
                status,
            )?;
            Ok(None)
        }
        (Router::Softmax { shared_gate }, Some((gate, zero))) => {
            let gate = gate.range(0, n * 4)?;
            CudaDev::router_softmax(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                Some(io.raw(shared_gate)?),
                sc.logits.range(0, n * (d.experts + 1) * 4)?,
                ids_range,
                weights_range,
                Some(gate),
                status,
            )?;
            Ok(Some((gate, zero.range(0, n * d.hidden * 4)?)))
        }
        (Router::Softmax { .. }, None) => Err(EngError::BadRequest(format!(
            "{}: the routed block has no rows for the shared expert's gate",
            io.family
        ))),
        (Router::SoftmaxOnly, _) => {
            CudaDev::router_softmax(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                None,
                sc.logits.range(0, n * (d.experts + 1) * 4)?,
                ids_range,
                weights_range,
                None,
                status,
            )?;
            Ok(None)
        }
    }
}

/// Runs only the shared expert stage of a routed block into `&sc.shared`.
#[cfg(feature = "native-cuda")]
pub(super) fn run_shared_cuda(
    io: &StepIo<'_>,
    names: &Names,
    join: ffn::Join,
    sc: &Scratch,
    shared: Option<ffn::Scratch<'_>>,
    x: Rows<'_>,
    n: usize,
) -> Result<(), EngError> {
    if !names.rule.has_shared() {
        return Ok(());
    }
    let Some(shared) = shared else {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block requires shared expert scratch",
            io.family
        )));
    };
    let [shared_gate, shared_up, shared_down] = &names.shared;
    ffn::gated(
        io,
        ffn::Weights::named(io, shared_gate, shared_up, shared_down)?,
        join,
        x,
        n,
        shared,
        &sc.shared,
    )
}

/// Whether `gate` and `up` native stacks support the fused SwiGLU expert matvec (`InHouse` or `Window`).
#[cfg(feature = "native-cuda")]
pub(super) fn fused_moe_swiglu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_CUDA_FUSED_MOE_SWIGLU"))
}

#[cfg(feature = "native-cuda")]
fn fused_swiglu_weights_match(
    gate: &crate::kernels::cuda::NativeWeight,
    up: &crate::kernels::cuda::NativeWeight,
) -> bool {
    gate.quant() == up.quant()
        && gate.k() == up.k()
        && gate.n_rows() == up.n_rows()
        && gate.active_bytes() == up.active_bytes()
        && gate.experts().is_some()
        && gate.experts() == up.experts()
}

#[cfg(feature = "native-cuda")]
pub(super) fn fused_swiglu_serves_weights(
    gate: &crate::kernels::cuda::NativeWeight,
    up: &crate::kernels::cuda::NativeWeight,
) -> bool {
    fused_moe_swiglu_enabled() && fused_swiglu_weights_match(gate, up)
}

/// Runs the routed gate/up/activation/down expert projections into `sc.down` without calling
/// `moe_combine`. Shared by [`run_stacks_cuda_with_policy`] (full-resident and Mailbox)
/// and [`super::expert_store::CompactedExpertStore`]. This lets small-`n` / partial-grouped
/// cold-staged passes mask cold misses with zero weight, overwrite missed slots in `sc.down`,
/// and run `moe_combine` once in exact original pick order.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_down_cuda_with_policy(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: Option<&crate::kernels::cuda::DeviceBuffer>,
    x: Rows<'_>,
    n: usize,
    policy: GroupedPolicy,
    spread: RoutingSpread,
) -> Result<(), EngError> {
    let [gate, up, down] = stacks;
    let decision = policy.decide(&MoeDispatchQuery {
        exact: io.exact,
        m: n,
        hidden: d.hidden,
        inner: d.inner,
        n_experts: n_expert,
        used: d.used,
        fused_swiglu_join: matches!(join, ffn::Join::Swiglu),
        gate: cuda_stack_profile(io.ctx, gate),
        up: cuda_stack_profile(io.ctx, up),
        down: cuda_stack_profile(io.ctx, down),
        spread,
        residency: ExpertResidency::Resident,
        workspace_preallocated: true,
    });
    run_stacks_down_cuda_with_decision(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        weights_buf,
        x,
        n,
        decision,
    )
}

/// One resolved dispatch as the window-parity device tests read it: the row count, the kernels
/// the pass took and the policy's reason.
#[cfg(all(test, feature = "native-cuda"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DispatchNote {
    pub(crate) rows: usize,
    pub(crate) gate_up_grouped: bool,
    pub(crate) down_grouped: bool,
    pub(crate) reason: MoeDispatchReason,
}

#[cfg(all(test, feature = "native-cuda"))]
thread_local! {
    static DISPATCH_NOTES: std::cell::RefCell<Vec<DispatchNote>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Takes the dispatch decisions this thread recorded since the last take, in call order.
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn take_dispatch_notes() -> Vec<DispatchNote> {
    DISPATCH_NOTES.with_borrow_mut(std::mem::take)
}

#[cfg(all(test, feature = "native-cuda"))]
fn note_dispatch(rows: usize, gate_up: bool, down: bool, reason: MoeDispatchReason) {
    DISPATCH_NOTES.with_borrow_mut(|notes| {
        notes.push(DispatchNote {
            rows,
            gate_up_grouped: gate_up,
            down_grouped: down,
            reason,
        })
    });
}

/// Runs routed gate/up/activation/down projections using a pre-resolved [`MoeDispatchDecision`].
/// With `weights_buf` set to `Some`, the routine excludes zero-weight dummy/duplicate slots from
/// grouped expert-bounds dispatch. It also zeroes their corresponding `sc.gate_up` / `sc.down` rows
/// so downstream `ffn::joined` / `moe_combine` never multiplies `0.0` by stale `NaN`/`Inf`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_down_cuda_with_decision(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: Option<&crate::kernels::cuda::DeviceBuffer>,
    x: Rows<'_>,
    n: usize,
    decision: MoeDispatchDecision,
) -> Result<(), EngError> {
    run_stacks_down_cuda_with_decision_out_slots(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        weights_buf,
        x,
        n,
        decision,
        None,
    )
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_down_cuda_with_decision_out_slots(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: Option<&crate::kernels::cuda::DeviceBuffer>,
    x: Rows<'_>,
    n: usize,
    decision: MoeDispatchDecision,
    out_slots: Option<(&crate::kernels::cuda::DeviceBuffer, usize)>,
) -> Result<(), EngError> {
    run_stacks_down_cuda_with_decision_mode(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        weights_buf,
        x,
        n,
        decision,
        true,
        out_slots,
    )
}

#[cfg(feature = "native-cuda")]
fn validate_out_slots(
    io: &StepIo<'_>,
    used: usize,
    gate_up: bool,
    down_grouped: bool,
    decision: MoeDispatchDecision,
    out_slots: Option<(&crate::kernels::cuda::DeviceBuffer, usize)>,
) -> Result<(), EngError> {
    if let Some((_, total)) = out_slots {
        if total != used {
            return Err(EngError::BadRequest(format!(
                "{}: out_slots total {total} != used {used}",
                io.family
            )));
        }
        if gate_up || down_grouped || (!io.exact && (decision.gate_up || decision.down)) {
            return Err(EngError::BadRequest(format!(
                "{}: out_slots is unsupported when grouped MoE dispatch is selected",
                io.family
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn slot_scatter_range<'a>(
    out_slots: Option<(&'a crate::kernels::cuda::DeviceBuffer, usize)>,
    t: usize,
    used: usize,
) -> Result<Option<DeviceRange<'a>>, EngError> {
    out_slots
        .map(|(buf, _)| buf.range(t * used * 4, used * 4))
        .transpose()
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct StackRun<'a> {
    n_expert: usize,
    d: Dims,
    sc: &'a Scratch,
    ids_buf: &'a crate::kernels::cuda::DeviceBuffer,
    n: usize,
    out_slots: Option<(&'a crate::kernels::cuda::DeviceBuffer, usize)>,
}

#[cfg(feature = "native-cuda")]
fn run_stacks_fused_swiglu(
    io: &StepIo<'_>,
    run: StackRun<'_>,
    gate: &NativeWeight,
    up: &NativeWeight,
    x_q8: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;

    let (hidden, inner, used) = (run.d.hidden, run.d.inner, run.d.used);
    let (n, n_expert, sc, ids_buf) = (run.n, run.n_expert, run.sc, run.ids_buf);
    let act_row = used * inner * 4;
    let x_stride = q8(hidden, 1);
    let y_slots_total = run.out_slots.map_or(0, |(_, total)| total);
    for t in 0..n {
        let slot_ids = ids_buf.range(t * used * 4, used * 4)?;
        let x_row = x_q8.range(t * x_stride, x_stride)?;
        let act_out = sc.act.range(t * act_row, act_row)?;
        CudaDev::matvec_expert_swiglu_routed(
            io,
            gate,
            up,
            x_row,
            slot_ids,
            act_out,
            ExpertStep {
                x_per_slot: false,
                y_slot_stride: inner,
                rows: inner,
                k: hidden,
                n_expert,
                n_used: used,
            },
            slot_scatter_range(run.out_slots, t, used)?,
            y_slots_total,
        )?;
    }
    CudaDev::quantize_rows(
        io,
        sc.act.range(0, n * act_row)?,
        sc.act_q8.range(0, q8(inner, n * used))?,
        inner,
        n * used,
    )
}

#[cfg(feature = "native-cuda")]
fn run_stacks_gate_up_grouped<'q>(
    io: &StepIo<'_>,
    run: StackRun<'_>,
    gate: &NativeWeight,
    up: &NativeWeight,
    ids: &'q crate::kernels::cuda::prefill::gemm_q::GemmQIds<'q>,
    x_f32: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    use super::experts;
    use crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall;
    use crate::kernels::cuda::prefill::grouped::routed_gemm;

    let (hidden, inner, used) = (run.d.hidden, run.d.inner, run.d.used);
    let (n, sc) = (run.n, run.sc);
    let gu_row = used * 2 * inner * 4;
    let stride = 2 * inner;
    let slots = n * used;
    let q8_bytes = product_q8_bytes(hidden, slots)?;
    let x_routed = experts::token_rows(
        ids,
        x_f32.range(0, n * hidden * 4)?,
        hidden,
        sc.routed_q8.range(0, q8_bytes)?,
    );
    let gu_bytes = n * gu_row;
    routed_gemm(
        io.ctx,
        io.stream,
        gate,
        ids,
        &x_routed,
        stride,
        sc.gate_up.range(0, gu_bytes)?,
    )?;
    routed_gemm(
        io.ctx,
        io.stream,
        up,
        ids,
        &x_routed,
        stride,
        sc.gate_up.range(inner * 4, gu_bytes - inner * 4)?,
    )?;
    if let Some(ids_g) = ids.inactive_ids_g() {
        io.ctx.gemm_q_zero_inactive(
            io.stream,
            GemmQZeroInactiveCall {
                total_cols: slots,
                rows: stride,
                ld: stride,
                ids_g,
                dst: sc.gate_up.range(0, gu_bytes)?,
            },
        )?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn run_stacks_gate_up_loop(
    io: &StepIo<'_>,
    run: StackRun<'_>,
    gate: &NativeWeight,
    up: &NativeWeight,
    x_q8: &crate::kernels::cuda::DeviceBuffer,
    x_f32: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;

    let (hidden, inner, used) = (run.d.hidden, run.d.inner, run.d.used);
    let (n, n_expert, sc, ids_buf) = (run.n, run.n_expert, run.sc, run.ids_buf);
    let expert_f32 = io.exact;
    let gu_row = used * 2 * inner * 4;
    let stride = 2 * inner;
    let gu_span = ((used - 1) * stride + inner) * 4;
    let x_stride = q8(hidden, 1);
    let y_slots_total = run.out_slots.map_or(0, |(_, total)| total);
    for t in 0..n {
        let slot_ids = ids_buf.range(t * used * 4, used * 4)?;
        let row = if expert_f32 {
            ExpertInput::F32(x_f32.range(t * hidden * 4, hidden * 4)?)
        } else {
            ExpertInput::Q8(x_q8.range(t * x_stride, x_stride)?)
        };
        for (w, offset) in [(gate, 0), (up, inner * 4)] {
            let y = sc.gate_up.range(t * gu_row + offset, gu_span)?;
            CudaDev::matvec_expert_routed(
                io,
                w,
                row,
                slot_ids,
                y,
                ExpertStep {
                    x_per_slot: false,
                    y_slot_stride: stride,
                    rows: inner,
                    k: hidden,
                    n_expert,
                    n_used: used,
                },
                slot_scatter_range(run.out_slots, t, used)?,
                y_slots_total,
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn run_stacks_down_grouped<'q>(
    io: &StepIo<'_>,
    run: StackRun<'_>,
    down: &NativeWeight,
    ids: &'q crate::kernels::cuda::prefill::gemm_q::GemmQIds<'q>,
) -> Result<(), EngError> {
    use super::experts;
    use crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall;
    use crate::kernels::cuda::prefill::grouped::routed_gemm;

    let (hidden, inner, used) = (run.d.hidden, run.d.inner, run.d.used);
    let (n, sc) = (run.n, run.sc);
    let slots = n * used;
    let q8_bytes = product_q8_bytes(inner, slots)?;
    let x_routed = experts::slot_rows(
        ids,
        sc.act.range(0, slots * inner * 4)?,
        inner,
        sc.act_product_q8.range(0, q8_bytes)?,
    );
    let down_dst = sc.down.range(0, slots * hidden * 4)?;
    routed_gemm(io.ctx, io.stream, down, ids, &x_routed, hidden, down_dst)?;
    if let Some(ids_g) = ids.inactive_ids_g() {
        io.ctx.gemm_q_zero_inactive(
            io.stream,
            GemmQZeroInactiveCall {
                total_cols: slots,
                rows: hidden,
                ld: hidden,
                ids_g,
                dst: down_dst,
            },
        )?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn run_stacks_down_loop(
    io: &StepIo<'_>,
    run: StackRun<'_>,
    down: &NativeWeight,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;

    let (hidden, inner, used) = (run.d.hidden, run.d.inner, run.d.used);
    let (n, n_expert, sc, ids_buf) = (run.n, run.n_expert, run.sc, run.ids_buf);
    let expert_f32 = io.exact;
    let e_stride = q8(inner, 1);
    let y_slots_total = run.out_slots.map_or(0, |(_, total)| total);
    for t in 0..n {
        let input = if expert_f32 {
            ExpertInput::F32(sc.act.range(t * used * inner * 4, used * inner * 4)?)
        } else {
            ExpertInput::Q8(sc.act_q8.range(t * used * e_stride, used * e_stride)?)
        };
        CudaDev::matvec_expert_routed(
            io,
            down,
            input,
            ids_buf.range(t * used * 4, used * 4)?,
            sc.down.range(t * used * hidden * 4, used * hidden * 4)?,
            ExpertStep {
                x_per_slot: true,
                y_slot_stride: hidden,
                rows: hidden,
                k: inner,
                n_expert,
                n_used: used,
            },
            slot_scatter_range(run.out_slots, t, used)?,
            y_slots_total,
        )?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn run_stacks_down_cuda_with_decision_mode(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: Option<&crate::kernels::cuda::DeviceBuffer>,
    x: Rows<'_>,
    n: usize,
    decision: MoeDispatchDecision,
    allow_fused_swiglu: bool,
    out_slots: Option<(&crate::kernels::cuda::DeviceBuffer, usize)>,
) -> Result<(), EngError> {
    let (_, inner, used) = (d.hidden, d.inner, d.used);
    let Some(x_f32) = x.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the router needs f32 rows",
            io.family
        )));
    };
    let [gate, up, down] = stacks;
    let gu_row = used * 2 * inner * 4;
    let stride = 2 * inner;
    let grouped_shape_ok = !io.exact && n_expert >= used;
    let gate_up = grouped_shape_ok && decision.gate_up;
    let down_grouped = grouped_shape_ok && decision.down;
    validate_out_slots(io, used, gate_up, down_grouped, decision, out_slots)?;
    #[cfg(test)]
    note_dispatch(n, gate_up, down_grouped, decision.reason);
    tracing::trace!(
        operation = "moe_grouped_dispatch",
        resource = "moe_ffn",
        mode = if gate_up && down_grouped {
            "grouped"
        } else if gate_up || down_grouped {
            "mixed"
        } else {
            "loop"
        },
        reason = decision.reason.as_str(),
        rows = n,
        "resolved CUDA stack MoE dispatch"
    );
    let ids = if gate_up || down_grouped {
        Some(
            Picks {
                experts: n_expert,
                used,
                ids: ids_buf,
                ids_g: &sc.ids_g,
                ids_src1: &sc.ids_src1,
                ids_dst: &sc.ids_dst,
                expert_bounds: &sc.expert_bounds,
            }
            .ids_with_weights(io, n, weights_buf)?,
        )
    } else {
        None
    };
    let run = StackRun {
        n_expert,
        d,
        sc,
        ids_buf,
        n,
        out_slots,
    };
    let expert_f32 = io.exact;
    let fused_swiglu = allow_fused_swiglu
        && !gate_up
        && !io.exact
        && matches!(join, ffn::Join::Swiglu)
        && n <= EXACT_BATCH_ROWS
        && !down_grouped
        && n * used <= 64
        && inner >= 32
        && inner.is_multiple_of(32)
        && fused_swiglu_serves_weights(gate, up);
    if fused_swiglu {
        run_stacks_fused_swiglu(io, run, gate, up, x.q8)?;
    } else {
        if let Some(ids) = ids.as_ref().filter(|_| gate_up) {
            run_stacks_gate_up_grouped(io, run, gate, up, ids, x_f32)?;
        } else {
            run_stacks_gate_up_loop(io, run, gate, up, x.q8, x_f32)?;
        }
        let gu = sc.gate_up.range(0, n * gu_row)?;
        let scratch = ffn::Scratch {
            gate: Out {
                dst: gu,
                ld: stride,
                col_off: 0,
            },
            up: Out {
                dst: gu,
                ld: stride,
                col_off: inner,
            },
            act: if down_grouped || expert_f32 || matches!(join, ffn::Join::Swiglu) {
                Rows::both(&sc.act_q8, &sc.act)
            } else {
                Rows::q8(&sc.act_q8)
            },
        };
        ffn::joined(
            io,
            join,
            (n * used, inner),
            scratch,
            !down_grouped && !expert_f32,
        )?;
    }
    if let Some(ids) = ids.as_ref().filter(|_| down_grouped) {
        run_stacks_down_grouped(io, run, down, ids)?;
    } else {
        run_stacks_down_loop(io, run, down)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_cuda(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: &crate::kernels::cuda::DeviceBuffer,
    gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
    x: Rows<'_>,
    n: usize,
    out: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    run_stacks_cuda_observed(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        weights_buf,
        gated,
        x,
        n,
        out,
        RoutingSpread::ExpectedUniform,
    )
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_cuda_observed(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: &crate::kernels::cuda::DeviceBuffer,
    gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
    x: Rows<'_>,
    n: usize,
    out: &crate::kernels::cuda::DeviceBuffer,
    spread: RoutingSpread,
) -> Result<(), EngError> {
    let policy = grouped_policy()?;
    run_stacks_cuda_with_policy(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        weights_buf,
        gated,
        x,
        n,
        out,
        policy,
        spread,
    )
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_cuda_with_policy(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: &crate::kernels::cuda::DeviceBuffer,
    gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
    x: Rows<'_>,
    n: usize,
    out: &crate::kernels::cuda::DeviceBuffer,
    policy: GroupedPolicy,
    spread: RoutingSpread,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;

    run_stacks_down_cuda_with_policy(
        io,
        stacks,
        n_expert,
        (d, join),
        sc,
        ids_buf,
        Some(weights_buf),
        x,
        n,
        policy,
        spread,
    )?;
    let (hidden, used) = (d.hidden, d.used);
    let shared_rows = sc.shared.range(0, n * hidden * 4)?;
    CudaDev::moe_combine(
        io,
        CombineDims {
            m: n,
            n: hidden,
            top_k: used,
            ld_down: hidden,
        },
        match gated {
            Some((_, zero)) => zero,
            None => shared_rows,
        },
        sc.down.range(0, n * used * hidden * 4)?,
        weights_buf.range(0, n * used * 4)?,
        gated.map(|(gate, _)| (gate, shared_rows)),
        out.range(0, n * hidden * 4)?,
    )
}

/// One sigmoid router dispatch with a host-rounded per-expert bias, writing logits, top-k ids
/// and weights.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct HostRoundedRoute<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) x: DeviceRange<'a>,
    pub(crate) w: DeviceRange<'a>,
    pub(crate) bias: DeviceRange<'a>,
    pub(crate) floor: f32,
    pub(crate) scale: f32,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) ids: DeviceRange<'a>,
    pub(crate) weights: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

/// Scores experts and picks top-k ids and weights with a host-rounded sigmoid bias.
#[cfg(feature = "native-cuda")]
pub(crate) fn route_host_rounded(
    ctx: &CudaContext,
    stream: &DeviceStream,
    route: HostRoundedRoute<'_>,
) -> Result<(), EngError> {
    ctx.router_logits_rows(
        stream,
        RouterLogitsCall {
            shape: route.shape,
            x: route.x,
            w: route.w,
            logits: route.logits,
        },
    )?;
    ctx.router_sigmoid_select_rows(
        stream,
        RouterSigmoidCall {
            shape: route.shape,
            bias: Some(RouterSigmoidBias::HostRounded {
                values: route.bias,
                floor: route.floor,
                scale: route.scale,
            }),
            logits: route.logits,
            ids: route.ids,
            weights: route.weights,
            status: route.status,
        },
    )
}

/// One routed feed-forward row over fused gate-up and down GGUF stacks with per-expert scales and
/// a host-rounded sigmoid router bias.
#[cfg(feature = "native-cuda")]
pub(crate) struct StackedRow<'a> {
    pub(crate) route: HostRoundedRoute<'a>,
    pub(crate) moe: GgufMoeShape,
    pub(crate) dtypes: [DenseDtype; 2],
    pub(crate) caps: [f32; 2],
    pub(crate) stacks: [DeviceRange<'a>; 2],
    pub(crate) scales: [DeviceRange<'a>; 2],
    pub(crate) scratch: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) schedule: GgufMoeSchedule,
}

/// Routes one row with a host-rounded sigmoid bias and runs its kept experts through fused
/// gate-up and down GGUF stacks with per-expert scales.
#[cfg(feature = "native-cuda")]
pub(crate) fn stacked_row(
    ctx: &CudaContext,
    stream: &DeviceStream,
    row: StackedRow<'_>,
) -> Result<GgufMoeSchedule, EngError> {
    route_host_rounded(ctx, stream, row.route)?;
    ctx.gguf_moe_scheduled(
        stream,
        GgufMoeCall {
            shape: row.moe,
            dtypes: row.dtypes,
            caps: row.caps,
            picks: GgufMoePicks::Device {
                count: row.route.shape.top_k,
                ids: row.route.ids,
                weights: row.route.weights,
                scales: row.scales,
            },
            weights: GgufMoeWeights::Stacks(row.stacks),
            x: row.route.x,
            scratch: row.scratch,
            y: row.out,
        },
        row.schedule,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The path tag is the exact dispatch predicate. Exhaustive over the five boolean
    /// gates and the row counts that select mailbox (n==1) vs staged (n!=1), so the tag a
    /// dispatch emits cannot name a path the branch did not take.
    #[test]
    fn expert_exec_path_compacted_matches_the_dispatch_predicate() {
        for n in [0usize, 1, 2, 8, 16] {
            for allow in [false, true] {
                for exact in [false, true] {
                    for sync_failed in [false, true] {
                        for armed in [false, true] {
                            for present in [false, true] {
                                let want_mailbox =
                                    n == 1 && allow && !exact && !sync_failed && armed && present;
                                let got = ExpertExecPath::compacted(
                                    n,
                                    allow,
                                    exact,
                                    sync_failed,
                                    armed,
                                    present,
                                );
                                let want = if want_mailbox {
                                    ExpertExecPath::MailboxCpuCold
                                } else {
                                    ExpertExecPath::StagedGpu
                                };
                                assert_eq!(
                                    got, want,
                                    "n={n} allow={allow} exact={exact} sync_failed={sync_failed} armed={armed} present={present}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Stable identifiers the documented `mode` values name.
        assert_eq!(ExpertExecPath::FullGpu.as_str(), "full_gpu");
        assert_eq!(ExpertExecPath::MailboxCpuCold.as_str(), "mailbox_cpu_cold");
        assert_eq!(ExpertExecPath::StagedGpu.as_str(), "staged_gpu");
    }

    /// With no subscriber (the `FIFI_TRACE` off path) one tag costs the six-input classifier
    /// plus one disabled callsite check, and evaluates no field value. The 1 us bound is
    /// generous on purpose; what it rules out is a readback, a sync or an allocation sneaking
    /// into the tag.
    #[test]
    fn expert_exec_path_tag_off_path_overhead_is_bounded() {
        const ITERS: u64 = 1_000_000;
        let mut checksum = 0usize;
        let elapsed =
            tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
                let start = std::time::Instant::now();
                for i in 0..ITERS {
                    let path = ExpertExecPath::compacted(1, true, false, false, true, true);
                    tracing::trace!(
                        operation = "moe_expert_path",
                        mode = path.as_str(),
                        rows = i as usize,
                        "routed expert execution path"
                    );
                    checksum += path.as_str().len();
                }
                start.elapsed()
            });
        let per_iter_ps = elapsed.as_nanos() * 1_000 / ITERS as u128;
        let per_iter_ns = per_iter_ps / 1_000;
        eprintln!(
            "expert path tag off path: {per_iter_ps} ps/iter over {ITERS} iters, \
             bound 1000000 ps/iter (checksum {checksum})"
        );
        assert!(
            per_iter_ns < 1_000,
            "off-path tag cost {per_iter_ns} ns/iter exceeds the 1 us bound"
        );
    }

    fn profile_for(ty: GgufType) -> StackDispatchProfile {
        match ty.moe_quant_class() {
            MoeQuantClass::StandardInHouse
            | MoeQuantClass::CodebookInHouse
            | MoeQuantClass::StandardWindow
            | MoeQuantClass::CodebookWindow
            | MoeQuantClass::DequantOnly => StackDispatchProfile::from_gguf(
                ty,
                true,
                !matches!(ty.moe_quant_class(), MoeQuantClass::DequantOnly),
                true,
            ),
            MoeQuantClass::Nvfp4 => StackDispatchProfile::from_gguf(ty, true, true, false),
            MoeQuantClass::Mxfp4 | MoeQuantClass::Other => {
                StackDispatchProfile::from_gguf(ty, false, false, false)
            }
        }
    }

    fn qwen36_query(m: usize, ty: GgufType) -> MoeDispatchQuery {
        let profile = profile_for(ty);
        MoeDispatchQuery {
            exact: false,
            m,
            hidden: 2048,
            inner: 768,
            n_experts: 256,
            used: 8,
            fused_swiglu_join: true,
            gate: profile,
            up: profile,
            down: profile,
            spread: RoutingSpread::ExpectedUniform,
            residency: ExpertResidency::Resident,
            workspace_preallocated: true,
        }
    }

    fn default_adaptive() -> GroupedPolicy {
        GroupedPolicy::Adaptive {
            min_rows: 2,
            params: AdaptiveModelParams::rtx3090_default(),
        }
    }

    #[test]
    fn default_policy_matches_grouped_from_9_across_shapes() {
        let policy = GroupedPolicy::from_lookup(|_| None).expect("default policy");
        assert_eq!(
            policy,
            GroupedPolicy::Fixed {
                grouped_from: GROUPED_FROM
            }
        );
        for ty in GgufType::TILED_BLOCK_QUANTS {
            for m in [1usize, 2, 4, 8] {
                let d = policy.decide(&qwen36_query(m, ty));
                assert!(!d.all_grouped(), "m={m} should stay loop for {ty:?}");
                assert_eq!(d.reason, MoeDispatchReason::FixedThreshold);
            }
            for m in [9usize, 16, 32] {
                let d = policy.decide(&qwen36_query(m, ty));
                assert!(d.all_grouped(), "m={m} should run grouped for {ty:?}");
                assert_eq!(d.reason, MoeDispatchReason::FixedThreshold);
            }
        }
        for codebook in [GgufType::Iq2S, GgufType::Iq3Xxs] {
            assert!(!policy.decide(&qwen36_query(8, codebook)).all_grouped());
            assert!(policy.decide(&qwen36_query(9, codebook)).all_grouped());
        }
        let mxfp4 = policy.decide(&qwen36_query(16, GgufType::Mxfp4));
        assert!(!mxfp4.gate_up && !mxfp4.down);
        assert_eq!(mxfp4.reason, MoeDispatchReason::UnsupportedWeights);

        let mut exact_q = qwen36_query(16, GgufType::Q4K);
        exact_q.exact = true;
        let exact_d = policy.decide(&exact_q);
        assert!(!exact_d.gate_up && !exact_d.down);
        assert_eq!(exact_d.reason, MoeDispatchReason::ExactMode);
    }

    #[test]
    fn env_policy_parsing_and_fail_closed_validation() {
        let lookup = |from: Option<&str>, pol: Option<&str>| {
            GroupedPolicy::from_lookup(move |k| match k {
                ENV_MOE_GROUPED_FROM => from.map(str::to_owned),
                ENV_MOE_GROUPED_POLICY => pol.map(str::to_owned),
                _ => None,
            })
        };

        assert_eq!(
            lookup(Some("4"), None).unwrap(),
            GroupedPolicy::Fixed { grouped_from: 4 }
        );
        assert_eq!(
            lookup(Some(" 12 "), Some(" fixed ")).unwrap(),
            GroupedPolicy::Fixed { grouped_from: 12 }
        );
        assert_eq!(
            lookup(None, Some("threshold")).unwrap(),
            GroupedPolicy::Fixed {
                grouped_from: GROUPED_FROM
            }
        );
        for rollback in ["0", "legacy", "LEGACY", "off", "false", "no"] {
            assert_eq!(
                lookup(None, Some(rollback)).unwrap(),
                GroupedPolicy::Fixed {
                    grouped_from: GROUPED_FROM
                },
                "rollback word {rollback:?} should restore default Fixed(9)"
            );
            assert_eq!(
                lookup(Some("4"), Some(rollback)).unwrap(),
                GroupedPolicy::Fixed {
                    grouped_from: GROUPED_FROM
                },
                "rollback word {rollback:?} must supersede FIFI_MOE_GROUPED_FROM"
            );
        }
        assert_eq!(lookup(None, Some("ADAPTIVE")).unwrap(), default_adaptive());
        assert_eq!(lookup(None, Some("1")).unwrap(), default_adaptive());
        assert_eq!(
            lookup(Some("6"), Some("adaptive")).unwrap(),
            GroupedPolicy::Adaptive {
                min_rows: 6,
                params: AdaptiveModelParams::rtx3090_default(),
            }
        );
        assert_eq!(
            lookup(Some("4"), Some("1")).unwrap(),
            GroupedPolicy::Adaptive {
                min_rows: 4,
                params: AdaptiveModelParams::rtx3090_default(),
            }
        );
        assert_eq!(
            lookup(None, Some("loop")).unwrap(),
            GroupedPolicy::AlwaysLoop
        );
        assert_eq!(
            lookup(None, Some("never")).unwrap(),
            GroupedPolicy::AlwaysLoop
        );
        assert_eq!(
            lookup(None, Some("grouped")).unwrap(),
            GroupedPolicy::AlwaysGrouped
        );
        assert_eq!(
            lookup(None, Some("always")).unwrap(),
            GroupedPolicy::AlwaysGrouped
        );

        assert!(lookup(Some("0"), None).is_err());
        assert!(lookup(Some("-2"), None).is_err());
        assert!(lookup(Some("abc"), None).is_err());
        assert!(lookup(Some(""), None).is_err());
        assert!(lookup(None, Some("")).is_err());
        assert!(lookup(None, Some("bogus")).is_err());
        assert!(
            env_switch::read_env_opt(
                ENV_MOE_GROUPED_POLICY,
                Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                    "invalid"
                )))
            )
            .is_err()
        );
    }

    #[test]
    fn moe_dispatch_reason_labels_cover_all_fallbacks() {
        assert_eq!(MoeDispatchReason::ExactMode.as_str(), "exact_mode");
        assert_eq!(MoeDispatchReason::ZeroWork.as_str(), "zero_work");
        assert_eq!(
            MoeDispatchReason::UnsupportedWeights.as_str(),
            "unsupported_weights"
        );
        assert_eq!(MoeDispatchReason::BelowMinRows.as_str(), "below_min_rows");
        assert_eq!(
            MoeDispatchReason::FixedThreshold.as_str(),
            "fixed_threshold"
        );
        assert_eq!(
            MoeDispatchReason::ForcedLoop.as_str(),
            "operator_override_loop"
        );
        assert_eq!(
            MoeDispatchReason::ForcedGrouped.as_str(),
            "operator_override_grouped"
        );
        assert_eq!(
            MoeDispatchReason::AdaptiveCostModel.as_str(),
            "measured_cost_model"
        );

        let mut zero_q = qwen36_query(0, GgufType::Q4K);
        assert_eq!(
            default_adaptive().decide(&zero_q).reason,
            MoeDispatchReason::ZeroWork
        );
        zero_q.m = 1;
        assert_eq!(
            default_adaptive().decide(&zero_q).reason,
            MoeDispatchReason::BelowMinRows
        );
        assert_eq!(
            GroupedPolicy::AlwaysLoop.decide(&zero_q).reason,
            MoeDispatchReason::ForcedLoop
        );
        assert_eq!(
            GroupedPolicy::AlwaysGrouped.decide(&zero_q).reason,
            MoeDispatchReason::ForcedGrouped
        );
    }

    #[test]
    fn adaptive_policy_never_groups_within_the_exact_row_contract() {
        let adaptive = default_adaptive();
        for ty in [GgufType::Q4K, GgufType::Q50] {
            for m in 1..=EXACT_BATCH_ROWS {
                let d = adaptive.decide(&qwen36_query(m, ty));
                assert!(
                    !d.gate_up && !d.down,
                    "{ty:?} m={m} must stay on the loop path within exact rows: {d:?}"
                );
            }
        }
    }

    #[test]
    fn adaptive_policy_sweeps_m_2_to_32_for_resident_uniform_qwen36() {
        let adaptive = default_adaptive();
        // Light & standard InHouse block quants (Q4_K, Q5_0) gain from fused SwiGLU through m = 8
        // (m*k <= 64) and transition cleanly to grouped execution at m = 9.
        for ty in [GgufType::Q4K, GgufType::Q50] {
            let mut prev_loop = 0.0f64;
            for m in [1usize, 2, 4, 8, 9, 16, 32] {
                let d = adaptive.decide(&qwen36_query(m, ty));
                assert!(d.cost_loop_us > prev_loop);
                prev_loop = d.cost_loop_us;
                assert!(
                    d.effective_unique_experts >= 8.0 - 1e-9
                        && d.effective_unique_experts <= (m * 8).min(256) as f64 + 1e-9
                );
                if m <= 8 {
                    assert!(
                        !d.all_grouped(),
                        "{ty:?} uniform m={m} should stay loop (loop={} grouped={})",
                        d.cost_loop_us,
                        d.cost_grouped_us
                    );
                    assert!(d.uses_fused_swiglu_in_loop);
                } else {
                    assert!(
                        d.all_grouped(),
                        "{ty:?} uniform m={m} should flip grouped (loop={} grouped={})",
                        d.cost_loop_us,
                        d.cost_grouped_us
                    );
                    assert!(!d.uses_fused_swiglu_in_loop);
                }
            }
        }
        // Heavier InHouse weights (Q6_K, Q8_0) carry ~1.5-1.9x more bytes per expert, so the
        // cost model wants grouped earlier, but the exact-row contract keeps m <= 8 on loop.
        for ty in [GgufType::Q6K, GgufType::Q80] {
            for m in [2usize, 4, 8] {
                assert!(!adaptive.decide(&qwen36_query(m, ty)).all_grouped());
            }
            for m in [9usize, 16, 32] {
                assert!(adaptive.decide(&qwen36_query(m, ty)).all_grouped());
            }
        }
        // `E = 128` brings the cost model to grouped at m = 8; the exact-row guard still loops.
        let mut q128 = qwen36_query(8, GgufType::Q4K);
        q128.n_experts = 128;
        assert!(!adaptive.decide(&q128).all_grouped());
    }

    #[test]
    fn adaptive_policy_quant_format_transitions() {
        let adaptive = default_adaptive();
        assert_eq!(
            grouped_column_tile_width(MoeQuantClass::StandardInHouse, true),
            16
        );
        assert_eq!(
            grouped_column_tile_width(MoeQuantClass::DequantOnly, false),
            64
        );

        // Window formats inherit fused SwiGLU in loop mode after main's guard lift; the exact
        // row contract keeps every m <= 8 window on the loop path regardless of cost model.
        let d_q5k_2 = adaptive.decide(&qwen36_query(2, GgufType::Q5K));
        assert!(!d_q5k_2.all_grouped(), "Q5K m=2 should stay loop");
        assert!(
            d_q5k_2.uses_fused_swiglu_in_loop,
            "Q5K m=2 should use fused SwiGLU"
        );
        let d_q5k_4 = adaptive.decide(&qwen36_query(4, GgufType::Q5K));
        assert!(
            !d_q5k_4.all_grouped(),
            "Q5K m=4 should stay loop under the exact row bound"
        );
        assert!(
            d_q5k_4.uses_fused_swiglu_in_loop,
            "Q5K m=4 should use fused SwiGLU"
        );
        for ty in [GgufType::Q3K, GgufType::Q40, GgufType::Q5K] {
            for m in [4usize, 8] {
                let d = adaptive.decide(&qwen36_query(m, ty));
                assert!(
                    !d.all_grouped(),
                    "{ty:?} m={m} should stay loop under the exact row bound"
                );
                assert!(
                    d.uses_fused_swiglu_in_loop,
                    "{ty:?} m={m} should use fused SwiGLU"
                );
            }
            assert!(
                adaptive.decide(&qwen36_query(9, ty)).all_grouped(),
                "{ty:?} m=9 should flip grouped"
            );
        }

        // CodebookInHouse (IQ2_S, IQ3_XXS, IQ4_XS) gets fused SwiGLU at m <= 8 and crosses at m = 9.
        for ty in [GgufType::Iq2S, GgufType::Iq3Xxs, GgufType::Iq4Xs] {
            for m in [4usize, 8] {
                let d = adaptive.decide(&qwen36_query(m, ty));
                assert!(
                    !d.all_grouped(),
                    "{ty:?} m={m} should stay loop under the exact row bound"
                );
                assert!(
                    d.uses_fused_swiglu_in_loop,
                    "{ty:?} m={m} should use fused SwiGLU"
                );
            }
            assert!(
                adaptive.decide(&qwen36_query(9, ty)).all_grouped(),
                "{ty:?} m=9 should flip grouped"
            );
        }

        // Nvfp4 lacks fused SwiGLU; the cost model wants grouped by m = 8, but the exact-row
        // contract keeps all m <= 8 on loop and transitions at m = 9. Mxfp4 is loop-only.
        for m in [4usize, 8] {
            let d = adaptive.decide(&qwen36_query(m, GgufType::Nvfp4));
            assert!(!d.all_grouped(), "Nvfp4 m={m} should stay loop");
            assert!(
                !d.uses_fused_swiglu_in_loop,
                "Nvfp4 m={m} lacks fused SwiGLU"
            );
        }
        assert!(
            adaptive
                .decide(&qwen36_query(9, GgufType::Nvfp4))
                .all_grouped()
        );
        assert!(
            !adaptive
                .decide(&qwen36_query(32, GgufType::Mxfp4))
                .all_grouped()
        );

        // Heterogeneous stacks: Q4_K gate/up can still run grouped if down is Mxfp4 loop-only.
        let mut mixed = qwen36_query(16, GgufType::Q4K);
        mixed.down = profile_for(GgufType::Mxfp4);
        let d = adaptive.decide(&mixed);
        assert!(d.gate_up && !d.down);

        // Mixed [gate, up] with different exact GGUF types disables fused SwiGLU in the cost
        // model (matching runtime fused_swiglu_weights_match) and averages both stacks' padding.
        let mut mixed_gu = qwen36_query(4, GgufType::Q4K);
        mixed_gu.up = profile_for(GgufType::Q6K);
        let d_mixed_gu = adaptive.decide(&mixed_gu);
        assert!(
            !d_mixed_gu.uses_fused_swiglu_in_loop,
            "mixed Q4_K/Q6_K gate+up cannot share a fused SwiGLU launch"
        );
        let mut mixed_pad = qwen36_query(4, GgufType::Q4K);
        mixed_pad.up = profile_for(GgufType::Q2K);
        let uni_m = DispatchMetrics::new(&qwen36_query(4, GgufType::Q4K), true);
        let mix_m = DispatchMetrics::new(&mixed_pad, true);
        assert!(
            mix_m.gu_eff < uni_m.gu_eff,
            "mixing Q2_K up (wider tile) should lower gu_eff: mix={} uni={}",
            mix_m.gu_eff,
            uni_m.gu_eff
        );
    }

    #[test]
    fn adaptive_policy_routing_skew_and_observed_reuse() {
        let adaptive = default_adaptive();
        let mut q_uni = qwen36_query(4, GgufType::Q4K);
        q_uni.spread = RoutingSpread::ExpectedUniform;
        let d_uni = adaptive.decide(&q_uni);
        assert!(!d_uni.all_grouped());
        assert!((d_uni.chosen_cost_us() - d_uni.cost_loop_us).abs() < 1e-9);

        // High concentration reuses the hot expert working set across all tokens -> flips at m = 4.
        let mut q_skew = q_uni;
        q_skew.spread = RoutingSpread::ExpectedSkewed {
            concentration: 0.95,
        };
        let d_skew = adaptive.decide(&q_skew);
        assert!(!d_skew.all_grouped());
        assert!((d_skew.chosen_cost_us() - d_skew.cost_loop_us).abs() < 1e-9);
        assert!(d_skew.cost_grouped_us < d_uni.cost_grouped_us);
        assert!(d_skew.gate_up_pad_efficiency > d_uni.gate_up_pad_efficiency);

        // Observed reuse across all m=4 tokens using only 8 unique experts flips to grouped.
        let mut q_obs_reuse = q_uni;
        q_obs_reuse.spread = RoutingSpread::Observed { unique_experts: 8 };
        let d_obs_reuse = adaptive.decide(&q_obs_reuse);
        assert!(!d_obs_reuse.all_grouped());

        // Observed maximal scatter (32 unique experts across 32 slots) keeps m = 4 in loop.
        let mut q_obs_scatter = q_uni;
        q_obs_scatter.spread = RoutingSpread::Observed { unique_experts: 32 };
        let d_obs_scatter = adaptive.decide(&q_obs_scatter);
        assert!(!d_obs_scatter.all_grouped());

        // Non-finite skewed concentration falls back cleanly to uniform spread.
        let mut q_nan_skew = q_uni;
        q_nan_skew.spread = RoutingSpread::ExpectedSkewed {
            concentration: f64::NAN,
        };
        assert_eq!(adaptive.decide(&q_nan_skew), d_uni);
    }

    #[test]
    fn adaptive_policy_residency_compacted_staged_vs_resident() {
        let adaptive = default_adaptive();

        // Single sparse cold miss on m = 2 decode batch stays loop.
        let mut q_sparse_cold = qwen36_query(2, GgufType::Q4K);
        q_sparse_cold.residency = ExpertResidency::CompactedStaged {
            resident_slots: 64,
            cold_unique: 1,
            cold_hits: 1,
            max_staged_per_batch: 8,
        };
        assert!(!adaptive.decide(&q_sparse_cold).all_grouped());

        // High cold miss reuse (m = 4, 8 cold hits over 4 unique experts) flips compacted grouped.
        let mut q_reuse_cold = qwen36_query(4, GgufType::Q4K);
        q_reuse_cold.residency = ExpertResidency::CompactedStaged {
            resident_slots: 64,
            cold_unique: 4,
            cold_hits: 12,
            max_staged_per_batch: 8,
        };
        let d_reuse = adaptive.decide(&q_reuse_cold);
        assert!(!d_reuse.all_grouped());

        // Higher cold hit count increases loop scatter/copy cost while grouped handles it in 1 batch.
        let mut q_fewer_hits = q_reuse_cold;
        q_fewer_hits.residency = ExpertResidency::CompactedStaged {
            resident_slots: 64,
            cold_unique: 4,
            cold_hits: 4,
            max_staged_per_batch: 8,
        };
        assert!(d_reuse.cost_loop_us > adaptive.decide(&q_fewer_hits).cost_loop_us);
    }

    #[test]
    fn adaptive_policy_workspace_and_launch_overhead() {
        let adaptive = default_adaptive();
        let q_pre = qwen36_query(9, GgufType::Q4K);
        let mut q_dyn = q_pre;
        q_dyn.workspace_preallocated = false;

        let d_pre = adaptive.decide(&q_pre);
        let d_dyn = adaptive.decide(&q_dyn);
        assert!(d_dyn.cost_grouped_us > d_pre.cost_grouped_us + 20.0);

        // Larger expert count raises histogram/scan overhead inside GPU `build_ids`.
        let mut q_many_exp = qwen36_query(8, GgufType::Q4K);
        q_many_exp.n_experts = 512;
        assert!(
            adaptive.decide(&q_many_exp).cost_grouped_us
                > adaptive
                    .decide(&qwen36_query(8, GgufType::Q4K))
                    .cost_grouped_us
        );

        // Elevated launch latency shifts m = 8 Q4_K toward single-grid grouped execution.
        let high_launch = GroupedPolicy::Adaptive {
            min_rows: 2,
            params: AdaptiveModelParams {
                launch_overhead_us: 9.0,
                ..AdaptiveModelParams::rtx3090_default()
            },
        };
        assert!(
            !high_launch
                .decide(&qwen36_query(8, GgufType::Q4K))
                .all_grouped()
        );
    }

    #[derive(Debug, PartialEq, Eq)]
    struct HostGroupedCompaction {
        ids_g: Vec<i32>,
        ids_src1: Vec<i32>,
        ids_dst: Vec<i32>,
        expert_bounds: Vec<i32>,
        active_cols: usize,
        bad_rows: usize,
        fault_rows: usize,
    }

    fn compact_host_routes(
        n_experts: usize,
        m: usize,
        top_k: usize,
        ids: &[i32],
        weights: &[f32],
    ) -> HostGroupedCompaction {
        let tc = m * top_k;
        assert_eq!(ids.len(), tc);
        assert_eq!(weights.len(), tc);
        let ne = n_experts as i32;
        let mut ids_g = Vec::with_capacity(tc);
        let mut bad_rows = 0usize;
        let mut fault_rows = 0usize;
        for (row, w_row) in ids.chunks_exact(top_k).zip(weights.chunks_exact(top_k)) {
            let mut fault_form = true;
            let mut flagged = false;
            for s in 0..top_k {
                let id = row[s];
                let inactive = w_row[s] == 0.0;
                fault_form = fault_form && !inactive && id == -1;
                if inactive {
                    continue;
                }
                if !(0..ne).contains(&id) {
                    flagged = true;
                }
                for p in 0..s {
                    if w_row[p] != 0.0 && row[p] == id {
                        flagged = true;
                    }
                }
            }
            if flagged {
                if fault_form {
                    fault_rows += 1;
                } else {
                    bad_rows += 1;
                }
                ids_g.extend(0..top_k as i32);
            } else {
                for s in 0..top_k {
                    ids_g.push(if w_row[s] == 0.0 { -1 } else { row[s] });
                }
            }
        }
        let mut ids_dst = Vec::with_capacity(tc);
        let mut expert_bounds = Vec::with_capacity(n_experts + 1);
        for e in 0..ne {
            expert_bounds.push(ids_dst.len() as i32);
            for (slot, &id) in ids_g.iter().enumerate() {
                if id == e {
                    ids_dst.push(slot as i32);
                }
            }
        }
        let active_cols = ids_dst.len();
        expert_bounds.push(active_cols as i32);
        let mut ids_src1 = vec![-1i32; tc];
        for (col, &slot) in ids_dst.iter().enumerate() {
            ids_src1[slot as usize] = col as i32;
        }
        ids_dst.resize(tc, -1);
        HostGroupedCompaction {
            ids_g,
            ids_src1,
            ids_dst,
            expert_bounds,
            active_cols,
            bad_rows,
            fault_rows,
        }
    }

    #[test]
    fn policy_stays_loop_when_n_experts_below_used() {
        let mut q = qwen36_query(16, GgufType::Q4K);
        q.n_experts = 4;
        q.used = 8;
        for pol in [
            GroupedPolicy::AlwaysGrouped,
            GroupedPolicy::Fixed { grouped_from: 1 },
            default_adaptive(),
        ] {
            let d = pol.decide(&q);
            assert!(
                !d.gate_up && !d.down,
                "pol={pol:?} must not group when E < top_k"
            );
            assert_eq!(d.reason, MoeDispatchReason::UnsupportedWeights);
        }
    }

    #[test]
    fn host_grouped_route_compaction_handles_dummy_zero_weight_and_mixed_rows() {
        // 1. Mixed batch: full active, duplicate dummy slot 0, active-0 + dummy-0 collision,
        //    zero-weight padded -1 & -0.0, and all-dummy row.
        let (n_experts, m, top_k, hidden) = (8usize, 5usize, 4usize, 4usize);
        let ids: Vec<i32> = vec![
            1, 3, 5, 7, // row 0: all active
            5, 0, 0, 7, // row 1: duplicate dummy slot 0
            0, 0, 4, 0, // row 2: active slot 0 + duplicate dummy slot 0
            2, -1, 6, -1, // row 3: zero-weight padded -1 and -0.0
            0, 0, 0, 0, // row 4: all dummy
        ];
        let weights: Vec<f32> = vec![
            0.4, 0.3, 0.2, 0.1, 0.6, 0.0, 0.0, 0.4, 0.5, 0.0, 0.5, -0.0, 0.7, 0.0, 0.3, -0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let c = compact_host_routes(n_experts, m, top_k, &ids, &weights);
        assert_eq!(c.bad_rows, 0);
        assert_eq!(c.fault_rows, 0);
        assert_eq!(c.active_cols, 10);
        assert_eq!(
            c.ids_g,
            vec![
                1, 3, 5, 7, 5, -1, -1, 7, 0, -1, 4, -1, 2, -1, 6, -1, -1, -1, -1, -1,
            ]
        );
        assert_eq!(c.expert_bounds, vec![0, 1, 2, 3, 4, 5, 7, 8, 10]);
        assert!(c.ids_dst[10..].iter().all(|&s| s == -1));
        for (slot, &g) in c.ids_g.iter().enumerate() {
            if g < 0 {
                assert_eq!(c.ids_src1[slot], -1);
            } else {
                let col = c.ids_src1[slot] as usize;
                assert_eq!(c.ids_dst[col], slot as i32);
            }
        }

        // Simulate grouped scatter + zero_inactive into NaN-poisoned scratch vs AlwaysLoop combine.
        let expert_vec = |t: usize, e: i32, h: usize| -> f32 {
            (t as f32 + 1.0) * 0.25 + (e as f32 + 1.0) * 0.5 - (h as f32) * 0.125
        };
        let shared: Vec<f32> = (0..m * hidden).map(|i| 0.1 * (i as f32 + 1.0)).collect();

        // AlwaysLoop reference (mapping -1 dummy ids to valid slot 0 as Loop requires).
        let mut loop_out = vec![0.0f32; m * hidden];
        for t in 0..m {
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for s in 0..top_k {
                    let flat = t * top_k + s;
                    let e = if ids[flat] < 0 { 0 } else { ids[flat] };
                    acc += weights[flat] * expert_vec(t, e, h);
                }
                loop_out[t * hidden + h] = shared[t * hidden + h] + acc;
            }
        }

        // Grouped path starting from NaN-poisoned `down`, scattering only active `ids_dst` columns
        // and zeroing inactive slots where `ids_g < 0`.
        let mut down_grouped = vec![f32::NAN; m * top_k * hidden];
        for e in 0..n_experts {
            let lo = c.expert_bounds[e] as usize;
            let hi = c.expert_bounds[e + 1] as usize;
            for &slot in &c.ids_dst[lo..hi] {
                let s = slot as usize;
                let t = s / top_k;
                for h in 0..hidden {
                    down_grouped[s * hidden + h] = expert_vec(t, e as i32, h);
                }
            }
        }
        for (slot, &g) in c.ids_g.iter().enumerate() {
            if g < 0 {
                down_grouped[slot * hidden..(slot + 1) * hidden].fill(0.0);
            }
        }
        let mut grp_out = vec![0.0f32; m * hidden];
        for t in 0..m {
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for s in 0..top_k {
                    let flat = t * top_k + s;
                    acc += weights[flat] * down_grouped[flat * hidden + h];
                }
                grp_out[t * hidden + h] = shared[t * hidden + h] + acc;
            }
        }
        crate::test_parity::assert_bits_eq_finite(
            "host_grouped_vs_loop_mixed_dummy",
            &grp_out,
            &loop_out,
        );

        // 2. All-dummy batch: 0 active columns, zero faults.
        let all_dummy = compact_host_routes(8, 3, 4, &[0; 12], &[0.0; 12]);
        assert_eq!(all_dummy.active_cols, 0);
        assert_eq!(all_dummy.bad_rows, 0);
        assert_eq!(all_dummy.fault_rows, 0);
        assert_eq!(all_dummy.expert_bounds, vec![0; 9]);
        assert_eq!(all_dummy.ids_dst, vec![-1; 12]);
        assert_eq!(all_dummy.ids_src1, vec![-1; 12]);

        // 3. Non-zero duplicate, NaN weight, and all-(-1) non-zero fault must still flag.
        let faults = compact_host_routes(
            8,
            3,
            4,
            &[2, 2, 3, 4, 1, 9, 2, 3, -1, -1, -1, -1],
            &[
                0.5,
                0.5,
                0.0,
                0.0,
                0.5,
                f32::NAN,
                0.0,
                0.5,
                0.25,
                0.25,
                0.25,
                0.25,
            ],
        );
        assert_eq!(faults.bad_rows, 2);
        assert_eq!(faults.fault_rows, 1);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests {
    use super::super::rows::{Cuda as CudaDev, Device};
    use super::super::scratch::{Alloc, OnDevice};
    use super::*;
    use crate::family::project::cuda::CudaWeights;
    use crate::kernels::cuda::resident::matvec_q::{MatvecCall, QuantType};
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
    use crate::kernels::cuda::{DeviceBuffer, QuantTensor, device_present};

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    fn make_blocks(ty: GgufType, rows: usize, k: usize, rng: &mut Lcg) -> Vec<u8> {
        const SCALES: [u16; 4] = [0x1c00, 0x2000, 0x2400, 0x2800];
        let (bb, be) = (ty.block_bytes() as usize, ty.block_elems() as usize);
        let mut bytes = vec![0u8; rows * (k / be) * bb];
        for chunk in bytes.chunks_mut(8) {
            let w = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&w[..chunk.len()]);
        }
        for block in bytes.chunks_mut(bb) {
            let d = SCALES[(rng.next_u64() % 4) as usize].to_le_bytes();
            match ty {
                GgufType::Q3K | GgufType::Q6K => block[bb - 2..bb].copy_from_slice(&d),
                GgufType::Q2K => {
                    block[bb - 4..bb - 2].copy_from_slice(&d);
                    block[bb - 2..bb].copy_from_slice(&SCALES[0].to_le_bytes());
                }
                GgufType::Iq1M => {
                    // Encode finite f16 `d = 0x1c00` across the top nibbles of the 4 scale words.
                    let w = [0x0123u16, 0x0456u16, 0xc789u16, 0x1234u16];
                    for (wi, word) in w.into_iter().enumerate() {
                        block[48 + 2 * wi..50 + 2 * wi].copy_from_slice(&word.to_le_bytes());
                    }
                }
                _ => {
                    block[0..2].copy_from_slice(&d);
                    if matches!(ty, GgufType::Q4K | GgufType::Q5K) {
                        block[2..4].copy_from_slice(&SCALES[0].to_le_bytes());
                    }
                }
            }
        }
        bytes
    }

    fn upload_stack(
        ctx: &CudaContext,
        ty: GgufType,
        bytes: &[u8],
        experts: usize,
        rows: usize,
        k: usize,
    ) -> NativeWeight {
        ctx.upload_native(
            QuantTensor {
                name: "moe_bench_stack",
                ty,
                n_rows: experts * rows,
                k,
                source_len: bytes.len(),
            },
            16 << 20,
            &mut |at, buf| {
                buf.copy_from_slice(&bytes[at..at + buf.len()]);
                Ok(())
            },
        )
        .expect("upload stack")
        .with_experts(Some(experts))
    }

    fn read_f32s(stream: &DeviceStream, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        buf.read_at(stream, 0, &mut raw).expect("read f32s");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn build_picks(m: usize, used: usize, experts: usize, skewed: bool) -> (Vec<i32>, usize) {
        let mut ids = vec![0i32; m * used];
        let mut seen = vec![false; experts];
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        for t in 0..m {
            let mut chosen = Vec::with_capacity(used);
            while chosen.len() < used {
                let candidate = if skewed {
                    ((rng.next_u64() % used as u64) as i32) * (experts as i32 / used as i32)
                } else {
                    (rng.next_u64() % experts as u64) as i32
                };
                if !chosen.contains(&candidate) {
                    chosen.push(candidate);
                }
            }
            for (k_idx, id) in chosen.into_iter().enumerate() {
                ids[t * used + k_idx] = id;
                seen[id as usize] = true;
            }
        }
        let unique = seen.into_iter().filter(|&v| v).count();
        (ids, unique)
    }

    fn cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite output: {x} vs {y}"
            );
            let fx = x as f64;
            let fy = y as f64;
            dot += fx * fy;
            na += fx * fx;
            nb += fy * fy;
            max_diff = max_diff.max((fx - fy).abs());
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
        (dot / denom, max_diff)
    }

    fn encode_le<T: Copy>(slice: &[T], to_le: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            out.extend_from_slice(&to_le(v));
        }
        out
    }

    /// CUDA device microbenchmark comparing `AlwaysLoop` vs `AlwaysGrouped` across `m = 2..32`,
    /// uniform vs skewed routing, and standard (`Q4_K`) vs codebook (`IQ2_S`, `IQ3_XXS`) quants.
    #[test]
    #[ignore = "device: needs the card"]
    fn cuda_moe_grouped_vs_loop_bench() {
        if !device_present("cuda_moe_grouped_vs_loop_bench") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let alloc = OnDevice(&ctx);
        let weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");

        let d = Dims {
            hidden: 2048,
            inner: 768,
            experts: 256,
            used: 8,
            gated_shared: false,
        };
        let max_m = 32usize;
        let sc = Scratch::new(&alloc, d, max_m).expect("scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(d.hidden.max(d.inner), max_m * d.used).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let io = StepIo {
            family: "moe_bench",
            ctx: &ctx,
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let mut x_host = vec![0.0f32; max_m * d.hidden];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.015;
        }
        let x_f32 = ctx
            .upload(&encode_le(&x_host, f32::to_le_bytes))
            .expect("x_f32");
        let x_q8 = alloc.zeroed(q8(d.hidden, max_m)).expect("x_q8");
        CudaDev::quantize_rows(
            &io,
            x_f32.range(0, max_m * d.hidden * 4).expect("x_f32 range"),
            x_q8.range(0, q8(d.hidden, max_m)).expect("x_q8 range"),
            d.hidden,
            max_m,
        )
        .expect("quantize x");

        // 68 MB L2 flush matvec (> 6 MiB RTX 3090 L2).
        let (flush_k, flush_rows) = (1024usize, 64_000usize);
        let flush_bytes = QuantType::Q80
            .weight_bytes(flush_rows, flush_k)
            .expect("flush sz");
        let flush_w = alloc.zeroed(flush_bytes).expect("flush w");
        let flush_x = alloc
            .zeroed(q8_1_bytes(flush_k, 1).expect("flush q8"))
            .expect("flush x");
        let flush_y = alloc.zeroed(flush_rows * 4).expect("flush y");
        let flush_l2 = || {
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: QuantType::Q80,
                    w: flush_w.range(0, flush_bytes).expect("fw"),
                    x_q8: flush_x.range(0, flush_x.bytes()).expect("fx"),
                    y: flush_y.range(0, flush_rows * 4).expect("fy"),
                    k: flush_k,
                    rows: flush_rows,
                    ncols: 1,
                },
            )
            .expect("flush");
        };

        let time_pair = |launch: &dyn Fn()| -> (f32, f32) {
            for _ in 0..4 {
                launch();
            }
            stream.synchronize().expect("warmup");
            let mut warm = Vec::with_capacity(20);
            for _ in 0..20 {
                let s = ctx.bench_mark(&stream).expect("s");
                launch();
                let e = ctx.bench_mark(&stream).expect("e");
                stream.synchronize().expect("drain");
                warm.push(ctx.bench_elapsed_ms(s, e).expect("ms") * 1000.0);
                ctx.bench_destroy(s).expect("ds");
                ctx.bench_destroy(e).expect("de");
            }
            warm.sort_by(|a, b| a.total_cmp(b));

            let mut cold = Vec::with_capacity(10);
            for _ in 0..10 {
                flush_l2();
                let s = ctx.bench_mark(&stream).expect("s");
                launch();
                let e = ctx.bench_mark(&stream).expect("e");
                stream.synchronize().expect("drain");
                cold.push(ctx.bench_elapsed_ms(s, e).expect("ms") * 1000.0);
                ctx.bench_destroy(s).expect("ds");
                ctx.bench_destroy(e).expect("de");
            }
            cold.sort_by(|a, b| a.total_cmp(b));
            (warm[warm.len() / 2], cold[cold.len() / 2])
        };

        let adaptive = GroupedPolicy::Adaptive {
            min_rows: 2,
            params: AdaptiveModelParams::rtx3090_default(),
        };
        let mut rng = Lcg(0xdead_beef_cafe_babe);
        let formats = [
            ("Q4_K", GgufType::Q4K),
            ("IQ2_S", GgufType::Iq2S),
            ("IQ3_XXS", GgufType::Iq3Xxs),
        ];

        for (label, ty) in formats {
            let gu_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let dn_bytes = make_blocks(ty, d.experts * d.hidden, d.inner, &mut rng);
            let gate = upload_stack(&ctx, ty, &gu_bytes, d.experts, d.inner, d.hidden);
            let up = upload_stack(&ctx, ty, &gu_bytes, d.experts, d.inner, d.hidden);
            let down = upload_stack(&ctx, ty, &dn_bytes, d.experts, d.hidden, d.inner);
            let prof_gu = cuda_stack_profile(&ctx, &gate);
            let prof_dn = cuda_stack_profile(&ctx, &down);

            for (spread_name, skewed) in [("uniform", false), ("skewed", true)] {
                println!(
                    "\n=== {label} ({spread_name}) E={} k={} hidden={} inner={} ===",
                    d.experts, d.used, d.hidden, d.inner
                );
                for m in [2usize, 4, 8, 9, 16, 32] {
                    let (ids_host, unique) = build_picks(m, d.used, d.experts, skewed);
                    sc.ids
                        .write_at_enqueue(&stream, 0, &encode_le(&ids_host, i32::to_le_bytes))
                        .expect("upload ids");
                    stream.synchronize().expect("sync ids");

                    let pred = adaptive.decide(&MoeDispatchQuery {
                        exact: false,
                        m,
                        hidden: d.hidden,
                        inner: d.inner,
                        n_experts: d.experts,
                        used: d.used,
                        fused_swiglu_join: true,
                        gate: prof_gu,
                        up: prof_gu,
                        down: prof_dn,
                        spread: RoutingSpread::Observed {
                            unique_experts: unique,
                        },
                        residency: ExpertResidency::Resident,
                        workspace_preallocated: true,
                    });

                    let run_policy = |pol: GroupedPolicy| {
                        run_stacks_down_cuda_with_policy(
                            &io,
                            [&gate, &up, &down],
                            d.experts,
                            (d, ffn::Join::Swiglu),
                            &sc,
                            &sc.ids,
                            None,
                            Rows::both(&x_q8, &x_f32),
                            m,
                            pol,
                            RoutingSpread::Observed {
                                unique_experts: unique,
                            },
                        )
                        .expect("run_stacks");
                    };

                    run_policy(GroupedPolicy::AlwaysLoop);
                    stream.synchronize().expect("loop sync");
                    let out_loop = read_f32s(&stream, &sc.down, m * d.used * d.hidden);

                    run_policy(GroupedPolicy::AlwaysGrouped);
                    stream.synchronize().expect("grouped sync");
                    let out_grp = read_f32s(&stream, &sc.down, m * d.used * d.hidden);
                    let (cos, max_diff) = cosine_and_max_diff(&out_loop, &out_grp);
                    assert!(
                        cos > 0.99,
                        "{label} {spread_name} m={m} loop vs grouped mismatch: cos={cos} max_diff={max_diff}"
                    );

                    let (lw, lc) = time_pair(&|| run_policy(GroupedPolicy::AlwaysLoop));
                    let (gw, gc) = time_pair(&|| run_policy(GroupedPolicy::AlwaysGrouped));
                    let pred_str = if pred.all_grouped() { "G" } else { "L" };
                    println!(
                        "m={m:2} u={unique:3} pred={pred_str}({:5.1}/{:5.1}us) | loop warm={lw:7.1} cold={lc:7.1} us | grp warm={gw:7.1} cold={gc:7.1} us | cold_speedup={:.2}x cos={cos:.5}",
                        pred.cost_loop_us,
                        pred.cost_grouped_us,
                        lc / gc.max(1e-3),
                    );
                }
            }
        }
    }

    /// Permanent CUDA regression covering duplicate dummy slots, active+dummy slot-0 collisions,
    /// zero-weight padded routes (including `-1` and `-0.0`), mixed active/inactive rows,
    /// all-dummy rows, NaN-poisoned scratch safety, and numerical parity against `AlwaysLoop`
    /// across Ampere INT8 `gemm_q_mmid` (`Q4_K`, `Q3_K`) and FP16 `gemm_dq_mmid` (`Q2_K`) paths.
    #[test]
    fn cuda_moe_grouped_dummy_slots_match_always_loop_parity() {
        use crate::test_parity::{
            CrossPrecisionBounds, assert_bits_eq_finite, assert_cross_precision_parity,
        };

        if !device_present("cuda_moe_grouped_dummy_slots_match_always_loop_parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let alloc = OnDevice(&ctx);
        let weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");

        let d = Dims {
            hidden: 256,
            inner: 256,
            experts: 8,
            used: 4,
            gated_shared: false,
        };
        let max_m = 6usize;
        let sc = Scratch::new(&alloc, d, max_m).expect("scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(d.hidden.max(d.inner), max_m * d.used).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let io = StepIo {
            family: "moe_dummy_parity",
            ctx: &ctx,
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let mut x_host = vec![0.0f32; max_m * d.hidden];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = ((i % 23) as f32 - 11.0) * 0.04;
        }
        let x_f32 = ctx
            .upload(&encode_le(&x_host, f32::to_le_bytes))
            .expect("x_f32");
        let x_q8 = alloc.zeroed(q8(d.hidden, max_m)).expect("x_q8");
        CudaDev::quantize_rows(
            &io,
            x_f32.range(0, max_m * d.hidden * 4).expect("x_f32 range"),
            x_q8.range(0, q8(d.hidden, max_m)).expect("x_q8 range"),
            d.hidden,
            max_m,
        )
        .expect("quantize x");

        let shared_host: Vec<f32> = (0..max_m * d.hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let shared_bytes = encode_le(&shared_host, f32::to_le_bytes);
        let out_buf = alloc.zeroed(max_m * d.hidden * 4).expect("out");

        let nan_gu = encode_le(
            &vec![f32::NAN; max_m * d.used * 2 * d.inner],
            f32::to_le_bytes,
        );
        let nan_act = encode_le(&vec![f32::NAN; max_m * d.used * d.inner], f32::to_le_bytes);
        let nan_down = encode_le(&vec![f32::NAN; max_m * d.used * d.hidden], f32::to_le_bytes);
        let nan_out = encode_le(&vec![f32::NAN; max_m * d.hidden], f32::to_le_bytes);

        let poison_scratch = || {
            sc.gate_up
                .write_at_enqueue(&stream, 0, &nan_gu)
                .expect("poison gu");
            sc.act
                .write_at_enqueue(&stream, 0, &nan_act)
                .expect("poison act");
            sc.down
                .write_at_enqueue(&stream, 0, &nan_down)
                .expect("poison down");
            sc.shared
                .write_at_enqueue(&stream, 0, &shared_bytes)
                .expect("shared");
            out_buf
                .write_at_enqueue(&stream, 0, &nan_out)
                .expect("poison out");
        };

        let bounds = CrossPrecisionBounds {
            min_ref_max_abs: 1e-3,
            min_cosine: 0.999,
            max_rms_rel_abs: 0.10,
            floor_rms_fraction: 0.05,
            min_floor: 1e-3,
            max_mean_rel_err: 0.03,
            max_rel_err: 0.15,
        };

        struct Case<'a> {
            name: &'a str,
            m: usize,
            loop_ids: Vec<i32>,
            grouped_ids: Vec<i32>,
            weights: Vec<f32>,
            all_dummy: bool,
        }

        let cases = [
            Case {
                name: "mailbox_m1_duplicate_dummy_slot0",
                m: 1,
                loop_ids: vec![0, 0, 5, 0],
                grouped_ids: vec![0, 0, 5, 0],
                weights: vec![0.45, 0.0, 0.55, 0.0],
                all_dummy: false,
            },
            Case {
                name: "duplicate_dummy_slots_m4",
                m: 4,
                loop_ids: vec![5, 0, 0, 7, 0, 0, 3, 0, 2, 4, 0, 0, 0, 6, 0, 1],
                grouped_ids: vec![5, 0, 0, 7, 0, 0, 3, 0, 2, 4, 0, 0, 0, 6, 0, 1],
                weights: vec![
                    0.6, 0.0, 0.0, 0.4, 0.5, 0.0, 0.5, -0.0, 0.3, 0.7, 0.0, 0.0, 0.0, 0.8, 0.0, 0.2,
                ],
                all_dummy: false,
            },
            Case {
                name: "zero_weight_padded_routes_with_negative_dummy_ids",
                m: 4,
                loop_ids: vec![1, 2, 3, 4, 5, 0, 6, 0, 7, 0, 0, 0, 0, 3, 0, 2],
                grouped_ids: vec![1, 2, 3, 4, 5, -1, 6, -1, 7, -1, -1, -1, -1, 3, -1, 2],
                weights: vec![
                    0.5, 0.0, 0.5, -0.0, 0.4, 0.0, 0.6, 0.0, 1.0, 0.0, 0.0, -0.0, 0.0, 0.35, 0.0,
                    0.65,
                ],
                all_dummy: false,
            },
            Case {
                name: "mixed_active_partial_and_all_dummy_rows_m6",
                m: 6,
                loop_ids: vec![
                    1, 2, 3, 4, // full active
                    5, 0, 0, 7, // partial duplicate dummy
                    0, 0, 0, 0, // all dummy
                    0, 6, 0, 0, // active slot 0 + duplicate dummy
                    2, 3, 4, 5, // zero-weight padded
                    0, 0, 0, 0, // trailing all dummy
                ],
                grouped_ids: vec![
                    1, 2, 3, 4, 5, 0, 0, 7, 0, 0, 0, 0, 0, 6, 0, 0, 2, 3, 4, 5, -1, -1, -1, -1,
                ],
                weights: vec![
                    0.25, 0.25, 0.25, 0.25, 0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 0.0,
                    -0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                all_dummy: false,
            },
            Case {
                name: "all_dummy_rows_m4",
                m: 4,
                loop_ids: vec![0; 16],
                grouped_ids: vec![0; 16],
                weights: vec![0.0; 16],
                all_dummy: true,
            },
        ];

        let mut rng = Lcg(0x51a7_c0de_1234_5678);
        for (fmt_label, ty) in [
            ("Q4_K", GgufType::Q4K),
            ("Q3_K", GgufType::Q3K),
            ("Q2_K", GgufType::Q2K),
        ] {
            let gu_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let up_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let dn_bytes = make_blocks(ty, d.experts * d.hidden, d.inner, &mut rng);
            let gate = upload_stack(&ctx, ty, &gu_bytes, d.experts, d.inner, d.hidden);
            let up = upload_stack(&ctx, ty, &up_bytes, d.experts, d.inner, d.hidden);
            let down = upload_stack(&ctx, ty, &dn_bytes, d.experts, d.hidden, d.inner);

            let io_loop = StepIo {
                family: io.family,
                ctx: io.ctx,
                stream: io.stream,
                weights: io.weights,
                derived: io.derived,
                product_q8: io.product_q8,
                fixup: io.fixup,
                exact: ty == GgufType::Q2K,
            };

            for case in &cases {
                let w_bytes = encode_le(&case.weights, f32::to_le_bytes);
                sc.weights
                    .write_at_enqueue(&stream, 0, &w_bytes)
                    .expect("upload weights");

                // 1. AlwaysLoop reference (F32 activations for Q2_K to match gemm_dq_mmid FP16/F32
                //    activations without spurious Q8_1 quantization noise in the reference).
                poison_scratch();
                sc.ids
                    .write_at_enqueue(&stream, 0, &encode_le(&case.loop_ids, i32::to_le_bytes))
                    .expect("upload loop ids");
                run_stacks_cuda_with_policy(
                    &io_loop,
                    [&gate, &up, &down],
                    d.experts,
                    (d, ffn::Join::Swiglu),
                    &sc,
                    &sc.ids,
                    &sc.weights,
                    None,
                    Rows::both(&x_q8, &x_f32),
                    case.m,
                    &out_buf,
                    GroupedPolicy::AlwaysLoop,
                    RoutingSpread::ExpectedUniform,
                )
                .expect("run AlwaysLoop");
                stream.synchronize().expect("sync loop");
                let out_loop = read_f32s(&stream, &out_buf, case.m * d.hidden);

                // 2. AlwaysGrouped candidate (from NaN-poisoned scratch!).
                poison_scratch();
                sc.ids
                    .write_at_enqueue(&stream, 0, &encode_le(&case.grouped_ids, i32::to_le_bytes))
                    .expect("upload grouped ids");
                run_stacks_cuda_with_policy(
                    &io,
                    [&gate, &up, &down],
                    d.experts,
                    (d, ffn::Join::Swiglu),
                    &sc,
                    &sc.ids,
                    &sc.weights,
                    None,
                    Rows::both(&x_q8, &x_f32),
                    case.m,
                    &out_buf,
                    GroupedPolicy::AlwaysGrouped,
                    RoutingSpread::ExpectedUniform,
                )
                .expect("run AlwaysGrouped");
                stream.synchronize().expect("sync grouped");
                let out_grp = read_f32s(&stream, &out_buf, case.m * d.hidden);

                let tag = format!("{fmt_label}/{}", case.name);
                if case.all_dummy {
                    assert_bits_eq_finite(&tag, &out_grp, &shared_host[..case.m * d.hidden]);
                    assert_bits_eq_finite(
                        &format!("{tag}/loop"),
                        &out_loop,
                        &shared_host[..case.m * d.hidden],
                    );
                } else {
                    assert_cross_precision_parity(&tag, &out_grp, &out_loop, bounds);
                }
            }
        }
    }

    /// Permanent CUDA regression verifying that active slots carrying non-finite weights (`NaN`)
    /// or non-finite input activations (`NaN`) propagate non-finite values explicitly rather than
    /// being silently filtered or zeroed by dummy-slot compaction, while sibling finite rows in
    /// the same batch remain finite and match `AlwaysLoop`.
    #[test]
    fn cuda_moe_grouped_active_non_finite_propagates() {
        use crate::test_parity::{CrossPrecisionBounds, assert_cross_precision_parity};

        if !device_present("cuda_moe_grouped_active_non_finite_propagates") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let alloc = OnDevice(&ctx);
        let weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");

        let d = Dims {
            hidden: 256,
            inner: 256,
            experts: 8,
            used: 4,
            gated_shared: false,
        };
        let m = 2usize;
        let sc = Scratch::new(&alloc, d, m).expect("scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(d.hidden.max(d.inner), m * d.used).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let io = StepIo {
            family: "moe_active_nan_prop",
            ctx: &ctx,
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let mut x_finite_host = vec![0.0f32; m * d.hidden];
        for (i, v) in x_finite_host.iter_mut().enumerate() {
            *v = ((i % 23) as f32 - 11.0) * 0.04;
        }
        let mut x_row0_nan_host = x_finite_host.clone();
        x_row0_nan_host[..d.hidden].fill(f32::NAN);

        let x_finite_f32 = ctx
            .upload(&encode_le(&x_finite_host, f32::to_le_bytes))
            .expect("x_finite_f32");
        let x_finite_q8 = alloc.zeroed(q8(d.hidden, m)).expect("x_finite_q8");
        CudaDev::quantize_rows(
            &io,
            x_finite_f32
                .range(0, m * d.hidden * 4)
                .expect("x_finite_f32 range"),
            x_finite_q8
                .range(0, q8(d.hidden, m))
                .expect("x_finite_q8 range"),
            d.hidden,
            m,
        )
        .expect("quantize finite x");

        let x_nan_f32 = ctx
            .upload(&encode_le(&x_row0_nan_host, f32::to_le_bytes))
            .expect("x_nan_f32");
        let x_nan_q8 = alloc.zeroed(q8(d.hidden, m)).expect("x_nan_q8");
        CudaDev::quantize_rows(
            &io,
            x_nan_f32
                .range(0, m * d.hidden * 4)
                .expect("x_nan_f32 range"),
            x_nan_q8.range(0, q8(d.hidden, m)).expect("x_nan_q8 range"),
            d.hidden,
            m,
        )
        .expect("quantize nan x");

        let mut shared_host = vec![0.0f32; m * d.hidden];
        for (i, v) in shared_host.iter_mut().enumerate() {
            *v = ((i % 19) as f32 - 9.0) * 0.025;
        }
        let shared_bytes = encode_le(&shared_host, f32::to_le_bytes);
        let out_buf = alloc.zeroed(m * d.hidden * 4).expect("out");
        let zero_gu = vec![0u8; m * d.used * 2 * d.inner * 4];
        let zero_act = vec![0u8; m * d.used * d.inner * 4];
        let zero_down = vec![0u8; m * d.used * d.hidden * 4];
        let reset_scratch = || {
            sc.gate_up
                .write_at_enqueue(&stream, 0, &zero_gu)
                .expect("zero gu");
            sc.act
                .write_at_enqueue(&stream, 0, &zero_act)
                .expect("zero act");
            sc.down
                .write_at_enqueue(&stream, 0, &zero_down)
                .expect("zero down");
            sc.shared
                .write_at_enqueue(&stream, 0, &shared_bytes)
                .expect("shared");
        };

        let bounds = CrossPrecisionBounds {
            min_ref_max_abs: 1e-3,
            min_cosine: 0.999,
            max_rms_rel_abs: 0.10,
            floor_rms_fraction: 0.05,
            min_floor: 1e-3,
            max_mean_rel_err: 0.03,
            max_rel_err: 0.15,
        };
        // Row 0: active slots 1 & 2 with zero-weight duplicate dummy slots 0, 0.
        // Row 1: sibling finite active slots 3 & 5 with zero-weight duplicate dummy slots 0, 0.
        let ids: Vec<i32> = vec![1, 2, 0, 0, 3, 5, 0, 0];
        let ids_bytes = encode_le(&ids, i32::to_le_bytes);

        let mut rng = Lcg(0x7a90_b312_9911_4401);
        for (fmt_label, ty) in [
            ("Q4_K", GgufType::Q4K),
            ("Q3_K", GgufType::Q3K),
            ("Q2_K", GgufType::Q2K),
        ] {
            let gu_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let up_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let dn_bytes = make_blocks(ty, d.experts * d.hidden, d.inner, &mut rng);
            let gate = upload_stack(&ctx, ty, &gu_bytes, d.experts, d.inner, d.hidden);
            let up = upload_stack(&ctx, ty, &up_bytes, d.experts, d.inner, d.hidden);
            let down = upload_stack(&ctx, ty, &dn_bytes, d.experts, d.hidden, d.inner);

            let io_loop = StepIo {
                family: io.family,
                ctx: io.ctx,
                stream: io.stream,
                weights: io.weights,
                derived: io.derived,
                product_q8: io.product_q8,
                fixup: io.fixup,
                exact: ty == GgufType::Q2K,
            };

            // Case 1: active slot carries NaN weight -> must stay active and propagate NaN to
            // row 0, while row 1 remains finite and matches AlwaysLoop.
            let nan_w: Vec<f32> = vec![f32::NAN, 0.5, 0.0, 0.0, 0.6, 0.4, 0.0, -0.0];
            sc.ids
                .write_at_enqueue(&stream, 0, &ids_bytes)
                .expect("upload ids");
            sc.weights
                .write_at_enqueue(&stream, 0, &encode_le(&nan_w, f32::to_le_bytes))
                .expect("upload nan_w");

            reset_scratch();
            run_stacks_cuda_with_policy(
                &io_loop,
                [&gate, &up, &down],
                d.experts,
                (d, ffn::Join::Swiglu),
                &sc,
                &sc.ids,
                &sc.weights,
                None,
                Rows::both(&x_finite_q8, &x_finite_f32),
                m,
                &out_buf,
                GroupedPolicy::AlwaysLoop,
                RoutingSpread::ExpectedUniform,
            )
            .expect("AlwaysLoop nan weight");
            stream.synchronize().expect("sync loop nan weight");
            let loop_nan_w = read_f32s(&stream, &out_buf, m * d.hidden);

            reset_scratch();
            run_stacks_cuda_with_policy(
                &io,
                [&gate, &up, &down],
                d.experts,
                (d, ffn::Join::Swiglu),
                &sc,
                &sc.ids,
                &sc.weights,
                None,
                Rows::both(&x_finite_q8, &x_finite_f32),
                m,
                &out_buf,
                GroupedPolicy::AlwaysGrouped,
                RoutingSpread::ExpectedUniform,
            )
            .expect("AlwaysGrouped nan weight");
            stream.synchronize().expect("sync grp nan weight");
            let grp_nan_w = read_f32s(&stream, &out_buf, m * d.hidden);

            assert!(
                grp_nan_w[..d.hidden].iter().all(|v| v.is_nan()),
                "{fmt_label}: active NaN weight must propagate NaN to row 0 (not silently zero)"
            );
            assert!(
                loop_nan_w[..d.hidden].iter().all(|v| v.is_nan()),
                "{fmt_label}: AlwaysLoop reference must propagate NaN weight to row 0"
            );
            assert_cross_precision_parity(
                &format!("{fmt_label}/active_nan_weight_sibling_row1"),
                &grp_nan_w[d.hidden..],
                &loop_nan_w[d.hidden..],
                bounds,
            );

            // Case 2: active row carries non-finite (NaN) input activations with finite positive
            // weights -> must propagate non-finite to row 0 while row 1 remains finite and matches.
            let finite_w: Vec<f32> = vec![0.5, 0.5, 0.0, 0.0, 0.6, 0.4, 0.0, -0.0];
            sc.weights
                .write_at_enqueue(&stream, 0, &encode_le(&finite_w, f32::to_le_bytes))
                .expect("upload finite_w");

            reset_scratch();
            run_stacks_cuda_with_policy(
                &io_loop,
                [&gate, &up, &down],
                d.experts,
                (d, ffn::Join::Swiglu),
                &sc,
                &sc.ids,
                &sc.weights,
                None,
                Rows::both(&x_nan_q8, &x_nan_f32),
                m,
                &out_buf,
                GroupedPolicy::AlwaysLoop,
                RoutingSpread::ExpectedUniform,
            )
            .expect("AlwaysLoop nan input");
            stream.synchronize().expect("sync loop nan input");
            let loop_nan_x = read_f32s(&stream, &out_buf, m * d.hidden);

            reset_scratch();
            run_stacks_cuda_with_policy(
                &io,
                [&gate, &up, &down],
                d.experts,
                (d, ffn::Join::Swiglu),
                &sc,
                &sc.ids,
                &sc.weights,
                None,
                Rows::both(&x_nan_q8, &x_nan_f32),
                m,
                &out_buf,
                GroupedPolicy::AlwaysGrouped,
                RoutingSpread::ExpectedUniform,
            )
            .expect("AlwaysGrouped nan input");
            stream.synchronize().expect("sync grp nan input");
            let grp_nan_x = read_f32s(&stream, &out_buf, m * d.hidden);

            assert!(
                grp_nan_x[..d.hidden].iter().all(|v| !v.is_finite()),
                "{fmt_label}: active NaN input must propagate non-finite to row 0 (not silently zero)"
            );
            assert_cross_precision_parity(
                &format!("{fmt_label}/active_nan_input_sibling_row1"),
                &grp_nan_x[d.hidden..],
                &loop_nan_x[d.hidden..],
                bounds,
            );
        }
    }

    #[test]
    fn cuda_fused_moe_swiglu_covers_window_formats_and_matches_unfused() {
        use crate::test_parity::assert_cross_precision_parity;

        if !device_present("cuda_fused_moe_swiglu_covers_window_formats_and_matches_unfused") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let alloc = OnDevice(&ctx);
        let weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");

        let d = Dims {
            hidden: 256,
            inner: 256,
            experts: 8,
            used: 4,
            gated_shared: false,
        };
        let max_m = 2usize;
        let sc = Scratch::new(&alloc, d, max_m).expect("scratch");
        let product_q8 = alloc
            .zeroed(product_q8_bytes(d.hidden.max(d.inner), max_m * d.used).expect("pq8"))
            .expect("product_q8");
        let fixup = alloc
            .zeroed(ctx.gemm_q_fixup_bytes().expect("fixup bytes"))
            .expect("fixup");
        let io = StepIo {
            family: "moe_window_fused",
            ctx: &ctx,
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let x_host: Vec<f32> = (0..max_m * d.hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();
        let x_f32 = ctx
            .upload(&encode_le(&x_host, f32::to_le_bytes))
            .expect("x_f32");
        let x_q8 = alloc.zeroed(q8(d.hidden, max_m)).expect("x_q8");
        CudaDev::quantize_rows(
            &io,
            x_f32.range(0, max_m * d.hidden * 4).expect("x_f32 range"),
            x_q8.range(0, q8(d.hidden, max_m)).expect("x_q8 range"),
            d.hidden,
            max_m,
        )
        .expect("quantize x");

        let shared_host: Vec<f32> = (0..max_m * d.hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.025)
            .collect();
        let shared_bytes = encode_le(&shared_host, f32::to_le_bytes);
        let out_buf = alloc.zeroed(max_m * d.hidden * 4).expect("out");

        let ids_host: Vec<i32> = vec![0, 3, 5, 7, 1, 2, 4, 6];
        let weights_host: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25];
        sc.ids
            .write_at_enqueue(&stream, 0, &encode_le(&ids_host, i32::to_le_bytes))
            .expect("ids");
        sc.weights
            .write_at_enqueue(&stream, 0, &encode_le(&weights_host, f32::to_le_bytes))
            .expect("weights");

        let nan_gu = encode_le(
            &vec![f32::NAN; max_m * d.used * 2 * d.inner],
            f32::to_le_bytes,
        );
        let nan_act = encode_le(&vec![f32::NAN; max_m * d.used * d.inner], f32::to_le_bytes);
        let nan_down = encode_le(&vec![f32::NAN; max_m * d.used * d.hidden], f32::to_le_bytes);
        let nan_out = encode_le(&vec![f32::NAN; max_m * d.hidden], f32::to_le_bytes);
        let poison = || {
            sc.gate_up
                .write_at_enqueue(&stream, 0, &nan_gu)
                .expect("poison gu");
            sc.act
                .write_at_enqueue(&stream, 0, &nan_act)
                .expect("poison act");
            sc.down
                .write_at_enqueue(&stream, 0, &nan_down)
                .expect("poison down");
            sc.shared
                .write_at_enqueue(&stream, 0, &shared_bytes)
                .expect("shared");
            out_buf
                .write_at_enqueue(&stream, 0, &nan_out)
                .expect("poison out");
        };

        let bounds = crate::test_parity::CrossPrecisionBounds {
            min_ref_max_abs: 1e-4,
            min_cosine: 0.99999,
            max_rms_rel_abs: 1e-3,
            floor_rms_fraction: 0.05,
            min_floor: 1e-4,
            max_mean_rel_err: 1e-3,
            max_rel_err: 5e-3,
        };

        let mut rng = Lcg(0x701d_0001_2026_1216);
        // Covers the six current Window formats plus promoted IQ3_XXS and IQ4_XS.
        let routed_types = [
            GgufType::Q40,
            GgufType::Q5K,
            GgufType::Q3K,
            GgufType::Q2K,
            GgufType::Iq3Xxs,
            GgufType::Iq3S,
            GgufType::Iq4Xs,
            GgufType::Iq1M,
        ];
        for ty in routed_types {
            let gu_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let up_bytes = make_blocks(ty, d.experts * d.inner, d.hidden, &mut rng);
            let dn_bytes = make_blocks(ty, d.experts * d.hidden, d.inner, &mut rng);
            let gate = upload_stack(&ctx, ty, &gu_bytes, d.experts, d.inner, d.hidden);
            let up = upload_stack(&ctx, ty, &up_bytes, d.experts, d.inner, d.hidden);
            let down = upload_stack(&ctx, ty, &dn_bytes, d.experts, d.inner, d.hidden);

            assert!(fused_swiglu_weights_match(&gate, &up), "{ty:?}");
            if ty == GgufType::Q40 {
                let factored =
                    upload_stack(&ctx, ty, &up_bytes, d.experts * 2, d.inner / 2, d.hidden);
                assert!(
                    !fused_swiglu_weights_match(&gate, &factored),
                    "equal total n_rows with distinct expert stack depths must not match"
                );
            }
            assert_eq!(
                fused_swiglu_serves_weights(&gate, &up),
                fused_moe_swiglu_enabled(),
                "{ty:?}"
            );
            assert_eq!(
                cuda_stack_profile(&ctx, &up).fused_swiglu_capable,
                fused_moe_swiglu_enabled(),
                "{ty:?} profile"
            );

            for m in [1usize, 2usize] {
                let decision = GroupedPolicy::AlwaysLoop.decide(&MoeDispatchQuery {
                    exact: false,
                    m,
                    hidden: d.hidden,
                    inner: d.inner,
                    n_experts: d.experts,
                    used: d.used,
                    fused_swiglu_join: true,
                    gate: cuda_stack_profile(&ctx, &gate),
                    up: cuda_stack_profile(&ctx, &up),
                    down: cuda_stack_profile(&ctx, &down),
                    spread: RoutingSpread::ExpectedUniform,
                    residency: ExpertResidency::Resident,
                    workspace_preallocated: true,
                });

                let run_mode = |fused: bool| {
                    poison();
                    run_stacks_down_cuda_with_decision_mode(
                        &io,
                        [&gate, &up, &down],
                        d.experts,
                        (d, ffn::Join::Swiglu),
                        &sc,
                        &sc.ids,
                        Some(&sc.weights),
                        Rows::both(&x_q8, &x_f32),
                        m,
                        decision,
                        fused,
                        None,
                    )
                    .expect("run down");
                    CudaDev::moe_combine(
                        &io,
                        CombineDims {
                            m,
                            n: d.hidden,
                            top_k: d.used,
                            ld_down: d.hidden,
                        },
                        sc.shared.range(0, m * d.hidden * 4).expect("shared"),
                        sc.down.range(0, m * d.used * d.hidden * 4).expect("down"),
                        sc.weights.range(0, m * d.used * 4).expect("weights"),
                        None,
                        out_buf.range(0, m * d.hidden * 4).expect("out"),
                    )
                    .expect("combine");
                    stream.synchronize().expect("sync");
                    let gu_vals = read_f32s(&stream, &sc.gate_up, m * d.used * 2 * d.inner);
                    (read_f32s(&stream, &out_buf, m * d.hidden), gu_vals)
                };

                let (out_unfused, gu_unfused) = run_mode(false);
                assert!(
                    gu_unfused.iter().all(|v| v.is_finite()),
                    "unfused path must populate sc.gate_up for {ty:?} m={m}"
                );
                let (out_fused, gu_fused) = run_mode(true);
                if fused_moe_swiglu_enabled() {
                    assert!(
                        gu_fused.iter().all(|v| v.is_nan()),
                        "fused path must bypass sc.gate_up writes for {ty:?} m={m}"
                    );
                }
                assert_cross_precision_parity(
                    &format!("window_fused_vs_unfused_{ty:?}_m{m}"),
                    &out_fused,
                    &out_unfused,
                    bounds,
                );
            }
        }
    }
}

#[cfg(test)]
mod exact_batch_contract_tests {
    use super::*;

    #[test]
    fn grouped_and_fused_moe_boundaries_stay_above_the_exact_row_contract() {
        assert_eq!(GROUPED_FROM, EXACT_BATCH_ROWS + 1);
        const {
            assert!(GROUPED_FROM > 8);
        }
        assert_eq!(EXACT_BATCH_ROWS, 8);
    }
}
