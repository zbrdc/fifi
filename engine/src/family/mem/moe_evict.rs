//! Shared cost-bounded, phase-aware physical expert eviction controller (`family::mem`).
//!
//! Consumes epoch-aggregated routed-MoE heat from [`MoeHeatEpochTracker`] and live memory
//! pressure demands across every MoE family (Qwen3.6, Raon-1, Inkling-2) without assuming a fixed
//! eviction percentage across architectures.
//!
//! Design invariants:
//! 1. **Demand-driven**: when `deficit_bytes == 0`, never evicts additional experts; when slack
//!    VRAM exceeds the hysteresis deadband, restores hottest evicted experts back into VRAM.
//! 2. **Cost-bounded, not percentage-bounded**: bounds cumulative projected decode reload latency
//!    (`us/token`, default `150 us/tok` = `0.15 ms/tok`) using actual per-layer expert byte sizes
//!    and EWMA-calibrated physical PCIe reload throughput, plus a hard safety cap per layer.
//! 3. **Separate prefill protection & hysteresis**: independently models batch-deduplicated prefill
//!    PCIe traffic per 1,000 prefill tokens, protects prefill-hot experts when long-context
//!    prefill is active, and enforces minimum resident/evicted dwell epochs against oscillation.
//! 4. **No visit-multiplicity double-counting**: looped architectures (e.g. Inkling-2's 48 visits
//!    over 24 physical layers) already accumulate every routed visit in `decode_counts` and
//!    `prefill_counts`; long-run rates divide by normalized true tokens directly, and per-visit
//!    EMAs are converted to per-token rates using the empirical layer visit multiplicity
//!    `layer_tokens[L] / normalized_tokens` without multiplying already-accumulated counts again.

use std::sync::Arc;
use std::time::Instant;

use crate::EngError;
use crate::family::expert_bank::HeterogeneousBankGeometry;
use crate::family::mem::moe_heat::{MoeHeatEpochTracker, MoeHeatGeometry};
use crate::family::mem::resource_cost::{
    ColdReloadRequest, ContentionState, CostShadowAuditor, ExpertReplacementRequest, HardwareClass,
    MemoryHeadroomInput, OperationCostEstimate, PcieLinkState, ResourceCostEstimator,
    SharedResourceCost, TransferChannel, cost_model_shadow_enabled_from_env,
};

const ENV_EVICT_ENABLE: &str = "FIFI_MOE_EVICT";
const ENV_DECODE_BUDGET_US: &str = "FIFI_MOE_EVICT_DECODE_BUDGET_US";
const ENV_PREFILL_BUDGET_MIB_PER_K: &str = "FIFI_MOE_EVICT_PREFILL_BUDGET_MIB_PER_K";
const ENV_MAX_PCT: &str = "FIFI_MOE_EVICT_MAX_PCT";
const ENV_MAX_LAYERS_PCT: &str = "FIFI_MOE_EVICT_MAX_LAYERS_PCT";
const ENV_USE_MAILBOX: &str = "FIFI_MOE_EVICT_MAILBOX";
const ENV_POLICY: &str = "FIFI_MOE_EVICT_POLICY";
const ENV_SWAP_MIN_DWELL: &str = "FIFI_MOE_EVICT_SWAP_MIN_DWELL";
const ENV_SWAP_RATIO: &str = "FIFI_MOE_EVICT_SWAP_RATIO";
const ENV_MAX_SWAPS: &str = "FIFI_MOE_EVICT_MAX_SWAPS";
const ENV_SWAP_INTERVAL: &str = "FIFI_MOE_EVICT_SWAP_INTERVAL";
const ENV_ASYNC_STAGE: &str = "FIFI_MOE_EVICT_ASYNC_STAGE";
const ENV_UNIFIED_COST: &str = "FIFI_MOE_EVICT_UNIFIED_COST";
const ENV_LOW_VRAM_SHRINK: &str = "FIFI_MOE_EVICT_LOW_VRAM_SHRINK";

/// Default minimum dwell epochs before an expert participates in a zero-net-VRAM swap.
pub(crate) const DEFAULT_MIN_SWAP_DWELL_EPOCHS: u64 = 2;
/// Default minimum epoch interval between successive batched in-place rebalances (amortizes
/// swap cadence and prevents per-epoch churn).
pub(crate) const DEFAULT_SWAP_MIN_EPOCH_INTERVAL: u64 = 4;
/// Default hysteresis advantage ratio (`1.5x`) required to promote an evicted expert over a
/// resident expert in-place.
pub(crate) const DEFAULT_SWAP_HYSTERESIS_RATIO: f64 = 1.5;
/// Default payback horizon (in epochs) over which `CostAware` requires avoided PCIe reload bytes
/// to strictly exceed the 1x promotion transfer cost.
pub(crate) const DEFAULT_SWAP_PAYBACK_EPOCHS: f64 = 4.0;
/// Default cap on in-place slot swaps per compacted layer per heat epoch.
pub(crate) const DEFAULT_MAX_SWAPS_PER_LAYER_PER_EPOCH: usize = 4;
/// Conservative prior fraction of cold-expert H2D latency hidden by E2 async double-buffering
/// when evaluating exposed reload savings before empirical overlap samples arrive.
const DEFAULT_E2_ASYNC_OVERLAP_PRIOR: f64 = 0.65;

/// Base stream-synchronization disruption (`ms`) per active session for an in-place swap batch:
/// GPU-only event fencing on E1.2 async swaps (`0.01 ms`) vs blocking sync swaps (`0.08 ms`).
#[inline]
const fn swap_disruption_base_ms(async_cold_staging_active: bool) -> f64 {
    if async_cold_staging_active {
        0.01
    } else {
        0.08
    }
}

/// Residency replacement policy for already-compacted layers (`FIFI_MOE_EVICT_POLICY`).
///
/// Default is [`Self::Static`] (no runtime slot replacement; preserves existing behavior until
/// adaptive replacement is qualified). Non-static policies perform zero-net-VRAM in-place slot
/// swaps inside already-compacted [`ExpertBank`]s without allocating VRAM or invalidating graphs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MoeEvictPolicy {
    /// Keep initial compacted residency until pressure eviction or idle slack restoration.
    #[default]
    Static,
    /// Promote most recently accessed evicted experts over stalest resident experts.
    Lru,
    /// Promote highest decayed token-frequency (`decode_ema + prefill_ema`) evicted experts.
    DecayedLfu,
    /// Separate prefill vs. decode demand (empirical chunk presence during prefill; decode EMA
    /// during decode).
    PhaseAware,
    /// Promote only when expected avoided PCIe transfer bytes over `swap_payback_epochs` strictly
    /// exceed the 1x promotion transfer cost, combining phase-aware empirical chunk probability
    /// and recent decode reload rate.
    CostAware,
    /// Dynamically resolve policy, cadence, per-epoch swap cap, and unified cost gating from
    /// hardware topology, workload phase/concurrency, KV pressure, and measured transfer costs.
    Auto,
}

impl MoeEvictPolicy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Lru => "lru",
            Self::DecayedLfu => "decayed_lfu",
            Self::PhaseAware => "phase_aware",
            Self::CostAware => "cost_aware",
            Self::Auto => "auto",
        }
    }

    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "static" => Ok(Self::Static),
            "lru" => Ok(Self::Lru),
            "decayed_lfu" | "lfu" => Ok(Self::DecayedLfu),
            "phase_aware" | "phase" => Ok(Self::PhaseAware),
            "cost_aware" | "cost" => Ok(Self::CostAware),
            "auto" | "adaptive" => Ok(Self::Auto),
            other => Err(bad_request(format!(
                "{ENV_POLICY}={other:?} is invalid (use static, lru, decayed_lfu, phase_aware, cost_aware, or auto)"
            ))),
        }
    }
}

/// Calibrated policy parameters governing noise floors, hysteresis, and contention cutoffs in
/// [`MoeEvictController`]. Seeded from measured [`HardwareClass`] and negotiated [`PcieLinkState`]
/// rather than permanent universal constants, while retaining deterministic defaults for debugging
/// and numerical qualification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CalibratedPolicyParams {
    /// Minimum host backing read size (`bytes`) accepted as a non-noise timing sample.
    pub(crate) backing_read_min_bytes: u64,
    /// Minimum host backing read duration (`us`) accepted as a non-noise timing sample.
    pub(crate) backing_read_min_elapsed_us: u64,
    /// Bandwidth threshold (`GB/s`) below which consecutive host reads indicate cold NVMe backing.
    pub(crate) nvme_detect_below_gb_s: f64,
    /// Bandwidth threshold (`GB/s`) at or above which consecutive host reads indicate warm host RAM.
    pub(crate) ram_recover_above_gb_s: f64,
    /// Consecutive samples required across a threshold before flipping backing classification.
    pub(crate) backing_hysteresis_streak: u8,
    /// Active-session threshold classifying the server as heavily contended.
    pub(crate) contended_sessions_threshold: usize,
    /// Active-session threshold classifying the server as moderately loaded.
    pub(crate) moderate_sessions_threshold: usize,
    /// KV pool utilization fraction classifying the server as heavily contended.
    pub(crate) contended_kv_pressure: f64,
    /// KV pool utilization fraction classifying the server as moderately loaded.
    pub(crate) moderate_kv_pressure: f64,
    /// Evicted-expert fraction above which rebalance caps tighten conservatively.
    pub(crate) high_eviction_ratio_threshold: f64,
    /// Effective PCIe H2D throughput (`GB/s`) below which warm-RAM traffic prefers `PhaseAware`
    /// PCIe byte reduction over standard `CostAware`.
    pub(crate) narrow_pcie_gb_s_threshold: f64,
}

impl Default for CalibratedPolicyParams {
    fn default() -> Self {
        Self {
            backing_read_min_bytes: 64 << 10,
            backing_read_min_elapsed_us: 10,
            nvme_detect_below_gb_s: 8.0,
            ram_recover_above_gb_s: 12.0,
            backing_hysteresis_streak: 2,
            contended_sessions_threshold: 8,
            moderate_sessions_threshold: 2,
            contended_kv_pressure: 0.85,
            moderate_kv_pressure: 0.55,
            high_eviction_ratio_threshold: 0.10,
            narrow_pcie_gb_s_threshold: 8.0,
        }
    }
}

impl CalibratedPolicyParams {
    /// Derives calibrated noise floors and thresholds from hardware class and negotiated PCIe link.
    pub(crate) fn for_hardware(hardware: HardwareClass, link: Option<PcieLinkState>) -> Self {
        let mut params = Self::default();
        match hardware {
            HardwareClass::IntegratedCuda => {
                // Integrated/shared-DRAM paths have lower nominal memcpy ceilings than workstation DDR5.
                params.nvme_detect_below_gb_s = 4.0;
                params.ram_recover_above_gb_s = 7.0;
                params.contended_sessions_threshold = 4;
            }
            HardwareClass::UnifiedMlx => {
                params.nvme_detect_below_gb_s = 6.0;
                params.ram_recover_above_gb_s = 10.0;
            }
            HardwareClass::DiscreteCuda => {
                if let Some(l) = link {
                    let eff = l.estimated_effective_gb_s();
                    if eff.is_finite() && eff > 0.0 && eff < params.narrow_pcie_gb_s_threshold {
                        // Narrow PCIe link (e.g., laptop Gen1/Gen2/x4): widen hysteresis slightly
                        // to avoid flapping on bursty transfers.
                        params.backing_hysteresis_streak = 3;
                    }
                }
            }
            HardwareClass::CpuHost | HardwareClass::Custom(_) => {}
        }
        params
    }
}

/// Live runtime execution context passed into [`MoeEvictController`] rebalance planning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RebalanceContext {
    pub(crate) is_prefill: bool,
    pub(crate) active_sessions: usize,
    pub(crate) async_cold_staging_active: bool,
    pub(crate) backing_is_nvme: bool,
    pub(crate) contention: ContentionState,
    /// KV pressure / pool utilization fraction in `[0.0, 1.0]`.
    pub(crate) kv_pressure_ratio: f64,
}

impl RebalanceContext {
    pub(crate) fn from_runtime(
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
        backing_is_nvme: bool,
        storage_degraded: bool,
        kv_pressure_ratio: f64,
    ) -> Self {
        Self::from_runtime_with_params(
            is_prefill,
            active_sessions,
            async_cold_staging_active,
            backing_is_nvme,
            storage_degraded,
            kv_pressure_ratio,
            CalibratedPolicyParams::default(),
        )
    }

    pub(crate) fn from_runtime_with_params(
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
        backing_is_nvme: bool,
        storage_degraded: bool,
        kv_pressure_ratio: f64,
        params: CalibratedPolicyParams,
    ) -> Self {
        let sessions = active_sessions.max(1);
        let pressure = if kv_pressure_ratio.is_finite() {
            kv_pressure_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let contention = if storage_degraded {
            ContentionState::Degraded
        } else if sessions >= params.contended_sessions_threshold
            || pressure >= params.contended_kv_pressure
        {
            ContentionState::Contended
        } else if sessions >= params.moderate_sessions_threshold
            || pressure >= params.moderate_kv_pressure
        {
            ContentionState::Moderate
        } else {
            ContentionState::Idle
        };
        Self {
            is_prefill,
            active_sessions: sessions,
            async_cold_staging_active,
            backing_is_nvme,
            contention,
            kv_pressure_ratio: pressure,
        }
    }
}

/// Effective resolved rebalance policy, cadence, cap, and cost-gating parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EffectiveRebalanceDecision {
    pub(crate) policy: MoeEvictPolicy,
    pub(crate) use_unified_cost_gate: bool,
    pub(crate) min_epoch_interval: u64,
    pub(crate) max_swaps_per_layer: usize,
    pub(crate) backing_is_nvme: bool,
}

/// Default decode reload latency budget (`150 us/token` = `0.15 ms/token`).
pub(crate) const DEFAULT_DECODE_RELOAD_BUDGET_US_PER_TOKEN: f64 = 150.0;
/// Default prefill PCIe reload budget (`192 MiB` per 1,000 prefill tokens, ~10 ms/1K @ 20 GB/s).
pub(crate) const DEFAULT_PREFILL_PCIE_BUDGET_BYTES_PER_K_TOKENS: u64 = 192 << 20;
/// Hard per-layer eviction cap (`25%` of experts in any single layer).
pub(crate) const DEFAULT_MAX_EVICT_PCT: u8 = 25;
/// Default maximum fraction of routed layers that may hold evicted experts (`25%`, min 2 layers),
/// preventing wide prefill-staging scatter across untouched layers under memory pressure.
pub(crate) const DEFAULT_MAX_EVICTED_LAYERS_PCT: u8 = 25;
/// Hard upper bound accepted by configuration validation (`50%`).
pub(crate) const HARD_MAX_EVICT_PCT: u8 = 50;
/// Default minimum completed heat epochs before live eviction decisions fire.
pub(crate) const DEFAULT_MIN_EPOCHS_BEFORE_EVICT: u64 = 4;
/// Default minimum epochs an expert stays evicted before normal hysteresis restoration.
pub(crate) const DEFAULT_MIN_EVICT_DWELL_EPOCHS: u64 = 4;
/// Default minimum epochs a restored expert stays resident before re-eviction.
pub(crate) const DEFAULT_MIN_RESIDENT_DWELL_EPOCHS: u64 = 4;
/// Default slack headroom multiplier required to restore an evicted expert (`1.5x`).
pub(crate) const DEFAULT_RESTORE_HEADROOM_RATIO: f64 = 1.5;
/// Default staging/bounce buffer VRAM reserved whenever at least one expert is evicted (`64 MiB`).
pub(crate) const DEFAULT_STAGING_RESERVE_BYTES: u64 = 64 << 20;
/// Minimum free VRAM headroom required before using the fast D2D compaction path (`64 MiB`).
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) const D2D_COMPACT_HEADROOM_BYTES: u64 = 64 << 20;
/// Minimum free VRAM headroom required for an explicitly armed low-VRAM host-staged shrink
/// (`FIFI_MOE_EVICT_LOW_VRAM_SHRINK=1`, `16 MiB`).
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) const LOW_VRAM_SHRINK_HEADROOM_BYTES: u64 = 16 << 20;
/// Default EWMA smoothing factor for physical PCIe bandwidth calibration.
pub(crate) const DEFAULT_PCIE_EWMA_ALPHA: f64 = 0.2;
/// Default initial nominal PCIe H2D prior (`16.0 GB/s`) before topology or live sample
/// calibration lands.
const DEFAULT_NOMINAL_PCIE_GB_S: f64 = 16.0;
/// Minimum clamped PCIe bandwidth (`0.5 GB/s` = `500 B/us`) against pathological timer jitter.
const MIN_OBSERVED_PCIE_GB_S: f64 = 0.5;
/// Maximum clamped PCIe bandwidth (`128.0 GB/s` = `128_000 B/us`) against sub-us clock skew.
const MAX_OBSERVED_PCIE_GB_S: f64 = 128.0;

fn bad_request(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("moe_evict: {}", msg.into()))
}

/// Routed expert feed-forward activation and weight layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeActivationKind {
    /// SwiGLU routed experts (`gate` + `up` -> SiLU * `up` -> `down`).
    Swiglu,
    /// Situ routed expert blocks.
    Situ,
    /// Other family-specific packed routed expert layout.
    Other,
}

/// Execution host managing KV growth, Honeycomb reclamation, and calm-window restoration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeExecutionHost {
    /// Shared `PooledStepHost` over `LoopStep` with `StepProgressiveKvCoordinator` (`sessions > 1`).
    PooledLoopStep,
    /// Single-session `LoopStep` / `SerialDecode` host (`sessions <= 1`).
    SoloLoopStep,
    /// Family-owned or alternative host outside shared pooled `LoopStep` arbitration.
    Other,
}

/// Cold-expert staging backend backing evicted-expert reload transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeColdStagingBackend {
    /// Default fixed-slot `ColdStageBank` double-buffered staging.
    FixedColdStageBank,
    /// Opt-in variable-stride `RawStagePool` (`FIFI_EXPERT_RAW_STAGE_POOL=1`).
    RawStagePool,
}

/// Structural compatibility inputs for adaptive MoE expert residency.
///
/// Captures routed expert layout, routing cardinality, execution host, progressive-KV
/// coordination, and cold-staging mechanism without using attention geometry as a proxy for
/// model identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeEvictStructuralProfile {
    /// Routed MoE layers eligible for block-granular compaction.
    pub(crate) routed_layers: usize,
    /// Total routed experts per MoE layer.
    pub(crate) experts_per_layer: usize,
    /// Active routed experts selected per token (`top_k`).
    pub(crate) top_k: usize,
    /// Routed block activation and weight layout.
    pub(crate) activation: MoeActivationKind,
    /// Whether a gated shared expert runs alongside routed experts.
    pub(crate) has_gated_shared_expert: bool,
    /// Execution host managing session concurrency, KV growth, and calm windows.
    pub(crate) execution_host: MoeExecutionHost,
    /// Active cold-staging backend.
    pub(crate) staging_backend: MoeColdStagingBackend,
    /// Whether shared progressive KV coordination (`FIFI_STEP_PROGRESSIVE_KV`) is active.
    pub(crate) progressive_kv_active: bool,
}

impl MoeEvictStructuralProfile {
    /// Structural profile for the shared Qwen routed-expert `LoopStep` path.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn qwen_routed_step(
        routed_layers: usize,
        experts_per_layer: usize,
        top_k: usize,
        pooled: bool,
    ) -> Self {
        Self {
            routed_layers,
            experts_per_layer,
            top_k,
            activation: MoeActivationKind::Swiglu,
            has_gated_shared_expert: true,
            execution_host: if pooled {
                MoeExecutionHost::PooledLoopStep
            } else {
                MoeExecutionHost::SoloLoopStep
            },
            staging_backend: MoeColdStagingBackend::FixedColdStageBank,
            progressive_kv_active: true,
        }
    }

    /// Structural profile for the Raon-1 routed-expert `LoopStep` path.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn raon_routed_step(
        routed_layers: usize,
        experts_per_layer: usize,
        top_k: usize,
        pooled: bool,
    ) -> Self {
        Self {
            routed_layers,
            experts_per_layer,
            top_k,
            activation: MoeActivationKind::Situ,
            has_gated_shared_expert: false,
            execution_host: if pooled {
                MoeExecutionHost::PooledLoopStep
            } else {
                MoeExecutionHost::SoloLoopStep
            },
            staging_backend: MoeColdStagingBackend::FixedColdStageBank,
            progressive_kv_active: true,
        }
    }

    /// Structural profile for packed routed-expert hosts outside shared pooled `LoopStep`.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn packed_other(
        routed_layers: usize,
        experts_per_layer: usize,
        top_k: usize,
    ) -> Self {
        Self {
            routed_layers,
            experts_per_layer,
            top_k,
            activation: MoeActivationKind::Other,
            has_gated_shared_expert: false,
            execution_host: MoeExecutionHost::Other,
            staging_backend: MoeColdStagingBackend::FixedColdStageBank,
            progressive_kv_active: false,
        }
    }

    /// Returns a copy with `staging_backend` updated from the resolved staging environment.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn with_staging_backend(
        mut self,
        staging_backend: MoeColdStagingBackend,
    ) -> Self {
        self.staging_backend = staging_backend;
        self
    }

    /// Returns a copy with `progressive_kv_active` updated from resolved progressive-KV state.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn with_progressive_kv(mut self, progressive_kv_active: bool) -> Self {
        self.progressive_kv_active = progressive_kv_active;
        self
    }

    /// True when routed layer and expert cardinality can participate in block-granular eviction.
    pub(crate) const fn is_structurally_compatible(self) -> bool {
        self.routed_layers > 0
            && self.experts_per_layer > 1
            && self.top_k > 0
            && self.top_k < self.experts_per_layer
    }
}

/// Parses a `"major.minor"` compute-capability string from [`crate::family::execution_identity::DeviceRef`].
pub(crate) fn parse_compute_capability(raw: Option<&str>) -> Option<(u32, u32)> {
    let text = raw?.trim();
    let (maj, min) = text.split_once('.')?;
    let major = maj.parse::<u32>().ok()?;
    let minor = min.parse::<u32>().ok()?;
    (major > 0).then_some((major, minor))
}

/// Runtime hardware and startup-memory feasibility inputs for adaptive MoE residency.
///
/// Consumes authoritative [`crate::family::execution_identity::DeviceRef`] plus context
/// memory-domain and startup-fit observations instead of introducing a separate device-facts type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeEvictRuntimeFeasibility {
    /// True on discrete NVIDIA CUDA GPUs (`!ctx.is_integrated()`).
    pub(crate) discrete_cuda: bool,
    /// CUDA compute capability `(major, minor)` resolved from `DeviceRef::compute_capability`.
    pub(crate) compute_capability: Option<(u32, u32)>,
    /// True when startup VRAM fits full-residency boot without forcing initial eviction or host
    /// spillover (`FullDirect` boot, compacting only under live memory pressure).
    pub(crate) fits_full_residency_boot: bool,
    /// True when an incompatible execution path or explicit override is active (e.g. `dflash2`,
    /// explicit `FIFI_HOST_EXPERT_BYTES > 0`, or non-GPU `FIFI_MOE_HEAT_TELEMETRY`).
    pub(crate) incompatible_path: bool,
}

impl MoeEvictRuntimeFeasibility {
    /// Builds runtime feasibility inputs from an authoritative [`crate::family::execution_identity::DeviceRef`].
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn from_device_ref(
        device: &crate::family::execution_identity::DeviceRef,
        discrete_cuda: bool,
        fits_full_residency_boot: bool,
        incompatible_path: bool,
    ) -> Self {
        Self {
            discrete_cuda,
            compute_capability: parse_compute_capability(device.compute_capability.as_deref()),
            fits_full_residency_boot,
            incompatible_path,
        }
    }

    /// Queries authoritative `DeviceRef`, memory domain, and environment compatibility from a live
    /// CUDA context.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn from_cuda_context(
        ctx: &crate::kernels::cuda::CudaContext,
        fits_full_residency_boot: bool,
        extra_incompatible_path: bool,
    ) -> Result<Self, EngError> {
        let discrete_cuda = !ctx.is_integrated()?;
        let device = ctx.device_ref()?;
        let env_incompatible = auto_evict_env_incompatible()?;
        Ok(Self::from_device_ref(
            device,
            discrete_cuda,
            fits_full_residency_boot,
            extra_incompatible_path || env_incompatible,
        ))
    }

    /// True when `DeviceRef` reports an Ampere (`sm_80`) or newer CUDA architecture.
    pub(crate) const fn is_ampere_or_newer(self) -> bool {
        match self.compute_capability {
            Some((major, _)) => major >= 8,
            None => false,
        }
    }

    /// True when runtime hardware and startup memory can support automatic `FIFI_MOE_EVICT`.
    pub(crate) const fn is_runtime_feasible_for_auto_evict(self) -> bool {
        self.discrete_cuda
            && self.is_ampere_or_newer()
            && self.fits_full_residency_boot
            && !self.incompatible_path
    }

    /// True when runtime hardware can support automatic `MoeEvictPolicy::Auto` when active.
    pub(crate) const fn is_runtime_feasible_for_auto_policy(self) -> bool {
        self.discrete_cuda && self.is_ampere_or_newer() && !self.incompatible_path
    }
}

/// Audited qualification envelope governing automatic `FIFI_MOE_EVICT` and `FIFI_MOE_EVICT_POLICY`
/// defaults when unset.
///
/// Qualification is never inferred from geometric similarity alone: each variant names an explicit
/// audited operating envelope whose structural and runtime invariants must all hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeEvictQualificationEnvelope {
    /// Audited discrete Ampere+ pooled `LoopStep` Qwen3.6-35B-A3B envelope: 40 routed SwiGLU
    /// layers, 256 experts/layer, `top_k = 8`, gated shared expert, `PooledLoopStep` with active
    /// `StepProgressiveKvCoordinator`, and default fixed `ColdStageBank` staging. Authorizes
    /// automatic `FIFI_MOE_EVICT` and `FIFI_MOE_EVICT_POLICY=auto` on that exact envelope while
    /// keeping solo starts and opt-in `RawStagePool` default-off for `FIFI_MOE_EVICT` (retaining
    /// automatic `Auto` policy when explicitly armed with `FIFI_MOE_EVICT=1`).
    PooledSwigluCompactedQualified,
    /// Audited for automatic `MoeEvictPolicy::Auto` when explicitly armed (`FIFI_MOE_EVICT=1`),
    /// keeping unset `FIFI_MOE_EVICT` default-off.
    #[cfg(test)]
    PolicyAutoOnly,
    /// Unqualified for automatic enablement or automatic policy promotion (opt-in `Static` only).
    Unqualified,
}

impl MoeEvictQualificationEnvelope {
    /// True when this audited qualification envelope authorizes default-on `FIFI_MOE_EVICT` for
    /// `structural`.
    pub(crate) const fn authorizes_automatic_evict(
        self,
        structural: MoeEvictStructuralProfile,
    ) -> bool {
        match self {
            Self::PooledSwigluCompactedQualified => {
                structural.is_structurally_compatible()
                    && matches!(structural.activation, MoeActivationKind::Swiglu)
                    && structural.has_gated_shared_expert
                    && matches!(structural.execution_host, MoeExecutionHost::PooledLoopStep)
                    && matches!(
                        structural.staging_backend,
                        MoeColdStagingBackend::FixedColdStageBank
                    )
                    && structural.progressive_kv_active
                    && structural.routed_layers == 40
                    && structural.experts_per_layer == 256
                    && structural.top_k == 8
            }
            #[cfg(test)]
            Self::PolicyAutoOnly => false,
            Self::Unqualified => false,
        }
    }

    /// True when this audited qualification envelope authorizes automatic `MoeEvictPolicy::Auto`
    /// whenever eviction is active on `structural`.
    pub(crate) const fn authorizes_automatic_policy(
        self,
        structural: MoeEvictStructuralProfile,
    ) -> bool {
        match self {
            Self::PooledSwigluCompactedQualified => {
                structural.is_structurally_compatible()
                    && matches!(structural.activation, MoeActivationKind::Swiglu)
                    && structural.has_gated_shared_expert
                    && structural.routed_layers == 40
                    && structural.experts_per_layer == 256
                    && structural.top_k == 8
            }
            #[cfg(test)]
            Self::PolicyAutoOnly => structural.is_structurally_compatible(),
            Self::Unqualified => false,
        }
    }
}

/// Complete capability and qualification descriptor separating structural compatibility, runtime
/// feasibility, and audited automatic-default selection for `FIFI_MOE_EVICT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeEvictPathDescriptor {
    pub(crate) structural: MoeEvictStructuralProfile,
    pub(crate) feasibility: MoeEvictRuntimeFeasibility,
    pub(crate) qualification: MoeEvictQualificationEnvelope,
}

impl MoeEvictPathDescriptor {
    /// True when structural compatibility, runtime feasibility, and the audited qualification
    /// envelope all authorize automatic `FIFI_MOE_EVICT` enablement when unset/`auto`.
    pub(crate) const fn qualifies_automatic_evict(self) -> bool {
        self.structural.is_structurally_compatible()
            && self.feasibility.is_runtime_feasible_for_auto_evict()
            && self
                .qualification
                .authorizes_automatic_evict(self.structural)
    }

    /// True when structural compatibility, runtime feasibility, and the audited qualification
    /// envelope authorize automatic `MoeEvictPolicy::Auto` whenever eviction is active.
    pub(crate) const fn qualifies_automatic_policy(self) -> bool {
        self.structural.is_structurally_compatible()
            && self.feasibility.is_runtime_feasible_for_auto_policy()
            && self
                .qualification
                .authorizes_automatic_policy(self.structural)
    }

    /// Machine-readable reason why automatic `FIFI_MOE_EVICT` stays off (`None` when qualified).
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn auto_evict_fallback_reason(self) -> Option<&'static str> {
        if !self.structural.is_structurally_compatible() {
            return Some("unsupported_structure");
        }
        if !self.feasibility.discrete_cuda || !self.feasibility.is_ampere_or_newer() {
            return Some("unsupported_hardware");
        }
        if self.feasibility.incompatible_path {
            return Some("incompatible_path");
        }
        if !self.feasibility.fits_full_residency_boot {
            return Some("resource_constrained");
        }
        if !self
            .qualification
            .authorizes_automatic_evict(self.structural)
        {
            return Some("missing_qualification");
        }
        None
    }
}

/// Parses a `FIFI_HOST_EXPERT_BYTES` override via
/// [`crate::family::step::expert_placement::parse_host_expert_bytes_override`] and returns
/// `Ok(true)` when a positive byte count is requested. Non-UTF-8 or invalid integer values fail
/// closed with `EngError::BadRequest`.
pub(crate) fn parse_host_expert_spill_override(
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, EngError> {
    Ok(
        crate::family::step::expert_placement::parse_host_expert_bytes_override(
            "FIFI_HOST_EXPERT_BYTES",
            value,
        )?
        .is_some_and(|bytes| bytes > 0),
    )
}

/// Returns `Ok(true)` when environment overrides request a path incompatible with automatic
/// `FIFI_MOE_EVICT` enablement: an explicit positive `FIFI_HOST_EXPERT_BYTES` spillover cap or a
/// non-GPU diagnostic `FIFI_MOE_HEAT_TELEMETRY` mode (`exact` or `compare`). Invalid override
/// spellings fail closed.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn auto_evict_env_incompatible() -> Result<bool, EngError> {
    let host_spill =
        parse_host_expert_spill_override(std::env::var_os("FIFI_HOST_EXPERT_BYTES").as_deref())?;
    let non_gpu_heat = crate::family::mem::moe_heat::MoeHeatConfig::from_env()?
        .is_some_and(|cfg| cfg.mode != crate::family::mem::moe_heat::MoeHeatMode::Gpu);
    Ok(host_spill || non_gpu_heat)
}

/// Configuration for [`MoeEvictController`].
///
/// Unresolved defaults stay conservative (`enabled = false`, `policy = Static`) until resolved
/// against hardware, structural, and qualification contracts via [`Self::resolve_with_descriptor`]
/// (or [`Self::resolve_for_cuda_path`]), following `env_override.unwrap_or(qualified_default)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MoeEvictConfig {
    /// Effective enabled state (explicit override or capability-resolved default).
    pub(crate) enabled: bool,
    /// Tri-state `FIFI_MOE_EVICT` override (`Some(true)` = explicit on, `Some(false)` = explicit
    /// rollback, `None` = unset/`auto` deferring to capability resolution).
    pub(crate) enable_override: Option<bool>,
    /// True only when the operator explicitly disabled eviction (`FIFI_MOE_EVICT=0|false|off|no`),
    /// unconditionally suppressing automatic and conditional defaults.
    pub(crate) explicitly_disabled: bool,
    /// Tri-state `FIFI_MOE_EVICT_POLICY` override (`Some(p)` = explicit policy, `None` = unset
    /// deferring to capability resolution).
    pub(crate) policy_override: Option<MoeEvictPolicy>,
    /// Maximum cumulative projected decode reload latency (`us/token`) allowed for the evicted set.
    pub(crate) decode_reload_budget_us_per_token: f64,
    /// Maximum cumulative projected prefill PCIe reload bytes per 1,000 prefill tokens.
    pub(crate) prefill_pcie_budget_bytes_per_k_tokens: u64,
    /// Hard safety rail: maximum fraction of experts evicted in any single layer (`1..=50`).
    pub(crate) max_evict_pct: u8,
    /// Maximum fraction of routed layers permitted to carry evicted experts (`1..=100`, floored at
    /// 2 layers), bounding prefill staging fan-out across layers.
    pub(crate) max_evicted_layers_pct: u8,
    /// Warmup epochs required before live eviction (bypassed only when `allow_cold_boot` is set).
    pub(crate) min_epochs_before_evict: u64,
    /// Hysteresis dwell epochs before an evicted expert is eligible for slack restoration.
    pub(crate) min_evict_dwell_epochs: u64,
    /// Hysteresis dwell epochs before a newly restored expert may be re-evicted.
    pub(crate) min_resident_dwell_epochs: u64,
    /// Required slack multiple (`>= 1.0`) of an expert's bytes before restoring it on idle slack.
    pub(crate) restore_headroom_ratio: f64,
    /// Staging/bounce buffer VRAM reserved whenever at least one expert is evicted.
    pub(crate) staging_reserve_bytes: u64,
    /// Initial nominal PCIe H2D bandwidth (`GB/s`) before physical reload calibration samples land.
    pub(crate) nominal_pcie_gb_s: f64,
    /// EWMA weight `(0.0, 1.0]` applied to observed physical reload throughput samples.
    pub(crate) pcie_ewma_alpha: f64,
    /// Opt-in CPU `Mailbox` (`ExpertKernel::Q8g`) decode-miss path for `n == 1` CUDA-graphed
    /// decode while layers are compacted (`FIFI_MOE_EVICT_MAILBOX=1`). Default-off so compacted
    /// `n == 1` misses execute through the bit-exact GPU `Q8_1` single-pass combine path instead
    /// of CPU `Q8g` (~`5e-4` FP16 scale divergence) + split `tiered_wait_add`.
    pub(crate) use_mailbox: bool,
    /// Adaptive zero-net-VRAM replacement policy inside already-compacted layers (default `Static`).
    pub(crate) policy: MoeEvictPolicy,
    /// Minimum dwell epochs since last migration/swap before an expert can be swapped again.
    pub(crate) min_swap_dwell_epochs: u64,
    /// Hysteresis multiplier (`>= 1.0`) by which a promoted expert's score must exceed the
    /// displaced resident expert's score.
    pub(crate) swap_hysteresis_ratio: f64,
    /// Payback horizon (in epochs) over which `CostAware` requires avoided reload bytes to exceed
    /// the 1x promotion cost.
    pub(crate) swap_payback_epochs: f64,
    /// Maximum in-place swaps permitted per compacted layer on any single heat epoch.
    pub(crate) max_swaps_per_layer_per_epoch: usize,
    /// Minimum epoch spacing between committed in-place rebalance batches (`FIFI_MOE_EVICT_SWAP_INTERVAL`).
    pub(crate) swap_min_epoch_interval: u64,
    /// E2 double-buffered async `copy_stream` cold staging & async swaps (`FIFI_MOE_EVICT_ASYNC_STAGE`,
    /// default ON; set `=0` for a same-binary synchronous E2-disabled control).
    pub(crate) async_cold_staging: bool,
    /// Opt-in unified `ResourceCostEstimator` economic gating for `CostAware` replacement
    /// (`FIFI_MOE_EVICT_UNIFIED_COST=1`, default OFF).
    pub(crate) unified_cost_gate: bool,
    /// Opt-in shadow-mode audit comparing legacy rebalance decisions against `ResourceCostEstimator`
    /// (`FIFI_COST_MODEL_SHADOW=1`, default OFF). Never alters runtime decisions.
    pub(crate) shadow_cost_model: bool,
    /// Opt-in explicit gate for low-VRAM layer shrink transitions (`FIFI_MOE_EVICT_LOW_VRAM_SHRINK=1`,
    /// default OFF) when free VRAM cannot simultaneously hold the existing and replacement banks.
    pub(crate) low_vram_shrink: bool,
}

impl Default for MoeEvictConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            enable_override: None,
            explicitly_disabled: false,
            policy_override: None,
            decode_reload_budget_us_per_token: DEFAULT_DECODE_RELOAD_BUDGET_US_PER_TOKEN,
            prefill_pcie_budget_bytes_per_k_tokens: DEFAULT_PREFILL_PCIE_BUDGET_BYTES_PER_K_TOKENS,
            max_evict_pct: DEFAULT_MAX_EVICT_PCT,
            max_evicted_layers_pct: DEFAULT_MAX_EVICTED_LAYERS_PCT,
            min_epochs_before_evict: DEFAULT_MIN_EPOCHS_BEFORE_EVICT,
            min_evict_dwell_epochs: DEFAULT_MIN_EVICT_DWELL_EPOCHS,
            min_resident_dwell_epochs: DEFAULT_MIN_RESIDENT_DWELL_EPOCHS,
            restore_headroom_ratio: DEFAULT_RESTORE_HEADROOM_RATIO,
            staging_reserve_bytes: DEFAULT_STAGING_RESERVE_BYTES,
            nominal_pcie_gb_s: DEFAULT_NOMINAL_PCIE_GB_S,
            pcie_ewma_alpha: DEFAULT_PCIE_EWMA_ALPHA,
            use_mailbox: false,
            policy: MoeEvictPolicy::Static,
            min_swap_dwell_epochs: DEFAULT_MIN_SWAP_DWELL_EPOCHS,
            swap_hysteresis_ratio: DEFAULT_SWAP_HYSTERESIS_RATIO,
            swap_payback_epochs: DEFAULT_SWAP_PAYBACK_EPOCHS,
            max_swaps_per_layer_per_epoch: DEFAULT_MAX_SWAPS_PER_LAYER_PER_EPOCH,
            swap_min_epoch_interval: DEFAULT_SWAP_MIN_EPOCH_INTERVAL,
            async_cold_staging: true,
            unified_cost_gate: false,
            shadow_cost_model: false,
            low_vram_shrink: false,
        }
    }
}

/// Parses `FIFI_MOE_EVICT_MAILBOX` (`0`/`false`/`off`/`no` or `1`/`true`/`on`/`yes`).
pub(crate) fn parse_use_mailbox(raw: Option<&str>) -> Result<bool, EngError> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "off" | "no" => Ok(false),
        "1" | "true" | "on" | "yes" => Ok(true),
        other => Err(bad_request(format!(
            "{ENV_USE_MAILBOX}={other:?} is invalid (use 0 or 1)"
        ))),
    }
}

/// Reads `FIFI_MOE_EVICT_MAILBOX` from the environment (default `false`; `=0` rolls back).
pub(crate) fn use_mailbox_from_env() -> Result<bool, EngError> {
    match std::env::var(ENV_USE_MAILBOX) {
        Ok(v) => parse_use_mailbox(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(bad_request(format!("{ENV_USE_MAILBOX} is not valid UTF-8")))
        }
    }
}

impl MoeEvictConfig {
    /// Returns a copy of this configuration with `enabled` forced on (for compacted layers).
    pub(crate) const fn enabled_for_eviction(mut self) -> Self {
        self.enabled = true;
        self
    }

    /// Emits the standard CUDA initialization notice describing resolved eviction configuration.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn log_armed(&self, family: &str, routed_layers: usize) {
        eprintln!(
            "{family} cuda: moe_evict armed (source={}, policy={} [{}], async_stage={}, layers={}, decode_budget={:.0} us/tok, prefill_budget={} MiB/1K, max_pct={}%, max_layers_pct={}%)",
            self.resolution_source(),
            self.policy.as_str(),
            self.policy_resolution_source(),
            self.async_cold_staging,
            routed_layers,
            self.decode_reload_budget_us_per_token,
            self.prefill_pcie_budget_bytes_per_k_tokens >> 20,
            self.max_evict_pct,
            self.max_evicted_layers_pct,
        );
    }

    /// Resolves unset `FIFI_MOE_EVICT` and `FIFI_MOE_EVICT_POLICY` through
    /// `env_override.unwrap_or(qualified_default)` against [`MoeEvictPathDescriptor`].
    /// Explicit overrides (`=0`, `=1`, `=static`, etc.) always take precedence.
    pub(crate) fn resolve_with_descriptor(mut self, descriptor: MoeEvictPathDescriptor) -> Self {
        let qualified_enable = descriptor.qualifies_automatic_evict();
        self.enabled = self.enable_override.unwrap_or(qualified_enable);
        self.explicitly_disabled = self.enable_override == Some(false);
        let qualified_policy = if self.enabled && descriptor.qualifies_automatic_policy() {
            MoeEvictPolicy::Auto
        } else {
            MoeEvictPolicy::Static
        };
        self.policy = self.policy_override.unwrap_or(qualified_policy);
        self
    }

    /// Resolves unset `FIFI_MOE_EVICT_POLICY` while keeping `self.enabled` unchanged (used by
    /// conditional fallback paths that already decided whether eviction is active).
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn resolve_policy_with_descriptor(
        mut self,
        descriptor: MoeEvictPathDescriptor,
    ) -> Self {
        let qualified_policy = if self.enabled && descriptor.qualifies_automatic_policy() {
            MoeEvictPolicy::Auto
        } else {
            MoeEvictPolicy::Static
        };
        self.policy = self.policy_override.unwrap_or(qualified_policy);
        self
    }

    /// Resolves capability-driven automatic enablement and policy from a live CUDA context using
    /// [`MoeEvictPathDescriptor`] (consuming `DeviceRef`, memory domain, staging backend, and
    /// progressive-KV state) and emits one bounded startup resolution trace event.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn resolve_for_cuda_path(
        self,
        ctx: &crate::kernels::cuda::CudaContext,
        structural: MoeEvictStructuralProfile,
        qualification: MoeEvictQualificationEnvelope,
        fits_full_residency_boot: bool,
        extra_incompatible_path: bool,
    ) -> Result<Self, EngError> {
        let feasibility = MoeEvictRuntimeFeasibility::from_cuda_context(
            ctx,
            fits_full_residency_boot,
            extra_incompatible_path,
        )?;
        let raw_stage = crate::expert_tier::raw_stage_pool_from_env()?;
        let staging_backend = if raw_stage {
            MoeColdStagingBackend::RawStagePool
        } else {
            MoeColdStagingBackend::FixedColdStageBank
        };
        let prog_env = crate::family::step::progressive_kv::StepProgressiveKvEnv::from_env()?;
        let progressive_kv_active = prog_env.override_enabled.unwrap_or(
            crate::family::step::progressive_kv::qualified_default_step_progressive_kv_for_cuda(
                !feasibility.discrete_cuda,
            ),
        );
        let descriptor = MoeEvictPathDescriptor {
            structural: structural
                .with_staging_backend(staging_backend)
                .with_progressive_kv(progressive_kv_active),
            feasibility,
            qualification,
        };
        let resolved = self.resolve_with_descriptor(descriptor);
        tracing::info!(
            operation = "moe_expert_evict_resolve",
            resource = "expert_weights",
            strategy = resolved.policy.as_str(),
            outcome = if resolved.enabled {
                "armed"
            } else if resolved.explicitly_disabled {
                "operator_override"
            } else {
                "fallback_off"
            },
            reason = if resolved.explicitly_disabled {
                "operator_override"
            } else if resolved.enabled {
                resolved.resolution_source()
            } else {
                descriptor
                    .auto_evict_fallback_reason()
                    .unwrap_or("missing_qualification")
            },
            "resolved adaptive MoE expert residency path"
        );
        Ok(resolved)
    }

    /// Resolves unset `FIFI_MOE_EVICT_POLICY` from a live CUDA context while preserving `enabled`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn resolve_policy_for_cuda_path(
        self,
        ctx: &crate::kernels::cuda::CudaContext,
        structural: MoeEvictStructuralProfile,
        qualification: MoeEvictQualificationEnvelope,
        extra_incompatible_path: bool,
    ) -> Result<Self, EngError> {
        let feasibility =
            MoeEvictRuntimeFeasibility::from_cuda_context(ctx, true, extra_incompatible_path)?;
        let descriptor = MoeEvictPathDescriptor {
            structural,
            feasibility,
            qualification,
        };
        Ok(self.resolve_policy_with_descriptor(descriptor))
    }

    /// Resolves unset `FIFI_MOE_EVICT_POLICY` from a live CUDA context for a packed routed host
    /// outside shared pooled `LoopStep` (building its [`MoeEvictPathDescriptor`] from `geom`).
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn resolve_policy_for_packed_cuda(
        self,
        ctx: &crate::kernels::cuda::CudaContext,
        geom: MoeHeatGeometry,
        packed: bool,
        extra_incompatible_path: bool,
    ) -> Result<Self, EngError> {
        let structural = MoeEvictStructuralProfile::packed_other(
            if packed { geom.layers } else { 0 },
            geom.experts_per_layer,
            geom.top_k,
        );
        self.resolve_policy_for_cuda_path(
            ctx,
            structural,
            MoeEvictQualificationEnvelope::Unqualified,
            extra_incompatible_path,
        )
    }

    /// Returns `"explicit-env"` when `FIFI_MOE_EVICT` was explicitly set, else `"qualified-default"`.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn resolution_source(&self) -> &'static str {
        if self.enable_override.is_some() {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Returns `"explicit-env"` when `FIFI_MOE_EVICT_POLICY` was explicitly set, else `"qualified-default"`.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) const fn policy_resolution_source(&self) -> &'static str {
        if self.policy_override.is_some() {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Parses configuration from environment variables (`FIFI_MOE_EVICT` defaults to off).
    pub(crate) fn from_env() -> Result<Self, EngError> {
        let read = |name: &str| -> Result<Option<String>, EngError> {
            match std::env::var(name) {
                Ok(v) => Ok(Some(v)),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(std::env::VarError::NotUnicode(_)) => {
                    Err(bad_request(format!("{name} is not valid UTF-8")))
                }
            }
        };
        let mut cfg = Self::parse_env_full(
            read(ENV_EVICT_ENABLE)?.as_deref(),
            read(ENV_DECODE_BUDGET_US)?.as_deref(),
            read(ENV_PREFILL_BUDGET_MIB_PER_K)?.as_deref(),
            read(ENV_MAX_PCT)?.as_deref(),
            read(ENV_MAX_LAYERS_PCT)?.as_deref(),
            None,
            read(ENV_POLICY)?.as_deref(),
            read(ENV_SWAP_MIN_DWELL)?.as_deref(),
            read(ENV_SWAP_RATIO)?.as_deref(),
            read(ENV_MAX_SWAPS)?.as_deref(),
        )?;
        cfg.use_mailbox = use_mailbox_from_env()?;
        cfg.apply_e12_env(
            read(ENV_SWAP_INTERVAL)?.as_deref(),
            read(ENV_ASYNC_STAGE)?.as_deref(),
            read(ENV_UNIFIED_COST)?.as_deref(),
        )?;
        cfg.apply_low_vram_shrink(read(ENV_LOW_VRAM_SHRINK)?.as_deref())?;
        cfg.shadow_cost_model = cost_model_shadow_enabled_from_env()?;
        Ok(cfg)
    }

    pub(crate) fn apply_low_vram_shrink(
        &mut self,
        low_vram_shrink: Option<&str>,
    ) -> Result<(), EngError> {
        if let Some(raw) = low_vram_shrink {
            self.low_vram_shrink =
                crate::family::mem::resource_cost::parse_bool_flag(ENV_LOW_VRAM_SHRINK, raw)?;
        }
        Ok(())
    }

    pub(crate) fn apply_e12_env(
        &mut self,
        swap_interval: Option<&str>,
        async_stage: Option<&str>,
        unified_cost: Option<&str>,
    ) -> Result<(), EngError> {
        if let Some(raw) = swap_interval {
            let v: u64 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_SWAP_INTERVAL}={raw:?} is not a u64")))?;
            self.swap_min_epoch_interval = v;
        }
        if let Some(raw) = async_stage {
            self.async_cold_staging =
                crate::family::mem::resource_cost::parse_bool_flag(ENV_ASYNC_STAGE, raw)?;
        }
        if let Some(raw) = unified_cost {
            self.unified_cost_gate =
                crate::family::mem::resource_cost::parse_bool_flag(ENV_UNIFIED_COST, raw)?;
        }
        self.validate()
    }

    #[cfg(test)]
    pub(crate) fn parse_env(
        enable: Option<&str>,
        decode_budget_us: Option<&str>,
        prefill_budget_mib: Option<&str>,
        max_pct: Option<&str>,
        max_layers_pct: Option<&str>,
    ) -> Result<Self, EngError> {
        Self::parse_env_all(
            enable,
            decode_budget_us,
            prefill_budget_mib,
            max_pct,
            max_layers_pct,
            None,
        )
    }

    pub(crate) fn parse_env_all(
        enable: Option<&str>,
        decode_budget_us: Option<&str>,
        prefill_budget_mib: Option<&str>,
        max_pct: Option<&str>,
        max_layers_pct: Option<&str>,
        use_mailbox: Option<&str>,
    ) -> Result<Self, EngError> {
        Self::parse_env_full(
            enable,
            decode_budget_us,
            prefill_budget_mib,
            max_pct,
            max_layers_pct,
            use_mailbox,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn parse_env_full(
        enable: Option<&str>,
        decode_budget_us: Option<&str>,
        prefill_budget_mib: Option<&str>,
        max_pct: Option<&str>,
        max_layers_pct: Option<&str>,
        use_mailbox: Option<&str>,
        policy: Option<&str>,
        swap_min_dwell: Option<&str>,
        swap_ratio: Option<&str>,
        max_swaps: Option<&str>,
    ) -> Result<Self, EngError> {
        let mut cfg = Self::default();
        if let Some(raw) = enable {
            let trimmed = raw.trim().to_ascii_lowercase();
            match trimmed.as_str() {
                "" | "auto" => {
                    cfg.enabled = false;
                    cfg.enable_override = None;
                    cfg.explicitly_disabled = false;
                }
                "0" | "false" | "off" | "no" => {
                    cfg.enabled = false;
                    cfg.enable_override = Some(false);
                    cfg.explicitly_disabled = true;
                }
                "1" | "true" | "on" | "yes" => {
                    cfg.enabled = true;
                    cfg.enable_override = Some(true);
                    cfg.explicitly_disabled = false;
                }
                other => {
                    return Err(bad_request(format!(
                        "{ENV_EVICT_ENABLE}={other:?} is invalid (use 0, 1, or auto)"
                    )));
                }
            }
        }
        if let Some(raw) = decode_budget_us {
            let v: f64 = raw.trim().parse().map_err(|_| {
                bad_request(format!("{ENV_DECODE_BUDGET_US}={raw:?} is not a float"))
            })?;
            cfg.decode_reload_budget_us_per_token = v;
        }
        if let Some(raw) = prefill_budget_mib {
            let mib: u64 = raw.trim().parse().map_err(|_| {
                bad_request(format!(
                    "{ENV_PREFILL_BUDGET_MIB_PER_K}={raw:?} is not an integer"
                ))
            })?;
            cfg.prefill_pcie_budget_bytes_per_k_tokens =
                mib.checked_mul(1 << 20).ok_or_else(|| {
                    bad_request(format!(
                        "{ENV_PREFILL_BUDGET_MIB_PER_K}={raw:?} overflows bytes"
                    ))
                })?;
        }
        if let Some(raw) = max_pct {
            let pct: u8 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_MAX_PCT}={raw:?} is not a u8")))?;
            cfg.max_evict_pct = pct;
        }
        if let Some(raw) = max_layers_pct {
            let pct: u8 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_MAX_LAYERS_PCT}={raw:?} is not a u8")))?;
            cfg.max_evicted_layers_pct = pct;
        }
        cfg.use_mailbox = parse_use_mailbox(use_mailbox)?;
        if let Some(raw) = policy {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                cfg.policy = MoeEvictPolicy::Static;
                cfg.policy_override = None;
            } else {
                let parsed = MoeEvictPolicy::parse(trimmed)?;
                cfg.policy = parsed;
                cfg.policy_override = Some(parsed);
            }
        }
        if let Some(raw) = swap_min_dwell {
            let v: u64 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_SWAP_MIN_DWELL}={raw:?} is not a u64")))?;
            cfg.min_swap_dwell_epochs = v;
        }
        if let Some(raw) = swap_ratio {
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_SWAP_RATIO}={raw:?} is not a float")))?;
            cfg.swap_hysteresis_ratio = v;
        }
        if let Some(raw) = max_swaps {
            let v: usize = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_MAX_SWAPS}={raw:?} is not a usize")))?;
            cfg.max_swaps_per_layer_per_epoch = v;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// True when a narrowly qualified conditional default (such as Inkling-2's `ResidentAttention`
    /// fallback) is permitted: `FIFI_MOE_EVICT` is either explicitly enabled (`1`) or unset, and
    /// NOT explicitly rolled back via `FIFI_MOE_EVICT=0|false|off|no`.
    pub(crate) fn allows_conditional_default(&self) -> bool {
        self.enabled || !self.explicitly_disabled
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if !self.decode_reload_budget_us_per_token.is_finite()
            || self.decode_reload_budget_us_per_token < 0.0
        {
            return Err(bad_request(format!(
                "decode_reload_budget_us_per_token ({}) must be finite and >= 0",
                self.decode_reload_budget_us_per_token
            )));
        }
        if self.max_evict_pct == 0 || self.max_evict_pct > HARD_MAX_EVICT_PCT {
            return Err(bad_request(format!(
                "max_evict_pct ({}) must be in 1..={HARD_MAX_EVICT_PCT}",
                self.max_evict_pct
            )));
        }
        if self.max_evicted_layers_pct == 0 || self.max_evicted_layers_pct > 100 {
            return Err(bad_request(format!(
                "max_evicted_layers_pct ({}) must be in 1..=100",
                self.max_evicted_layers_pct
            )));
        }
        if !self.restore_headroom_ratio.is_finite() || self.restore_headroom_ratio < 1.0 {
            return Err(bad_request(format!(
                "restore_headroom_ratio ({}) must be finite and >= 1.0",
                self.restore_headroom_ratio
            )));
        }
        if !self.nominal_pcie_gb_s.is_finite()
            || !(MIN_OBSERVED_PCIE_GB_S..=MAX_OBSERVED_PCIE_GB_S).contains(&self.nominal_pcie_gb_s)
        {
            return Err(bad_request(format!(
                "nominal_pcie_gb_s ({}) must be in [{MIN_OBSERVED_PCIE_GB_S}, {MAX_OBSERVED_PCIE_GB_S}]",
                self.nominal_pcie_gb_s
            )));
        }
        if !self.pcie_ewma_alpha.is_finite()
            || !(0.0 < self.pcie_ewma_alpha && self.pcie_ewma_alpha <= 1.0)
        {
            return Err(bad_request(format!(
                "pcie_ewma_alpha ({}) must be in (0.0, 1.0]",
                self.pcie_ewma_alpha
            )));
        }
        if !self.swap_hysteresis_ratio.is_finite() || self.swap_hysteresis_ratio < 1.0 {
            return Err(bad_request(format!(
                "swap_hysteresis_ratio ({}) must be finite and >= 1.0",
                self.swap_hysteresis_ratio
            )));
        }
        if !self.swap_payback_epochs.is_finite() || self.swap_payback_epochs <= 0.0 {
            return Err(bad_request(format!(
                "swap_payback_epochs ({}) must be finite and > 0.0",
                self.swap_payback_epochs
            )));
        }
        if self.swap_min_epoch_interval == 0 {
            return Err(bad_request("swap_min_epoch_interval must be >= 1"));
        }
        Ok(())
    }
}

/// Live memory-pressure input handed to [`MoeEvictController::plan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemoryPressureDemand {
    /// Additional VRAM bytes required right now (KV pool expansion, admission shortage, or
    /// startup reserve fit). Zero means no eviction pressure: evict nothing.
    pub(crate) deficit_bytes: u64,
    /// Free VRAM slack above the headroom floor, available to restore evicted experts when
    /// `deficit_bytes == 0`.
    pub(crate) slack_bytes: u64,
    /// True when long-context prefill is active in the current scheduling window.
    pub(crate) prefill_active: bool,
    /// Representative prefill chunk size in tokens for batch-deduplicated prefill cost modeling.
    pub(crate) prefill_chunk_tokens: usize,
    /// Permits deterministic cold-boot eviction before `min_epochs_before_evict` (e.g. startup
    /// reservation to fit `token_embd.weight` on Raon-1 before the first token runs).
    pub(crate) allow_cold_boot: bool,
    /// Emergency / rollback trigger: restore every evicted expert immediately.
    pub(crate) force_restore_all: bool,
    /// Optional structured telemetry: KV pool growth bytes contributing to this pressure evaluation.
    pub(crate) kv_growth_bytes: u64,
    /// Optional structured telemetry: execution workspace peak bytes required alongside KV growth.
    pub(crate) workspace_peak_bytes: u64,
    /// Optional structured telemetry: outstanding committed/reserved bytes (e.g. `ResourceLedger`
    /// `outstanding_credits` + peer `HostLedger` promises) subtracted before measuring usable slack.
    pub(crate) outstanding_commitment_bytes: u64,
    /// Optional structured telemetry: transient source+destination overlap bytes needed during
    /// safe non-destructive migration (`fast_d2d` replacement bank alongside source bank).
    pub(crate) transient_migration_overlap_bytes: u64,
    /// Optional host-RAM admission headroom (`HostFacts` / `ResourceLedger` `HostRam` domain).
    /// When `Some(avail)` falls below `staging_reserve_bytes`, pressure eviction refuses new
    /// evictions to prevent host OOM / blind NVMe thrashing unless `allow_cold_boot` is set.
    pub(crate) host_available_bytes: Option<u64>,
    /// Optional CUDA page-locked host bytes currently committed to expert/staging buffers.
    pub(crate) host_pinned_bytes: u64,
    /// True when the caller has already satisfied sustained wall-clock idle-calm cooldown
    /// (`PooledSessions::moe_restore_cooldown`) with no active burst traffic, permitting
    /// restoration of recently evicted experts even when no new heat epochs advance while idle.
    pub(crate) idle_calm: bool,
}

impl MemoryPressureDemand {
    /// Derives [`MemoryPressureDemand`] directly from shared [`MemoryHeadroomInput`] contracts
    /// (device + optional host domain) without introducing a separate global pressure controller.
    ///
    /// Subtracts `dev.transient_peak_bytes` and `outstanding_commitment_bytes` from physical free
    /// memory before computing `deficit_bytes` and `slack_bytes`, and includes KV growth,
    /// workspace peak, and transient source/destination migration overlap in the demand envelope.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared_headroom(
        dev: MemoryHeadroomInput,
        host: Option<MemoryHeadroomInput>,
        kv_growth_bytes: u64,
        workspace_peak_bytes: u64,
        outstanding_commitment_bytes: u64,
        transient_migration_overlap_bytes: u64,
        host_pinned_bytes: u64,
        prefill_active: bool,
        prefill_chunk_tokens: usize,
    ) -> Self {
        let free_physical = dev.free_physical_bytes();
        let total_needed = kv_growth_bytes
            .saturating_add(workspace_peak_bytes)
            .saturating_add(transient_migration_overlap_bytes);
        let effective_demand = total_needed
            .saturating_add(dev.transient_peak_bytes)
            .saturating_add(outstanding_commitment_bytes);
        let deficit_bytes = effective_demand.saturating_sub(free_physical);
        let slack_bytes = free_physical.saturating_sub(effective_demand);
        let host_available_bytes = host.map(|h| {
            h.available_with_reclaim_bytes()
                .saturating_sub(h.transient_peak_bytes)
        });
        Self {
            deficit_bytes,
            slack_bytes,
            prefill_active,
            prefill_chunk_tokens,
            allow_cold_boot: false,
            force_restore_all: false,
            kv_growth_bytes,
            workspace_peak_bytes,
            outstanding_commitment_bytes,
            transient_migration_overlap_bytes,
            host_available_bytes,
            host_pinned_bytes,
            idle_calm: false,
        }
    }

    /// True when host-RAM admission headroom is exhausted or below `min_host_headroom_bytes`.
    pub(crate) const fn has_tight_host_capacity(&self, min_host_headroom_bytes: u64) -> bool {
        match self.host_available_bytes {
            Some(avail) => avail == 0 || avail < min_host_headroom_bytes,
            None => false,
        }
    }
}

/// Reason attached to an [`EvictPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvictPlanReason {
    /// Controller is disabled (`FIFI_MOE_EVICT` off) and no experts are evicted.
    Disabled,
    /// No memory pressure and no eligible restoration.
    NoPressure,
    /// Waiting for `min_epochs_before_evict` heat epochs before evicting live experts.
    WarmupHold,
    /// Pressure-triggered eviction bounded by decode/prefill cost budgets and per-layer caps.
    PressureEvict,
    /// Budget or per-layer cap reached before satisfying the entire deficit.
    BudgetCapped,
    /// Slack-triggered hysteresis restoration of hottest evicted experts.
    SlackRestore,
    /// Prefill-active emergency restoration of prefill-hot evicted experts.
    PrefillRestore,
    /// Full rollback restoration (controller disabled or `force_restore_all`).
    ForceRestoreAll,
}

impl EvictPlanReason {
    /// Machine-readable reason code for bounded tracing and admission diagnostics.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::NoPressure => "no_pressure",
            Self::WarmupHold => "warmup_hold",
            Self::PressureEvict => "pressure_evict",
            Self::BudgetCapped => "budget_capped",
            Self::SlackRestore => "slack_restore",
            Self::PrefillRestore => "prefill_restore",
            Self::ForceRestoreAll => "force_restore_all",
        }
    }
}

/// Execution strategy selected by the single shared migration feasibility evaluator for one layer.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerMigrationMode {
    /// Layer is already in the requested residency state.
    Noop,
    /// Non-destructive dual-bank D2D restoration to full residency.
    FastD2dFull,
    /// Tight-VRAM host-RAM pre-staged full restoration (requires net delta VRAM + host admission).
    HostStagedFullRestore,
    /// Non-destructive dual-bank D2D compaction/resize of a compacted bank.
    FastD2dCompact,
    /// Explicitly armed fenced host-staged shrink (`FIFI_MOE_EVICT_LOW_VRAM_SHRINK=1`).
    HostStagedLowVramShrink,
    /// Non-destructive fixed-VA CUDA VMM in-place compaction/resize (`Group C C4`): evacuates
    /// surviving tail experts into evicted holes with zero replacement bank and unmaps freed tail
    /// physical granules (or maps only delta granules on partial growth).
    VmmInPlaceCompact,
    /// Non-destructive fixed-VA CUDA VMM in-place full identity restoration (`Group C C4`): maps
    /// only delta physical granules, unwinds open chains and cycles in place with zero replacement
    /// bank and zero host-RAM full-layer staging, and uploads evicted experts into identity slots.
    VmmInPlaceFull,
}

/// Exact physical/accounting reason a planned expert migration cannot safely execute.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MigrationInfeasibility {
    BackingQuarantined,
    InvalidTargetSlots {
        layer: usize,
        kept: usize,
        top_k: usize,
    },
    TargetSlotsExceedExperts {
        layer: usize,
        kept: usize,
        n_experts: usize,
    },
    InvalidVmmGeometry {
        layer: usize,
        detail: &'static str,
    },
    ActiveReaders {
        layer: usize,
        readers: u32,
    },
    InsufficientHostRamForStaging {
        required_bytes: u64,
    },
    InsufficientVramForStaging {
        available_bytes: u64,
        required_bytes: u64,
    },
    InsufficientVramForRestore {
        layer: usize,
        available_bytes: u64,
        full_required_bytes: u64,
        delta_required_bytes: u64,
    },
    InsufficientVramForGrowth {
        layer: usize,
        available_bytes: u64,
        required_bytes: u64,
    },
    InsufficientVramForShrinkMetadata {
        layer: usize,
        available_bytes: u64,
        required_bytes: u64,
    },
    LowVramShrinkDisabled {
        layer: usize,
        available_bytes: u64,
        fast_d2d_required_bytes: u64,
    },
    InsufficientVramForLowVramShrink {
        layer: usize,
        available_bytes: u64,
        old_bytes: u64,
        required_bytes: u64,
    },
    InsufficientHostRamForMigration {
        layer: usize,
        required_bytes: u64,
    },
    InsufficientNetRecovery {
        gross_freed_bytes: u64,
        staging_bytes: u64,
        net_recovery_bytes: i64,
    },
    MigrationCostExceedsBenefit {
        expected_net_bytes: u64,
        min_useful_bytes: u64,
    },
}

impl MigrationInfeasibility {
    /// Machine-readable reason code for bounded allowlisted tracing.
    pub(crate) const fn reason_str(self) -> &'static str {
        match self {
            Self::BackingQuarantined => "expert_backing_quarantined",
            Self::InvalidTargetSlots { .. } | Self::TargetSlotsExceedExperts { .. } => {
                "invalid_target_slots"
            }
            Self::InvalidVmmGeometry { .. } => "invalid_vmm_geometry",
            Self::ActiveReaders { .. } => "active_readers",
            Self::InsufficientHostRamForStaging { .. } => "insufficient_host_ram_staging",
            Self::InsufficientVramForStaging { .. } => "insufficient_vram_staging",
            Self::InsufficientVramForRestore { .. } => "insufficient_vram_restore",
            Self::InsufficientVramForGrowth { .. } => "insufficient_vram_growth",
            Self::InsufficientVramForShrinkMetadata { .. } => "insufficient_vram_shrink_metadata",
            Self::LowVramShrinkDisabled { .. } => "low_vram_shrink_disabled",
            Self::InsufficientVramForLowVramShrink { .. } => "insufficient_vram_low_vram_shrink",
            Self::InsufficientHostRamForMigration { .. } => "insufficient_host_ram_migration",
            Self::InsufficientNetRecovery { .. } => "insufficient_net_recovery",
            Self::MigrationCostExceedsBenefit { .. } => "migration_cost_exceeds_benefit",
        }
    }

    /// Converts an infeasible migration assessment into the exact runtime error expected by
    /// callers (`BadRequest` for structural violations, `MemoryPlan` for resource deficits).
    #[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
    pub(crate) fn into_error(self) -> EngError {
        match self {
            Self::BackingQuarantined => EngError::MemoryPlan(
                "expert_store: expert backing is quarantined; rebuild before migration".into(),
            ),
            Self::InvalidTargetSlots { layer, kept, top_k } => EngError::BadRequest(format!(
                "expert_store: layer {layer} kept {kept} < top_k {top_k}"
            )),
            Self::TargetSlotsExceedExperts {
                layer,
                kept,
                n_experts,
            } => EngError::BadRequest(format!(
                "expert_store: layer {layer} kept {kept} > n_experts {n_experts}"
            )),
            Self::InvalidVmmGeometry { layer, detail } => EngError::BadRequest(format!(
                "expert_store: layer {layer} invalid VMM in-place geometry: {detail}"
            )),
            Self::ActiveReaders { layer, readers } => EngError::MemoryPlan(format!(
                "expert_store: layer {layer} has {readers} active pinned reader(s)"
            )),
            Self::InsufficientHostRamForStaging { required_bytes } => {
                EngError::MemoryPlan(format!(
                    "expert_store: host memory unavailable ({required_bytes} B) for cold staging pinned ring"
                ))
            }
            Self::InsufficientVramForStaging {
                available_bytes,
                required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B) for cold staging ({required_bytes} B required)"
            )),
            Self::InsufficientVramForRestore {
                layer,
                available_bytes,
                full_required_bytes,
                delta_required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B) for safe full restore of layer {layer} (fast_d2d {full_required_bytes} B, host-staged delta {delta_required_bytes} B)"
            )),
            Self::InsufficientVramForGrowth {
                layer,
                available_bytes,
                required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B) to grow compacted layer {layer} ({required_bytes} B)"
            )),
            Self::InsufficientVramForShrinkMetadata {
                layer,
                available_bytes,
                required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B) for VMM shrink slot metadata on layer {layer} ({required_bytes} B)"
            )),
            Self::LowVramShrinkDisabled {
                layer,
                available_bytes,
                fast_d2d_required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B) to preserve existing backing while compacting layer {layer} ({fast_d2d_required_bytes} B needed); low-VRAM destructive shrink requires FIFI_MOE_EVICT_LOW_VRAM_SHRINK=1"
            )),
            Self::InsufficientVramForLowVramShrink {
                layer,
                available_bytes,
                old_bytes,
                required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: insufficient usable VRAM ({available_bytes} B + {old_bytes} B old < {required_bytes} B) to shrink layer {layer}"
            )),
            Self::InsufficientHostRamForMigration {
                layer,
                required_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: host memory unavailable ({required_bytes} B) for pre-staged migration of layer {layer}"
            )),
            Self::InsufficientNetRecovery {
                gross_freed_bytes,
                staging_bytes,
                net_recovery_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: eviction net recovery non-positive (gross {gross_freed_bytes} B - staging {staging_bytes} B = {net_recovery_bytes} B)"
            )),
            Self::MigrationCostExceedsBenefit {
                expected_net_bytes,
                min_useful_bytes,
            } => EngError::MemoryPlan(format!(
                "expert_store: expected net recovery ({expected_net_bytes} B) below minimum useful migration threshold ({min_useful_bytes} B)"
            )),
        }
    }
}

/// Physical VMM slab geometry for a layer backed by per-stack `DeviceVmmBuffer`s (`Group C C4`).
///
/// Present on [`LayerMigrationCandidate`] only when every weight stack in the layer is backed by
/// an eligible `DeviceVmmBuffer` (explicit `FIFI_CUDA_VMM=1`, non-zero runtime-queried driver
/// allocation granularity). When `None`, feasibility preserves conventional `FastD2d*` /
/// `HostStaged*` planning verbatim.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmInPlaceLayerGeometry {
    /// Runtime-queried CUDA VMM allocation granularity (`bytes`, never hardcoded).
    pub(crate) granule_bytes: u64,
    /// Per-expert byte stride of each weight stack (`[gate, up, down]`; unused stacks = `0` for
    /// 2-stack architectures such as `[w13, w2]`).
    pub(crate) stack_slice_bytes: [u64; 3],
    /// Current logical slot count resident in the layer (`n_experts` when `Full`).
    pub(crate) current_slots: usize,
    /// Currently mapped physical VMM bytes across all weight stacks (excluding `slot_row_dev`).
    pub(crate) current_mapped_bank_bytes: u64,
}

#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
impl VmmInPlaceLayerGeometry {
    /// Physical VMM bytes required across all active weight stacks for `slots` experts, rounding
    /// each stack independently up to `granule_bytes`.
    pub(crate) fn bank_mapped_bytes_for_slots(self, slots: usize) -> Option<u64> {
        if self.granule_bytes == 0 {
            return None;
        }
        let mut total = 0u64;
        let slots_u64 = slots as u64;
        for slice in self.stack_slice_bytes {
            if slice == 0 {
                continue;
            }
            let logical = slice.checked_mul(slots_u64)?;
            let rem = logical % self.granule_bytes;
            let mapped = if rem == 0 {
                logical
            } else {
                logical.checked_add(self.granule_bytes - rem)?
            };
            total = total.checked_add(mapped)?;
        }
        Some(total)
    }

    /// Validates structural VMM invariants fail-closed against the owning layer candidate and
    /// computes the exact granule-aligned physical bytes mapped for `target_slots`.
    pub(crate) fn validate_and_mapped_bytes(
        self,
        layer: usize,
        n_experts: usize,
        expert_bytes: u64,
        target_slots: usize,
    ) -> Result<u64, MigrationInfeasibility> {
        if self.granule_bytes == 0 {
            return Err(MigrationInfeasibility::InvalidVmmGeometry {
                layer,
                detail: "granule_bytes must be non-zero",
            });
        }
        if self.current_slots > n_experts {
            return Err(MigrationInfeasibility::InvalidVmmGeometry {
                layer,
                detail: "current_slots exceeds n_experts",
            });
        }
        let slice_sum = self
            .stack_slice_bytes
            .iter()
            .try_fold(0u64, |acc, &s| acc.checked_add(s))
            .ok_or(MigrationInfeasibility::InvalidVmmGeometry {
                layer,
                detail: "stack_slice_bytes sum overflowed u64",
            })?;
        if slice_sum != expert_bytes || (expert_bytes > 0 && slice_sum == 0) {
            return Err(MigrationInfeasibility::InvalidVmmGeometry {
                layer,
                detail: "stack_slice_bytes sum must equal expert_bytes",
            });
        }
        self.bank_mapped_bytes_for_slots(target_slots).ok_or(
            MigrationInfeasibility::InvalidVmmGeometry {
                layer,
                detail: "VMM mapped bank byte calculation overflowed",
            },
        )
    }

    /// Physical VMM bytes stranded in trailing partial granules across all stacks at `slots`.
    pub(crate) fn stranded_bytes_for_slots(self, slots: usize) -> Option<u64> {
        let mapped = self.bank_mapped_bytes_for_slots(slots)?;
        let mut logical_total = 0u64;
        let slots_u64 = slots as u64;
        for slice in self.stack_slice_bytes {
            logical_total = logical_total.checked_add(slice.checked_mul(slots_u64)?)?;
        }
        Some(mapped.saturating_sub(logical_total))
    }
}

/// Authoritative layer geometry & residency inputs shared between pre-disruption feasibility
/// checks and [`CompactedExpertStore::migrate_layer`].
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerMigrationCandidate {
    pub(crate) layer: usize,
    pub(crate) n_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) already_full: bool,
    pub(crate) target_slots: usize,
    pub(crate) old_vram_bytes: u64,
    pub(crate) expert_bytes: u64,
    pub(crate) slot_row_bytes: u64,
    pub(crate) active_readers: u32,
    pub(crate) vmm_in_place: Option<VmmInPlaceLayerGeometry>,
}

#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
impl LayerMigrationCandidate {
    /// Authoritative current device allocation bytes for this layer: when `vmm_in_place` is
    /// present, derives directly from `current_mapped_bank_bytes` plus `slot_row_bytes` (only when
    /// currently compacted) so `slot_row_bytes` is never double-deducted or inconsistent with
    /// [`Self::checked_destination_vram_bytes`].
    pub(crate) fn effective_old_vram_bytes(self) -> u64 {
        if let Some(vmm) = self.vmm_in_place {
            if self.already_full {
                vmm.current_mapped_bank_bytes
            } else {
                vmm.current_mapped_bank_bytes
                    .saturating_add(self.slot_row_bytes)
            }
        } else {
            self.old_vram_bytes
        }
    }

    /// Checked destination device allocation bytes for this layer (`full_bytes` for Full,
    /// `new_bytes + slot_row_bytes` for Compacted; rounded per stack to runtime VMM granularity
    /// when `vmm_in_place` is active, failing closed on invalid or overflowing VMM geometry).
    pub(crate) fn checked_destination_vram_bytes(self) -> Result<u64, MigrationInfeasibility> {
        let bank = if let Some(vmm) = self.vmm_in_place {
            vmm.validate_and_mapped_bytes(
                self.layer,
                self.n_experts,
                self.expert_bytes,
                self.target_slots,
            )?
        } else {
            self.expert_bytes.saturating_mul(self.target_slots as u64)
        };
        if self.target_slots == self.n_experts {
            Ok(bank)
        } else {
            Ok(bank.saturating_add(self.slot_row_bytes))
        }
    }

    /// Destination device allocation bytes for conventional (non-VMM) paths.
    pub(crate) fn destination_vram_bytes(self) -> u64 {
        self.checked_destination_vram_bytes().unwrap_or_else(|_| {
            let bank = self.expert_bytes.saturating_mul(self.target_slots as u64);
            if self.target_slots == self.n_experts {
                bank
            } else {
                bank.saturating_add(self.slot_row_bytes)
            }
        })
    }
}

/// Plan-level resource-accounting inputs for [`assess_migration_plan_feasibility`].
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanFeasibilityInput {
    pub(crate) free_vram_bytes: u64,
    pub(crate) protected_commitment_bytes: u64,
    pub(crate) additional_staging_vram_bytes: u64,
    pub(crate) additional_staging_host_pinned_bytes: u64,
    pub(crate) released_staging_vram_bytes: u64,
    pub(crate) is_eviction_plan: bool,
    pub(crate) low_vram_shrink: bool,
    pub(crate) require_positive_net_recovery: bool,
    pub(crate) min_useful_net_recovery_bytes: u64,
}

/// Verified resource and migration-cost summary for an executable migration plan.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanFeasibilityReport {
    pub(crate) executable_layers: usize,
    pub(crate) expected_net_vram_delta_bytes: i64,
    pub(crate) estimated_migration_bytes: u64,
    pub(crate) additional_staging_vram_bytes: u64,
    pub(crate) released_staging_vram_bytes: u64,
    pub(crate) graph_invalidation_required: bool,
}

/// Machine-readable classification separating executable reclamation from policy-selected
/// deferral, infeasible physical migration, and exhausted physical capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimDisposition {
    /// At least one migration layer is physically feasible and clears net-recovery/cost checks.
    Feasible(PlanFeasibilityReport),
    /// Controller policy intentionally declined migration (warmup, budget cap, dwell, no pressure).
    PolicyDeferred { reason: EvictPlanReason },
    /// Controller wanted to migrate, but physical VRAM/host/staging/reader/net checks refused it
    /// before graph invalidation or staging allocation.
    InfeasibleReclaim(MigrationInfeasibility),
    /// No reclaimable experts or expert store exist to relieve the deficit.
    ResourceConstrained { reason: &'static str },
}

impl ReclaimDisposition {
    pub(crate) const fn is_feasible(self) -> bool {
        matches!(self, Self::Feasible(_))
    }

    pub(crate) const fn outcome_str(self) -> &'static str {
        match self {
            Self::Feasible(_) => "feasible",
            Self::PolicyDeferred { .. } => "policy_deferred",
            Self::InfeasibleReclaim(_) => "infeasible_reclaim",
            Self::ResourceConstrained { .. } => "resource_constrained",
        }
    }

    pub(crate) const fn reason_str(self) -> &'static str {
        match self {
            Self::Feasible(_) => "feasible",
            Self::PolicyDeferred { reason } => reason.as_str(),
            Self::InfeasibleReclaim(infeas) => infeas.reason_str(),
            Self::ResourceConstrained { reason } => reason,
        }
    }
}

#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
fn decide_full_restore_mode(
    cand: LayerMigrationCandidate,
    vmm_target_mapped: Option<(VmmInPlaceLayerGeometry, u64)>,
    avail_vram_bytes: u64,
    mut host_admit: impl FnMut(u64) -> bool,
) -> Result<LayerMigrationMode, MigrationInfeasibility> {
    if cand.already_full {
        return Ok(LayerMigrationMode::Noop);
    }
    if let Some((vmm, full_mapped)) = vmm_target_mapped {
        let delta_bytes = full_mapped.saturating_sub(vmm.current_mapped_bank_bytes);
        // A non-identity full permutation with 0 evicted slots (`current_slots >= n_experts`)
        // requires 1 external expert scratch buffer during cycle breaking; compacted restores
        // (`current_slots < n_experts`) reuse an evicted in-bank slot with zero extra scratch.
        let scratch_bytes = if vmm.current_slots >= cand.n_experts {
            cand.expert_bytes
        } else {
            0
        };
        let delta_req = delta_bytes
            .saturating_add(scratch_bytes)
            .saturating_add(D2D_COMPACT_HEADROOM_BYTES);
        if avail_vram_bytes >= delta_req {
            return Ok(LayerMigrationMode::VmmInPlaceFull);
        }
        return Err(MigrationInfeasibility::InsufficientVramForRestore {
            layer: cand.layer,
            available_bytes: avail_vram_bytes,
            full_required_bytes: delta_req,
            delta_required_bytes: delta_req,
        });
    }
    let full_bytes = cand.expert_bytes.saturating_mul(cand.n_experts as u64);
    let fast_req = full_bytes.saturating_add(D2D_COMPACT_HEADROOM_BYTES);
    if avail_vram_bytes >= fast_req {
        return Ok(LayerMigrationMode::FastD2dFull);
    }
    let delta_bytes = full_bytes.saturating_sub(cand.old_vram_bytes);
    let delta_req = delta_bytes.saturating_add(D2D_COMPACT_HEADROOM_BYTES);
    if avail_vram_bytes < delta_req {
        return Err(MigrationInfeasibility::InsufficientVramForRestore {
            layer: cand.layer,
            available_bytes: avail_vram_bytes,
            full_required_bytes: fast_req,
            delta_required_bytes: delta_req,
        });
    }
    if !host_admit(full_bytes) {
        return Err(MigrationInfeasibility::InsufficientHostRamForMigration {
            layer: cand.layer,
            required_bytes: full_bytes,
        });
    }
    Ok(LayerMigrationMode::HostStagedFullRestore)
}

#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
fn decide_vmm_compact_mode(
    cand: LayerMigrationCandidate,
    vmm: VmmInPlaceLayerGeometry,
    new_mapped: u64,
    avail_vram_bytes: u64,
) -> Result<LayerMigrationMode, MigrationInfeasibility> {
    let slot_row_extra = if cand.already_full {
        cand.slot_row_bytes
    } else {
        0
    };
    if cand.target_slots < vmm.current_slots {
        // Non-destructive VMM in-place shrink: refuses before graph invalidation whenever
        // evicted experts stay inside the same physical granules and free <= `slot_row_extra`.
        let gross_freed = vmm.current_mapped_bank_bytes.saturating_sub(new_mapped);
        if gross_freed <= slot_row_extra {
            let net_i64 = (i128::from(gross_freed) - i128::from(slot_row_extra))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            return Err(MigrationInfeasibility::InsufficientNetRecovery {
                gross_freed_bytes: gross_freed,
                staging_bytes: slot_row_extra,
                net_recovery_bytes: net_i64,
            });
        }
        if avail_vram_bytes < slot_row_extra {
            return Err(MigrationInfeasibility::InsufficientVramForShrinkMetadata {
                layer: cand.layer,
                available_bytes: avail_vram_bytes,
                required_bytes: slot_row_extra,
            });
        }
        return Ok(LayerMigrationMode::VmmInPlaceCompact);
    }
    // Compacted in-place growth / resize: only map newly crossed physical granules.
    let delta_bytes = new_mapped
        .saturating_sub(vmm.current_mapped_bank_bytes)
        .saturating_add(slot_row_extra);
    if delta_bytes == 0 {
        return Ok(LayerMigrationMode::VmmInPlaceCompact);
    }
    let req = delta_bytes.saturating_add(D2D_COMPACT_HEADROOM_BYTES);
    if avail_vram_bytes >= req {
        return Ok(LayerMigrationMode::VmmInPlaceCompact);
    }
    Err(MigrationInfeasibility::InsufficientVramForGrowth {
        layer: cand.layer,
        available_bytes: avail_vram_bytes,
        required_bytes: req,
    })
}

#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
fn decide_conventional_compact_mode(
    cand: LayerMigrationCandidate,
    avail_vram_bytes: u64,
    low_vram_shrink: bool,
    mut host_admit: impl FnMut(u64) -> bool,
) -> Result<LayerMigrationMode, MigrationInfeasibility> {
    let new_bytes = cand.expert_bytes.saturating_mul(cand.target_slots as u64);
    let dest_bytes = cand.destination_vram_bytes();
    let fast_req = dest_bytes.saturating_add(D2D_COMPACT_HEADROOM_BYTES);
    if avail_vram_bytes >= fast_req {
        return Ok(LayerMigrationMode::FastD2dCompact);
    }
    if new_bytes >= cand.old_vram_bytes {
        return Err(MigrationInfeasibility::InsufficientVramForGrowth {
            layer: cand.layer,
            available_bytes: avail_vram_bytes,
            required_bytes: fast_req,
        });
    }
    if !low_vram_shrink {
        return Err(MigrationInfeasibility::LowVramShrinkDisabled {
            layer: cand.layer,
            available_bytes: avail_vram_bytes,
            fast_d2d_required_bytes: fast_req,
        });
    }
    let low_req = dest_bytes.saturating_add(LOW_VRAM_SHRINK_HEADROOM_BYTES);
    if avail_vram_bytes.saturating_add(cand.old_vram_bytes) < low_req {
        return Err(MigrationInfeasibility::InsufficientVramForLowVramShrink {
            layer: cand.layer,
            available_bytes: avail_vram_bytes,
            old_bytes: cand.old_vram_bytes,
            required_bytes: low_req,
        });
    }
    if !host_admit(new_bytes) {
        return Err(MigrationInfeasibility::InsufficientHostRamForMigration {
            layer: cand.layer,
            required_bytes: new_bytes,
        });
    }
    Ok(LayerMigrationMode::HostStagedLowVramShrink)
}

/// Single authoritative per-layer migration feasibility & mode selector shared by both
/// pre-disruption plan admission ([`assess_migration_plan_feasibility`]) and live execution
/// (`CompactedExpertStore::migrate_layer`).
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn decide_layer_migration_mode(
    cand: LayerMigrationCandidate,
    avail_vram_bytes: u64,
    low_vram_shrink: bool,
    host_admit: impl FnMut(u64) -> bool,
) -> Result<LayerMigrationMode, MigrationInfeasibility> {
    if cand.target_slots < cand.top_k {
        return Err(MigrationInfeasibility::InvalidTargetSlots {
            layer: cand.layer,
            kept: cand.target_slots,
            top_k: cand.top_k,
        });
    }
    if cand.target_slots > cand.n_experts {
        return Err(MigrationInfeasibility::TargetSlotsExceedExperts {
            layer: cand.layer,
            kept: cand.target_slots,
            n_experts: cand.n_experts,
        });
    }
    if cand.active_readers > 0 {
        return Err(MigrationInfeasibility::ActiveReaders {
            layer: cand.layer,
            readers: cand.active_readers,
        });
    }
    // Fail closed on any invalid or overflowing VMM geometry before choosing any path: never fall
    // through silently to conventional FastD2d* / HostStaged* when VMM backing is declared.
    let vmm_target_mapped = match cand.vmm_in_place {
        Some(vmm) => Some((
            vmm,
            vmm.validate_and_mapped_bytes(
                cand.layer,
                cand.n_experts,
                cand.expert_bytes,
                cand.target_slots,
            )?,
        )),
        None => None,
    };
    if cand.target_slots == cand.n_experts {
        return decide_full_restore_mode(cand, vmm_target_mapped, avail_vram_bytes, host_admit);
    }
    if let Some((vmm, new_mapped)) = vmm_target_mapped {
        return decide_vmm_compact_mode(cand, vmm, new_mapped, avail_vram_bytes);
    }
    decide_conventional_compact_mode(cand, avail_vram_bytes, low_vram_shrink, host_admit)
}

/// Evaluates whether an ordered sequence of layer migrations can safely execute before graph
/// invalidation or staging allocation, accounting for destination backing, compaction headroom,
/// staging VRAM + host pinned admission, protected `ResourceLedger` commitments, active readers,
/// expected net VRAM recovery, and minimum useful recovery threshold.
///
/// Mirrors `CompactedExpertStore::apply_plan_with_protected`: full-restore plans release existing staging before
/// layer 0, whereas compaction plans compact layers first (releasing `old_vram - dest_vram`
/// headroom immediately) and allocate any missing cold staging banks afterward.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn assess_migration_plan_feasibility(
    ordered_candidates: &[LayerMigrationCandidate],
    input: PlanFeasibilityInput,
    mut host_admit: impl FnMut(u64) -> bool,
) -> Result<PlanFeasibilityReport, MigrationInfeasibility> {
    if input.additional_staging_host_pinned_bytes > 0
        && !host_admit(input.additional_staging_host_pinned_bytes)
    {
        return Err(MigrationInfeasibility::InsufficientHostRamForStaging {
            required_bytes: input.additional_staging_host_pinned_bytes,
        });
    }

    let mut avail = input
        .free_vram_bytes
        .saturating_sub(input.protected_commitment_bytes)
        .saturating_add(input.released_staging_vram_bytes);
    let mut executable_layers = 0usize;
    let mut gross_vram_delta: i64 = 0;
    let mut estimated_migration_bytes = 0u64;

    for &cand in ordered_candidates {
        match decide_layer_migration_mode(cand, avail, input.low_vram_shrink, &mut host_admit) {
            Ok(LayerMigrationMode::Noop) => {}
            Ok(mode) => {
                executable_layers += 1;
                let dest = cand.checked_destination_vram_bytes()?;
                let old_vram = cand.effective_old_vram_bytes();
                let moved = match (mode, cand.vmm_in_place) {
                    (LayerMigrationMode::VmmInPlaceCompact, Some(vmm)) => cand
                        .expert_bytes
                        .saturating_mul(vmm.current_slots.abs_diff(cand.target_slots) as u64),
                    (LayerMigrationMode::VmmInPlaceFull, Some(vmm)) => cand
                        .expert_bytes
                        .saturating_mul(cand.n_experts.saturating_sub(vmm.current_slots) as u64)
                        .saturating_mul(2),
                    _ => dest,
                };
                estimated_migration_bytes = estimated_migration_bytes.saturating_add(moved);
                let delta = i128::from(old_vram) - i128::from(dest);
                gross_vram_delta = (i128::from(gross_vram_delta) + delta)
                    .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                    as i64;
                avail = if delta >= 0 {
                    avail.saturating_add(delta as u64)
                } else {
                    avail.saturating_sub(delta.unsigned_abs() as u64)
                };
            }
            Err(err) => {
                if executable_layers == 0 {
                    return Err(err);
                }
                break;
            }
        }
    }

    if executable_layers == 0 {
        return Err(MigrationInfeasibility::InsufficientNetRecovery {
            gross_freed_bytes: 0,
            staging_bytes: input.additional_staging_vram_bytes,
            net_recovery_bytes: 0,
        });
    }

    if input.additional_staging_vram_bytes > 0 {
        let staging_req = input
            .additional_staging_vram_bytes
            .saturating_add(D2D_COMPACT_HEADROOM_BYTES);
        if avail < staging_req {
            return Err(MigrationInfeasibility::InsufficientVramForStaging {
                available_bytes: avail,
                required_bytes: staging_req,
            });
        }
    }

    let expected_net = (i128::from(gross_vram_delta)
        + i128::from(input.released_staging_vram_bytes)
        - i128::from(input.additional_staging_vram_bytes))
    .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    if input.is_eviction_plan && input.require_positive_net_recovery {
        let gross_freed = gross_vram_delta.max(0) as u64;
        if expected_net <= 0 {
            return Err(MigrationInfeasibility::InsufficientNetRecovery {
                gross_freed_bytes: gross_freed,
                staging_bytes: input.additional_staging_vram_bytes,
                net_recovery_bytes: expected_net,
            });
        }
        let net_u64 = expected_net as u64;
        if net_u64 < input.min_useful_net_recovery_bytes {
            return Err(MigrationInfeasibility::MigrationCostExceedsBenefit {
                expected_net_bytes: net_u64,
                min_useful_bytes: input.min_useful_net_recovery_bytes,
            });
        }
    }

    Ok(PlanFeasibilityReport {
        executable_layers,
        expected_net_vram_delta_bytes: expected_net,
        estimated_migration_bytes,
        additional_staging_vram_bytes: input.additional_staging_vram_bytes,
        released_staging_vram_bytes: input.released_staging_vram_bytes,
        graph_invalidation_required: executable_layers > 0,
    })
}

/// Upper bound on bounded feasibility replans when an initial `PressureEvict` stops early
/// because configured `staging_reserve_bytes` underestimated the actual physical staging
/// allocation (or a replan opened an additional quantization triple).
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) const MAX_FEASIBILITY_REPLANS: usize = 4;

/// Static device and admission parameters supplied to [`plan_and_assess_eviction_demand`].
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DemandFeasibilityContext {
    pub(crate) free_vram_bytes: u64,
    pub(crate) protected_commitment_bytes: u64,
    pub(crate) low_vram_shrink: bool,
    pub(crate) require_positive_net_recovery: bool,
    pub(crate) min_useful_net_recovery_bytes: u64,
}

/// Executor-derived physical migration candidates and cold-staging requirements for a concrete
/// [`EvictPlan`], ensuring planner and executor consume identical geometry and staging semantics.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlanStagingGeometry {
    pub(crate) candidates: Vec<LayerMigrationCandidate>,
    pub(crate) additional_staging_vram_bytes: u64,
    pub(crate) additional_staging_host_pinned_bytes: u64,
    pub(crate) released_staging_vram_bytes: u64,
}

/// Authoritative demand-planning and pre-disruption feasibility evaluator shared across
/// `MoeEvictController` and `CompactedExpertStore`.
///
/// Revalidates every bounded replan against the final selected expert set, quantization geometry,
/// executor staging capacity, metadata (accounted once inside `LayerMigrationCandidate`),
/// transient migration peaks, protected admission credits, host RAM admission, and cancellation
/// before any caller invalidates graphs, allocates staging, or mutates residency.
#[cfg_attr(not(any(feature = "native-cuda", test)), allow(dead_code))]
pub(crate) fn plan_and_assess_eviction_demand(
    controller: &MoeEvictController,
    heat: &MoeHeatEpochTracker,
    demand: MemoryPressureDemand,
    feasibility_ctx: DemandFeasibilityContext,
    mut build_geometry: impl FnMut(&EvictPlan) -> Result<PlanStagingGeometry, MigrationInfeasibility>,
    mut host_admit: impl FnMut(u64) -> bool,
    mut is_cancelled: impl FnMut() -> bool,
) -> (Option<EvictPlan>, ReclaimDisposition) {
    let mut adjusted = demand;
    let mut prev_evict_keys: Option<Vec<(usize, usize)>> = None;
    let rep_before = controller.report();
    let cfg_staging = controller.config().staging_reserve_bytes;

    for iter in 0..MAX_FEASIBILITY_REPLANS {
        if is_cancelled() {
            return (
                None,
                ReclaimDisposition::ResourceConstrained {
                    reason: "cancelled",
                },
            );
        }
        let plan = controller.plan(heat, adjusted);
        if plan.is_noop() {
            return (
                None,
                ReclaimDisposition::PolicyDeferred {
                    reason: plan.reason,
                },
            );
        }
        let geom = match build_geometry(&plan) {
            Ok(g) => g,
            Err(infeas) => return (None, ReclaimDisposition::InfeasibleReclaim(infeas)),
        };
        let req_pos = feasibility_ctx.require_positive_net_recovery && !plan.to_evict.is_empty();
        // Eviction plans must deliver enough net VRAM recovery to satisfy the requested admission
        // deficit (never merely a positive byte count), preventing disruptive evictions that still
        // fail to admit the triggering session or KV growth.
        let required_net = if req_pos {
            demand
                .deficit_bytes
                .max(feasibility_ctx.min_useful_net_recovery_bytes)
                .max(1)
        } else {
            0
        };
        let input = PlanFeasibilityInput {
            free_vram_bytes: feasibility_ctx.free_vram_bytes,
            protected_commitment_bytes: feasibility_ctx.protected_commitment_bytes,
            additional_staging_vram_bytes: geom.additional_staging_vram_bytes,
            additional_staging_host_pinned_bytes: geom.additional_staging_host_pinned_bytes,
            released_staging_vram_bytes: geom.released_staging_vram_bytes,
            is_eviction_plan: !plan.to_evict.is_empty(),
            low_vram_shrink: feasibility_ctx.low_vram_shrink,
            require_positive_net_recovery: req_pos,
            min_useful_net_recovery_bytes: required_net,
        };
        match assess_migration_plan_feasibility(&geom.candidates, input, &mut host_admit) {
            Ok(report) => return (Some(plan), ReclaimDisposition::Feasible(report)),
            Err(infeas) => {
                let shortfall = match infeas {
                    MigrationInfeasibility::InsufficientNetRecovery {
                        net_recovery_bytes, ..
                    } => Some(
                        (i128::from(required_net) - i128::from(net_recovery_bytes))
                            .clamp(1, i128::from(u64::MAX)) as u64,
                    ),
                    MigrationInfeasibility::MigrationCostExceedsBenefit {
                        expected_net_bytes,
                        min_useful_bytes,
                    } => Some(min_useful_bytes.saturating_sub(expected_net_bytes).max(1)),
                    _ => None,
                };
                let cur_keys: Vec<(usize, usize)> =
                    plan.to_evict.iter().map(|m| (m.layer, m.expert)).collect();
                let made_progress = prev_evict_keys.as_ref() != Some(&cur_keys);
                prev_evict_keys = Some(cur_keys);
                if let Some(shortfall) = shortfall
                    && req_pos
                    && plan.reason == EvictPlanReason::PressureEvict
                    && demand.deficit_bytes > 0
                    && made_progress
                    && iter + 1 < MAX_FEASIBILITY_REPLANS
                {
                    // `net_recovery_bytes` / `expected_net_bytes` already deducts `slot_row_dev`
                    // and `additional_staging_vram_bytes` exactly once inside
                    // `assess_migration_plan_feasibility`. Solve for the exact `deficit_bytes`
                    // that lifts `controller.plan`'s gross target by `shortfall`.
                    let desired_total_gross = rep_before
                        .gross_evicted_bytes
                        .saturating_add(plan.gross_evict_bytes)
                        .saturating_add(shortfall);
                    let solved_deficit = desired_total_gross
                        .saturating_sub(rep_before.net_reclaimed_bytes.saturating_add(cfg_staging));
                    adjusted.deficit_bytes = adjusted
                        .deficit_bytes
                        .saturating_add(shortfall)
                        .max(solved_deficit);
                    continue;
                }
                return (None, ReclaimDisposition::InfeasibleReclaim(infeas));
            }
        }
    }

    (
        None,
        ReclaimDisposition::ResourceConstrained {
            reason: "replan_limit_exhausted",
        },
    )
}

type RestorePick = (ExpertMigration, usize, f64, u64);
type RestoreCandidate = (usize, usize, u64, f64, u64, bool);

/// A single expert migration delta (`evict` or `restore`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertMigration {
    pub(crate) layer: usize,
    pub(crate) expert: usize,
    pub(crate) bytes: u64,
    pub(crate) marginal_decode_us_per_tok_x1000: u64,
}

/// Transactional migration plan emitted by [`MoeEvictController::plan`].
///
/// The controller does not mutate its residency table until [`MoeEvictController::commit_plan`]
/// is called after the device migration succeeds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EvictPlan {
    pub(crate) reason: EvictPlanReason,
    pub(crate) epoch: u64,
    pub(crate) to_evict: Vec<ExpertMigration>,
    pub(crate) to_restore: Vec<ExpertMigration>,
    /// Gross VRAM bytes freed by `to_evict` (before staging reserve deduction).
    pub(crate) gross_evict_bytes: u64,
    /// Gross VRAM bytes consumed by `to_restore`.
    pub(crate) restore_bytes: u64,
    /// Net cumulative VRAM reclaimed after applying this plan (deducting `staging_reserve_bytes`
    /// whenever the resulting evicted set is non-empty).
    pub(crate) resulting_net_reclaimed_bytes: u64,
    /// Projected cumulative decode reload latency (`us/token`) after applying this plan.
    pub(crate) projected_decode_reload_us_per_tok: f64,
    /// Projected cumulative prefill PCIe reload bytes per 1K prefill tokens after applying this plan.
    pub(crate) projected_prefill_bytes_per_k_tok: u64,
}

impl EvictPlan {
    pub(crate) fn is_noop(&self) -> bool {
        self.to_evict.is_empty() && self.to_restore.is_empty()
    }
}

/// One zero-net-VRAM in-place expert replacement inside an already-compacted layer: evict
/// resident `evict_expert` and load `promote_expert` directly into its freed bank slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertSwap {
    pub(crate) layer: usize,
    pub(crate) evict_expert: usize,
    pub(crate) promote_expert: usize,
    pub(crate) bytes: u64,
}

/// Zero-net-VRAM in-place rebalancing plan produced by [`MoeEvictController::plan_rebalance`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RebalancePlan {
    pub(crate) epoch: u64,
    pub(crate) swaps: Vec<ExpertSwap>,
    pub(crate) total_swap_bytes: u64,
}

impl RebalancePlan {
    pub(crate) fn is_noop(&self) -> bool {
        self.swaps.is_empty()
    }

    /// Retains swaps matching `pred`, recomputes `total_swap_bytes`, and returns whether any remain.
    pub(crate) fn retain_swaps(&mut self, mut pred: impl FnMut(&ExpertSwap) -> bool) -> bool {
        self.swaps.retain(|swap| pred(swap));
        self.total_swap_bytes = self
            .swaps
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.bytes));
        !self.swaps.is_empty()
    }
}

/// Provenance of [`MoeEvictController`]'s active H2D transfer bandwidth estimate, cleanly
/// separating uncalibrated priors from live measured DMA transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BandwidthProvenance {
    /// Explicit configuration nominal bandwidth prior (`MoeEvictConfig::nominal_pcie_gb_s`).
    #[default]
    ConfigNominalPrior,
    /// Hardware-class nominal prior (`HardwareClass`) before topology or live transfer samples.
    HardwareClassPrior,
    /// Active PCIe sysfs link-topology prior (`PcieLinkState`), not a measured transfer rate.
    PcieTopologyPrior,
    /// Calibrated online via EWMA from live timed H2D physical transfer sample(s).
    MeasuredCalibrated,
}

impl BandwidthProvenance {
    pub(crate) const fn is_measured(self) -> bool {
        matches!(self, Self::MeasuredCalibrated)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ConfigNominalPrior => "config_nominal_prior",
            Self::HardwareClassPrior => "hardware_class_prior",
            Self::PcieTopologyPrior => "pcie_topology_prior",
            Self::MeasuredCalibrated => "measured_calibrated",
        }
    }
}

/// Portable status snapshot suitable for `/metrics` and qualification reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MoeEvictReport {
    pub(crate) enabled: bool,
    pub(crate) total_experts: u64,
    pub(crate) evicted_experts: u64,
    pub(crate) gross_evicted_bytes: u64,
    pub(crate) net_reclaimed_bytes: u64,
    pub(crate) net_extra_kv_cells: u64,
    pub(crate) projected_decode_reload_us_per_tok: f64,
    pub(crate) projected_prefill_bytes_per_k_tok: u64,
    /// Effective transfer bandwidth (`calibrated_pcie_gb_s` once measured, else `prior_pcie_gb_s`).
    pub(crate) observed_pcie_gb_s: f64,
    /// Active uncalibrated prior (`GB/s`) from config, hardware class, or PCIe link topology.
    pub(crate) prior_pcie_gb_s: f64,
    /// Live EWMA-calibrated transfer bandwidth (`GB/s`), `None` until measured samples arrive.
    pub(crate) calibrated_pcie_gb_s: Option<f64>,
    /// True once at least one timed physical transfer sample backs `calibrated_pcie_gb_s`.
    pub(crate) bandwidth_is_measured: bool,
    /// Number of timed H2D transfer samples backing the active calibration (resets on link change).
    pub(crate) bandwidth_samples: u64,
    /// Provenance of the active `observed_pcie_gb_s` figure (prior vs measured).
    pub(crate) bandwidth_provenance: BandwidthProvenance,
    /// Resolved hardware execution class (`DiscreteCuda`, `IntegratedCuda`, etc.).
    pub(crate) hardware_class: HardwareClass,
    /// Last observed PCIe link `(generation, width)` when applicable.
    pub(crate) pcie_link: Option<PcieLinkState>,
    pub(crate) evictions_committed_total: u64,
    pub(crate) restorations_committed_total: u64,
    pub(crate) swaps_committed_total: u64,
    pub(crate) swap_bytes_total: u64,
    pub(crate) physical_reloads_total: u64,
    pub(crate) physical_reload_bytes_total: u64,
    pub(crate) physical_reload_us_total: u64,
    pub(crate) graph_invalidations_total: u64,
    pub(crate) mailbox_decode_misses_total: u64,
    pub(crate) effective_policy: MoeEvictPolicy,
    pub(crate) observed_backing_is_nvme: bool,
    pub(crate) observed_active_sessions: usize,
}

/// Shared cost-bounded, phase-aware physical expert eviction controller.
#[derive(Clone, Debug)]
pub(crate) struct MoeEvictController {
    geom: MoeHeatGeometry,
    cfg: MoeEvictConfig,
    /// Exact per-layer byte footprint of one expert (supports mixed-quant models).
    layer_expert_bytes: Vec<u64>,
    /// Live residency bitmap (`true` = physically evicted from VRAM).
    evicted: Vec<bool>,
    /// Per-layer count of currently evicted experts.
    layer_evicted_count: Vec<usize>,
    /// Epoch index of the last residency transition for each expert (`None` if never migrated).
    last_transition_epoch: Vec<Option<u64>>,
    /// Highest heat epoch already evaluated for rebalancing or mutated by a residency plan.
    last_rebalance_epoch: u64,
    /// Epoch of the most recent committed in-place swap batch (enforces `swap_min_epoch_interval`).
    last_swap_epoch: Option<u64>,
    /// Resolved hardware class (`DiscreteCuda`, `IntegratedCuda`, etc.) from the capability contract.
    hardware: HardwareClass,
    /// Bound PCI bus id (`0000:01:00.0`) for discrete CUDA sysfs link observation.
    pci_bus_id: Option<String>,
    /// Uncalibrated bandwidth prior (`GB/s` == `1_000 B/us`) from config, hardware class, or link.
    prior_pcie_gb_s: f64,
    /// Provenance category for `prior_pcie_gb_s`.
    prior_provenance: BandwidthProvenance,
    /// EWMA-calibrated H2D bandwidth (`GB/s`), `None` until real transfer timings land.
    calibrated_pcie_gb_s: Option<f64>,
    /// Count of timed H2D samples contributing to `calibrated_pcie_gb_s`.
    bandwidth_samples: u64,
    gross_evicted_bytes: u64,
    projected_decode_reload_us_per_tok: f64,
    projected_prefill_bytes_per_k_tok: u64,
    evictions_committed_total: u64,
    restorations_committed_total: u64,
    swaps_committed_total: u64,
    swap_bytes_total: u64,
    physical_reloads_total: u64,
    physical_reload_bytes_total: u64,
    physical_reload_us_total: u64,
    graph_invalidations_total: u64,
    mailbox_decode_misses_total: u64,
    /// Shared calibrated resource-cost estimator fed alongside legacy PCIe EWMA samples.
    cost_estimator: ResourceCostEstimator,
    /// Optional per-device shared cost/contention handle coordinating with KV disk and Honeycomb.
    shared_cost: Option<Arc<SharedResourceCost>>,
    /// Shadow-mode calibration & counterfactual decision audit counters (never alters decisions).
    shadow_audit: CostShadowAuditor,
    /// True when `FIFI_COST_MODEL_SHADOW=1` (default OFF).
    shadow_enabled: bool,
    /// True when host backing reads empirically triggered slow storage I/O.
    observed_backing_is_nvme: bool,
    /// Consecutive slow (`< 8 GB/s`) host backing read samples for hysteresis.
    nvme_backing_streak: u8,
    /// Consecutive warm (`>= 12 GB/s`) host backing read samples for hysteresis.
    warm_backing_streak: u8,
    /// Most recently resolved effective rebalance policy.
    effective_policy: MoeEvictPolicy,
    /// Last active-session count observed during rebalance evaluation.
    observed_active_sessions: usize,
    /// Topology-calibrated noise floor, hysteresis, and contention cutoffs.
    policy_params: CalibratedPolicyParams,
    /// True when `set_policy_params` explicitly locked parameters for debugging/qualification.
    policy_params_overridden: bool,
    /// Monotonic origin for computing calibration measurement ages without system clock drift.
    clock_origin: Instant,
}

/// Plans uniform per-layer initial resident expert slot counts within `vram_budget_bytes`.
///
/// Full-fit budgets return `n_experts` per layer. Budgets below `min_slots` across all layers
/// fail closed with [`EngError::MemoryPlan`].
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "called by CUDA CompactedExpertStore direct-compacted opener"
    )
)]
pub(crate) fn plan_initial_compacted_slots(
    layer_expert_bytes: &[u64],
    n_experts: usize,
    top_k: usize,
    min_slots: usize,
    vram_budget_bytes: u64,
) -> Result<Vec<usize>, EngError> {
    if layer_expert_bytes.is_empty() || min_slots == 0 || min_slots > n_experts {
        return Err(EngError::BadRequest(format!(
            "moe_evict: invalid initial slot planning inputs (layers={}, min_slots={min_slots}, n_experts={n_experts})",
            layer_expert_bytes.len()
        )));
    }
    let mut per_slot_total = 0u64;
    for (layer, &bytes) in layer_expert_bytes.iter().enumerate() {
        if bytes == 0 {
            return Err(EngError::BadRequest(format!(
                "moe_evict: layer {layer} has zero expert byte size"
            )));
        }
        per_slot_total = per_slot_total.checked_add(bytes).ok_or_else(|| {
            EngError::MemoryPlan("moe_evict: per-slot byte total overflows u64".into())
        })?;
    }
    let full_total = per_slot_total
        .checked_mul(n_experts as u64)
        .ok_or_else(|| {
            EngError::MemoryPlan("moe_evict: full routed byte total overflows u64".into())
        })?;
    if full_total <= vram_budget_bytes {
        return Ok(vec![n_experts; layer_expert_bytes.len()]);
    }
    if min_slots <= top_k {
        return Err(EngError::BadRequest(format!(
            "moe_evict: min_slots {min_slots} must exceed top_k {top_k} for compacted startup"
        )));
    }
    let min_total = per_slot_total
        .checked_mul(min_slots as u64)
        .ok_or_else(|| {
            EngError::MemoryPlan("moe_evict: minimum slot byte total overflows u64".into())
        })?;
    if min_total > vram_budget_bytes {
        return Err(EngError::MemoryPlan(format!(
            "moe_evict: minimum {min_slots} slots/layer requires {min_total} bytes, exceeding budget {vram_budget_bytes} bytes"
        )));
    }
    let slots = (vram_budget_bytes / per_slot_total).min(n_experts as u64) as usize;
    Ok(vec![slots; layer_expert_bytes.len()])
}

/// Summary of one shadow-mode comparison between `MoeEvictController`'s legacy rebalance policy
/// and the unified [`ResourceCostEstimator`] economic equation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RebalanceShadowSummary {
    pub(crate) pairs_evaluated: usize,
    pub(crate) legacy_swaps: usize,
    pub(crate) unified_swaps: usize,
    pub(crate) agreements: usize,
    pub(crate) disagreements: usize,
    pub(crate) total_unified_net_benefit_ms: f64,
}

fn swap_ratio_ok(hot_s: f64, cold_s: f64, hysteresis_ratio: f64) -> bool {
    if cold_s > 0.0 {
        hot_s >= cold_s * hysteresis_ratio
    } else {
        hot_s > 0.0
    }
}

struct RebalanceScoring<'a> {
    heat: &'a MoeHeatEpochTracker,
    policy: MoeEvictPolicy,
    is_prefill: bool,
    decay_norm: f64,
    decode_epoch_steps: f64,
    dec_tokens: u64,
}

impl<'a> RebalanceScoring<'a> {
    fn new(heat: &'a MoeHeatEpochTracker, policy: MoeEvictPolicy, is_prefill: bool) -> Self {
        Self {
            heat,
            policy,
            is_prefill,
            decay_norm: f64::from(1.0 - heat.config().epoch_ema_decay).max(1e-6),
            decode_epoch_steps: heat.config().epoch_steps.max(1) as f64,
            dec_tokens: heat.decode_tokens(),
        }
    }

    fn score_expert(&self, layer: usize, flat: usize) -> (f64, f64) {
        let dec_ema = f64::from(self.heat.decode_ema()[flat]) * self.decay_norm;
        let pre_ema = f64::from(self.heat.prefill_ema()[flat]) * self.decay_norm;
        let pre_chunk = self.heat.empirical_prefill_chunk_prob(flat);
        let layer_mult = if self.dec_tokens > 0 {
            (self.heat.layer_decode_tokens()[layer] as f64 / self.dec_tokens as f64).max(1.0)
        } else {
            1.0
        };
        // Unclamped expected decode reloads per epoch (every decode hit reloads `expert_bytes`).
        let dec_reloads_per_epoch = dec_ema * layer_mult * self.decode_epoch_steps;
        match self.policy {
            MoeEvictPolicy::Static | MoeEvictPolicy::Auto => (0.0, 0.0),
            MoeEvictPolicy::Lru => (self.heat.last_seen_epoch(flat) as f64, dec_ema + pre_ema),
            MoeEvictPolicy::DecayedLfu => (dec_ema + pre_ema, pre_chunk),
            MoeEvictPolicy::PhaseAware => {
                if self.is_prefill {
                    (pre_chunk + 0.05 * pre_ema, dec_ema)
                } else {
                    (dec_ema * layer_mult + 0.1 * pre_chunk, pre_ema)
                }
            }
            MoeEvictPolicy::CostAware => {
                // Expected reloads per epoch in units of `expert_bytes`:
                // - Prefill epoch: empirical chunk-hit probability + weighted decode contribution.
                // - Decode epoch: unclamped expected decode reloads/epoch + weighted prefill contribution.
                let expected_reloads_per_epoch = if self.is_prefill {
                    pre_chunk + 0.25 * dec_reloads_per_epoch
                } else {
                    dec_reloads_per_epoch + 0.25 * pre_chunk
                };
                (expected_reloads_per_epoch, dec_ema + pre_ema)
            }
        }
    }

    fn prefill_entropy_gate_ok(
        &self,
        check_decode_ema: bool,
        payback_epochs: f64,
        cold_flat: usize,
        hot_flat: usize,
    ) -> bool {
        if !self.is_prefill {
            return true;
        }
        // During pure high-entropy uniform prefill where even the coldest resident victim is hit
        // in >=75% of chunks (and decode reload savings do not dominate), swapping burns 1x H2D
        // upload + WAR/RAW sync for minimal net reload reduction unless prefill payback is positive.
        if check_decode_ema {
            let hot_dec = f64::from(self.heat.decode_ema()[hot_flat]) * self.decay_norm;
            let cold_dec = f64::from(self.heat.decode_ema()[cold_flat]) * self.decay_norm;
            if hot_dec > cold_dec {
                return true;
            }
        }
        let cold_p = self.heat.empirical_prefill_chunk_prob(cold_flat);
        let hot_p = self.heat.empirical_prefill_chunk_prob(hot_flat);
        cold_p < 0.75 || (hot_p - cold_p) * payback_epochs > 1.0
    }

    fn swap_advantage_ok(
        &self,
        cfg: &MoeEvictConfig,
        layer_base: usize,
        cold: (usize, f64),
        hot: (usize, f64),
    ) -> bool {
        let (cold_e, cold_s) = cold;
        let (hot_e, hot_s) = hot;
        match self.policy {
            MoeEvictPolicy::Lru => hot_s >= cold_s + 1.0,
            MoeEvictPolicy::CostAware => {
                swap_ratio_ok(hot_s, cold_s, cfg.swap_hysteresis_ratio)
                    && (hot_s - cold_s) * cfg.swap_payback_epochs > 1.0
                    && self.prefill_entropy_gate_ok(
                        true,
                        cfg.swap_payback_epochs,
                        layer_base + cold_e,
                        layer_base + hot_e,
                    )
            }
            MoeEvictPolicy::PhaseAware => {
                swap_ratio_ok(hot_s, cold_s, cfg.swap_hysteresis_ratio)
                    && self.prefill_entropy_gate_ok(
                        false,
                        cfg.swap_payback_epochs,
                        layer_base + cold_e,
                        layer_base + hot_e,
                    )
            }
            MoeEvictPolicy::DecayedLfu => swap_ratio_ok(hot_s, cold_s, cfg.swap_hysteresis_ratio),
            MoeEvictPolicy::Static | MoeEvictPolicy::Auto => false,
        }
    }
}

impl MoeEvictController {
    /// Constructs a controller with uniform per-expert byte size (`geom.expert_bytes`).
    pub(crate) fn new(geom: MoeHeatGeometry, cfg: MoeEvictConfig) -> Result<Self, EngError> {
        geom.validate()?;
        let layer_bytes = vec![geom.expert_bytes; geom.layers];
        Self::with_layer_bytes(geom, cfg, layer_bytes)
    }

    /// Constructs a controller with exact per-layer expert byte sizes for the specified
    /// [`HardwareClass`], initializing uncalibrated priors from that hardware class rather than
    /// assuming discrete PCIe.
    pub(crate) fn with_hardware_and_layer_bytes(
        geom: MoeHeatGeometry,
        cfg: MoeEvictConfig,
        layer_expert_bytes: Vec<u64>,
        hardware: HardwareClass,
    ) -> Result<Self, EngError> {
        geom.validate()?;
        cfg.validate()?;
        if layer_expert_bytes.len() != geom.layers {
            return Err(bad_request(format!(
                "layer_expert_bytes len ({}) != layers ({})",
                layer_expert_bytes.len(),
                geom.layers
            )));
        }
        if layer_expert_bytes.contains(&0) {
            return Err(bad_request(
                "layer_expert_bytes entries must all be nonzero",
            ));
        }
        let total = geom.total_experts()?;
        let (prior_pcie_gb_s, prior_provenance) = Self::bandwidth_prior(&cfg, hardware, None);
        let mut ctrl = Self {
            geom,
            cfg,
            layer_expert_bytes,
            evicted: vec![false; total],
            layer_evicted_count: vec![0; geom.layers],
            last_transition_epoch: vec![None; total],
            last_rebalance_epoch: 0,
            last_swap_epoch: None,
            hardware,
            pci_bus_id: None,
            prior_pcie_gb_s,
            prior_provenance,
            calibrated_pcie_gb_s: None,
            bandwidth_samples: 0,
            gross_evicted_bytes: 0,
            projected_decode_reload_us_per_tok: 0.0,
            projected_prefill_bytes_per_k_tok: 0,
            evictions_committed_total: 0,
            restorations_committed_total: 0,
            swaps_committed_total: 0,
            swap_bytes_total: 0,
            physical_reloads_total: 0,
            physical_reload_bytes_total: 0,
            physical_reload_us_total: 0,
            graph_invalidations_total: 0,
            mailbox_decode_misses_total: 0,
            cost_estimator: ResourceCostEstimator::new(hardware),
            shared_cost: None,
            shadow_audit: CostShadowAuditor::default(),
            shadow_enabled: cfg.shadow_cost_model,
            observed_backing_is_nvme: false,
            nvme_backing_streak: 0,
            warm_backing_streak: 0,
            effective_policy: cfg.policy,
            observed_active_sessions: 1,
            policy_params: CalibratedPolicyParams::for_hardware(hardware, None),
            policy_params_overridden: false,
            clock_origin: Instant::now(),
        };
        if ctrl.cfg.async_cold_staging {
            ctrl.seed_async_overlap_priors();
        }
        Ok(ctrl)
    }

    /// Constructs a controller with exact per-layer expert byte sizes (assuming
    /// [`HardwareClass::DiscreteCuda`] when no runtime hardware profile is supplied).
    pub(crate) fn with_layer_bytes(
        geom: MoeHeatGeometry,
        cfg: MoeEvictConfig,
        layer_expert_bytes: Vec<u64>,
    ) -> Result<Self, EngError> {
        Self::with_hardware_and_layer_bytes(
            geom,
            cfg,
            layer_expert_bytes,
            HardwareClass::DiscreteCuda,
        )
    }

    /// Constructs a controller from a live [`CudaContext`], resolving host classification and PCI
    /// bus identity via `capability::probe`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn with_cuda_context(
        ctx: &crate::kernels::cuda::CudaContext,
        geom: MoeHeatGeometry,
        cfg: MoeEvictConfig,
        layer_expert_bytes: Vec<u64>,
    ) -> Result<Self, EngError> {
        let (hardware, bus_id) = crate::capability::probe::cuda_hardware_profile_for_context(ctx);
        Self::with_host_profile(geom, cfg, layer_expert_bytes, hardware, bus_id)
    }

    /// Constructs a controller from resolved capability hardware classification and optional PCI
    /// bus id, seeding any active discrete PCIe topology prior (no-op on `IntegratedCuda`).
    pub(crate) fn with_host_profile(
        geom: MoeHeatGeometry,
        cfg: MoeEvictConfig,
        layer_expert_bytes: Vec<u64>,
        hardware: HardwareClass,
        pci_bus_id: Option<String>,
    ) -> Result<Self, EngError> {
        let mut ctrl =
            Self::with_hardware_and_layer_bytes(geom, cfg, layer_expert_bytes, hardware)?;
        ctrl.pci_bus_id = pci_bus_id;
        let _ = ctrl.observe_host_pcie_link();
        Ok(ctrl)
    }

    /// Seeds conservative E2 copy/compute overlap priors once per distinct `PayloadBucket`
    /// represented across layers (supports mixed-quant models spanning bucket boundaries).
    fn seed_async_overlap_priors(&mut self) {
        let mut seeded_buckets = Vec::with_capacity(3);
        for &b in &self.layer_expert_bytes {
            let bucket = crate::family::mem::resource_cost::PayloadBucket::of_bytes(b);
            if !seeded_buckets.contains(&bucket) {
                seeded_buckets.push(bucket);
                self.cost_estimator.record_transfer_overlap(
                    TransferChannel::HostToDevicePcie,
                    b,
                    DEFAULT_E2_ASYNC_OVERLAP_PRIOR,
                );
            }
        }
    }

    /// Attaches the device's shared [`SharedResourceCost`] handle so PCIe/NVMe calibration,
    /// storage degradation, and live transport contention coordinate with KV disk and Honeycomb.
    pub(crate) fn attach_shared_cost(&mut self, shared: Arc<SharedResourceCost>) {
        if let Some(link) = self.cost_estimator.observed_pcie_link() {
            shared.observe_pcie_link(Some(link));
        }
        self.shared_cost = Some(shared);
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn shared_cost_arc(&self) -> Option<Arc<SharedResourceCost>> {
        self.shared_cost.as_ref().map(Arc::clone)
    }

    /// True for backing storage that local or shared F3d/NVMe calibration marks degraded.
    pub(crate) fn is_storage_degraded(&self) -> bool {
        self.cost_estimator.is_storage_degraded()
            || self
                .shared_cost
                .as_ref()
                .is_some_and(|s| s.is_storage_degraded())
    }

    /// Live contention state on `channel`, combining caller-observed state with shared in-flight
    /// PCIe/NVMe transfers across expert staging and KV restoration.
    fn live_contention(&self, channel: TransferChannel, local: ContentionState) -> ContentionState {
        match self.shared_cost.as_ref() {
            Some(shared) => local.max(shared.live_contention(channel, 0, false)),
            None => local,
        }
    }

    /// Observes live PCIe link topology `(generation, width)`.
    ///
    /// - Before any live PCIe transfer sample arrives, caps the initial PCIe prior to the
    ///   negotiated link's conservative effective throughput (protecting degraded links such
    ///   as laptop PCIe Gen1/Gen2 negotiation from optimistic class defaults).
    /// - When the negotiated link changes or becomes unavailable, invalidates stale PCIe buckets inside
    ///   `ResourceCostEstimator`, resets `observed_pcie_gb_s` and projected decode latency to
    ///   the active prior, re-seeds E2 overlap priors when async staging is active, and
    ///   returns `true`.
    pub(crate) fn observe_pcie_link(&mut self, link: Option<PcieLinkState>) -> bool {
        if self.hardware != HardwareClass::DiscreteCuda {
            return false;
        }
        let old_effective = self.effective_transfer_gb_s();
        let prev_link = self.cost_estimator.observed_pcie_link();
        let changed = self.cost_estimator.observe_pcie_link(link);
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.observe_pcie_link(link);
        }
        if !self.policy_params_overridden && (changed || (prev_link.is_none() && link.is_some())) {
            self.policy_params = CalibratedPolicyParams::for_hardware(self.hardware, link);
        }
        (self.prior_pcie_gb_s, self.prior_provenance) =
            Self::bandwidth_prior(&self.cfg, self.hardware, link);
        if changed {
            self.calibrated_pcie_gb_s = None;
            self.bandwidth_samples = 0;
            if self.cfg.async_cold_staging {
                self.seed_async_overlap_priors();
            }
        }
        let new_effective = self.effective_transfer_gb_s();
        if self.gross_evicted_bytes > 0
            && new_effective > 0.0
            && (old_effective - new_effective).abs() > 1e-12
        {
            self.projected_decode_reload_us_per_tok *= old_effective / new_effective;
        }
        changed
    }

    /// Probes the live negotiated PCIe link for this controller's hardware domain and bound PCI
    /// bus id through the authoritative capability contract (no-op on `IntegratedCuda` or
    /// non-Linux hosts) and forwards it to [`Self::observe_pcie_link`].
    pub(crate) fn observe_host_pcie_link(&mut self) -> bool {
        let link = crate::family::mem::resource_cost::active_pcie_link_for(
            self.hardware,
            self.pci_bus_id.as_deref(),
        );
        self.observe_pcie_link(link)
    }

    /// Shared engine-wide cadence-gated entry point that also checks for live PCIe link-state
    /// changes once per new heat epoch (zero sysfs reads between epoch boundaries) before
    /// evaluating rebalance economics.
    pub(crate) fn plan_rebalance_if_due_with_host_link(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
    ) -> Option<RebalancePlan> {
        if !self.is_rebalance_epoch_due(heat) {
            return None;
        }
        let _ = self.observe_host_pcie_link();
        let ctx = RebalanceContext::from_runtime_with_params(
            is_prefill,
            active_sessions,
            async_cold_staging_active,
            self.observed_backing_is_nvme,
            self.is_storage_degraded(),
            0.0,
            self.policy_params,
        );
        self.plan_rebalance_if_due_for_context(heat, ctx)
    }

    pub(crate) fn plan_rebalance_if_due_with_host_link_and_context(
        &mut self,
        heat: &MoeHeatEpochTracker,
        ctx: RebalanceContext,
    ) -> Option<RebalancePlan> {
        if !self.is_rebalance_epoch_due(heat) {
            return None;
        }
        let _ = self.observe_host_pcie_link();
        self.plan_rebalance_if_due_for_context(heat, ctx)
    }

    /// Resolves backing classification and degraded storage state from `self`, builds a device
    /// [`RebalanceContext`], and delegates to [`Self::plan_rebalance_if_due_for_context`].
    /// Evaluates `kv_pressure_ratio` lazily ONLY when an epoch boundary is actually due so
    /// off-epoch hot-path calls avoid device memory probes (`cuMemGetInfo`).
    pub(crate) fn plan_rebalance_if_due_for_device(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        backing_is_nvme_default: bool,
        kv_pressure_ratio: impl FnOnce() -> f64,
    ) -> Option<RebalancePlan> {
        if !self.is_rebalance_epoch_due(heat) {
            return None;
        }
        let _ = self.observe_host_pcie_link();
        let backing_is_nvme = self.observed_backing_is_nvme
            || (backing_is_nvme_default
                && self.swaps_committed_total == 0
                && self.physical_reloads_total == 0);
        let ctx = RebalanceContext::from_runtime_with_params(
            is_prefill,
            1,
            false,
            backing_is_nvme,
            self.is_storage_degraded(),
            kv_pressure_ratio(),
            self.policy_params,
        );
        self.plan_rebalance_if_due_for_context(heat, ctx)
    }

    /// Returns the controller's active topology-calibrated policy parameters.
    pub(crate) const fn policy_params(&self) -> CalibratedPolicyParams {
        self.policy_params
    }

    /// Overrides calibrated policy parameters (for controlled qualification or debugging).
    #[cfg(test)]
    pub(crate) fn set_policy_params(&mut self, params: CalibratedPolicyParams) {
        self.policy_params = params;
        self.policy_params_overridden = true;
    }

    /// True when host backing reads recently exhibited physical NVMe bandwidth rather than DRAM.
    pub(crate) const fn observed_backing_is_nvme(&self) -> bool {
        self.observed_backing_is_nvme
    }

    /// Feeds one observed host backing read timing (`MappedFile` / `GgufWeights::read_range`)
    /// into [`ResourceCostEstimator`] as [`TransferChannel::NvmeRead`] whenever bandwidth is
    /// consistently in the physical-storage regime rather than warm DRAM memcpy.
    ///
    /// Applies calibrated noise floors and hysteresis from [`Self::policy_params`] before flipping
    /// `observed_backing_is_nvme` or updating `NvmeRead` calibration.
    pub(crate) fn record_host_backing_read(
        &mut self,
        bytes: u64,
        elapsed_us: u64,
        contention: ContentionState,
    ) {
        let params = self.policy_params;
        if bytes < params.backing_read_min_bytes || elapsed_us < params.backing_read_min_elapsed_us
        {
            return;
        }
        let streak_needed = params.backing_hysteresis_streak.max(1);
        let gb_s = bytes as f64 / (elapsed_us as f64 * 1_000.0);
        if gb_s < params.nvme_detect_below_gb_s {
            self.nvme_backing_streak = self.nvme_backing_streak.saturating_add(1);
            self.warm_backing_streak = 0;
            if self.nvme_backing_streak >= streak_needed {
                let elapsed_ms = (elapsed_us as f64) / 1_000.0;
                let now_secs = self.clock_origin.elapsed().as_secs_f64();
                let effective_contention =
                    self.live_contention(TransferChannel::NvmeRead, contention);
                self.cost_estimator.record_transfer(
                    TransferChannel::NvmeRead,
                    bytes,
                    elapsed_ms,
                    effective_contention,
                    now_secs,
                );
                if let Some(shared) = self.shared_cost.as_ref() {
                    shared.record_transfer(
                        TransferChannel::NvmeRead,
                        bytes,
                        elapsed_ms,
                        Some(effective_contention),
                    );
                }
                self.observed_backing_is_nvme = true;
            }
        } else if gb_s >= params.ram_recover_above_gb_s {
            self.warm_backing_streak = self.warm_backing_streak.saturating_add(1);
            self.nvme_backing_streak = 0;
            if self.warm_backing_streak >= streak_needed && !self.is_storage_degraded() {
                self.observed_backing_is_nvme = false;
            }
        } else {
            self.nvme_backing_streak = 0;
            self.warm_backing_streak = 0;
        }
    }

    /// Mutual-exclusion guard for slack restoration: only per-expert compacted layers that are not
    /// currently whole-promoted by phase residency may be restored by eviction slack.
    pub(crate) const fn is_layer_restorable_by_evict(
        phase_promoted: bool,
        is_compacted: bool,
    ) -> bool {
        !phase_promoted && is_compacted
    }

    /// O(1) check returning `true` when `plan_rebalance_if_due` will evaluate a new heat epoch
    /// (allowing callers to skip periodic hardware topology probes between epoch boundaries).
    pub(crate) fn is_rebalance_epoch_due(&self, heat: &MoeHeatEpochTracker) -> bool {
        if !self.cfg.enabled
            || self.cfg.policy == MoeEvictPolicy::Static
            || self.gross_evicted_bytes == 0
        {
            return false;
        }
        let epoch = heat.epochs_ingested();
        if epoch == 0 || epoch <= self.last_rebalance_epoch {
            return false;
        }
        self.last_swap_epoch.is_none_or(|prev| {
            epoch.saturating_sub(prev) >= self.cfg.swap_min_epoch_interval.max(1)
        })
    }

    pub(crate) fn cost_estimator(&self) -> &ResourceCostEstimator {
        &self.cost_estimator
    }

    pub(crate) fn cost_estimator_mut(&mut self) -> &mut ResourceCostEstimator {
        &mut self.cost_estimator
    }

    /// Evaluates expert cold-reload cost with the attached device-wide shared calibrated
    /// estimator. F3d NVMe and Honeycomb PCIe measurements inform that estimate.
    /// Without an attached handle the local controller estimator takes over.
    pub(crate) fn estimate_cold_reload(
        &self,
        req: ColdReloadRequest,
        now_secs: f64,
    ) -> OperationCostEstimate {
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.estimate_expert_cold_reload(req)
        } else {
            self.cost_estimator
                .estimate_expert_cold_reload(req, now_secs)
        }
    }

    /// Evaluates expert replacement economics with the attached device-wide shared calibrated
    /// estimator. Without an attached handle the local controller estimator takes over.
    pub(crate) fn estimate_replacement(
        &self,
        req: ExpertReplacementRequest,
        now_secs: f64,
    ) -> (OperationCostEstimate, f64) {
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.estimate_expert_replacement(req)
        } else {
            self.cost_estimator
                .estimate_expert_replacement(req, now_secs)
        }
    }

    pub(crate) fn shadow_audit(&self) -> CostShadowAuditor {
        self.shadow_audit
    }

    pub(crate) fn shadow_enabled(&self) -> bool {
        self.shadow_enabled
    }

    pub(crate) fn set_shadow_mode(&mut self, enabled: bool) {
        self.shadow_enabled = enabled;
    }

    pub(crate) fn kv_bytes_per_cell(&self) -> u64 {
        self.geom.kv_bytes_per_cell
    }

    pub(crate) fn has_evicted(&self) -> bool {
        self.gross_evicted_bytes > 0
    }

    /// Maximum additional net VRAM bytes that could still be reclaimed under both the per-layer
    /// cap (`max_evict_pct`) and the layer-spread cap (`max_evicted_layers_pct`).
    pub(crate) fn potential_reclaimable_bytes(&self) -> u64 {
        if !self.cfg.enabled {
            return 0;
        }
        let max_per_layer = self.max_evict_per_layer();
        let max_layers = self.max_evicted_layers();
        let mut active_layers = 0usize;
        let mut additional_gross = 0u64;
        let mut untouched_layer_caps: Vec<u64> = Vec::new();
        for (layer, &bytes) in self.layer_expert_bytes.iter().enumerate() {
            let count = self.layer_evicted_count[layer];
            if count > 0 {
                active_layers += 1;
                let rem_experts = max_per_layer.saturating_sub(count);
                additional_gross =
                    additional_gross.saturating_add(bytes.saturating_mul(rem_experts as u64));
            } else {
                untouched_layer_caps.push(bytes.saturating_mul(max_per_layer as u64));
            }
        }
        let rem_layers = max_layers.saturating_sub(active_layers);
        if rem_layers > 0 && !untouched_layer_caps.is_empty() {
            untouched_layer_caps.sort_unstable_by(|a, b| b.cmp(a));
            for cap_bytes in untouched_layer_caps.into_iter().take(rem_layers) {
                additional_gross = additional_gross.saturating_add(cap_bytes);
            }
        }
        let max_net =
            self.net_reclaimed_for(self.gross_evicted_bytes.saturating_add(additional_gross));
        let cur_net = self.net_reclaimed_for(self.gross_evicted_bytes);
        max_net.saturating_sub(cur_net)
    }

    pub(crate) fn potential_extra_kv_cells(&self) -> usize {
        let bytes = self.potential_reclaimable_bytes();
        let raw = bytes / self.geom.kv_bytes_per_cell.max(1);
        let granule = self.geom.cell_granule.max(1);
        usize::try_from((raw / granule) * granule).unwrap_or(usize::MAX)
    }

    pub(crate) fn record_graph_invalidation(&mut self) {
        self.graph_invalidations_total = self.graph_invalidations_total.saturating_add(1);
    }

    pub(crate) fn record_mailbox_decode_miss(&mut self, served_requests: u64, busy_us: u64) {
        if served_requests == 0 {
            return;
        }
        self.mailbox_decode_misses_total = self
            .mailbox_decode_misses_total
            .saturating_add(served_requests);
        self.physical_reload_us_total = self.physical_reload_us_total.saturating_add(busy_us);
    }

    pub(crate) fn config(&self) -> MoeEvictConfig {
        self.cfg
    }

    pub(crate) fn is_evicted(&self, layer: usize, expert: usize) -> bool {
        if layer >= self.geom.layers || expert >= self.geom.experts_per_layer {
            return false;
        }
        self.evicted[layer * self.geom.experts_per_layer + expert]
    }

    pub(crate) fn layer_resident_count(&self, layer: usize) -> usize {
        self.geom
            .experts_per_layer
            .saturating_sub(self.layer_evicted_count.get(layer).copied().unwrap_or(0))
    }

    pub(crate) fn layer_keep_mask(&self, layer: usize) -> Vec<bool> {
        if layer >= self.geom.layers {
            return Vec::new();
        }
        let e = self.geom.experts_per_layer;
        let base = layer * e;
        self.evicted[base..base + e].iter().map(|&ev| !ev).collect()
    }

    /// Maximum experts permitted to be evicted from any single layer (hard safety cap + never
    /// leaving fewer than `top_k` resident experts).
    fn max_evict_per_layer(&self) -> usize {
        let pct_cap = (self.geom.experts_per_layer * usize::from(self.cfg.max_evict_pct)) / 100;
        let floor_cap = self.geom.experts_per_layer.saturating_sub(self.geom.top_k);
        pct_cap.min(floor_cap)
    }

    /// Maximum distinct routed layers permitted to hold evicted experts simultaneously.
    /// Floored at 2 (clamped to `geom.layers`) so small multi-layer models/tests remain packable.
    fn max_evicted_layers(&self) -> usize {
        let pct_cap = (self.geom.layers * usize::from(self.cfg.max_evicted_layers_pct)) / 100;
        pct_cap.max(2).min(self.geom.layers)
    }

    fn bandwidth_prior(
        cfg: &MoeEvictConfig,
        hardware: HardwareClass,
        link: Option<PcieLinkState>,
    ) -> (f64, BandwidthProvenance) {
        let topology_rate = link.map(|link| {
            link.estimated_effective_gb_s()
                .clamp(MIN_OBSERVED_PCIE_GB_S, MAX_OBSERVED_PCIE_GB_S)
        });
        let configured = cfg.nominal_pcie_gb_s;
        let explicit = (configured - DEFAULT_NOMINAL_PCIE_GB_S).abs() > 1e-9;
        if explicit && topology_rate.is_none_or(|rate| configured < rate) {
            (configured, BandwidthProvenance::ConfigNominalPrior)
        } else if let Some(rate) = topology_rate {
            (rate, BandwidthProvenance::PcieTopologyPrior)
        } else {
            let rate = (TransferChannel::HostToDevicePcie.nominal_bps(hardware) / 1e9)
                .clamp(MIN_OBSERVED_PCIE_GB_S, MAX_OBSERVED_PCIE_GB_S);
            (rate, BandwidthProvenance::HardwareClassPrior)
        }
    }

    fn effective_transfer_gb_s(&self) -> f64 {
        self.calibrated_pcie_gb_s.unwrap_or(self.prior_pcie_gb_s)
    }

    fn effective_bandwidth_provenance(&self) -> BandwidthProvenance {
        if self.calibrated_pcie_gb_s.is_some() {
            BandwidthProvenance::MeasuredCalibrated
        } else {
            self.prior_provenance
        }
    }

    fn pcie_bytes_per_us(&self) -> f64 {
        self.effective_transfer_gb_s() * 1_000.0
    }

    /// Feeds one observed physical PCIe cold-expert reload back into the controller's EWMA
    /// bandwidth estimator so reload cost projections self-calibrate to real hardware.
    pub(crate) fn record_physical_reload(&mut self, bytes: u64, elapsed_us: u64) {
        self.physical_reloads_total = self.physical_reloads_total.saturating_add(1);
        self.physical_reload_bytes_total = self.physical_reload_bytes_total.saturating_add(bytes);
        self.record_pcie_timing_sample(bytes, elapsed_us);
    }

    /// Feeds a deferred GPU-timed PCIe transfer sample harvested asynchronously after an earlier
    /// `record_physical_reload(bytes, 0)` enqueue, without double-counting reload count or bytes.
    pub(crate) fn record_pcie_timing_sample(&mut self, bytes: u64, elapsed_us: u64) {
        self.physical_reload_us_total = self.physical_reload_us_total.saturating_add(elapsed_us);
        self.record_pcie_bandwidth_sample(bytes, elapsed_us);
    }

    /// Updates the EWMA PCIe bandwidth estimator from an observed H2D transfer (e.g. an in-place
    /// slot swap) without incrementing `physical_reloads_total` or `physical_reload_bytes_total`,
    /// keeping reload and swap byte counters strictly disjoint.
    pub(crate) fn record_pcie_bandwidth_sample(&mut self, bytes: u64, elapsed_us: u64) {
        if bytes == 0 || elapsed_us == 0 {
            return;
        }
        let elapsed_ms = (elapsed_us as f64) / 1_000.0;
        let now_secs = self.clock_origin.elapsed().as_secs_f64();
        let pcie_contention =
            self.live_contention(TransferChannel::HostToDevicePcie, ContentionState::Idle);
        if self.shadow_enabled {
            let pre_est = self.estimate_cold_reload(
                ColdReloadRequest {
                    transfer_bytes: bytes,
                    backing_is_nvme: false,
                    async_overlapped: false,
                    contention: pcie_contention,
                },
                now_secs,
            );
            self.shadow_audit
                .record_latency_outcome(&pre_est, elapsed_ms);
        }
        self.cost_estimator.record_transfer(
            TransferChannel::HostToDevicePcie,
            bytes,
            elapsed_ms,
            pcie_contention,
            now_secs,
        );
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.record_transfer(
                TransferChannel::HostToDevicePcie,
                bytes,
                elapsed_ms,
                Some(pcie_contention),
            );
        }
        let sample_gb_s = (bytes as f64 / (elapsed_us as f64 * 1_000.0))
            .clamp(MIN_OBSERVED_PCIE_GB_S, MAX_OBSERVED_PCIE_GB_S);
        let old_effective = self.effective_transfer_gb_s();
        let a = self.cfg.pcie_ewma_alpha;
        let next_calibrated = match self.calibrated_pcie_gb_s {
            Some(prev) => (1.0 - a) * prev + a * sample_gb_s,
            // Initialize calibration directly from the first measured transfer instead of blending
            // an uncalibrated prior into physical telemetry.
            None => sample_gb_s,
        };
        self.calibrated_pcie_gb_s = Some(next_calibrated);
        self.bandwidth_samples = self.bandwidth_samples.saturating_add(1);
        if self.gross_evicted_bytes > 0 && next_calibrated > 0.0 {
            self.projected_decode_reload_us_per_tok *= old_effective / next_calibrated;
        }
    }

    /// Computes expected decode reloads per generated token and batch-deduplicated prefill reload
    /// bytes per 1,000 prefill tokens for physical expert `(layer, expert)`.
    ///
    /// Uses recorded visit counts directly without double-counting visit multiplicity:
    /// - `decode_counts[flat] / decode_tokens` already accumulates all visits (e.g. 3x on Inkling2
    ///   core layers) divided by true normalized decode tokens.
    /// - `decode_ema[flat]` is stored per-visit inside `MoeHeatEpochTracker`, so converting its
    ///   steady-state scale `(1 - decay)` to per-token multiplies by the empirical layer visit
    ///   multiplicity `layer_decode_tokens[layer] / decode_tokens`.
    fn expert_costs(
        &self,
        heat: &MoeHeatEpochTracker,
        layer: usize,
        expert: usize,
        prefill_chunk_tokens: usize,
    ) -> (f64, u64) {
        let flat = layer * self.geom.experts_per_layer + expert;
        let bytes = self.layer_expert_bytes[layer] as f64;
        let reload_us = bytes / self.pcie_bytes_per_us();
        let one_minus_decay = f64::from((1.0 - heat.config().epoch_ema_decay).max(1e-4));

        // 1. Decode marginal reload latency (us/token).
        let dec_tokens = heat.decode_tokens();
        let decode_us_per_tok = if dec_tokens > 0 {
            let rate_long = heat.decode_counts()[flat] as f64 / dec_tokens as f64;
            let layer_mult =
                (heat.layer_decode_tokens()[layer] as f64 / dec_tokens as f64).max(1.0);
            let rate_ema = f64::from(heat.decode_ema()[flat]) * one_minus_decay * layer_mult;
            rate_long.max(rate_ema) * reload_us
        } else {
            0.0
        };

        // 2. Batch-deduplicated prefill PCIe bytes per 1,000 prefill tokens.
        let pre_tokens = heat.prefill_tokens();
        let prefill_bytes_per_k = if pre_tokens > 0 {
            let chunk = prefill_chunk_tokens.max(1) as f64;
            let layer_pre = heat.layer_prefill_tokens()[layer].max(1) as f64;
            let p_visit_long = (heat.prefill_counts()[flat] as f64 / layer_pre).clamp(0.0, 1.0);
            let p_visit_ema =
                (f64::from(heat.prefill_ema()[flat]) * one_minus_decay).clamp(0.0, 1.0);
            let p_visit = p_visit_long.max(p_visit_ema);
            let chunk_hit_prob = 1.0 - (1.0 - p_visit).powf(chunk);
            let layer_mult = (layer_pre / pre_tokens as f64).max(1.0);
            let chunks_per_k = 1_000.0 / chunk;
            (chunk_hit_prob * layer_mult * chunks_per_k * bytes).round() as u64
        } else {
            0
        };

        (decode_us_per_tok, prefill_bytes_per_k)
    }

    fn net_reclaimed_for(&self, gross_bytes: u64) -> u64 {
        if gross_bytes == 0 {
            0
        } else {
            gross_bytes.saturating_sub(self.cfg.staging_reserve_bytes)
        }
    }

    fn current_evicted_totals(
        &self,
        heat: &MoeHeatEpochTracker,
        prefill_chunk_tokens: usize,
    ) -> (f64, u64) {
        let mut dec_us = 0.0f64;
        let mut pre_bytes = 0u64;
        let e = self.geom.experts_per_layer;
        for layer in 0..self.geom.layers {
            for expert in 0..e {
                if self.evicted[layer * e + expert] {
                    let (d, p) = self.expert_costs(heat, layer, expert, prefill_chunk_tokens);
                    dec_us += d;
                    pre_bytes = pre_bytes.saturating_add(p);
                }
            }
        }
        (dec_us, pre_bytes)
    }

    /// Computes a transactional eviction/restoration plan from current heat and memory demand.
    /// Does not mutate residency until [`Self::commit_plan`] is called.
    pub(crate) fn plan(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
    ) -> EvictPlan {
        let epoch = heat.epochs_ingested();
        let heat_geom = heat.geometry();
        debug_assert_eq!(heat_geom.layers, self.geom.layers);
        debug_assert_eq!(heat_geom.experts_per_layer, self.geom.experts_per_layer);
        if heat_geom.layers != self.geom.layers
            || heat_geom.experts_per_layer != self.geom.experts_per_layer
        {
            return self.plan_noop(
                EvictPlanReason::NoPressure,
                epoch,
                self.projected_decode_reload_us_per_tok,
                self.projected_prefill_bytes_per_k_tok,
            );
        }
        let chunk = if demand.prefill_chunk_tokens > 0 {
            demand.prefill_chunk_tokens
        } else {
            512
        };
        let (cur_dec_us, cur_pre_bytes) = self.current_evicted_totals(heat, chunk);

        if demand.force_restore_all || !self.cfg.enabled {
            return self.plan_restore_all(heat, epoch, chunk);
        }
        if demand.deficit_bytes == 0 {
            return self.plan_idle_restore(heat, demand, epoch, chunk, cur_dec_us, cur_pre_bytes);
        }
        self.plan_pressure_evict(heat, demand, epoch, chunk, cur_dec_us, cur_pre_bytes)
    }

    fn plan_noop(
        &self,
        reason: EvictPlanReason,
        epoch: u64,
        projected_decode_reload_us_per_tok: f64,
        projected_prefill_bytes_per_k_tok: u64,
    ) -> EvictPlan {
        EvictPlan {
            reason,
            epoch,
            to_evict: Vec::new(),
            to_restore: Vec::new(),
            gross_evict_bytes: 0,
            restore_bytes: 0,
            resulting_net_reclaimed_bytes: self.net_reclaimed_for(self.gross_evicted_bytes),
            projected_decode_reload_us_per_tok,
            projected_prefill_bytes_per_k_tok,
        }
    }

    /// Rollback / disabled path: restore everything currently evicted (hottest first).
    fn plan_restore_all(&self, heat: &MoeHeatEpochTracker, epoch: u64, chunk: usize) -> EvictPlan {
        let mut to_restore = Vec::new();
        let mut restore_bytes = 0u64;
        let e = self.geom.experts_per_layer;
        for layer in 0..self.geom.layers {
            let bytes = self.layer_expert_bytes[layer];
            for expert in 0..e {
                if self.evicted[layer * e + expert] {
                    let (d, _) = self.expert_costs(heat, layer, expert, chunk);
                    to_restore.push(ExpertMigration {
                        layer,
                        expert,
                        bytes,
                        marginal_decode_us_per_tok_x1000: (d * 1_000.0).round() as u64,
                    });
                    restore_bytes = restore_bytes.saturating_add(bytes);
                }
            }
        }
        to_restore.sort_by(|a, b| {
            b.marginal_decode_us_per_tok_x1000
                .cmp(&a.marginal_decode_us_per_tok_x1000)
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.expert.cmp(&b.expert))
        });
        let reason = if to_restore.is_empty() && !self.cfg.enabled {
            EvictPlanReason::Disabled
        } else {
            EvictPlanReason::ForceRestoreAll
        };
        EvictPlan {
            reason,
            epoch,
            to_evict: Vec::new(),
            to_restore,
            gross_evict_bytes: 0,
            restore_bytes,
            resulting_net_reclaimed_bytes: 0,
            projected_decode_reload_us_per_tok: 0.0,
            projected_prefill_bytes_per_k_tok: 0,
        }
    }

    /// Demand-driven idle / restoration path (`deficit_bytes == 0`): never evict anything new.
    fn plan_idle_restore(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
        epoch: u64,
        chunk: usize,
        cur_dec_us: f64,
        cur_pre_bytes: u64,
    ) -> EvictPlan {
        if self.gross_evicted_bytes == 0 || demand.slack_bytes == 0 {
            return self.plan_noop(
                EvictPlanReason::NoPressure,
                epoch,
                cur_dec_us,
                cur_pre_bytes,
            );
        }
        let candidates = self.collect_restore_candidates(heat, demand, epoch, chunk, cur_pre_bytes);
        let (mut to_restore, mut restore_bytes, used_prefill_override) =
            self.pick_restore_candidates(&candidates, demand, cur_pre_bytes);

        // Never leave 0 < next_gross <= staging_reserve_bytes (net-negative VRAM with staging
        // still pinned). Either finish restoring all remaining evicted experts to reach
        // next_gross == 0 when slack covers them, or unwind partial restores above the reserve.
        let mut next_gross = self.gross_evicted_bytes.saturating_sub(restore_bytes);
        if next_gross > 0 && next_gross <= self.cfg.staging_reserve_bytes {
            (restore_bytes, next_gross) = self.enforce_restore_reserve_floor(
                &candidates,
                &mut to_restore,
                restore_bytes,
                demand.slack_bytes,
            );
        }

        // Recompute projected costs directly from remaining evicted experts (zero float drift).
        let (next_dec_us, next_pre_bytes) = if next_gross == 0 {
            (0.0, 0)
        } else {
            self.remaining_evicted_costs(&candidates, &to_restore)
        };
        let migrations: Vec<ExpertMigration> =
            to_restore.into_iter().map(|(m, _, _, _)| m).collect();
        let reason = if migrations.is_empty() {
            EvictPlanReason::NoPressure
        } else if used_prefill_override {
            EvictPlanReason::PrefillRestore
        } else {
            EvictPlanReason::SlackRestore
        };
        EvictPlan {
            reason,
            epoch,
            to_evict: Vec::new(),
            to_restore: migrations,
            gross_evict_bytes: 0,
            restore_bytes,
            resulting_net_reclaimed_bytes: self.net_reclaimed_for(next_gross),
            projected_decode_reload_us_per_tok: next_dec_us,
            projected_prefill_bytes_per_k_tok: next_pre_bytes,
        }
    }

    /// Collects all currently evicted experts (hottest first) so prefill-budget restoration
    /// can re-check budget per step and full-restore fallback has the complete set.
    fn collect_restore_candidates(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
        epoch: u64,
        chunk: usize,
        cur_pre_bytes: u64,
    ) -> Vec<RestoreCandidate> {
        let e = self.geom.experts_per_layer;
        let mut candidates: Vec<RestoreCandidate> = Vec::new();
        let initially_prefill_over = demand.prefill_active
            && cur_pre_bytes > self.cfg.prefill_pcie_budget_bytes_per_k_tokens;
        for layer in 0..self.geom.layers {
            let bytes = self.layer_expert_bytes[layer];
            for expert in 0..e {
                let flat = layer * e + expert;
                if !self.evicted[flat] {
                    continue;
                }
                let dwell_ok = demand.idle_calm
                    || self.last_transition_epoch[flat]
                        .is_none_or(|t| epoch.saturating_sub(t) >= self.cfg.min_evict_dwell_epochs);
                let (d, p) = self.expert_costs(heat, layer, expert, chunk);
                candidates.push((layer, expert, bytes, d, p, dwell_ok));
            }
        }
        if initially_prefill_over {
            // Prioritize restoring prefill-hottest experts first when prefill thrash exceeds budget.
            candidates.sort_by(|a, b| {
                b.4.cmp(&a.4)
                    .then_with(|| b.3.total_cmp(&a.3))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
        } else {
            candidates.sort_by(|a, b| {
                b.3.total_cmp(&a.3)
                    .then_with(|| b.4.cmp(&a.4))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
        }
        candidates
    }

    fn pick_restore_candidates(
        &self,
        candidates: &[RestoreCandidate],
        demand: MemoryPressureDemand,
        cur_pre_bytes: u64,
    ) -> (Vec<RestorePick>, u64, bool) {
        let e = self.geom.experts_per_layer;
        let mut to_restore: Vec<RestorePick> = Vec::new();
        let mut remaining_slack = demand.slack_bytes;
        let mut restore_bytes = 0u64;
        let mut running_pre_bytes = cur_pre_bytes;
        let mut used_prefill_override = false;
        for (layer, expert, bytes, d, p, dwell_ok) in candidates {
            let still_prefill_over = demand.prefill_active
                && running_pre_bytes > self.cfg.prefill_pcie_budget_bytes_per_k_tokens
                && *p > 0;
            if !dwell_ok && !still_prefill_over {
                continue;
            }
            let required_slack = if still_prefill_over || demand.idle_calm {
                *bytes
            } else {
                (*bytes as f64 * self.cfg.restore_headroom_ratio).ceil() as u64
            };
            if remaining_slack < required_slack {
                continue;
            }
            if still_prefill_over {
                used_prefill_override = true;
            }
            remaining_slack = remaining_slack.saturating_sub(*bytes);
            restore_bytes = restore_bytes.saturating_add(*bytes);
            running_pre_bytes = running_pre_bytes.saturating_sub(*p);
            to_restore.push((
                ExpertMigration {
                    layer: *layer,
                    expert: *expert,
                    bytes: *bytes,
                    marginal_decode_us_per_tok_x1000: (*d * 1_000.0).round() as u64,
                },
                *layer * e + *expert,
                *d,
                *p,
            ));
        }
        (to_restore, restore_bytes, used_prefill_override)
    }

    fn enforce_restore_reserve_floor(
        &self,
        candidates: &[(usize, usize, u64, f64, u64, bool)],
        to_restore: &mut Vec<(ExpertMigration, usize, f64, u64)>,
        mut restore_bytes: u64,
        slack_bytes: u64,
    ) -> (u64, u64) {
        let e = self.geom.experts_per_layer;
        if slack_bytes >= self.gross_evicted_bytes {
            let mut chosen = vec![false; self.evicted.len()];
            for (_, flat, _, _) in to_restore.iter() {
                chosen[*flat] = true;
            }
            for (layer, expert, bytes, d, p, _) in candidates {
                let flat = *layer * e + *expert;
                if !chosen[flat] {
                    chosen[flat] = true;
                    restore_bytes = restore_bytes.saturating_add(*bytes);
                    to_restore.push((
                        ExpertMigration {
                            layer: *layer,
                            expert: *expert,
                            bytes: *bytes,
                            marginal_decode_us_per_tok_x1000: (*d * 1_000.0).round() as u64,
                        },
                        flat,
                        *d,
                        *p,
                    ));
                }
            }
            return (restore_bytes, 0);
        }
        let mut next_gross = self.gross_evicted_bytes.saturating_sub(restore_bytes);
        while next_gross > 0 && next_gross <= self.cfg.staging_reserve_bytes {
            let Some((popped, _, _, _)) = to_restore.pop() else {
                break;
            };
            restore_bytes = restore_bytes.saturating_sub(popped.bytes);
            next_gross = self.gross_evicted_bytes.saturating_sub(restore_bytes);
        }
        (restore_bytes, next_gross)
    }

    fn remaining_evicted_costs(
        &self,
        candidates: &[(usize, usize, u64, f64, u64, bool)],
        to_restore: &[(ExpertMigration, usize, f64, u64)],
    ) -> (f64, u64) {
        let experts_per_layer = self.geom.experts_per_layer;
        let mut restoring = vec![false; self.evicted.len()];
        for (_, flat, _, _) in to_restore {
            restoring[*flat] = true;
        }
        let mut dec_sum = 0.0f64;
        let mut pre_sum = 0u64;
        for (layer, expert, _, d, p, _) in candidates {
            if !restoring[*layer * experts_per_layer + *expert] {
                dec_sum += *d;
                pre_sum = pre_sum.saturating_add(*p);
            }
        }
        (dec_sum, pre_sum)
    }

    /// Pressure-triggered eviction path (`deficit_bytes > 0`).
    fn plan_pressure_evict(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
        epoch: u64,
        chunk: usize,
        cur_dec_us: f64,
        cur_pre_bytes: u64,
    ) -> EvictPlan {
        if epoch < self.cfg.min_epochs_before_evict && !demand.allow_cold_boot {
            return self.plan_noop(
                EvictPlanReason::WarmupHold,
                epoch,
                cur_dec_us,
                cur_pre_bytes,
            );
        }
        // When shared host-RAM admission telemetry reports headroom below the staging reserve,
        // refuse additional pressure eviction (except explicit cold-boot startup fit) so we do
        // not amplify cold NVMe thrashing or push host RAM toward OOM.
        if !demand.allow_cold_boot && demand.has_tight_host_capacity(self.cfg.staging_reserve_bytes)
        {
            return self.plan_noop(
                EvictPlanReason::BudgetCapped,
                epoch,
                cur_dec_us,
                cur_pre_bytes,
            );
        }

        // Size gross eviction against net reclaimed VRAM so incremental eviction delivers at least
        // `deficit_bytes` of net VRAM above `staging_reserve_bytes`.
        let current_net = self.net_reclaimed_for(self.gross_evicted_bytes);
        let desired_gross = current_net
            .saturating_add(demand.deficit_bytes)
            .saturating_add(self.cfg.staging_reserve_bytes);
        let target_gross_evict = desired_gross.saturating_sub(self.gross_evicted_bytes);

        let max_per_layer = self.max_evict_per_layer();
        let mut candidates =
            self.collect_evict_candidates(heat, demand, epoch, chunk, max_per_layer);
        let tier3_start = self.rank_evict_candidates(&mut candidates, max_per_layer);

        let enforce_prefill_budget = demand.prefill_active || heat.prefill_tokens() > 0;
        let (to_evict, gross_evict_bytes, next_dec_us, next_pre_bytes) = self
            .select_evict_migrations(
                &candidates,
                tier3_start,
                target_gross_evict,
                max_per_layer,
                cur_dec_us,
                cur_pre_bytes,
                enforce_prefill_budget,
            );

        // If starting from 0 evicted and the cost-bounded selection doesn't even cover the staging
        // reserve, evicting would produce 0 net reclaimed VRAM — decline cleanly.
        if self.gross_evicted_bytes == 0 && gross_evict_bytes <= self.cfg.staging_reserve_bytes {
            return EvictPlan {
                reason: EvictPlanReason::BudgetCapped,
                epoch,
                to_evict: Vec::new(),
                to_restore: Vec::new(),
                gross_evict_bytes: 0,
                restore_bytes: 0,
                resulting_net_reclaimed_bytes: 0,
                projected_decode_reload_us_per_tok: cur_dec_us,
                projected_prefill_bytes_per_k_tok: cur_pre_bytes,
            };
        }

        let next_gross = self.gross_evicted_bytes.saturating_add(gross_evict_bytes);
        let reason = if gross_evict_bytes >= target_gross_evict {
            EvictPlanReason::PressureEvict
        } else {
            EvictPlanReason::BudgetCapped
        };
        EvictPlan {
            reason,
            epoch,
            to_evict,
            to_restore: Vec::new(),
            gross_evict_bytes,
            restore_bytes: 0,
            resulting_net_reclaimed_bytes: self.net_reclaimed_for(next_gross),
            projected_decode_reload_us_per_tok: next_dec_us,
            projected_prefill_bytes_per_k_tok: next_pre_bytes,
        }
    }

    fn collect_evict_candidates(
        &self,
        heat: &MoeHeatEpochTracker,
        demand: MemoryPressureDemand,
        epoch: u64,
        chunk: usize,
        max_per_layer: usize,
    ) -> Vec<(usize, usize, u64, f64, u64)> {
        let e = self.geom.experts_per_layer;
        let mut candidates: Vec<(usize, usize, u64, f64, u64)> = Vec::new();
        for layer in 0..self.geom.layers {
            if self.layer_evicted_count[layer] >= max_per_layer {
                continue;
            }
            let bytes = self.layer_expert_bytes[layer];
            for expert in 0..e {
                let flat = layer * e + expert;
                if self.evicted[flat] {
                    continue;
                }
                if !demand.allow_cold_boot
                    && let Some(prev_epoch) = self.last_transition_epoch[flat]
                    && epoch.saturating_sub(prev_epoch) < self.cfg.min_resident_dwell_epochs
                {
                    continue;
                }
                let (d, p) = self.expert_costs(heat, layer, expert, chunk);
                candidates.push((layer, expert, bytes, d, p));
            }
        }
        candidates
    }

    /// Pack cold evictions into the fewest layers possible within each decode-cost tier so
    /// physical compaction touches ~1-6 layers instead of scattering 2 experts across all 40
    /// layers (which amplifies D2D/PCIe migration traffic and forces prefill staging on every
    /// layer). Hotter fallback experts (tier 3) pack into already-opened layers first
    /// (including layers freshly opened in tiers 0-2 of this same plan) before opening
    /// untouched layers up to `max_evicted_layers()`. Returns the index of the first tier-3
    /// candidate.
    fn rank_evict_candidates(
        &self,
        candidates: &mut [(usize, usize, u64, f64, u64)],
        max_per_layer: usize,
    ) -> usize {
        let decode_tier = |d: f64| -> u8 {
            if d == 0.0 {
                0
            } else if d <= 0.5 {
                1
            } else if d <= 2.0 {
                2
            } else {
                3
            }
        };
        let n_layers = self.geom.layers;
        let mut tier_buckets: Vec<Vec<Vec<(f64, f64)>>> = vec![vec![Vec::new(); n_layers]; 3];
        for &(layer, _, bytes, d, p) in candidates.iter() {
            let t = usize::from(decode_tier(d));
            if t < 3 {
                tier_buckets[t][layer].push((d / bytes as f64, p as f64 / bytes as f64));
            }
        }
        let mut layer_tier_rank = vec![vec![usize::MAX; n_layers]; 3];
        let dense_threshold = (max_per_layer / 2).max(1);
        for (tier, ranks) in layer_tier_rank.iter_mut().enumerate() {
            let mut per_layer_score: Vec<(usize, u8, u8, f64, f64, usize)> = Vec::new();
            for (l, bucket) in tier_buckets[tier].iter_mut().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                bucket.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                let cap = max_per_layer
                    .saturating_sub(self.layer_evicted_count[l])
                    .min(bucket.len())
                    .max(1);
                let avg_dec = if tier == 0 {
                    0.0
                } else {
                    bucket[..cap].iter().map(|x| x.0).sum::<f64>() / cap as f64
                };
                let avg_pre = bucket[..cap].iter().map(|x| x.1).sum::<f64>() / cap as f64;
                let already_compacted = u8::from(self.layer_evicted_count[l] == 0);
                let dense_packable = u8::from(cap < dense_threshold);
                per_layer_score.push((l, already_compacted, dense_packable, avg_dec, avg_pre, cap));
            }
            per_layer_score.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.total_cmp(&b.3))
                    .then_with(|| a.4.total_cmp(&b.4))
                    .then_with(|| b.5.cmp(&a.5))
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (rank, (l, ..)) in per_layer_score.into_iter().enumerate() {
                ranks[l] = rank;
            }
        }
        candidates.sort_by(|a, b| {
            let ta = decode_tier(a.3);
            let tb = decode_tier(b.3);
            let cost_a = a.3 / a.2 as f64;
            let cost_b = b.3 / b.2 as f64;
            let pre_a = a.4 as f64 / a.2 as f64;
            let pre_b = b.4 as f64 / b.2 as f64;
            ta.cmp(&tb)
                .then_with(|| {
                    if ta < 3 {
                        layer_tier_rank[usize::from(ta)][a.0]
                            .cmp(&layer_tier_rank[usize::from(tb)][b.0])
                            .then_with(|| a.0.cmp(&b.0))
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| cost_a.total_cmp(&cost_b))
                .then_with(|| pre_a.total_cmp(&pre_b))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        candidates.partition_point(|c| decode_tier(c.3) < 3)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_evict_migrations(
        &self,
        candidates: &[(usize, usize, u64, f64, u64)],
        tier3_start: usize,
        target_gross_evict: u64,
        max_per_layer: usize,
        cur_dec_us: f64,
        cur_pre_bytes: u64,
        enforce_prefill_budget: bool,
    ) -> (Vec<ExpertMigration>, u64, f64, u64) {
        let mut layer_evicted = self.layer_evicted_count.clone();
        let mut active_evicted_layers = layer_evicted.iter().filter(|&&c| c > 0).count();
        let max_evicted_layers = self.max_evicted_layers();
        let mut to_evict = Vec::new();
        let mut gross_evict_bytes = 0u64;
        let mut next_dec_us = cur_dec_us;
        let mut next_pre_bytes = cur_pre_bytes;

        let mut try_pick =
            |layer: usize, expert: usize, bytes: u64, d: f64, p: u64, require_open: bool| -> u8 {
                // 0 = continue, 1 = target reached, 2 = untouched layer deferred (when require_open)
                if gross_evict_bytes >= target_gross_evict {
                    return 1;
                }
                if layer_evicted[layer] >= max_per_layer {
                    return 0;
                }
                if layer_evicted[layer] == 0 {
                    if require_open {
                        return 2;
                    }
                    if active_evicted_layers >= max_evicted_layers {
                        return 0;
                    }
                }
                if next_dec_us + d > self.cfg.decode_reload_budget_us_per_token {
                    return 0;
                }
                if enforce_prefill_budget
                    && next_pre_bytes.saturating_add(p)
                        > self.cfg.prefill_pcie_budget_bytes_per_k_tokens
                {
                    return 0;
                }
                if layer_evicted[layer] == 0 {
                    active_evicted_layers += 1;
                }
                layer_evicted[layer] += 1;
                gross_evict_bytes = gross_evict_bytes.saturating_add(bytes);
                next_dec_us += d;
                next_pre_bytes = next_pre_bytes.saturating_add(p);
                to_evict.push(ExpertMigration {
                    layer,
                    expert,
                    bytes,
                    marginal_decode_us_per_tok_x1000: (d * 1_000.0).round() as u64,
                });
                u8::from(gross_evict_bytes >= target_gross_evict)
            };

        let mut done = false;
        for &(layer, expert, bytes, d, p) in &candidates[..tier3_start] {
            if try_pick(layer, expert, bytes, d, p, false) == 1 {
                done = true;
                break;
            }
        }
        if !done {
            // Pass 3a: fill remaining capacity in already-opened layers (including layers opened
            // by tiers 0-2 in this same plan) before opening untouched layers.
            let mut deferred_tier3 = Vec::new();
            for &(layer, expert, bytes, d, p) in &candidates[tier3_start..] {
                match try_pick(layer, expert, bytes, d, p, true) {
                    1 => {
                        done = true;
                        break;
                    }
                    2 => deferred_tier3.push((layer, expert, bytes, d, p)),
                    _ => {}
                }
            }
            // Pass 3b: only if already-opened layers cannot satisfy remaining demand, open fresh
            // layers up to `max_evicted_layers`.
            if !done {
                for (layer, expert, bytes, d, p) in deferred_tier3 {
                    if try_pick(layer, expert, bytes, d, p, false) == 1 {
                        break;
                    }
                }
            }
        }
        (to_evict, gross_evict_bytes, next_dec_us, next_pre_bytes)
    }

    /// Plans eviction of coldest eligible experts specifically within `target_layers` (up to
    /// `max_evict_per_layer()`), keeping hottest experts resident for transactional rollback and
    /// phase demotion.
    pub(crate) fn plan_evict_layers(
        &self,
        heat: &MoeHeatEpochTracker,
        target_layers: &[u32],
        prefill_chunk_tokens: usize,
    ) -> EvictPlan {
        let epoch = heat.epochs_ingested();
        let heat_geom = heat.geometry();
        let chunk = prefill_chunk_tokens.max(1);
        let (cur_dec_us, cur_pre_bytes) = self.current_evicted_totals(heat, chunk);
        let max_per_layer = self.max_evict_per_layer();
        let e = self.geom.experts_per_layer;
        let unique: std::collections::BTreeSet<usize> = target_layers
            .iter()
            .filter_map(|&l| usize::try_from(l).ok())
            .filter(|&l| l < self.geom.layers)
            .collect();

        let mut to_evict = Vec::new();
        let mut gross_evict_bytes = 0u64;
        let mut next_dec_us = cur_dec_us;
        let mut next_pre_bytes = cur_pre_bytes;

        if self.cfg.enabled
            && heat_geom.layers == self.geom.layers
            && heat_geom.experts_per_layer == e
        {
            for layer in unique {
                let slots_left = max_per_layer.saturating_sub(self.layer_evicted_count[layer]);
                if slots_left == 0 {
                    continue;
                }
                let bytes = self.layer_expert_bytes[layer];
                let mut candidates: Vec<(usize, f64, u64)> = (0..e)
                    .filter(|&expert| !self.evicted[layer * e + expert])
                    .map(|expert| {
                        let (d, p) = self.expert_costs(heat, layer, expert, chunk);
                        (expert, d, p)
                    })
                    .collect();
                candidates.sort_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.0.cmp(&b.0))
                });
                for (expert, d, p) in candidates.into_iter().take(slots_left) {
                    gross_evict_bytes = gross_evict_bytes.saturating_add(bytes);
                    next_dec_us += d;
                    next_pre_bytes = next_pre_bytes.saturating_add(p);
                    to_evict.push(ExpertMigration {
                        layer,
                        expert,
                        bytes,
                        marginal_decode_us_per_tok_x1000: (d * 1_000.0).round() as u64,
                    });
                }
            }
        }

        let next_gross = self.gross_evicted_bytes.saturating_add(gross_evict_bytes);
        let reason = if to_evict.is_empty() {
            EvictPlanReason::NoPressure
        } else {
            EvictPlanReason::PressureEvict
        };
        EvictPlan {
            reason,
            epoch,
            to_evict,
            to_restore: Vec::new(),
            gross_evict_bytes,
            restore_bytes: 0,
            resulting_net_reclaimed_bytes: self.net_reclaimed_for(next_gross),
            projected_decode_reload_us_per_tok: next_dec_us,
            projected_prefill_bytes_per_k_tok: next_pre_bytes,
        }
    }

    /// Commits a previously planned migration after the physical GPU migration succeeded.
    pub(crate) fn commit_plan(&mut self, plan: &EvictPlan) {
        self.commit_plan_inner(plan, None, 512);
    }

    /// Marks experts `slots..n_experts` as initially cold on a freshly opened controller for
    /// direct compacted startup.
    #[cfg_attr(
        not(any(feature = "native-cuda", test)),
        allow(
            dead_code,
            reason = "called by native-cuda CompactedExpertStore direct compacted opener"
        )
    )]
    pub(crate) fn seed_initial_compacted(
        &mut self,
        slots_per_layer: &[usize],
    ) -> Result<(), EngError> {
        if slots_per_layer.len() != self.geom.layers {
            return Err(EngError::BadRequest(format!(
                "moe_evict: initial slots len {} != layer count {}",
                slots_per_layer.len(),
                self.geom.layers
            )));
        }
        if self.gross_evicted_bytes != 0 || self.layer_evicted_count.iter().any(|&c| c != 0) {
            return Err(EngError::BadRequest(
                "moe_evict: seed_initial_compacted requires a freshly initialized controller"
                    .into(),
            ));
        }
        let e = self.geom.experts_per_layer;
        let compacts_any = slots_per_layer.iter().any(|&slots| slots < e);
        if compacts_any && !self.cfg.enabled {
            return Err(EngError::BadRequest(
                "moe_evict: direct compacted startup requires MoeEvictConfig::enabled == true"
                    .into(),
            ));
        }
        for (layer, &slots) in slots_per_layer.iter().enumerate() {
            if slots > e || (slots < e && slots <= self.geom.top_k) {
                return Err(EngError::BadRequest(format!(
                    "moe_evict: layer {layer} initial slots {slots} must equal {e} or exceed top_k {}",
                    self.geom.top_k
                )));
            }
        }
        for (layer, &slots) in slots_per_layer.iter().enumerate() {
            if slots == e {
                continue;
            }
            let base = layer * e;
            let evicted = e - slots;
            for expert in slots..e {
                self.evicted[base + expert] = true;
                self.last_transition_epoch[base + expert] = Some(0);
            }
            self.layer_evicted_count[layer] = evicted;
            self.gross_evicted_bytes = self
                .gross_evicted_bytes
                .saturating_add(self.layer_expert_bytes[layer].saturating_mul(evicted as u64));
        }
        Ok(())
    }

    /// Commits a partial subset of migrations and recomputes live decode/prefill projections from
    /// `heat` so partial-failure commits never store stale whole-plan projections.
    pub(crate) fn commit_plan_with_heat(
        &mut self,
        plan: &EvictPlan,
        heat: &MoeHeatEpochTracker,
        prefill_chunk_tokens: usize,
    ) {
        self.commit_plan_inner(plan, Some(heat), prefill_chunk_tokens);
    }

    fn commit_plan_inner(
        &mut self,
        plan: &EvictPlan,
        heat: Option<&MoeHeatEpochTracker>,
        prefill_chunk_tokens: usize,
    ) {
        let e = self.geom.experts_per_layer;
        let mut mutated = false;
        for m in &plan.to_evict {
            if m.layer >= self.geom.layers || m.expert >= e {
                continue;
            }
            let flat = m.layer * e + m.expert;
            if !self.evicted[flat] {
                self.evicted[flat] = true;
                self.layer_evicted_count[m.layer] += 1;
                self.last_transition_epoch[flat] = Some(plan.epoch);
                self.gross_evicted_bytes = self
                    .gross_evicted_bytes
                    .saturating_add(self.layer_expert_bytes[m.layer]);
                self.evictions_committed_total = self.evictions_committed_total.saturating_add(1);
                mutated = true;
            }
        }
        for m in &plan.to_restore {
            if m.layer >= self.geom.layers || m.expert >= e {
                continue;
            }
            let flat = m.layer * e + m.expert;
            if self.evicted[flat] {
                self.evicted[flat] = false;
                self.layer_evicted_count[m.layer] =
                    self.layer_evicted_count[m.layer].saturating_sub(1);
                self.last_transition_epoch[flat] = Some(plan.epoch);
                self.gross_evicted_bytes = self
                    .gross_evicted_bytes
                    .saturating_sub(self.layer_expert_bytes[m.layer]);
                self.restorations_committed_total =
                    self.restorations_committed_total.saturating_add(1);
                mutated = true;
            }
        }
        if mutated {
            let sync_epoch = heat.map_or(plan.epoch, |h| h.epochs_ingested().max(plan.epoch));
            self.last_rebalance_epoch = self.last_rebalance_epoch.max(sync_epoch);
        }
        if self.gross_evicted_bytes == 0 {
            self.projected_decode_reload_us_per_tok = 0.0;
            self.projected_prefill_bytes_per_k_tok = 0;
        } else if let Some(h) = heat {
            let chunk = prefill_chunk_tokens.max(1);
            let (dec_us, pre_bytes) = self.current_evicted_totals(h, chunk);
            self.projected_decode_reload_us_per_tok = dec_us;
            self.projected_prefill_bytes_per_k_tok = pre_bytes;
        } else {
            self.projected_decode_reload_us_per_tok = plan.projected_decode_reload_us_per_tok;
            self.projected_prefill_bytes_per_k_tok = plan.projected_prefill_bytes_per_k_tok;
        }
    }

    /// Exposes this controller's live per-layer resident slot counts and exact per-layer physical
    /// expert byte sizes through the authoritative shared [`HeterogeneousBankGeometry`] contract.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "shared heterogeneous residency contract for P1")
    )]
    pub(crate) fn bank_geometry(&self) -> Result<HeterogeneousBankGeometry, EngError> {
        let layer_slots: Vec<usize> = self
            .layer_evicted_count
            .iter()
            .map(|&ev| self.geom.experts_per_layer.saturating_sub(ev))
            .collect();
        HeterogeneousBankGeometry::new(
            self.geom.experts_per_layer,
            self.geom.top_k,
            layer_slots,
            self.layer_expert_bytes.clone(),
        )
    }

    /// Translates an authoritative [`HeterogeneousBankGeometry`] target into a transactional
    /// [`EvictPlan`] for [`crate::family::step::expert_store::CompactedExpertStore::apply_plan_with_protected`],
    /// reusing the existing shared eviction/restoration machinery without duplicating policy,
    /// allocation, or `ResourceLedger` ownership.
    ///
    /// Layers whose current resident count exceeds `target.layer_slots[l]` evict their coldest
    /// resident experts (by `heat_scores[l]`, lowest score then highest expert id); layers below
    /// target restore their hottest evicted experts (highest score then lowest expert id).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "shared heterogeneous residency contract for P1")
    )]
    pub(crate) fn plan_heterogeneous_target(
        &self,
        target: &HeterogeneousBankGeometry,
        heat_scores: Option<&[Vec<f64>]>,
        epoch: u64,
    ) -> Result<EvictPlan, EngError> {
        let layers = self.geom.layers;
        let experts = self.geom.experts_per_layer;
        if target.layers() != layers
            || target.experts != experts
            || target.top_k != self.geom.top_k
            || target.layer_record_bytes != self.layer_expert_bytes
        {
            return Err(bad_request(format!(
                "heterogeneous target geometry does not match controller ({layers}L x {experts}E, top_k={})",
                self.geom.top_k
            )));
        }
        if let Some(scores) = heat_scores
            && (scores.len() != layers || scores.iter().any(|row| row.len() != experts))
        {
            return Err(bad_request(
                "heterogeneous target heat_scores dimensions do not match controller",
            ));
        }

        let mut to_evict = Vec::new();
        let mut to_restore = Vec::new();
        let mut gross_evict_bytes = 0u64;
        let mut restore_bytes = 0u64;
        let mut resulting_evicted_total = 0usize;

        for layer in 0..layers {
            let cur_resident = experts.saturating_sub(self.layer_evicted_count[layer]);
            let want_resident = target.layer_slots[layer];
            let eb = self.layer_expert_bytes[layer];
            let base = layer * experts;
            let score_of = |e: usize| -> f64 {
                heat_scores
                    .and_then(|s| s.get(layer))
                    .and_then(|row| row.get(e))
                    .copied()
                    .unwrap_or(0.0)
            };

            if cur_resident > want_resident {
                let delta = cur_resident - want_resident;
                let mut resident: Vec<usize> =
                    (0..experts).filter(|&e| !self.evicted[base + e]).collect();
                // Coldest first; tie-break highest expert id first so low-id warm experts stay resident.
                resident
                    .sort_by(|&a, &b| score_of(a).total_cmp(&score_of(b)).then_with(|| b.cmp(&a)));
                for &expert in resident.iter().take(delta) {
                    to_evict.push(ExpertMigration {
                        layer,
                        expert,
                        bytes: eb,
                        marginal_decode_us_per_tok_x1000: 0,
                    });
                    gross_evict_bytes = gross_evict_bytes.saturating_add(eb);
                }
            } else if cur_resident < want_resident {
                let delta = want_resident - cur_resident;
                let mut evicted_ids: Vec<usize> =
                    (0..experts).filter(|&e| self.evicted[base + e]).collect();
                // Hottest first; tie-break lowest expert id first.
                evicted_ids
                    .sort_by(|&a, &b| score_of(b).total_cmp(&score_of(a)).then_with(|| a.cmp(&b)));
                for &expert in evicted_ids.iter().take(delta) {
                    to_restore.push(ExpertMigration {
                        layer,
                        expert,
                        bytes: eb,
                        marginal_decode_us_per_tok_x1000: 0,
                    });
                    restore_bytes = restore_bytes.saturating_add(eb);
                }
            }
            resulting_evicted_total += experts.saturating_sub(want_resident);
        }

        let resulting_gross = self
            .gross_evicted_bytes
            .saturating_add(gross_evict_bytes)
            .saturating_sub(restore_bytes);
        let resulting_net_reclaimed_bytes = if resulting_evicted_total == 0 {
            0
        } else {
            resulting_gross.saturating_sub(self.cfg.staging_reserve_bytes)
        };
        let reason = if to_evict.is_empty() && to_restore.is_empty() {
            EvictPlanReason::NoPressure
        } else if !to_evict.is_empty() {
            EvictPlanReason::PressureEvict
        } else {
            EvictPlanReason::SlackRestore
        };
        Ok(EvictPlan {
            reason,
            epoch,
            to_evict,
            to_restore,
            gross_evict_bytes,
            restore_bytes,
            resulting_net_reclaimed_bytes,
            projected_decode_reload_us_per_tok: self.projected_decode_reload_us_per_tok,
            projected_prefill_bytes_per_k_tok: self.projected_prefill_bytes_per_k_tok,
        })
    }

    /// Plans zero-net-VRAM in-place expert replacements (`evict_expert` <-> `promote_expert`)
    /// inside already-compacted layers under `self.cfg.policy`.
    ///
    /// Preserves exact resident slot count and reclaimed VRAM in every layer, enforces dwell
    /// hysteresis (`min_swap_dwell_epochs`), advantage hysteresis (`swap_hysteresis_ratio`),
    /// per-layer swap cap (`max_swaps_per_layer_per_epoch`), and (for [`MoeEvictPolicy::CostAware`])
    /// strict payback over `swap_payback_epochs` against the 1x promotion transfer cost.
    pub(crate) fn resolve_effective_rebalance(
        &self,
        ctx: RebalanceContext,
    ) -> EffectiveRebalanceDecision {
        let backing_is_nvme = ctx.backing_is_nvme || self.observed_backing_is_nvme;
        let base_interval = self.cfg.swap_min_epoch_interval.max(1);
        let base_cap = self.cfg.max_swaps_per_layer_per_epoch;
        if self.cfg.policy != MoeEvictPolicy::Auto {
            return EffectiveRebalanceDecision {
                policy: self.cfg.policy,
                use_unified_cost_gate: self.cfg.unified_cost_gate
                    && self.cfg.policy == MoeEvictPolicy::CostAware,
                min_epoch_interval: base_interval,
                max_swaps_per_layer: base_cap,
                backing_is_nvme,
            };
        }
        if !self.cfg.enabled || self.gross_evicted_bytes == 0 || base_cap == 0 {
            return EffectiveRebalanceDecision {
                policy: MoeEvictPolicy::Static,
                use_unified_cost_gate: false,
                min_epoch_interval: base_interval,
                max_swaps_per_layer: 0,
                backing_is_nvme,
            };
        }

        let degraded = ctx.contention == ContentionState::Degraded || self.is_storage_degraded();
        let total_expert_bytes: u64 = self
            .layer_expert_bytes
            .iter()
            .copied()
            .sum::<u64>()
            .saturating_mul(self.geom.experts_per_layer as u64)
            .max(1);
        let evicted_ratio = (self.gross_evicted_bytes as f64) / (total_expert_bytes as f64);

        let params = self.policy_params;
        // Never auto-promote the unified cost gate without measured benefit (RTX 3090 cold-cache
        // campaign measured E1.2-G unified at 295.8s / 178 swaps vs E1.2-F cost_aware at 289.7s /
        // 2121 swaps); honor only explicit operator opt-in (`FIFI_MOE_EVICT_UNIFIED_COST=1`).
        let use_unified_cost_gate = self.cfg.unified_cost_gate;

        if matches!(
            self.hardware,
            HardwareClass::IntegratedCuda | HardwareClass::UnifiedMlx
        ) {
            return EffectiveRebalanceDecision {
                policy: MoeEvictPolicy::CostAware,
                use_unified_cost_gate,
                min_epoch_interval: base_interval.max(2),
                max_swaps_per_layer: base_cap.min(2),
                backing_is_nvme,
            };
        }

        if backing_is_nvme || degraded {
            // Cold NVMe or degraded storage: select CostAware (measured end-to-end winner on
            // cold NVMe without PhaseAware's extra swap-induced NVMe read amplification).
            return EffectiveRebalanceDecision {
                policy: MoeEvictPolicy::CostAware,
                use_unified_cost_gate,
                min_epoch_interval: base_interval.max(2),
                max_swaps_per_layer: base_cap.min(if degraded { 1 } else { 2 }),
                backing_is_nvme: true,
            };
        }

        let contended = ctx.contention == ContentionState::Contended
            || ctx.active_sessions >= params.contended_sessions_threshold
            || ctx.kv_pressure_ratio >= params.contended_kv_pressure
            || evicted_ratio >= params.high_eviction_ratio_threshold;
        if contended {
            return EffectiveRebalanceDecision {
                policy: MoeEvictPolicy::CostAware,
                use_unified_cost_gate,
                min_epoch_interval: base_interval.max(2),
                max_swaps_per_layer: base_cap.min(2),
                backing_is_nvme,
            };
        }

        // Warm host-RAM backing: leverage PhaseAware's measured PCIe byte reduction (-14.6% to
        // -15.9%) during low-concurrency prefill or on narrow/degraded PCIe links, and CostAware
        // during steady decode.
        let narrow_pcie = self.effective_transfer_gb_s() < params.narrow_pcie_gb_s_threshold;
        let policy = if (ctx.is_prefill
            && ctx.active_sessions <= params.moderate_sessions_threshold)
            || narrow_pcie
        {
            MoeEvictPolicy::PhaseAware
        } else {
            MoeEvictPolicy::CostAware
        };
        EffectiveRebalanceDecision {
            policy,
            use_unified_cost_gate: use_unified_cost_gate && policy == MoeEvictPolicy::CostAware,
            // During prefill, amortize rebalance evaluations over 16 chunks (~8,192 tokens at
            // chunk=512) without coarsening per-chunk `empirical_prefill_chunk_prob` tracking.
            min_epoch_interval: if ctx.is_prefill {
                base_interval.max(16)
            } else {
                base_interval
            },
            max_swaps_per_layer: base_cap,
            backing_is_nvme,
        }
    }

    pub(crate) fn plan_rebalance(
        &self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
    ) -> RebalancePlan {
        self.plan_rebalance_with_resolved(
            heat,
            is_prefill,
            self.cfg.policy,
            self.cfg.max_swaps_per_layer_per_epoch,
        )
    }

    fn plan_rebalance_with_resolved(
        &self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        policy: MoeEvictPolicy,
        max_swaps: usize,
    ) -> RebalancePlan {
        let epoch = heat.epochs_ingested();
        let heat_geom = heat.geometry();
        if !self.cfg.enabled
            || policy == MoeEvictPolicy::Static
            || policy == MoeEvictPolicy::Auto
            || self.gross_evicted_bytes == 0
            || max_swaps == 0
            || epoch == 0
            || heat_geom.layers != self.geom.layers
            || heat_geom.experts_per_layer != self.geom.experts_per_layer
        {
            return RebalancePlan {
                epoch,
                swaps: Vec::new(),
                total_swap_bytes: 0,
            };
        }

        let scoring = RebalanceScoring::new(heat, policy, is_prefill);
        let mut swaps = Vec::new();
        let mut total_swap_bytes = 0u64;
        for layer in 0..self.geom.layers {
            total_swap_bytes = total_swap_bytes.saturating_add(
                self.collect_layer_swaps(&scoring, epoch, layer, max_swaps, &mut swaps),
            );
        }
        RebalancePlan {
            epoch,
            swaps,
            total_swap_bytes,
        }
    }

    fn collect_layer_swaps(
        &self,
        scoring: &RebalanceScoring<'_>,
        epoch: u64,
        layer: usize,
        max_swaps: usize,
        swaps: &mut Vec<ExpertSwap>,
    ) -> u64 {
        let e = self.geom.experts_per_layer;
        let evicted_in_layer = self.layer_evicted_count[layer];
        if evicted_in_layer == 0 || evicted_in_layer >= e {
            return 0;
        }
        let layer_base = layer * e;
        let (mut resident, mut evicted) = (Vec::new(), Vec::new());
        for expert in 0..e {
            let flat = layer_base + expert;
            let dwell_ok = self.last_transition_epoch[flat]
                .is_none_or(|prev| epoch.saturating_sub(prev) >= self.cfg.min_swap_dwell_epochs);
            if !dwell_ok {
                continue;
            }
            let (primary, tie) = scoring.score_expert(layer, flat);
            if self.evicted[flat] {
                if primary > 0.0 {
                    evicted.push((expert, primary, tie));
                }
            } else {
                resident.push((expert, primary, tie));
            }
        }
        if resident.is_empty() || evicted.is_empty() {
            return 0;
        }
        // Sort resident coldest-first, evicted hottest-first (deterministic tie-break by id).
        resident.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        evicted.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let bytes = self.layer_expert_bytes[layer];
        let mut layer_swap_bytes = 0u64;
        let cap = resident.len().min(evicted.len()).min(max_swaps);
        for i in 0..cap {
            let (cold_e, cold_s, _) = resident[i];
            let (hot_e, hot_s, _) = evicted[i];
            if hot_s <= cold_s
                || !scoring.swap_advantage_ok(
                    &self.cfg,
                    layer_base,
                    (cold_e, cold_s),
                    (hot_e, hot_s),
                )
            {
                break;
            }
            swaps.push(ExpertSwap {
                layer,
                evict_expert: cold_e,
                promote_expert: hot_e,
                bytes,
            });
            layer_swap_bytes = layer_swap_bytes.saturating_add(bytes);
        }
        layer_swap_bytes
    }

    /// Shadow-mode comparison of `plan_rebalance` against [`ResourceCostEstimator`]'s unified
    /// latency/disruption/confidence economic contract (`T_benefit = T_future_misses_avoided -
    /// T_replacement - T_disruption`). Never modifies residency or production rebalance plans.
    pub(crate) fn shadow_compare_rebalance(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
        contention: ContentionState,
    ) -> RebalanceShadowSummary {
        self.shadow_compare_rebalance_with_backing(
            heat,
            is_prefill,
            active_sessions,
            async_cold_staging_active,
            contention,
            self.observed_backing_is_nvme,
            self.cfg.policy,
            self.cfg.max_swaps_per_layer_per_epoch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn shadow_compare_rebalance_with_backing(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
        contention: ContentionState,
        backing_is_nvme: bool,
        resolved_policy: MoeEvictPolicy,
        max_swaps: usize,
    ) -> RebalanceShadowSummary {
        let mut summary = RebalanceShadowSummary::default();
        if !self.cfg.enabled || self.gross_evicted_bytes == 0 {
            return summary;
        }
        let heat_geom = heat.geometry();
        if heat_geom.layers != self.geom.layers
            || heat_geom.experts_per_layer != self.geom.experts_per_layer
        {
            return summary;
        }
        let legacy_plan =
            self.plan_rebalance_with_resolved(heat, is_prefill, resolved_policy, max_swaps);
        let legacy_set: std::collections::BTreeSet<(usize, usize, usize)> = legacy_plan
            .swaps
            .iter()
            .map(|s| (s.layer, s.evict_expert, s.promote_expert))
            .collect();

        let epoch = heat.epochs_ingested();
        let e = self.geom.experts_per_layer;
        let dec_tokens = heat.decode_tokens();
        let decay_norm = f64::from(1.0 - heat.config().epoch_ema_decay).max(1e-6);
        let decode_epoch_steps = (heat.config().epoch_steps.max(1)) as f64;
        let now_secs = self.clock_origin.elapsed().as_secs_f64();

        let expected_reloads_of = |layer: usize, flat: usize| -> (f64, f64) {
            let dec_ema = f64::from(heat.decode_ema()[flat]) * decay_norm;
            let pre_ema = f64::from(heat.prefill_ema()[flat]) * decay_norm;
            let pre_chunk = heat.empirical_prefill_chunk_prob(flat);
            let layer_mult = if dec_tokens > 0 {
                (heat.layer_decode_tokens()[layer] as f64 / dec_tokens as f64).max(1.0)
            } else {
                1.0
            };
            let dec_reloads_per_epoch = dec_ema * layer_mult * decode_epoch_steps;
            let primary = if is_prefill {
                pre_chunk + 0.25 * dec_reloads_per_epoch
            } else {
                dec_reloads_per_epoch + 0.25 * pre_chunk
            };
            (primary, dec_ema + pre_ema)
        };

        for layer in 0..self.geom.layers {
            let evicted_in_layer = self.layer_evicted_count[layer];
            if evicted_in_layer == 0 || evicted_in_layer >= e {
                continue;
            }
            let bytes = self.layer_expert_bytes[layer];
            let mut resident: Vec<(usize, f64, f64)> = Vec::new();
            let mut evicted: Vec<(usize, f64, f64)> = Vec::new();
            for expert in 0..e {
                let flat = layer * e + expert;
                let dwell_ok = self.last_transition_epoch[flat].is_none_or(|prev| {
                    epoch.saturating_sub(prev) >= self.cfg.min_swap_dwell_epochs
                });
                if !dwell_ok {
                    continue;
                }
                let (reloads, tie) = expected_reloads_of(layer, flat);
                if self.evicted[flat] {
                    if reloads > 0.0 {
                        evicted.push((expert, reloads, tie));
                    }
                } else {
                    resident.push((expert, reloads, tie));
                }
            }
            resident.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            evicted.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let cap = resident.len().min(evicted.len()).min(max_swaps);
            for i in 0..cap {
                let (cold_e, cold_r, _) = resident[i];
                let (hot_e, hot_r, _) = evicted[i];
                if hot_r <= cold_r {
                    break;
                }
                let (est, disruption_ms) = self.estimate_replacement(
                    ExpertReplacementRequest {
                        expert_bytes: bytes,
                        host_stage_bytes: bytes,
                        hot_reloads_per_epoch: hot_r,
                        cold_reloads_per_epoch: cold_r,
                        payback_epochs: self.cfg.swap_payback_epochs,
                        backing_is_nvme,
                        async_cold_staging_active,
                        contention,
                        active_sessions,
                        sync_disruption_base_ms: swap_disruption_base_ms(async_cold_staging_active),
                    },
                    now_secs,
                );
                let legacy_act = legacy_set.contains(&(layer, cold_e, hot_e));
                let unified_act = est.is_economically_beneficial(disruption_ms, 0.0, 0.25);
                let net_ms = est.net_benefit_ms(disruption_ms);
                if self.shadow_enabled {
                    self.shadow_audit
                        .record_decision_comparison(legacy_act, unified_act, net_ms);
                }
                summary.pairs_evaluated += 1;
                if legacy_act {
                    summary.legacy_swaps += 1;
                }
                if unified_act {
                    summary.unified_swaps += 1;
                    summary.total_unified_net_benefit_ms += net_ms;
                }
                if legacy_act == unified_act {
                    summary.agreements += 1;
                } else {
                    summary.disagreements += 1;
                }
            }
        }
        summary
    }

    /// Context-aware rebalance planner used by runtime stores:
    /// - When `FIFI_MOE_EVICT_UNIFIED_COST=1` with `CostAware`, evaluates each candidate pair via
    ///   [`ResourceCostEstimator::estimate_expert_replacement`] (`T_exposed_avoided - T_replace -
    ///   T_disruption`, accounting for E2 async overlap and active-session disruption).
    /// - Otherwise runs `plan_rebalance` unchanged (and, when `FIFI_COST_MODEL_SHADOW=1`, records
    ///   shadow-mode counterfactual comparisons without altering production decisions).
    pub(crate) fn plan_rebalance_with_context(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
    ) -> RebalancePlan {
        self.plan_rebalance_for_context(
            heat,
            RebalanceContext::from_runtime_with_params(
                is_prefill,
                active_sessions,
                async_cold_staging_active,
                self.observed_backing_is_nvme,
                self.is_storage_degraded(),
                0.0,
                self.policy_params,
            ),
        )
    }

    pub(crate) fn plan_rebalance_for_context(
        &mut self,
        heat: &MoeHeatEpochTracker,
        ctx: RebalanceContext,
    ) -> RebalancePlan {
        let decision = self.resolve_effective_rebalance(ctx);
        self.effective_policy = decision.policy;
        self.observed_active_sessions = ctx.active_sessions.max(1);
        let is_prefill = ctx.is_prefill;
        let active_sessions = ctx.active_sessions;
        let async_cold_staging_active = ctx.async_cold_staging_active;
        if !decision.use_unified_cost_gate {
            if self.shadow_enabled {
                let _ = self.shadow_compare_rebalance_with_backing(
                    heat,
                    is_prefill,
                    active_sessions,
                    async_cold_staging_active,
                    ctx.contention,
                    decision.backing_is_nvme,
                    decision.policy,
                    decision.max_swaps_per_layer,
                );
            }
            return self.plan_rebalance_with_resolved(
                heat,
                is_prefill,
                decision.policy,
                decision.max_swaps_per_layer,
            );
        }

        let epoch = heat.epochs_ingested();
        let noop = RebalancePlan {
            epoch,
            swaps: Vec::new(),
            total_swap_bytes: 0,
        };
        if !self.cfg.enabled
            || decision.policy == MoeEvictPolicy::Static
            || self.gross_evicted_bytes == 0
        {
            return noop;
        }
        let heat_geom = heat.geometry();
        if heat_geom.layers != self.geom.layers
            || heat_geom.experts_per_layer != self.geom.experts_per_layer
        {
            return noop;
        }

        let legacy_set: Option<std::collections::BTreeSet<(usize, usize, usize)>> =
            if self.shadow_enabled {
                Some(
                    self.plan_rebalance_with_resolved(
                        heat,
                        is_prefill,
                        decision.policy,
                        decision.max_swaps_per_layer,
                    )
                    .swaps
                    .into_iter()
                    .map(|s| (s.layer, s.evict_expert, s.promote_expert))
                    .collect(),
                )
            } else {
                None
            };

        let e = self.geom.experts_per_layer;
        let dec_tokens = heat.decode_tokens();
        let decay_norm = f64::from(1.0 - heat.config().epoch_ema_decay).max(1e-6);
        let decode_epoch_steps = (heat.config().epoch_steps.max(1)) as f64;
        let now_secs = self.clock_origin.elapsed().as_secs_f64();
        let base_disruption_ms = swap_disruption_base_ms(async_cold_staging_active);

        let expected_reloads_of = |layer: usize, flat: usize| -> (f64, f64) {
            let dec_ema = f64::from(heat.decode_ema()[flat]) * decay_norm;
            let pre_ema = f64::from(heat.prefill_ema()[flat]) * decay_norm;
            let pre_chunk = heat.empirical_prefill_chunk_prob(flat);
            let layer_mult = if dec_tokens > 0 {
                (heat.layer_decode_tokens()[layer] as f64 / dec_tokens as f64).max(1.0)
            } else {
                1.0
            };
            let dec_reloads_per_epoch = dec_ema * layer_mult * decode_epoch_steps;
            let primary = if is_prefill {
                pre_chunk + 0.25 * dec_reloads_per_epoch
            } else {
                dec_reloads_per_epoch + 0.25 * pre_chunk
            };
            (primary, dec_ema + pre_ema)
        };

        let mut swaps = Vec::new();
        let mut total_swap_bytes = 0u64;
        for layer in 0..self.geom.layers {
            let evicted_in_layer = self.layer_evicted_count[layer];
            if evicted_in_layer == 0 || evicted_in_layer >= e {
                continue;
            }
            let bytes = self.layer_expert_bytes[layer];
            let mut resident: Vec<(usize, f64, f64)> = Vec::new();
            let mut evicted: Vec<(usize, f64, f64)> = Vec::new();
            for expert in 0..e {
                let flat = layer * e + expert;
                let dwell_ok = self.last_transition_epoch[flat].is_none_or(|prev| {
                    epoch.saturating_sub(prev) >= self.cfg.min_swap_dwell_epochs
                });
                if !dwell_ok {
                    continue;
                }
                let (reloads, tie) = expected_reloads_of(layer, flat);
                if self.evicted[flat] {
                    if reloads > 0.0 {
                        evicted.push((expert, reloads, tie));
                    }
                } else {
                    resident.push((expert, reloads, tie));
                }
            }
            resident.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            evicted.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let cap = resident
                .len()
                .min(evicted.len())
                .min(decision.max_swaps_per_layer);
            for i in 0..cap {
                let (cold_e, cold_r, _) = resident[i];
                let (hot_e, hot_r, _) = evicted[i];
                if hot_r <= cold_r {
                    break;
                }
                let ratio_ok = if cold_r > 0.0 {
                    hot_r >= cold_r * self.cfg.swap_hysteresis_ratio
                } else {
                    hot_r > 0.0
                };
                if !ratio_ok {
                    break;
                }
                let (est, disruption_ms) = self.estimate_replacement(
                    ExpertReplacementRequest {
                        expert_bytes: bytes,
                        host_stage_bytes: bytes,
                        hot_reloads_per_epoch: hot_r,
                        cold_reloads_per_epoch: cold_r,
                        payback_epochs: self.cfg.swap_payback_epochs,
                        backing_is_nvme: decision.backing_is_nvme,
                        async_cold_staging_active,
                        contention: ctx.contention,
                        active_sessions,
                        sync_disruption_base_ms: base_disruption_ms,
                    },
                    now_secs,
                );
                let unified_act = est.is_economically_beneficial(disruption_ms, 0.0, 0.25);
                if let Some(ref legacy) = legacy_set {
                    let legacy_act = legacy.contains(&(layer, cold_e, hot_e));
                    self.shadow_audit.record_decision_comparison(
                        legacy_act,
                        unified_act,
                        est.net_benefit_ms(disruption_ms),
                    );
                }
                if !unified_act {
                    break;
                }
                swaps.push(ExpertSwap {
                    layer,
                    evict_expert: cold_e,
                    promote_expert: hot_e,
                    bytes,
                });
                total_swap_bytes = total_swap_bytes.saturating_add(bytes);
            }
        }
        RebalancePlan {
            epoch,
            swaps,
            total_swap_bytes,
        }
    }

    /// Shared engine-wide cadence and epoch-gated entry point for zero-net-VRAM in-place expert
    /// replacement. Consumed by `CompactedExpertStore` (Qwen3.6, Raon-1, and recipe-based MoE
    /// families), Inkling-2 `GgufCuda`, and future backends so every MoE family inherits
    /// identical monotonic epoch gating, cadence batching (`swap_min_epoch_interval`), dwell,
    /// hysteresis, shadow auditing, and `ResourceCostEstimator` overlap/disruption gating.
    pub(crate) fn plan_rebalance_if_due(
        &mut self,
        heat: &MoeHeatEpochTracker,
        is_prefill: bool,
        active_sessions: usize,
        async_cold_staging_active: bool,
    ) -> Option<RebalancePlan> {
        self.plan_rebalance_if_due_for_context(
            heat,
            RebalanceContext::from_runtime_with_params(
                is_prefill,
                active_sessions,
                async_cold_staging_active,
                self.observed_backing_is_nvme,
                self.is_storage_degraded(),
                0.0,
                self.policy_params,
            ),
        )
    }

    pub(crate) fn plan_rebalance_if_due_for_context(
        &mut self,
        heat: &MoeHeatEpochTracker,
        ctx: RebalanceContext,
    ) -> Option<RebalancePlan> {
        if !self.cfg.enabled
            || self.cfg.policy == MoeEvictPolicy::Static
            || self.gross_evicted_bytes == 0
        {
            return None;
        }
        let epoch = heat.epochs_ingested();
        if epoch == 0 || epoch <= self.last_rebalance_epoch {
            return None;
        }
        let decision = self.resolve_effective_rebalance(ctx);
        if let Some(prev) = self.last_swap_epoch
            && epoch.saturating_sub(prev) < decision.min_epoch_interval.max(1)
        {
            self.last_rebalance_epoch = epoch;
            return None;
        }
        self.last_rebalance_epoch = epoch;
        let plan = self.plan_rebalance_for_context(heat, ctx);
        (!plan.is_noop()).then_some(plan)
    }

    /// Commits a subset or full set of zero-net-VRAM swaps after in-place GPU slot writes succeed.
    pub(crate) fn commit_rebalance(
        &mut self,
        plan: &RebalancePlan,
        heat: &MoeHeatEpochTracker,
        prefill_chunk_tokens: usize,
    ) {
        let e = self.geom.experts_per_layer;
        let mut committed = 0u64;
        for swap in &plan.swaps {
            if swap.layer >= self.geom.layers
                || swap.evict_expert >= e
                || swap.promote_expert >= e
                || swap.evict_expert == swap.promote_expert
            {
                continue;
            }
            let flat_evict = swap.layer * e + swap.evict_expert;
            let flat_promote = swap.layer * e + swap.promote_expert;
            if !self.evicted[flat_evict] && self.evicted[flat_promote] {
                self.evicted[flat_evict] = true;
                self.evicted[flat_promote] = false;
                self.last_transition_epoch[flat_evict] = Some(plan.epoch);
                self.last_transition_epoch[flat_promote] = Some(plan.epoch);
                self.swaps_committed_total = self.swaps_committed_total.saturating_add(1);
                self.swap_bytes_total = self
                    .swap_bytes_total
                    .saturating_add(self.layer_expert_bytes[swap.layer]);
                committed += 1;
            }
        }
        if committed > 0 {
            self.last_swap_epoch = Some(
                self.last_swap_epoch
                    .map_or(plan.epoch, |prev| prev.max(plan.epoch)),
            );
            self.last_rebalance_epoch = self.last_rebalance_epoch.max(plan.epoch);
        }
        if committed > 0 && self.gross_evicted_bytes > 0 {
            let heat_geom = heat.geometry();
            if heat_geom.layers == self.geom.layers
                && heat_geom.experts_per_layer == self.geom.experts_per_layer
            {
                let chunk = prefill_chunk_tokens.max(1);
                let (dec_us, pre_bytes) = self.current_evicted_totals(heat, chunk);
                self.projected_decode_reload_us_per_tok = dec_us;
                self.projected_prefill_bytes_per_k_tok = pre_bytes;
            }
        }
    }

    /// Records PCIe bandwidth, commits succeeded zero-net-VRAM swaps, and mirrors any failed-slot
    /// unmap into [`Self::commit_plan_with_heat`] so controller placement stays synchronized.
    pub(crate) fn commit_compacted_rebalance(
        &mut self,
        heat: &MoeHeatEpochTracker,
        epoch: u64,
        committed_swaps: Vec<ExpertSwap>,
        bw_sample: Option<(u64, u64)>,
        torn_evict: Option<(usize, usize, u64)>,
        prefill_chunk_tokens: usize,
    ) -> (usize, Option<(&'static str, u64, f64)>) {
        let committed_count = committed_swaps.len();
        if committed_count > 0 {
            if let Some((uploaded_bytes, elapsed_us)) = bw_sample {
                self.record_pcie_bandwidth_sample(uploaded_bytes, elapsed_us);
            }
            let committed_plan = RebalancePlan {
                epoch,
                total_swap_bytes: committed_swaps
                    .iter()
                    .fold(0u64, |acc, s| acc.saturating_add(s.bytes)),
                swaps: committed_swaps,
            };
            self.commit_rebalance(&committed_plan, heat, prefill_chunk_tokens);
        }
        if let Some((t_layer, t_expert, t_bytes)) = torn_evict {
            let torn_plan = EvictPlan {
                reason: EvictPlanReason::PressureEvict,
                epoch,
                gross_evict_bytes: t_bytes,
                restore_bytes: 0,
                to_evict: vec![ExpertMigration {
                    layer: t_layer,
                    expert: t_expert,
                    bytes: t_bytes,
                    marginal_decode_us_per_tok_x1000: 0,
                }],
                to_restore: Vec::new(),
                resulting_net_reclaimed_bytes: 0,
                projected_decode_reload_us_per_tok: 0.0,
                projected_prefill_bytes_per_k_tok: 0,
            };
            self.commit_plan_with_heat(&torn_plan, heat, prefill_chunk_tokens);
        }
        let summary = (committed_count > 0).then(|| {
            let rep = self.report();
            (
                self.effective_policy.as_str(),
                rep.swaps_committed_total,
                rep.observed_pcie_gb_s,
            )
        });
        (committed_count, summary)
    }

    /// Returns a portable telemetry snapshot of current physical eviction state.
    pub(crate) fn report(&self) -> MoeEvictReport {
        let evicted_experts: u64 = self.layer_evicted_count.iter().map(|&c| c as u64).sum();
        let net_reclaimed_bytes = self.net_reclaimed_for(self.gross_evicted_bytes);
        let raw_cells = net_reclaimed_bytes / self.geom.kv_bytes_per_cell.max(1);
        let net_extra_kv_cells = (raw_cells / self.geom.cell_granule) * self.geom.cell_granule;
        MoeEvictReport {
            enabled: self.cfg.enabled,
            total_experts: (self.geom.layers as u64)
                .saturating_mul(self.geom.experts_per_layer as u64),
            evicted_experts,
            gross_evicted_bytes: self.gross_evicted_bytes,
            net_reclaimed_bytes,
            net_extra_kv_cells,
            projected_decode_reload_us_per_tok: self.projected_decode_reload_us_per_tok,
            projected_prefill_bytes_per_k_tok: self.projected_prefill_bytes_per_k_tok,
            observed_pcie_gb_s: self.effective_transfer_gb_s(),
            prior_pcie_gb_s: self.prior_pcie_gb_s,
            calibrated_pcie_gb_s: self.calibrated_pcie_gb_s,
            bandwidth_is_measured: self.calibrated_pcie_gb_s.is_some(),
            bandwidth_samples: self.bandwidth_samples,
            bandwidth_provenance: self.effective_bandwidth_provenance(),
            hardware_class: self.hardware,
            pcie_link: self.cost_estimator.observed_pcie_link(),
            evictions_committed_total: self.evictions_committed_total,
            restorations_committed_total: self.restorations_committed_total,
            swaps_committed_total: self.swaps_committed_total,
            swap_bytes_total: self.swap_bytes_total,
            physical_reloads_total: self.physical_reloads_total,
            physical_reload_bytes_total: self.physical_reload_bytes_total,
            physical_reload_us_total: self.physical_reload_us_total,
            graph_invalidations_total: self.graph_invalidations_total,
            mailbox_decode_misses_total: self.mailbox_decode_misses_total,
            effective_policy: self.effective_policy,
            observed_backing_is_nvme: self.observed_backing_is_nvme,
            observed_active_sessions: self.observed_active_sessions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::moe_heat::{MoeHeatConfig, MoeHeatMode};

    fn heat_cfg() -> MoeHeatConfig {
        MoeHeatConfig {
            mode: MoeHeatMode::Gpu,
            staging_reserve_bytes: 0,
            pcie_gb_s: 16.0,
            ..MoeHeatConfig::default()
        }
    }

    fn enabled_cfg() -> MoeEvictConfig {
        MoeEvictConfig {
            enabled: true,
            staging_reserve_bytes: 0,
            ..MoeEvictConfig::default()
        }
    }

    #[test]
    fn demand_driven_zero_deficit_never_evicts_and_disabled_never_evicts() {
        let geom = MoeHeatGeometry::with_default_granule(4, 32, 4, 2_000_000, 10_000);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let mut dec = vec![0u32; 4 * 32];
        for l in 0..4 {
            for e in 0..4 {
                dec[l * 32 + e] = 16;
            }
        }
        for _ in 0..6 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 4 * 32]);
        }

        // Disabled by default -> never evicts even under deficit.
        let off = MoeEvictController::new(geom, MoeEvictConfig::default()).expect("off");
        let p_off = off.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 100_000_000,
                ..Default::default()
            },
        );
        assert_eq!(p_off.reason, EvictPlanReason::Disabled);
        assert!(p_off.is_noop());

        // Enabled, zero deficit -> demand-driven: evict nothing.
        let on = MoeEvictController::new(geom, enabled_cfg()).expect("on");
        let p_idle = on.plan(&heat, MemoryPressureDemand::default());
        assert_eq!(p_idle.reason, EvictPlanReason::NoPressure);
        assert!(p_idle.is_noop());
    }

    #[test]
    fn cost_bounded_budget_adapts_ceiling_across_qwen_raon_and_looped_inkling() {
        // Build identical per-visit skew (20% tail experts hit at low uniform rate) across:
        //  - Qwen-like:   4 layers x 64 experts, 1.77 MB/expert, 1x visits
        //  - Raon-like:   4 layers x 64 experts, 5.57 MB/expert, 1x visits
        //  - Inkling-like:4 layers x 64 experts, 5.14 MB/expert, core layers 1..3 visited 3x/tok (8 visits/tok)
        let run_case = |expert_bytes: u64,
                        visits_per_tok: usize,
                        looped: bool|
         -> (usize, f64, usize, usize) {
            let layers = 4usize;
            let experts = 64usize;
            let top_k = 4usize;
            let geom =
                MoeHeatGeometry::with_default_granule(layers, experts, top_k, expert_bytes, 10_000)
                    .with_routed_visits_per_token(visits_per_tok);
            let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
            let mut dec = vec![0u32; layers * experts];
            for l in 0..layers {
                let mult = if looped && (l == 1 || l == 2) { 3 } else { 1 };
                // Hot experts 0..48 take bulk of traffic; tail experts 48..64 get 1 hit per 16 tokens per visit.
                for e in 0..48 {
                    dec[l * experts + e] = (4 * mult) as u32;
                }
                for e in 48..64 {
                    dec[l * experts + e] = mult as u32;
                }
            }
            for _ in 0..6 {
                heat.ingest_epoch_deltas(&dec, &vec![0u32; layers * experts]);
            }
            let cfg = MoeEvictConfig {
                enabled: true,
                decode_reload_budget_us_per_token: 150.0,
                max_evict_pct: 25,
                staging_reserve_bytes: 0,
                ..MoeEvictConfig::default()
            };
            let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
            let plan = ctrl.plan(
                &heat,
                MemoryPressureDemand {
                    deficit_bytes: u64::MAX / 4,
                    ..Default::default()
                },
            );
            ctrl.commit_plan(&plan);
            let prelude_epilogue = ctrl.layer_evicted_count[0] + ctrl.layer_evicted_count[3];
            let core = ctrl.layer_evicted_count[1] + ctrl.layer_evicted_count[2];
            (
                plan.to_evict.len(),
                plan.projected_decode_reload_us_per_tok,
                prelude_epilogue,
                core,
            )
        };

        let (q_ev, q_us, _, _) = run_case(1_769_472, 4, false);
        let (r_ev, r_us, _, _) = run_case(5_570_560, 4, false);
        let (i_ev, i_us, i_outer, i_core) = run_case(5_142_528, 8, true);

        // Same 150 us/tok budget evicts strictly more experts on lighter Qwen than heavier Raon,
        // and strictly protects 3x-looped Inkling core layers ahead of 1x outer layers.
        assert!(q_us <= 150.0 && r_us <= 150.0 && i_us <= 150.0);
        assert!(
            q_ev > r_ev,
            "Qwen ({q_ev}) should safely evict more experts than 3.15x heavier Raon ({r_ev})"
        );
        assert!(
            i_outer > i_core,
            "Looped Inkling should evict 1x outer layers ({i_outer}) before 3x core layers ({i_core}); total={i_ev}"
        );
    }

    #[test]
    fn looped_visit_counts_are_not_double_counted() {
        // Core layer 1 visited 3x/token, expert 0 hit once per token (i.e. 1 of 3 visits).
        // At 16 GB/s (16_000 B/us) and 1_600_000 B/expert (100 us/reload):
        // True reload cost of evicting expert (1, 0) is 1.0 hits/tok * 100 us = 100 us/tok (NOT 300 us/tok!).
        let geom = MoeHeatGeometry::with_default_granule(2, 16, 2, 1_600_000, 10_000)
            .with_routed_visits_per_token(4); // layer 0: 1x, layer 1: 3x
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let mut dec = vec![0u32; 32];
        // 10 tokens per epoch: layer 0 gets 20 lookups, layer 1 gets 60 lookups (total 80 -> 10 true tokens).
        dec[1] = 10;
        dec[2] = 10;
        // Layer 1 expert 0 gets exactly 10 hits (1.0/token); experts 1,2 split remaining 50 hits.
        dec[16] = 10;
        dec[17] = 25;
        dec[18] = 25;
        for _ in 0..20 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        }
        assert_eq!(heat.decode_tokens(), 200);
        let ctrl = MoeEvictController::new(geom, enabled_cfg()).expect("ctrl");
        let (cost_us, _) = ctrl.expert_costs(&heat, 1, 0, 512);
        assert!(
            (cost_us - 100.0).abs() < 1.0,
            "expected ~100 us/tok (no double-counting), got {cost_us}"
        );
    }

    #[test]
    fn prefill_protection_hysteresis_and_physical_pcie_calibration() {
        let geom = MoeHeatGeometry::with_default_granule(2, 32, 4, 4_000_000, 10_000);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let mut dec = vec![0u32; 64];
        let mut pre = vec![0u32; 64];
        for l in 0..2 {
            // Decode touches 0..4 heavily; prefill touches 0..32 uniformly (like Inkling/Qwen 99% prefill).
            for e in 0..4 {
                dec[l * 32 + e] = 16;
            }
            for e in 0..32 {
                pre[l * 32 + e] = 64;
            }
        }
        for _ in 0..6 {
            heat.ingest_epoch_deltas(&dec, &pre);
        }

        // Prefill budget = 16 MiB / 1K prefill tokens caps eviction even though decode cost is 0!
        let cfg = MoeEvictConfig {
            enabled: true,
            prefill_pcie_budget_bytes_per_k_tokens: 16_000_000,
            staging_reserve_bytes: 0,
            min_evict_dwell_epochs: 3,
            min_resident_dwell_epochs: 3,
            restore_headroom_ratio: 1.5,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        let p_ev = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 64_000_000,
                prefill_active: true,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        assert_eq!(p_ev.reason, EvictPlanReason::BudgetCapped);
        // Each 4 MB expert hit every 512-tok chunk costs ~8 MB / 1K prefill tokens -> at most 2 fit in 16 MB!
        assert_eq!(p_ev.to_evict.len(), 2);
        ctrl.commit_plan(&p_ev);

        // Immediately checking with slack on the SAME epoch -> dwell hysteresis blocks restoration!
        let p_hold = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: 100_000_000,
                prefill_active: false,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        assert_eq!(p_hold.reason, EvictPlanReason::NoPressure);
        assert!(p_hold.to_restore.is_empty());

        // Advance 3 epochs -> dwell satisfied, slack >= 1.5x bytes restores evicted experts.
        for _ in 0..3 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 64]);
        }
        let p_rest = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: 100_000_000,
                prefill_active: false,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        assert_eq!(p_rest.reason, EvictPlanReason::SlackRestore);
        assert_eq!(p_rest.to_restore.len(), 2);
        ctrl.commit_plan(&p_rest);
        assert_eq!(ctrl.report().evicted_experts, 0);

        // Physical PCIe latency calibration slows observed_pcie_gb_s when real reloads take longer.
        let before = ctrl.report().observed_pcie_gb_s;
        for _ in 0..5 {
            // 4 MB taking 1000 us = 4.0 GB/s (4x slower than nominal 16 GB/s)
            ctrl.record_physical_reload(4_000_000, 1_000);
        }
        let after = ctrl.report().observed_pcie_gb_s;
        assert!(
            after < before * 0.6,
            "observed PCIe should calibrate downward: before={before} after={after}"
        );
        assert_eq!(ctrl.report().physical_reloads_total, 5);
    }

    #[test]
    fn staging_reserve_prevents_net_negative_eviction_and_force_restore_rolls_back() {
        let geom = MoeHeatGeometry::with_default_granule(2, 16, 2, 10_000_000, 10_000);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let cfg = MoeEvictConfig {
            enabled: true,
            staging_reserve_bytes: 64_000_000,
            max_evict_pct: 25, // max 4/layer * 2 layers = 80 MB gross > 64 MB staging
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");

        // Warmup blocks live eviction when allow_cold_boot=false.
        let p_warm = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 10_000_000,
                allow_cold_boot: false,
                ..Default::default()
            },
        );
        assert_eq!(p_warm.reason, EvictPlanReason::WarmupHold);

        // Cold-boot allowed (e.g. Raon startup fit) evicts enough to cover deficit + staging reserve.
        let p_boot = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 10_000_000,
                allow_cold_boot: true,
                ..Default::default()
            },
        );
        assert_eq!(p_boot.reason, EvictPlanReason::PressureEvict);
        assert_eq!(p_boot.gross_evict_bytes, 80_000_000);
        assert_eq!(p_boot.resulting_net_reclaimed_bytes, 16_000_000);
        ctrl.commit_plan(&p_boot);

        // Emergency force_restore_all rolls back every expert immediately regardless of dwell.
        let _ = &mut heat;
        let p_back = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..Default::default()
            },
        );
        assert_eq!(p_back.reason, EvictPlanReason::ForceRestoreAll);
        assert_eq!(p_back.to_restore.len(), 8);
        ctrl.commit_plan(&p_back);
        assert_eq!(ctrl.report().evicted_experts, 0);
        assert_eq!(ctrl.report().gross_evicted_bytes, 0);
        assert_eq!(ctrl.report().projected_decode_reload_us_per_tok, 0.0);
    }

    #[test]
    fn commit_plan_ignores_out_of_range_and_duplicate_migrations_and_rescales_pcie() {
        let geom = MoeHeatGeometry::with_default_granule(2, 16, 2, 10_000_000, 10_000);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let mut dec = vec![0u32; 32];
        dec[0] = 8;
        dec[1] = 8;
        dec[16] = 8;
        dec[17] = 8;
        for _ in 0..6 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        }

        let mut ctrl = MoeEvictController::new(
            geom,
            MoeEvictConfig {
                enabled: true,
                staging_reserve_bytes: 0,
                ..MoeEvictConfig::default()
            },
        )
        .expect("ctrl");

        // Synthetic plan with out-of-range expert (layer=0, expert=16 would have aliased layer=1, expert=0),
        // huge layer (would have overflowed), bogus byte count, and duplicate valid entry.
        let bad_plan = EvictPlan {
            reason: EvictPlanReason::PressureEvict,
            epoch: 6,
            to_evict: vec![
                ExpertMigration {
                    layer: 0,
                    expert: 16,
                    bytes: 999,
                    marginal_decode_us_per_tok_x1000: 0,
                },
                ExpertMigration {
                    layer: usize::MAX,
                    expert: 0,
                    bytes: 999,
                    marginal_decode_us_per_tok_x1000: 0,
                },
                ExpertMigration {
                    layer: 0,
                    expert: 5,
                    bytes: 123, // ignored in favor of canonical layer_expert_bytes
                    marginal_decode_us_per_tok_x1000: 0,
                },
                ExpertMigration {
                    layer: 0,
                    expert: 5,
                    bytes: 123, // duplicate
                    marginal_decode_us_per_tok_x1000: 0,
                },
            ],
            to_restore: Vec::new(),
            gross_evict_bytes: 10_000_000,
            restore_bytes: 0,
            resulting_net_reclaimed_bytes: 10_000_000,
            projected_decode_reload_us_per_tok: 40.0,
            projected_prefill_bytes_per_k_tok: 0,
        };
        ctrl.commit_plan(&bad_plan);
        assert_eq!(ctrl.layer_resident_count(0), 15);
        assert_eq!(ctrl.layer_resident_count(1), 16);
        assert!(!ctrl.is_evicted(1, 0));
        assert!(ctrl.is_evicted(0, 5));
        assert_eq!(ctrl.report().gross_evicted_bytes, 10_000_000);
        assert_eq!(ctrl.report().evictions_committed_total, 1);

        // Rescaling projected reload latency immediately on record_physical_reload.
        let before_us = ctrl.report().projected_decode_reload_us_per_tok;
        ctrl.record_physical_reload(8_000_000, 1_000); // 8 GB/s vs nominal 16 GB/s
        assert!(ctrl.report().projected_decode_reload_us_per_tok > before_us);
    }

    #[test]
    fn partial_restore_never_leaves_net_negative_staging_and_env_parser_fails_closed() {
        // Env parsing validation
        let def = MoeEvictConfig::parse_env(None, None, None, None, None).unwrap();
        assert!(!def.enabled);
        assert!(!def.explicitly_disabled);
        assert!(def.allows_conditional_default());
        assert_eq!(def.prefill_pcie_budget_bytes_per_k_tokens, 192 << 20);
        assert_eq!(def.max_evicted_layers_pct, 25);

        // Empty string behaves as unset; explicit 0/false/off/no unconditionally disables
        // conditional defaults (rollback guard).
        let empty = MoeEvictConfig::parse_env(Some(""), None, None, None, None).unwrap();
        assert!(!empty.enabled && !empty.explicitly_disabled && empty.allows_conditional_default());
        for off_val in ["0", "false", "OFF", "no"] {
            let off = MoeEvictConfig::parse_env(Some(off_val), None, None, None, None).unwrap();
            assert!(!off.enabled, "{off_val} must keep enabled=false");
            assert!(
                off.explicitly_disabled,
                "{off_val} must mark explicitly_disabled=true"
            );
            assert!(
                !off.allows_conditional_default(),
                "{off_val} must block conditional defaults unconditionally"
            );
        }

        let custom =
            MoeEvictConfig::parse_env(Some("1"), Some("120"), Some("256"), Some("20"), Some("30"))
                .unwrap();
        assert!(custom.enabled);
        assert!(!custom.explicitly_disabled);
        assert!(custom.allows_conditional_default());
        assert_eq!(custom.max_evicted_layers_pct, 30);
        assert!(MoeEvictConfig::parse_env(Some("maybe"), None, None, None, None).is_err());
        assert!(MoeEvictConfig::parse_env(Some("1"), Some("-5"), None, None, None).is_err());
        assert!(
            MoeEvictConfig::parse_env(Some("1"), None, Some("999999999999999"), None, None)
                .is_err()
        );
        assert!(MoeEvictConfig::parse_env(Some("1"), None, None, Some("80"), None).is_err());
        assert!(MoeEvictConfig::parse_env(Some("1"), None, None, None, Some("0")).is_err());
        assert!(MoeEvictConfig::parse_env(Some("1"), None, None, None, Some("101")).is_err());
        assert!(MoeEvictConfig::parse_env(Some("1"), None, None, None, Some("abc")).is_err());
        assert!(
            !def.use_mailbox,
            "CPU mailbox must stay default-off for 0-ULP GPU exact parity"
        );
        let mb_on =
            MoeEvictConfig::parse_env_all(Some("1"), None, None, None, None, Some("1")).unwrap();
        assert!(mb_on.use_mailbox);
        let mb_off =
            MoeEvictConfig::parse_env_all(Some("1"), None, None, None, None, Some("0")).unwrap();
        assert!(!mb_off.use_mailbox);
        assert!(
            MoeEvictConfig::parse_env_all(Some("1"), None, None, None, None, Some("maybe"))
                .is_err()
        );

        // Partial restore guard: staging = 64 MB, expert = 10 MB, 8 evicted (gross 80 MB, net 16 MB).
        let geom = MoeHeatGeometry::with_default_granule(2, 16, 2, 10_000_000, 10_000);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let dec = vec![1u32; 32];
        for _ in 0..6 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        }
        let cfg = MoeEvictConfig {
            enabled: true,
            staging_reserve_bytes: 64_000_000,
            max_evict_pct: 25,
            min_evict_dwell_epochs: 1,
            restore_headroom_ratio: 1.5,
            decode_reload_budget_us_per_token: 50_000.0,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        let ev = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 16_000_000,
                ..Default::default()
            },
        );
        assert_eq!(ev.gross_evict_bytes, 80_000_000);
        ctrl.commit_plan(&ev);

        heat.ingest_epoch_deltas(&dec, &[0u32; 32]);
        // 30 MB slack would naively restore 2 experts -> gross 60 MB <= 64 MB staging (net-negative!).
        // Guard must unwind to at most 1 restored (gross 70 MB > 64 MB staging -> net 6 MB > 0).
        let partial = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: 30_000_000,
                ..Default::default()
            },
        );
        assert_eq!(partial.to_restore.len(), 1);
        assert_eq!(partial.resulting_net_reclaimed_bytes, 6_000_000);

        // 80 MB slack restores ALL 8 experts cleanly to gross = 0, projected = 0.0 (zero float drift).
        let full = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: 80_000_000,
                ..Default::default()
            },
        );
        assert_eq!(full.to_restore.len(), 8);
        assert_eq!(full.resulting_net_reclaimed_bytes, 0);
        assert_eq!(full.projected_decode_reload_us_per_tok, 0.0);
    }

    #[test]
    fn layer_concentrated_packing_minimizes_compacted_layers_without_sacrificing_hot_experts() {
        let geom = MoeHeatGeometry::with_default_granule(8, 32, 4, 2 << 20, 10_880);
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec = vec![0u32; 8 * 32];
        let mut pre = vec![0u32; 8 * 32];
        for l in 0..8 {
            dec[l * 32..l * 32 + 20].fill(100);
            pre[l * 32..l * 32 + 20].fill(10_000);
            let base_pre = match l {
                3 => 1,
                5 => 2,
                _ => 50 + (l as u32) * 10,
            };
            for (offset, slot) in pre[l * 32 + 20..l * 32 + 32].iter_mut().enumerate() {
                *slot = base_pre + offset as u32;
            }
        }
        heat.ingest_epoch_deltas(&dec, &pre);

        let cfg = MoeEvictConfig {
            enabled: true,
            max_evict_pct: 25, // max 8 experts per layer
            staging_reserve_bytes: 0,
            min_epochs_before_evict: 1,
            prefill_pcie_budget_bytes_per_k_tokens: 10 << 30,
            ..MoeEvictConfig::default()
        };
        let ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        let plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 24 << 20,
                ..Default::default()
            },
        );
        assert_eq!(plan.to_evict.len(), 12);
        let mut touched: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for m in &plan.to_evict {
            touched.insert(m.layer);
            assert!(
                m.expert >= 20,
                "must never evict hot decode expert {}",
                m.expert
            );
        }
        assert_eq!(
            touched.len(),
            2,
            "12 zero-decode-heat experts with cap 8/layer must pack into exactly 2 layers, got {touched:?}"
        );
        assert!(touched.contains(&3) && touched.contains(&5));
    }

    #[test]
    fn layer_spread_cap_and_tier3_packing_prevent_wide_scatter() {
        // 16 layers x 32 experts; max_evicted_layers_pct=25 -> at most 4 distinct layers may ever
        // hold evicted experts, even when Tier-3 fallback experts are available across all 16 layers.
        let geom = MoeHeatGeometry::with_default_granule(16, 32, 4, 2 << 20, 10_880);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let mut dec = vec![0u32; 16 * 32];
        let mut pre = vec![0u32; 16 * 32];
        for l in 0..16 {
            // Experts 0..24 are Tier 3 (hot decode), 24..32 are colder on layers 0..4 and slightly
            // hotter Tier 3 on layers 4..16.
            for e in 0..24 {
                dec[l * 32 + e] = 40;
                pre[l * 32 + e] = 200;
            }
            for e in 24..32 {
                // `dec = 10` yields ~5.0 us/tok (genuine Tier 3 > 2.0 us/tok), strictly cheaper
                // than `e in 0..24` (`dec = 40`, ~20 us/tok), so single-plan Tier-3 spillover must
                // pack hotter Tier-3 experts in freshly opened layers 0..4 ahead of untouched 4..16.
                dec[l * 32 + e] = if l < 4 { 0 } else { 10 };
                pre[l * 32 + e] = 10;
            }
        }
        for _ in 0..6 {
            heat.ingest_epoch_deltas(&dec, &pre);
        }
        let cfg = MoeEvictConfig {
            enabled: true,
            decode_reload_budget_us_per_token: 50_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 10 << 30,
            max_evict_pct: 25,          // 8 experts/layer
            max_evicted_layers_pct: 25, // 4 of 16 layers max
            staging_reserve_bytes: 0,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");

        // Potential reclaimable bytes must be bounded by max_evicted_layers (4 * 8 * 2 MiB = 64 MiB),
        // NOT all 16 layers (256 MiB).
        assert_eq!(ctrl.potential_reclaimable_bytes(), 64 << 20);

        // Request massive deficit covering all 16 layers -> must cap cleanly at 4 layers (32 experts).
        let plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 256 << 20,
                ..Default::default()
            },
        );
        assert_eq!(plan.reason, EvictPlanReason::BudgetCapped);
        assert_eq!(plan.to_evict.len(), 32);
        let touched: std::collections::BTreeSet<usize> =
            plan.to_evict.iter().map(|m| m.layer).collect();
        assert_eq!(
            touched.len(),
            4,
            "layer spread cap (25% of 16) must bound active evicted layers to 4, got {touched:?}"
        );
        ctrl.commit_plan(&plan);
        assert_eq!(
            ctrl.potential_reclaimable_bytes(),
            0,
            "saturated layer cap must report 0 potential_reclaimable_bytes"
        );

        // Single-plan Tier-3 packing: starting from 0 committed layers, if Tiers 0-2 open layers 0..4
        // (8 experts/layer) and demand spills into Tier 3, Pass 3a must pack into layers 0..4 first
        // even though committed `layer_evicted_count` was 0 at the start of `plan()`.
        let cfg2 = MoeEvictConfig {
            enabled: true,
            decode_reload_budget_us_per_token: 50_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 10 << 30,
            max_evict_pct: 50,          // 16 experts/layer
            max_evicted_layers_pct: 50, // 8 layers allowed, so staying in 0..4 proves Pass 3a packing
            staging_reserve_bytes: 0,
            ..MoeEvictConfig::default()
        };
        let mut ctrl2 = MoeEvictController::new(geom, cfg2).expect("ctrl2");
        let single_plan = ctrl2.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 80 << 20, // 32 zero-heat (layers 0..4) + 8 Tier-3 experts
                ..Default::default()
            },
        );
        assert_eq!(single_plan.to_evict.len(), 40);
        assert!(
            single_plan.to_evict.iter().all(|m| m.layer < 4),
            "single-plan Tier-3 spillover must pack into layers freshly opened in Tiers 0-2, got {:?}",
            single_plan.to_evict
        );
        ctrl2.commit_plan(&single_plan);

        // Boundary cases for max_evicted_layers(): 1-layer model clamps safely to 1; 4-layer model
        // floors at 2; 100% allows all layers.
        let geom1 = MoeHeatGeometry::with_default_granule(1, 16, 2, 2 << 20, 10_880);
        let c1 = MoeEvictController::new(geom1, cfg).expect("c1");
        assert_eq!(c1.max_evicted_layers(), 1);
        let geom4 = MoeHeatGeometry::with_default_granule(4, 16, 2, 2 << 20, 10_880);
        let c4 = MoeEvictController::new(
            geom4,
            MoeEvictConfig {
                max_evicted_layers_pct: 1,
                ..cfg
            },
        )
        .expect("c4");
        assert_eq!(c4.max_evicted_layers(), 2);

        // Partial restore keeps active_evicted_layers at cap (blocking new layers); full restore of
        // one layer frees a layer slot and reports additional potential_reclaimable_bytes again.
        let mut ctrl3 = MoeEvictController::new(
            geom,
            MoeEvictConfig {
                min_evict_dwell_epochs: 0,
                min_resident_dwell_epochs: 0,
                restore_headroom_ratio: 1.0,
                ..cfg
            },
        )
        .expect("ctrl3");
        let p_fill = ctrl3.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 64 << 20,
                ..Default::default()
            },
        );
        ctrl3.commit_plan(&p_fill);
        assert_eq!(ctrl3.potential_reclaimable_bytes(), 0);
        // Restore just 1 expert (2 MiB slack) -> still 4 active layers, only 1 slot freed in that layer.
        let p_part = ctrl3.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: 2 << 20,
                ..Default::default()
            },
        );
        assert_eq!(p_part.to_restore.len(), 1);
        ctrl3.commit_plan(&p_part);
        assert_eq!(ctrl3.potential_reclaimable_bytes(), 2 << 20);
        // Full restore of all 32 experts frees all 4 layer slots -> back to full 64 MiB potential.
        let p_all = ctrl3.plan(
            &heat,
            MemoryPressureDemand {
                force_restore_all: true,
                ..Default::default()
            },
        );
        ctrl3.commit_plan(&p_all);
        assert_eq!(ctrl3.potential_reclaimable_bytes(), 64 << 20);
    }

    #[test]
    fn deferred_pcie_timing_sample_calibrates_ewma_without_double_counting() {
        let geom = MoeHeatGeometry::with_default_granule(4, 32, 4, 2 << 20, 10_880);
        let mut ctrl = MoeEvictController::new(geom, MoeEvictConfig::default()).expect("ctrl");
        let gb_before = ctrl.report().observed_pcie_gb_s;
        // Enqueue 16 MB async reload with deferred timing (0 us initially).
        ctrl.record_physical_reload(16_000_000, 0);
        let mid = ctrl.report();
        assert_eq!(mid.physical_reloads_total, 1);
        assert_eq!(mid.physical_reload_bytes_total, 16_000_000);
        assert_eq!(mid.physical_reload_us_total, 0);
        assert_eq!(mid.observed_pcie_gb_s, gb_before);
        // Deferred harvest of 800 us -> 20 GB/s sample without double-counting reloads or bytes.
        ctrl.record_pcie_timing_sample(16_000_000, 800);
        let after = ctrl.report();
        assert_eq!(after.physical_reloads_total, 1);
        assert_eq!(after.physical_reload_bytes_total, 16_000_000);
        assert_eq!(after.physical_reload_us_total, 800);
        assert!(
            after.observed_pcie_gb_s > gb_before,
            "20 GB/s sample must nudge EWMA above default {gb_before} GB/s (got {})",
            after.observed_pcie_gb_s
        );
    }

    #[test]
    fn adaptive_policy_env_parsing_fails_closed_and_defaults_to_static() {
        let def = MoeEvictConfig::parse_env_full(
            None, None, None, None, None, None, None, None, None, None,
        )
        .expect("default");
        assert_eq!(def.policy, MoeEvictPolicy::Static);
        assert_eq!(def.policy.as_str(), "static");
        for (raw, expected) in [
            ("static", MoeEvictPolicy::Static),
            ("lru", MoeEvictPolicy::Lru),
            ("decayed_lfu", MoeEvictPolicy::DecayedLfu),
            ("phase_aware", MoeEvictPolicy::PhaseAware),
            ("cost_aware", MoeEvictPolicy::CostAware),
        ] {
            let parsed = MoeEvictConfig::parse_env_full(
                Some("1"),
                None,
                None,
                None,
                None,
                None,
                Some(raw),
                Some("2"),
                Some("1.5"),
                Some("4"),
            )
            .expect("valid policy");
            assert_eq!(parsed.policy, expected);
        }
        assert!(
            MoeEvictConfig::parse_env_full(
                Some("1"),
                None,
                None,
                None,
                None,
                None,
                Some("bogus_policy"),
                None,
                None,
                None,
            )
            .is_err()
        );
        assert!(
            MoeEvictConfig::parse_env_full(
                Some("1"),
                None,
                None,
                None,
                None,
                None,
                Some("cost_aware"),
                None,
                Some("0.5"),
                None,
            )
            .is_err()
        );
        for (dwell, ratio, max_swaps) in [
            (Some("bad"), None, None),
            (None, Some("NaN"), None),
            (None, Some("inf"), None),
            (None, None, Some("-1")),
        ] {
            assert!(
                MoeEvictConfig::parse_env_full(
                    Some("1"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some("cost_aware"),
                    dwell,
                    ratio,
                    max_swaps,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn adaptive_policies_cut_pcie_traffic_under_working_set_shift_and_reject_transient_noise() {
        // Replay a multi-phase routing trace across all 5 policies at identical compacted VRAM
        // budget (8/32 experts evicted per layer = 25% compacted):
        // - Warmup (4 epochs): [0..24) hot, [24..32) cold -> initial compaction evicts [24..32).
        // - Working-set shift (24 prefill chunks): [0..16) + [24..32) hot; [16..24) cold.
        // - Transient noise burst (1 chunk): evicted expert 16 gets a single 1-chunk spike;
        //   CostAware payback gating must reject promoting it (avoiding transient thrashing).
        let (layers, n_experts, top_k) = (2usize, 32usize, 8usize);
        let expert_bytes = 2u64 << 20;
        let geom =
            MoeHeatGeometry::with_default_granule(layers, n_experts, top_k, expert_bytes, 10_880);

        let replay = |policy: MoeEvictPolicy| -> (u64, u64, u64, u64) {
            let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
            let cfg = MoeEvictConfig {
                enabled: true,
                policy,
                max_evict_pct: 25,
                max_evicted_layers_pct: 100,
                decode_reload_budget_us_per_token: 2_000.0,
                prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
                min_epochs_before_evict: 1,
                min_evict_dwell_epochs: 0,
                min_resident_dwell_epochs: 0,
                staging_reserve_bytes: 0,
                min_swap_dwell_epochs: 2,
                swap_hysteresis_ratio: 1.5,
                swap_payback_epochs: 4.0,
                max_swaps_per_layer_per_epoch: 4,
                ..MoeEvictConfig::default()
            };
            let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");

            // Warmup: [0..24) hot, [24..32) cold -> initial static compaction evicts [24..32).
            let mut warm_pre = vec![0u32; layers * n_experts];
            for l in 0..layers {
                for e in 0..24 {
                    warm_pre[l * n_experts + e] = 64;
                }
            }
            for _ in 0..4 {
                heat.ingest_epoch_deltas(&vec![0u32; layers * n_experts], &warm_pre);
            }
            let init_plan = ctrl.plan(
                &heat,
                MemoryPressureDemand {
                    deficit_bytes: (layers * 8) as u64 * expert_bytes,
                    prefill_active: true,
                    prefill_chunk_tokens: 512,
                    ..Default::default()
                },
            );
            ctrl.commit_plan_with_heat(&init_plan, &heat, 512);
            assert_eq!(ctrl.report().evicted_experts, (layers * 8) as u64);

            // Shifted workload (24 prefill chunks): [0..16) + [24..32) hot; [16..24) cold!
            let mut shift_pre = vec![0u32; layers * n_experts];
            for l in 0..layers {
                for e in 0..16 {
                    shift_pre[l * n_experts + e] = 64;
                }
                for e in 24..32 {
                    shift_pre[l * n_experts + e] = 64;
                }
            }
            let mut reload_bytes = 0u64;
            let zeros = vec![0u32; layers * n_experts];
            for _ in 0..24 {
                // Charge physical staging reload for every evicted expert hit in this chunk.
                for l in 0..layers {
                    for e in 0..n_experts {
                        if shift_pre[l * n_experts + e] > 0 && ctrl.is_evicted(l, e) {
                            reload_bytes += expert_bytes;
                        }
                    }
                }
                heat.ingest_epoch_deltas(&zeros, &shift_pre);
                let reb = ctrl.plan_rebalance(&heat, true);
                if !reb.is_noop() {
                    ctrl.commit_rebalance(&reb, &heat, 512);
                }
                // Zero-net-VRAM invariant: evicted count never changes on rebalance!
                assert_eq!(ctrl.report().evicted_experts, (layers * 8) as u64);
            }
            // One-shot transient noise spike on now-evicted expert 16 (single chunk only).
            let swaps_before_noise = ctrl.report().swaps_committed_total;
            let mut noise_pre = shift_pre.clone();
            for l in 0..layers {
                noise_pre[l * n_experts + 16] = 8;
            }
            heat.ingest_epoch_deltas(&zeros, &noise_pre);
            let noise_reb = ctrl.plan_rebalance(&heat, true);
            if !noise_reb.is_noop() {
                ctrl.commit_rebalance(&noise_reb, &heat, 512);
            }
            let noise_swaps = ctrl.report().swaps_committed_total - swaps_before_noise;
            let rep = ctrl.report();
            (
                reload_bytes,
                rep.swap_bytes_total,
                rep.swaps_committed_total,
                noise_swaps,
            )
        };

        let (static_rel, static_swp, static_cnt, _) = replay(MoeEvictPolicy::Static);
        let (lru_rel, lru_swp, _, _) = replay(MoeEvictPolicy::Lru);
        let (lfu_rel, lfu_swp, _, _) = replay(MoeEvictPolicy::DecayedLfu);
        let (phase_rel, phase_swp, _, _) = replay(MoeEvictPolicy::PhaseAware);
        let (cost_rel, cost_swp, cost_cnt, cost_noise_swaps) = replay(MoeEvictPolicy::CostAware);

        assert_eq!(static_cnt, 0);
        assert_eq!(static_swp, 0);
        assert!(
            cost_cnt > 0,
            "CostAware must adapt to sustained working-set shift"
        );
        assert_eq!(
            cost_noise_swaps, 0,
            "CostAware payback gating must reject 1-chunk transient noise spike"
        );
        for (name, rel, swp) in [
            ("Lru", lru_rel, lru_swp),
            ("DecayedLfu", lfu_rel, lfu_swp),
            ("PhaseAware", phase_rel, phase_swp),
            ("CostAware", cost_rel, cost_swp),
        ] {
            let total = rel + swp;
            assert!(
                total * 2 < static_rel,
                "{name} total PCIe ({total}) must cut >50% vs Static ({static_rel})"
            );
        }
        // CostAware & PhaseAware must beat Static by >70% on sustained working-set shift!
        assert!(
            (phase_rel + phase_swp) * 10 < static_rel * 3,
            "PhaseAware ({}) must cut >70% vs Static ({static_rel})",
            phase_rel + phase_swp
        );
        assert!(
            (cost_rel + cost_swp) * 10 < static_rel * 3,
            "CostAware ({}) must cut >70% vs Static ({static_rel})",
            cost_rel + cost_swp
        );
    }

    #[test]
    fn cost_aware_decode_rebalance_distinguishes_high_vs_moderate_decode_rates_and_commit_guards() {
        // Regression test for unclamped decode reload scoring: an evicted expert hit on 100% of
        // decode tokens (~16 reloads/epoch) must displace a resident expert hit on ~7% of decode
        // tokens (~1.12 reloads/epoch) rather than saturating both at 1.0!
        let (layers, n_experts, top_k) = (1usize, 16usize, 4usize);
        let expert_bytes = 2u64 << 20;
        let geom =
            MoeHeatGeometry::with_default_granule(layers, n_experts, top_k, expert_bytes, 10_880);
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg()).expect("heat");
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            max_evict_pct: 25,
            max_evicted_layers_pct: 100,
            decode_reload_budget_us_per_token: 20_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 1 << 30,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            staging_reserve_bytes: 0,
            min_swap_dwell_epochs: 2,
            swap_hysteresis_ratio: 1.5,
            swap_payback_epochs: 4.0,
            max_swaps_per_layer_per_epoch: 2,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        let zeros = vec![0u32; n_experts];

        // Warmup: [0..12) resident, [12..16) evicted.
        let mut init_dec = vec![0u32; n_experts];
        init_dec[..12].fill(16);
        heat.ingest_epoch_deltas(&init_dec, &zeros);
        let init_plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 * expert_bytes,
                ..Default::default()
            },
        );
        ctrl.commit_plan_with_heat(&init_plan, &heat, 512);
        assert_eq!(ctrl.report().evicted_experts, 4);

        // Shift decode workload across 8 epochs:
        // - Resident experts [0..10): ~100% hit rate (100/100 tokens)
        // - Resident experts [10..12): ~7% hit rate (7/100 tokens -> > 1/16, previously saturated!)
        // - Evicted experts [12..14): ~100% hit rate (100/100 tokens)
        let mut shift_dec = vec![0u32; n_experts];
        shift_dec[..10].fill(100);
        shift_dec[10..12].fill(7);
        shift_dec[12..14].fill(100);
        let mut total_swapped = 0usize;
        for _ in 0..8 {
            heat.ingest_epoch_deltas(&shift_dec, &zeros);
            let reb = ctrl.plan_rebalance(&heat, false);
            assert!(
                reb.swaps.len() <= cfg.max_swaps_per_layer_per_epoch,
                "must respect max_swaps_per_layer_per_epoch"
            );
            if !reb.is_noop() {
                total_swapped += reb.swaps.len();
                ctrl.commit_rebalance(&reb, &heat, 512);
            }
        }
        assert!(
            total_swapped >= 2,
            "unclamped CostAware decode must promote [12..14) over 7%-hit [10..12)"
        );
        assert!(!ctrl.is_evicted(0, 12) && !ctrl.is_evicted(0, 13));
        assert!(ctrl.is_evicted(0, 10) && ctrl.is_evicted(0, 11));
        assert_eq!(ctrl.report().evicted_experts, 4);

        // Verify commit_rebalance ignores OOB, self-swap, duplicate, and mismatched-geometry plans.
        let before = ctrl.report();
        let bad_plan = RebalancePlan {
            epoch: heat.epochs_ingested(),
            swaps: vec![
                ExpertSwap {
                    layer: 99,
                    evict_expert: 0,
                    promote_expert: 10,
                    bytes: expert_bytes,
                },
                ExpertSwap {
                    layer: 0,
                    evict_expert: 0,
                    promote_expert: 0,
                    bytes: expert_bytes,
                },
                ExpertSwap {
                    layer: 0,
                    evict_expert: 10,
                    promote_expert: 0,
                    bytes: expert_bytes,
                }, // reversed residency
            ],
            total_swap_bytes: 3 * expert_bytes,
        };
        ctrl.commit_rebalance(&bad_plan, &heat, 512);
        assert_eq!(
            ctrl.report().swaps_committed_total,
            before.swaps_committed_total
        );
        assert_eq!(ctrl.report().evicted_experts, 4);

        // Mismatched geometry heat tracker returns noop cleanly without panicking.
        let wrong_geom = MoeHeatGeometry::with_default_granule(2, 8, 2, expert_bytes, 10_880);
        let wrong_heat = MoeHeatEpochTracker::new(wrong_geom, heat_cfg()).expect("wrong heat");
        assert!(ctrl.plan_rebalance(&wrong_heat, false).is_noop());
    }

    #[test]
    fn shadow_cost_estimator_audits_latency_and_rebalance_without_altering_decisions() {
        let expert_bytes = 2 << 20;
        let geom = MoeHeatGeometry::with_default_granule(1, 16, 2, expert_bytes, 10_880);
        let heat_cfg = MoeHeatConfig {
            epoch_steps: 16,
            ..MoeHeatConfig::default()
        };
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg).expect("heat");

        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            min_epochs_before_evict: 1,
            min_swap_dwell_epochs: 1,
            staging_reserve_bytes: 0,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            shadow_cost_model: true,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        assert!(ctrl.shadow_enabled());

        // Calibrate PCIe H2D (~20 GB/s) and verify shadow latency audit tracks observations
        // with tight MAPE (no double-counted base overhead bias).
        for _ in 0..8 {
            ctrl.record_pcie_bandwidth_sample(expert_bytes, 105);
        }
        let audit_after_cal = ctrl.shadow_audit();
        assert_eq!(audit_after_cal.observations, 8);
        assert!(
            audit_after_cal.mape() < 0.15,
            "calibrated MAPE should converge tightly (got {})",
            audit_after_cal.mape()
        );

        // Warmup with [0..12) hot and [12..16) cold, then evict 4 experts ([12..16)).
        let mut init_counts = vec![0u32; 16];
        init_counts[..12].fill(16);
        let empty = vec![0u32; 16];
        heat.ingest_epoch_deltas(&init_counts, &empty);
        let evict_plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 * expert_bytes,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        ctrl.commit_plan_with_heat(&evict_plan, &heat, 512);
        assert_eq!(ctrl.report().evicted_experts, 4);

        // Shift working set: evicted [12..14) become hot while resident [10..12) go cold.
        let mut shifted = vec![0u32; 16];
        shifted[..10].fill(16);
        shifted[12] = 16;
        shifted[13] = 16;
        heat.ingest_epoch_deltas(&shifted, &empty);
        heat.ingest_epoch_deltas(&shifted, &empty);

        // Shadow comparison must leave residency untouched and agree on strong working-set shift.
        let before_plan = ctrl.plan_rebalance(&heat, false);
        let shadow = ctrl.shadow_compare_rebalance(&heat, false, 1, false, ContentionState::Idle);
        let after_plan = ctrl.plan_rebalance(&heat, false);
        assert_eq!(
            before_plan, after_plan,
            "shadow comparison must never alter legacy decisions"
        );
        assert!(shadow.pairs_evaluated >= 2);
        assert_eq!(shadow.legacy_swaps, before_plan.swaps.len());
        assert!(shadow.unified_swaps >= 2);
        assert_eq!(shadow.disagreements, 0);

        // Under extreme E2 overlap (95%) + heavy 16-session degraded contention, unified estimator
        // records lower economic benefit and counterfactual disagreement without altering legacy plan.
        for _ in 0..16 {
            ctrl.cost_estimator_mut().record_transfer_overlap(
                TransferChannel::HostToDevicePcie,
                expert_bytes,
                0.95,
            );
        }
        let shadow_contended =
            ctrl.shadow_compare_rebalance(&heat, false, 16, true, ContentionState::Degraded);
        assert_eq!(shadow_contended.legacy_swaps, before_plan.swaps.len());
        assert!(shadow_contended.unified_swaps <= shadow_contended.legacy_swaps);
        assert!(
            ctrl.shadow_audit().decision_agreements + ctrl.shadow_audit().decision_disagreements
                >= 4
        );
    }

    #[test]
    fn e12_env_flags_and_unified_cost_gate_respect_overlap_and_disruption() {
        let mut cfg = MoeEvictConfig::default();
        assert!(cfg.async_cold_staging);
        assert_eq!(cfg.swap_min_epoch_interval, DEFAULT_SWAP_MIN_EPOCH_INTERVAL);
        assert!(!cfg.unified_cost_gate);

        cfg.apply_e12_env(Some("6"), Some("0"), Some("1"))
            .expect("valid E1.2 flags");
        assert_eq!(cfg.swap_min_epoch_interval, 6);
        assert!(!cfg.async_cold_staging);
        assert!(cfg.unified_cost_gate);
        assert!(cfg.apply_e12_env(Some("0"), None, None).is_err());
        assert!(cfg.apply_e12_env(None, Some("bogus"), None).is_err());
        assert!(cfg.apply_e12_env(None, None, Some("bogus")).is_err());

        let expert_bytes = 2 << 20;
        let geom = MoeHeatGeometry::with_default_granule(1, 16, 2, expert_bytes, 10_880);
        let heat_cfg = MoeHeatConfig {
            epoch_steps: 16,
            ..MoeHeatConfig::default()
        };
        let mut heat = MoeHeatEpochTracker::new(geom, heat_cfg).expect("heat");
        let mut ctrl = MoeEvictController::new(
            geom,
            MoeEvictConfig {
                enabled: true,
                policy: MoeEvictPolicy::CostAware,
                min_epochs_before_evict: 1,
                min_swap_dwell_epochs: 1,
                staging_reserve_bytes: 0,
                decode_reload_budget_us_per_token: 10_000.0,
                prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
                unified_cost_gate: true,
                async_cold_staging: true,
                ..MoeEvictConfig::default()
            },
        )
        .expect("ctrl");
        for _ in 0..8 {
            ctrl.record_pcie_bandwidth_sample(expert_bytes, 105);
        }
        let mut init_counts = vec![0u32; 16];
        init_counts[..12].fill(16);
        let empty = vec![0u32; 16];
        heat.ingest_epoch_deltas(&init_counts, &empty);
        let evict_plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 * expert_bytes,
                prefill_chunk_tokens: 512,
                ..Default::default()
            },
        );
        ctrl.commit_plan_with_heat(&evict_plan, &heat, 512);

        // Shift working set: evicted [12..14) hit 12x/epoch while resident [10..12) go cold.
        let mut shifted = vec![0u32; 16];
        shifted[..10].fill(16);
        shifted[12] = 12;
        shifted[13] = 12;
        for _ in 0..3 {
            heat.ingest_epoch_deltas(&shifted, &empty);
        }

        // With E2 disabled (0% overlap), exposed miss savings easily beat 1x replacement cost.
        let sync_plan = ctrl.plan_rebalance_with_context(&heat, false, 1, false);
        assert!(
            sync_plan.swaps.len() >= 2,
            "sync E2=0 should promote [12..14), got {:?}",
            sync_plan.swaps
        );

        // With 95% E2 overlap + 16 active sessions, exposed savings drop below replacement + disruption.
        for _ in 0..16 {
            ctrl.cost_estimator_mut().record_transfer_overlap(
                TransferChannel::HostToDevicePcie,
                expert_bytes,
                0.95,
            );
        }
        let heavy_ov_plan = ctrl.plan_rebalance_with_context(&heat, false, 16, true);
        assert!(
            heavy_ov_plan.swaps.is_empty(),
            "95% overlap + high disruption should suppress marginal swaps, got {:?}",
            heavy_ov_plan.swaps
        );
    }

    #[test]
    fn shared_plan_rebalance_if_due_enforces_epoch_and_cadence_across_families() {
        // Test across both standard (1-visit) and looped (3-visit, Inkling-like) geometries.
        for visits in [1usize, 3usize] {
            let expert_bytes = 2 * 1024 * 1024;
            let geom = MoeHeatGeometry::with_default_granule(2, 16, 2, expert_bytes, 10_880)
                .with_routed_visits_per_token(2 * visits);
            let mut hcfg = heat_cfg();
            hcfg.epoch_steps = 4;
            let mut heat = MoeHeatEpochTracker::new(geom, hcfg).expect("heat");

            let mut cfg = enabled_cfg();
            cfg.policy = MoeEvictPolicy::PhaseAware;
            cfg.min_swap_dwell_epochs = 1;
            cfg.swap_min_epoch_interval = 4;
            cfg.max_swaps_per_layer_per_epoch = 2;
            cfg.staging_reserve_bytes = 0;

            let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
            let empty = vec![0u32; 32];

            // Epoch 0 -> never due.
            assert!(ctrl.plan_rebalance_if_due(&heat, false, 1, false).is_none());

            // Seed epoch 1 with experts [0..4) hot in layer 0, then evict [12..16) in layer 0.
            let mut ep1 = vec![0u32; 32];
            ep1[0] = 4;
            ep1[1] = 4;
            heat.ingest_epoch_deltas(&ep1, &empty);
            assert_eq!(heat.epochs_ingested(), 1);
            let evict_plan = EvictPlan {
                reason: EvictPlanReason::PressureEvict,
                epoch: 1,
                gross_evict_bytes: 4 * expert_bytes,
                restore_bytes: 0,
                to_evict: (12..16)
                    .map(|e| ExpertMigration {
                        layer: 0,
                        expert: e,
                        bytes: expert_bytes,
                        marginal_decode_us_per_tok_x1000: 0,
                    })
                    .collect(),
                to_restore: Vec::new(),
                resulting_net_reclaimed_bytes: 4 * expert_bytes,
                projected_decode_reload_us_per_tok: 0.0,
                projected_prefill_bytes_per_k_tok: 0,
            };
            ctrl.commit_plan_with_heat(&evict_plan, &heat, 512);
            // Same epoch as commit_plan -> gated off immediately.
            assert!(ctrl.plan_rebalance_if_due(&heat, false, 1, false).is_none());

            // Shift working set to evicted experts [12, 13] at epoch 2.
            let mut ep_shift_a = vec![0u32; 32];
            ep_shift_a[12] = 4;
            ep_shift_a[13] = 4;
            heat.ingest_epoch_deltas(&ep_shift_a, &empty);
            assert_eq!(heat.epochs_ingested(), 2);

            // First call at epoch 2 produces a swap plan; second call at same epoch returns None.
            let plan_e2 = ctrl
                .plan_rebalance_if_due(&heat, false, 1, false)
                .expect("epoch 2 due");
            assert!(!plan_e2.swaps.is_empty());
            assert!(ctrl.plan_rebalance_if_due(&heat, false, 1, false).is_none());

            // Without committing plan_e2, cooldown must NOT fire: epoch 3 is still eligible.
            heat.ingest_epoch_deltas(&ep_shift_a, &empty);
            assert_eq!(heat.epochs_ingested(), 3);
            let plan_e3 = ctrl
                .plan_rebalance_if_due(&heat, false, 1, false)
                .expect("uncommitted epoch 2 must not trigger cooldown");
            ctrl.commit_rebalance(&plan_e3, &heat, 512);

            // Now swap_min_epoch_interval = 4 cooldown is active from epoch 3:
            // epochs 4, 5, 6 must return None; epoch 7 (7 - 3 == 4) is eligible again!
            let mut ep_shift_b = vec![0u32; 32];
            ep_shift_b[14] = 4;
            ep_shift_b[15] = 4;
            for expected_epoch in 4..=6 {
                heat.ingest_epoch_deltas(&ep_shift_b, &empty);
                assert_eq!(heat.epochs_ingested(), expected_epoch);
                assert!(
                    ctrl.plan_rebalance_if_due(&heat, false, 1, false).is_none(),
                    "visits={visits}: epoch {expected_epoch} must respect 4-epoch cooldown"
                );
            }
            heat.ingest_epoch_deltas(&ep_shift_b, &empty);
            assert_eq!(heat.epochs_ingested(), 7);
            let plan_e7 = ctrl
                .plan_rebalance_if_due(&heat, false, 1, false)
                .expect("epoch 7 exits 4-epoch cooldown");
            assert!(!plan_e7.swaps.is_empty());
        }
    }

    #[test]
    fn unavailable_pcie_refresh_retires_old_topology_and_calibration() {
        let expert_bytes = 2 << 20;
        let geom = MoeHeatGeometry::with_default_granule(1, 16, 2, expert_bytes, 10_880);
        let mut ctrl = MoeEvictController::new(geom, MoeEvictConfig::default()).unwrap();
        ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 3,
            width: 4,
        }));
        ctrl.record_pcie_bandwidth_sample(expert_bytes, 1_000);
        assert!(ctrl.report().bandwidth_is_measured);

        // A bound address whose facts cannot be resolved must not borrow another GPU's link.
        ctrl.pci_bus_id = Some("unavailable".into());
        assert!(ctrl.observe_host_pcie_link());
        let report = ctrl.report();
        assert_eq!(report.pcie_link, None);
        assert_eq!(report.calibrated_pcie_gb_s, None);
        assert_eq!(report.bandwidth_samples, 0);
        assert_eq!(
            report.bandwidth_provenance,
            BandwidthProvenance::HardwareClassPrior,
        );
        assert!(!ctrl.observe_host_pcie_link());
    }

    #[test]
    fn moe_evict_pcie_link_topology_sets_prior_and_invalidates_stale_calibration() {
        let expert_bytes = 2 << 20;
        let geom = MoeHeatGeometry::with_default_granule(1, 16, 2, expert_bytes, 10_880);
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::CostAware,
            async_cold_staging: true,
            nominal_pcie_gb_s: 16.0,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::new(geom, cfg).expect("ctrl");
        assert_eq!(
            ctrl.report().bandwidth_provenance,
            BandwidthProvenance::HardwareClassPrior
        );
        assert!(!ctrl.report().bandwidth_is_measured);
        assert_eq!(ctrl.report().calibrated_pcie_gb_s, None);

        // Initial degraded laptop link (PCIe Gen1 x8 -> 1.44 GB/s) caps initial prior below 16 GB/s
        // while staying marked as PcieTopologyPrior (0 measured samples).
        assert!(!ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8,
        })));
        let prior_rep = ctrl.report();
        assert!((prior_rep.observed_pcie_gb_s - 1.44).abs() < 1e-6);
        assert!((prior_rep.prior_pcie_gb_s - 1.44).abs() < 1e-6);
        assert_eq!(
            prior_rep.bandwidth_provenance,
            BandwidthProvenance::PcieTopologyPrior
        );
        assert!(!prior_rep.bandwidth_is_measured);
        assert_eq!(prior_rep.bandwidth_samples, 0);

        // First live sample calibrates measured bandwidth directly without prior bias; repeating
        // identical link preserves calibrated state and sample count.
        ctrl.record_pcie_bandwidth_sample(expert_bytes, 1_000); // ~2.097 GB/s
        let cal_rep = ctrl.report();
        let after_sample = cal_rep.observed_pcie_gb_s;
        assert!(after_sample > 2.09 && after_sample < 2.11, "{after_sample}");
        assert_eq!(cal_rep.calibrated_pcie_gb_s, Some(after_sample));
        assert!((cal_rep.prior_pcie_gb_s - 1.44).abs() < 1e-6);
        assert!(cal_rep.bandwidth_is_measured);
        assert_eq!(cal_rep.bandwidth_samples, 1);
        assert_eq!(
            cal_rep.bandwidth_provenance,
            BandwidthProvenance::MeasuredCalibrated
        );
        assert!(!ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8,
        })));
        assert!((ctrl.report().observed_pcie_gb_s - after_sample).abs() < 1e-9);
        assert_eq!(ctrl.report().bandwidth_samples, 1);

        // Link upshifts Gen1 x8 -> Gen4 x16 (22.40 GB/s): invalidates stale calibration, clears
        // sample count back to topology prior 22.40 GB/s (unclamped by default nominal 16.0), and
        // re-seeds E2 overlap prior.
        assert!(ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        let upshift_rep = ctrl.report();
        assert!((upshift_rep.observed_pcie_gb_s - 22.40).abs() < 1e-6);
        assert_eq!(upshift_rep.calibrated_pcie_gb_s, None);
        assert!(!upshift_rep.bandwidth_is_measured);
        assert_eq!(upshift_rep.bandwidth_samples, 0);
        assert_eq!(
            upshift_rep.bandwidth_provenance,
            BandwidthProvenance::PcieTopologyPrior
        );
        assert!(
            ctrl.cost_estimator()
                .learned_overlap_ratio(TransferChannel::HostToDevicePcie, expert_bytes)
                > 0.0
        );

        // Explicit custom nominal ceiling caps topology prior and records ConfigNominalPrior.
        let mut capped_ctrl = MoeEvictController::new(
            geom,
            MoeEvictConfig {
                nominal_pcie_gb_s: 4.0,
                ..cfg
            },
        )
        .expect("capped ctrl");
        assert!(!capped_ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        assert!((capped_ctrl.report().prior_pcie_gb_s - 4.0).abs() < 1e-6);
        assert_eq!(
            capped_ctrl.report().bandwidth_provenance,
            BandwidthProvenance::ConfigNominalPrior
        );

        // Integrated CUDA hardware class initializes at 0.5 GB/s HardwareClassPrior (not 16.0 GB/s)
        // and ignores discrete PCIe link overrides.
        let mut int_ctrl = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![expert_bytes],
            HardwareClass::IntegratedCuda,
        )
        .expect("integrated ctrl");
        assert!(!int_ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        let int_rep = int_ctrl.report();
        assert_eq!(int_rep.hardware_class, HardwareClass::IntegratedCuda);
        assert_eq!(
            int_rep.bandwidth_provenance,
            BandwidthProvenance::HardwareClassPrior
        );
        assert!((int_rep.prior_pcie_gb_s - 0.5).abs() < 1e-6);
        assert!((int_rep.observed_pcie_gb_s - 0.5).abs() < 1e-6);
        assert_eq!(int_rep.pcie_link, None);
        assert_eq!(
            int_ctrl.cost_estimator().hardware(),
            HardwareClass::IntegratedCuda
        );
    }

    #[test]
    fn moe_evict_auto_policy_resolves_dynamically_and_tracks_host_backing_reads() {
        assert_eq!(MoeEvictPolicy::parse("auto").unwrap(), MoeEvictPolicy::Auto);
        assert_eq!(
            MoeEvictPolicy::parse("adaptive").unwrap(),
            MoeEvictPolicy::Auto
        );

        let geom = MoeHeatGeometry::with_default_granule(8, 16, 4, 2 << 20, 4096);
        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::Auto,
            min_epochs_before_evict: 0,
            min_evict_dwell_epochs: 0,
            min_swap_dwell_epochs: 0,
            swap_min_epoch_interval: 1,
            max_swaps_per_layer_per_epoch: 4,
            staging_reserve_bytes: 0,
            ..Default::default()
        };

        let mut disc = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![2 << 20; 8],
            HardwareClass::DiscreteCuda,
        )
        .expect("discrete auto ctrl");
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                epoch_steps: 4,
                epoch_ema_decay: 0.5,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut pre = vec![0u32; 8 * 16];
        for l in 0..8 {
            for e in 0..12 {
                pre[l * 16 + e] = 80;
            }
        }
        for _ in 0..2 {
            heat.ingest_epoch_deltas(&pre, &pre);
        }
        let evict_plan = disc.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 8 << 20,
                slack_bytes: 0,
                prefill_active: true,
                prefill_chunk_tokens: 512,
                allow_cold_boot: true,
                force_restore_all: false,
                ..Default::default()
            },
        );
        assert!(
            !evict_plan.to_evict.is_empty(),
            "test setup must commit at least one eviction"
        );
        disc.commit_plan_with_heat(&evict_plan, &heat, 512);

        // Warm low-concurrency discrete prefill resolves PhaseAware.
        let warm_pre = disc.resolve_effective_rebalance(RebalanceContext::from_runtime(
            true, 1, true, false, false, 0.25,
        ));
        assert_eq!(warm_pre.policy, MoeEvictPolicy::PhaseAware);
        assert!(!warm_pre.use_unified_cost_gate);

        // High session concurrency or KV pressure selects CostAware with capped swaps.
        let heavy = disc.resolve_effective_rebalance(RebalanceContext::from_runtime(
            false, 16, true, false, false, 0.90,
        ));
        assert_eq!(heavy.policy, MoeEvictPolicy::CostAware);
        assert!(heavy.max_swaps_per_layer <= 2);

        // Tiny or sub-10us reads are ignored as timer noise; two consecutive slow reads (~2 GB/s)
        // confirm NVMe classification and select CostAware WITHOUT auto-promoting the unified gate.
        disc.record_host_backing_read(4_096, 100, ContentionState::Contended);
        disc.record_host_backing_read(2_000_000, 5, ContentionState::Contended);
        disc.record_host_backing_read(2_000_000, 1_000, ContentionState::Contended);
        assert!(
            !disc.report().observed_backing_is_nvme,
            "single slow sample must not flap NVMe classification"
        );
        disc.record_host_backing_read(2_000_000, 1_000, ContentionState::Contended);
        assert!(disc.report().observed_backing_is_nvme);
        let cold_nvme = disc.resolve_effective_rebalance(RebalanceContext::from_runtime(
            false, 8, true, false, false, 0.70,
        ));
        assert_eq!(cold_nvme.policy, MoeEvictPolicy::CostAware);
        assert!(
            !cold_nvme.use_unified_cost_gate,
            "Auto must not auto-promote unified cost gate without measured benefit"
        );
        assert!(cold_nvme.backing_is_nvme);

        // Two consecutive fast host backing reads (~20.0 GB/s) clear NVMe flag unless degraded.
        disc.record_host_backing_read(20_000_000, 1_000, ContentionState::Idle);
        assert!(
            disc.report().observed_backing_is_nvme,
            "single fast sample must not clear NVMe classification"
        );
        disc.record_host_backing_read(20_000_000, 1_000, ContentionState::Idle);
        assert!(!disc.report().observed_backing_is_nvme);

        // Narrow PCIe link (Gen3 x4 -> ~2.88 GB/s) with warm host RAM prefers PhaseAware to reduce
        // PCIe transfer bytes, and widens backing hysteresis streak via CalibratedPolicyParams.
        let mut narrow = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![2 << 20; 8],
            HardwareClass::DiscreteCuda,
        )
        .expect("narrow pcie auto ctrl");
        narrow.commit_plan_with_heat(&evict_plan, &heat, 512);
        narrow.observe_pcie_link(Some(PcieLinkState {
            generation: 3,
            width: 4,
        }));
        assert_eq!(narrow.policy_params().backing_hysteresis_streak, 3);
        let narrow_dec = narrow.resolve_effective_rebalance(RebalanceContext::from_runtime(
            false, 2, true, false, false, 0.25,
        ));
        assert_eq!(narrow_dec.policy, MoeEvictPolicy::PhaseAware);
        assert!(!narrow_dec.use_unified_cost_gate);

        // Integrated CUDA selects CostAware without auto-promoting unified cost gate, and calibrates
        // lower host-RAM backing thresholds for shared-memory ceilings.
        let mut integ = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![2 << 20; 8],
            HardwareClass::IntegratedCuda,
        )
        .expect("integrated auto ctrl");
        integ.commit_plan_with_heat(&evict_plan, &heat, 512);
        assert!(integ.policy_params().nvme_detect_below_gb_s < 8.0);
        let int_dec = integ.resolve_effective_rebalance(RebalanceContext::from_runtime(
            true, 1, true, false, false, 0.10,
        ));
        assert_eq!(int_dec.policy, MoeEvictPolicy::CostAware);
        assert!(!int_dec.use_unified_cost_gate);

        // Explicit `FIFI_MOE_EVICT_UNIFIED_COST=1` opt-in still enables unified gate under Auto.
        let mut explicit_unified = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            MoeEvictConfig {
                unified_cost_gate: true,
                ..cfg
            },
            vec![2 << 20; 8],
            HardwareClass::DiscreteCuda,
        )
        .expect("explicit unified ctrl");
        explicit_unified.commit_plan_with_heat(&evict_plan, &heat, 512);
        let exp_dec = explicit_unified.resolve_effective_rebalance(RebalanceContext::from_runtime(
            false, 8, true, true, false, 0.70,
        ));
        assert_eq!(exp_dec.policy, MoeEvictPolicy::CostAware);
        assert!(exp_dec.use_unified_cost_gate);

        // `plan_rebalance_for_context` records resolved effective policy and session count in report.
        let _ = disc.plan_rebalance_for_context(
            &heat,
            RebalanceContext::from_runtime(false, 16, true, false, false, 0.88),
        );
        let rep = disc.report();
        assert_eq!(rep.effective_policy, MoeEvictPolicy::CostAware);
        assert_eq!(rep.observed_active_sessions, 16);
    }

    #[test]
    fn moe_evict_restore_excludes_arm_j_and_non_compacted_layers() {
        assert!(MoeEvictController::is_layer_restorable_by_evict(
            false, true
        ));
        assert!(!MoeEvictController::is_layer_restorable_by_evict(
            true, true
        ));
        assert!(!MoeEvictController::is_layer_restorable_by_evict(
            false, false
        ));
        assert!(!MoeEvictController::is_layer_restorable_by_evict(
            true, false
        ));
    }

    #[test]
    fn device_rebalance_skips_pressure_probe_between_epochs() {
        let geom = MoeHeatGeometry::with_default_granule(4, 16, 4, 2 << 20, 10_880);
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                epoch_steps: 4,
                epoch_ema_decay: 0.5,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut pre = vec![0u32; 4 * 16];
        for l in 0..4 {
            for e in 0..12 {
                pre[l * 16 + e] = 80;
            }
        }
        heat.ingest_epoch_deltas(&pre, &pre);

        let cfg = MoeEvictConfig {
            enabled: true,
            policy: MoeEvictPolicy::Auto,
            min_epochs_before_evict: 0,
            min_evict_dwell_epochs: 0,
            min_swap_dwell_epochs: 0,
            swap_min_epoch_interval: 2,
            staging_reserve_bytes: 0,
            ..Default::default()
        };
        let mut ctrl = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![2 << 20; 4],
            HardwareClass::DiscreteCuda,
        )
        .expect("ctrl");
        let evict_plan = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 8 << 20,
                slack_bytes: 0,
                prefill_active: true,
                prefill_chunk_tokens: 512,
                allow_cold_boot: true,
                force_restore_all: false,
                ..Default::default()
            },
        );
        assert!(!evict_plan.to_evict.is_empty());
        ctrl.commit_plan_with_heat(&evict_plan, &heat, 512);

        // Same epoch as commit: rebalance is NOT due, so the pressure probe must NOT run.
        let mut probe_calls = 0usize;
        let _ = ctrl.plan_rebalance_if_due_for_device(&heat, false, true, || {
            probe_calls += 1;
            0.5
        });
        assert_eq!(
            probe_calls, 0,
            "off-epoch call must not probe device memory"
        );

        // Advance one epoch: rebalance IS due, so the pressure probe runs exactly once.
        heat.ingest_epoch_deltas(&pre, &pre);
        let _ = ctrl.plan_rebalance_if_due_for_device(&heat, false, true, || {
            probe_calls += 1;
            0.5
        });
        assert_eq!(probe_calls, 1, "due epoch must probe device memory once");

        // Repeated call within the same epoch must not probe again.
        let _ = ctrl.plan_rebalance_if_due_for_device(&heat, false, true, || {
            probe_calls += 1;
            0.5
        });
        assert_eq!(
            probe_calls, 1,
            "post-eval call in same epoch must not probe"
        );

        // After committing a swap, cooldown epochs (< swap_min_epoch_interval) skip probing too.
        let swap_plan = RebalancePlan {
            epoch: heat.epochs_ingested(),
            swaps: vec![ExpertSwap {
                layer: evict_plan.to_evict[0].layer,
                evict_expert: 0,
                promote_expert: evict_plan.to_evict[0].expert,
                bytes: 2 << 20,
            }],
            total_swap_bytes: 2 << 20,
        };
        ctrl.commit_rebalance(&swap_plan, &heat, 512);
        heat.ingest_epoch_deltas(&pre, &pre);
        let _ = ctrl.plan_rebalance_if_due_for_device(&heat, false, true, || {
            probe_calls += 1;
            0.5
        });
        assert_eq!(
            probe_calls, 1,
            "cooldown epoch must skip device memory probe"
        );
    }

    #[test]
    fn low_vram_shrink_is_default_off_and_respects_tristate_override() {
        let mut cfg = MoeEvictConfig::default();
        assert!(!cfg.low_vram_shrink);
        cfg.apply_low_vram_shrink(None).unwrap();
        assert!(!cfg.low_vram_shrink);
        cfg.apply_low_vram_shrink(Some("1")).unwrap();
        assert!(cfg.low_vram_shrink);
        cfg.apply_low_vram_shrink(Some("0")).unwrap();
        assert!(!cfg.low_vram_shrink);
        assert!(cfg.apply_low_vram_shrink(Some("bogus")).is_err());
    }

    #[test]
    fn plan_evict_layers_targets_only_requested_layers_within_cap() {
        let geom = MoeHeatGeometry::with_default_granule(4, 8, 2, 1 << 20, 10_880);
        let cfg = MoeEvictConfig {
            enabled: true,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![1 << 20; 4],
            HardwareClass::DiscreteCuda,
        )
        .expect("ctrl");
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let dec = vec![10u32; 4 * 8];
        heat.ingest_epoch_deltas(&dec, &[0u32; 4 * 8]);

        let plan = ctrl.plan_evict_layers(&heat, &[1, 3, 99, 1], 512);
        assert!(!plan.is_noop());
        assert_eq!(plan.to_evict.len(), 8);
        assert!(plan.to_evict.iter().all(|m| m.layer == 1 || m.layer == 3));
        ctrl.commit_plan_with_heat(&plan, &heat, 512);
        let rep = ctrl.report();
        assert_eq!(rep.gross_evicted_bytes, 8 << 20);
        assert_eq!(rep.evicted_experts, 8);
        assert_eq!(rep.evictions_committed_total, 8);
    }

    #[test]
    fn capability_resolution_promotes_qualified_discrete_ampere_and_preserves_rollbacks() {
        let dev_sm86 = crate::family::execution_identity::DeviceRef {
            name: None,
            uuid: None,
            compute_capability: Some("8.6".to_owned()),
            sm_count: Some(82),
            vram_total_bytes: None,
            driver: None,
            cuda_runtime: None,
            unified_addressing: None,
            managed_memory: None,
            integrated: None,
            pcie_link: None,
        };
        let dev_sm89 = crate::family::execution_identity::DeviceRef {
            compute_capability: Some("8.9".to_owned()),
            ..dev_sm86.clone()
        };
        let dev_sm75 = crate::family::execution_identity::DeviceRef {
            compute_capability: Some("7.5".to_owned()),
            ..dev_sm86.clone()
        };
        let dev_unknown = crate::family::execution_identity::DeviceRef {
            compute_capability: None,
            ..dev_sm86.clone()
        };

        assert_eq!(parse_compute_capability(Some("8.6")), Some((8, 6)));
        assert_eq!(parse_compute_capability(Some("0.0")), None);
        assert_eq!(parse_compute_capability(Some("invalid")), None);
        assert_eq!(parse_compute_capability(None), None);

        let qwen_pooled = MoeEvictStructuralProfile::qwen_routed_step(40, 256, 8, true);
        let qwen_solo = MoeEvictStructuralProfile::qwen_routed_step(40, 256, 8, false);
        let qwen_raw_stage = qwen_pooled.with_staging_backend(MoeColdStagingBackend::RawStagePool);
        let qwen_no_prog_kv = qwen_pooled.with_progressive_kv(false);
        let qwen_other_layout = MoeEvictStructuralProfile::qwen_routed_step(48, 128, 8, true);
        let raon_pooled = MoeEvictStructuralProfile::raon_routed_step(24, 128, 6, true);
        let inkling_packed = MoeEvictStructuralProfile::packed_other(20, 64, 4);
        let invalid_struct = MoeEvictStructuralProfile::packed_other(0, 64, 4);

        let sm86_fit_feas =
            MoeEvictRuntimeFeasibility::from_device_ref(&dev_sm86, true, true, false);
        let sm89_small_feas =
            MoeEvictRuntimeFeasibility::from_device_ref(&dev_sm89, true, false, false);
        let turing_feas = MoeEvictRuntimeFeasibility::from_device_ref(&dev_sm75, true, true, false);
        let unknown_cc_feas =
            MoeEvictRuntimeFeasibility::from_device_ref(&dev_unknown, true, true, false);
        let xavier_feas =
            MoeEvictRuntimeFeasibility::from_device_ref(&dev_sm86, false, true, false);
        let dflash2_feas = MoeEvictRuntimeFeasibility::from_device_ref(&dev_sm86, true, true, true);

        let sm86_fit = MoeEvictPathDescriptor {
            structural: qwen_pooled,
            feasibility: sm86_fit_feas,
            qualification: MoeEvictQualificationEnvelope::PooledSwigluCompactedQualified,
        };
        let sm86_policy_only = MoeEvictPathDescriptor {
            structural: qwen_solo,
            feasibility: sm86_fit_feas,
            qualification: MoeEvictQualificationEnvelope::PooledSwigluCompactedQualified,
        };
        let sm86_policy_only_env = MoeEvictPathDescriptor {
            structural: qwen_pooled,
            feasibility: sm86_fit_feas,
            qualification: MoeEvictQualificationEnvelope::PolicyAutoOnly,
        };
        let sm86_raw_stage = MoeEvictPathDescriptor {
            structural: qwen_raw_stage,
            ..sm86_fit
        };
        let sm86_no_prog_kv = MoeEvictPathDescriptor {
            structural: qwen_no_prog_kv,
            ..sm86_fit
        };
        let sm86_other_layout = MoeEvictPathDescriptor {
            structural: qwen_other_layout,
            ..sm86_fit
        };
        let sm86_unqualified_raon = MoeEvictPathDescriptor {
            structural: raon_pooled,
            feasibility: sm86_fit_feas,
            qualification: MoeEvictQualificationEnvelope::Unqualified,
        };
        let sm86_unqualified_inkling = MoeEvictPathDescriptor {
            structural: inkling_packed,
            feasibility: sm86_fit_feas,
            qualification: MoeEvictQualificationEnvelope::Unqualified,
        };
        let sm89_small_vram = MoeEvictPathDescriptor {
            feasibility: sm89_small_feas,
            ..sm86_fit
        };
        let turing = MoeEvictPathDescriptor {
            feasibility: turing_feas,
            ..sm86_fit
        };
        let unknown_cc = MoeEvictPathDescriptor {
            feasibility: unknown_cc_feas,
            ..sm86_fit
        };
        let xavier_integrated = MoeEvictPathDescriptor {
            feasibility: xavier_feas,
            ..sm86_fit
        };
        let dflash2 = MoeEvictPathDescriptor {
            feasibility: dflash2_feas,
            ..sm86_fit
        };
        let unsupported_struct = MoeEvictPathDescriptor {
            structural: invalid_struct,
            ..sm86_fit
        };

        assert_eq!(sm86_fit.auto_evict_fallback_reason(), None);
        assert_eq!(
            unsupported_struct.auto_evict_fallback_reason(),
            Some("unsupported_structure")
        );
        assert_eq!(
            turing.auto_evict_fallback_reason(),
            Some("unsupported_hardware")
        );
        assert_eq!(
            unknown_cc.auto_evict_fallback_reason(),
            Some("unsupported_hardware")
        );
        assert_eq!(
            xavier_integrated.auto_evict_fallback_reason(),
            Some("unsupported_hardware")
        );
        assert_eq!(
            dflash2.auto_evict_fallback_reason(),
            Some("incompatible_path")
        );
        assert_eq!(
            sm89_small_vram.auto_evict_fallback_reason(),
            Some("resource_constrained")
        );
        for missing_qual in [
            sm86_policy_only,
            sm86_policy_only_env,
            sm86_raw_stage,
            sm86_no_prog_kv,
            sm86_other_layout,
            sm86_unqualified_raon,
            sm86_unqualified_inkling,
        ] {
            assert_eq!(
                missing_qual.auto_evict_fallback_reason(),
                Some("missing_qualification")
            );
        }

        // 1. Unset env (and explicit `auto`) auto-enable eviction + `Auto` policy on the qualified
        //    discrete Ampere+ pooled SwiGLU envelope, leaving opt-in/experimental controls off.
        for enable_raw in [None, Some(""), Some("auto")] {
            let resolved = MoeEvictConfig::parse_env_full(
                enable_raw, None, None, None, None, None, None, None, None, None,
            )
            .unwrap()
            .resolve_with_descriptor(sm86_fit);
            assert!(resolved.enabled);
            assert!(!resolved.explicitly_disabled);
            assert_eq!(resolved.policy, MoeEvictPolicy::Auto);
            assert!(resolved.async_cold_staging);
            assert!(!resolved.use_mailbox);
            assert!(!resolved.unified_cost_gate);
            assert!(!resolved.low_vram_shrink);
            assert_eq!(resolved.resolution_source(), "qualified-default");
            assert_eq!(resolved.policy_resolution_source(), "qualified-default");
        }

        // 2. Solo starts, opt-in RawStagePool, disabled progressive KV, non-qualified layouts,
        //    unqualified families (Raon-1, Inkling-2), small-VRAM cards, pre-Ampere/unknown CC,
        //    integrated/UMA devices, and `dflash2` keep unset eviction off.
        for desc in [
            sm86_policy_only,
            sm86_policy_only_env,
            sm86_raw_stage,
            sm86_no_prog_kv,
            sm86_other_layout,
            sm86_unqualified_raon,
            sm86_unqualified_inkling,
            sm89_small_vram,
            turing,
            unknown_cc,
            xavier_integrated,
            dflash2,
            unsupported_struct,
        ] {
            let resolved = MoeEvictConfig::parse_env_full(
                None, None, None, None, None, None, None, None, None, None,
            )
            .unwrap()
            .resolve_with_descriptor(desc);
            assert!(!resolved.enabled);
            assert_eq!(resolved.policy, MoeEvictPolicy::Static);
        }

        // Explicit `FIFI_MOE_EVICT=1` on solo or RawStagePool SwiGLU still upgrades unset policy
        // to `Auto`, while honoring explicit `FIFI_MOE_EVICT_POLICY=static` rollback.
        let qwen_explicit = MoeEvictConfig::parse_env_full(
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .resolve_with_descriptor(sm86_policy_only);
        assert!(qwen_explicit.enabled);
        assert_eq!(qwen_explicit.policy, MoeEvictPolicy::Auto);
        assert_eq!(qwen_explicit.resolution_source(), "explicit-env");
        assert_eq!(
            qwen_explicit.policy_resolution_source(),
            "qualified-default"
        );
        let qwen_explicit_static = MoeEvictConfig::parse_env_full(
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            Some("static"),
            None,
            None,
            None,
        )
        .unwrap()
        .resolve_with_descriptor(sm86_policy_only);
        assert!(qwen_explicit_static.enabled);
        assert_eq!(qwen_explicit_static.policy, MoeEvictPolicy::Static);
        assert_eq!(
            qwen_explicit_static.policy_resolution_source(),
            "explicit-env"
        );

        // Explicit `FIFI_MOE_EVICT=1` on an unqualified family or non-audited geometry stays
        // conservative `Static` unless policy is also explicitly overridden.
        for non_audited in [sm86_unqualified_raon, sm86_other_layout] {
            let explicit = MoeEvictConfig::parse_env_full(
                Some("1"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap()
            .resolve_with_descriptor(non_audited);
            assert!(explicit.enabled);
            assert_eq!(explicit.policy, MoeEvictPolicy::Static);
        }

        // 3. Explicit rollback (`FIFI_MOE_EVICT=0`) overrides qualified discrete SM86+.
        let rolled_back = MoeEvictConfig::parse_env_full(
            Some("0"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .resolve_with_descriptor(sm86_fit);
        assert!(!rolled_back.enabled);
        assert!(rolled_back.explicitly_disabled);
        assert!(!rolled_back.allows_conditional_default());
        assert_eq!(rolled_back.policy, MoeEvictPolicy::Static);
        assert_eq!(rolled_back.resolution_source(), "explicit-env");

        // 4. Explicit policy rollback (`FIFI_MOE_EVICT_POLICY=static`) keeps eviction auto-enabled
        //    while pinning replacement policy to `Static`.
        let static_policy = MoeEvictConfig::parse_env_full(
            None,
            None,
            None,
            None,
            None,
            None,
            Some("static"),
            None,
            None,
            None,
        )
        .unwrap()
        .resolve_with_descriptor(sm86_fit);
        assert!(static_policy.enabled);
        assert_eq!(static_policy.policy, MoeEvictPolicy::Static);
        assert_eq!(static_policy.resolution_source(), "qualified-default");
        assert_eq!(static_policy.policy_resolution_source(), "explicit-env");

        // 5. Explicit `FIFI_MOE_EVICT=1` on unqualified hardware enables eviction with conservative
        //    `Static` policy unless policy is also explicitly overridden.
        let explicit_unqual = MoeEvictConfig::parse_env_full(
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .resolve_with_descriptor(xavier_integrated);
        assert!(explicit_unqual.enabled);
        assert_eq!(explicit_unqual.policy, MoeEvictPolicy::Static);
        assert_eq!(explicit_unqual.resolution_source(), "explicit-env");

        // 6. Conditional-default policy resolver upgrades qualified active eviction to `Auto`
        //    while keeping unqualified families (`Unqualified`) conservative.
        let qualified_auto = MoeEvictConfig::parse_env_full(
            None, None, None, None, None, None, None, None, None, None,
        )
        .unwrap()
        .enabled_for_eviction()
        .resolve_policy_with_descriptor(sm86_policy_only_env);
        assert!(qualified_auto.enabled);
        assert_eq!(qualified_auto.policy, MoeEvictPolicy::Auto);
        let unqualified_static = MoeEvictConfig::parse_env_full(
            None, None, None, None, None, None, None, None, None, None,
        )
        .unwrap()
        .enabled_for_eviction()
        .resolve_policy_with_descriptor(sm86_unqualified_inkling);
        assert!(unqualified_static.enabled);
        assert_eq!(unqualified_static.policy, MoeEvictPolicy::Static);

        // 7. Host spillover parser unifies with `parse_host_expert_bytes_override`: canonical and
        //    non-canonical zero spellings stay `false`, positive bytes return `true`, and invalid
        //    or non-UTF-8 values fail closed.
        assert!(!parse_host_expert_spill_override(None).unwrap());
        assert!(!parse_host_expert_spill_override(Some(std::ffi::OsStr::new(""))).unwrap());
        assert!(!parse_host_expert_spill_override(Some(std::ffi::OsStr::new("0"))).unwrap());
        assert!(!parse_host_expert_spill_override(Some(std::ffi::OsStr::new("00"))).unwrap());
        assert!(!parse_host_expert_spill_override(Some(std::ffi::OsStr::new("+0"))).unwrap());
        assert!(parse_host_expert_spill_override(Some(std::ffi::OsStr::new("1048576"))).unwrap());
        assert!(parse_host_expert_spill_override(Some(std::ffi::OsStr::new("nope"))).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let bad_utf8 = std::ffi::OsStr::from_bytes(&[0xff, 0xfe]);
            assert!(parse_host_expert_spill_override(Some(bad_utf8)).is_err());
        }
    }

    #[test]
    fn shared_headroom_demand_accounts_commitments_overlap_tight_host_and_oscillation() {
        let dev = MemoryHeadroomInput {
            capacity_bytes: 24 << 30,
            committed_physical_bytes: 22 << 30,
            reclaimable_bytes: 2 << 30,
            transient_peak_bytes: 256 << 20,
            active_sessions: 4,
        };
        let host_healthy = MemoryHeadroomInput {
            capacity_bytes: 64 << 30,
            committed_physical_bytes: 20 << 30,
            reclaimable_bytes: 4 << 30,
            transient_peak_bytes: 128 << 20,
            active_sessions: 4,
        };
        // Free physical = 2 GiB; subtract 256 MiB transient + 512 MiB outstanding = 1280 MiB usable.
        // Needed = 1024 MiB KV growth + 256 MiB workspace + 512 MiB migration overlap = 1792 MiB.
        // Deficit must be 512 MiB and slack must be 0.
        let demand = MemoryPressureDemand::from_shared_headroom(
            dev,
            Some(host_healthy),
            1024 << 20,
            256 << 20,
            512 << 20,
            512 << 20,
            64 << 20,
            true,
            1024,
        );
        assert_eq!(demand.deficit_bytes, 512 << 20);
        assert_eq!(demand.slack_bytes, 0);
        assert_eq!(demand.kv_growth_bytes, 1024 << 20);
        assert_eq!(demand.workspace_peak_bytes, 256 << 20);
        assert_eq!(demand.outstanding_commitment_bytes, 512 << 20);
        assert_eq!(demand.transient_migration_overlap_bytes, 512 << 20);
        assert!(!demand.has_tight_host_capacity(64 << 20));

        // When no KV growth is requested, outstanding commitments & workspace still cap slack so
        // restoration never steals promised VRAM.
        let slack_demand = MemoryPressureDemand::from_shared_headroom(
            dev,
            Some(host_healthy),
            0,
            256 << 20,
            512 << 20,
            0,
            0,
            false,
            0,
        );
        assert_eq!(slack_demand.deficit_bytes, 0);
        assert_eq!(slack_demand.slack_bytes, 1024 << 20);

        // Overcommitted transient + outstanding commitments preserve full shortfall even with 0 new KV growth.
        let overcommit = MemoryPressureDemand::from_shared_headroom(
            dev,
            Some(host_healthy),
            0,
            0,
            3 << 30,
            0,
            0,
            false,
            0,
        );
        assert_eq!(overcommit.deficit_bytes, (1 << 30) + (256 << 20));
        assert_eq!(overcommit.slack_bytes, 0);

        // Zero host headroom triggers tight-host guard even when staging_reserve_bytes == 0.
        let host_zero = MemoryHeadroomInput {
            capacity_bytes: 16 << 30,
            committed_physical_bytes: 16 << 30,
            reclaimable_bytes: 0,
            transient_peak_bytes: 0,
            active_sessions: 4,
        };
        let zero_host_demand = MemoryPressureDemand::from_shared_headroom(
            dev,
            Some(host_zero),
            1024 << 20,
            0,
            0,
            0,
            0,
            false,
            512,
        );
        assert!(zero_host_demand.has_tight_host_capacity(0));

        // Tight host RAM (< staging_reserve_bytes) refuses new pressure eviction cleanly.
        let host_tight = MemoryHeadroomInput {
            capacity_bytes: 16 << 30,
            committed_physical_bytes: (16 << 30) - (16 << 20),
            reclaimable_bytes: 0,
            transient_peak_bytes: 0,
            active_sessions: 4,
        };
        let tight_demand = MemoryPressureDemand::from_shared_headroom(
            dev,
            Some(host_tight),
            1024 << 20,
            256 << 20,
            512 << 20,
            512 << 20,
            64 << 20,
            false,
            512,
        );
        assert_eq!(tight_demand.deficit_bytes, 512 << 20);
        assert!(tight_demand.has_tight_host_capacity(64 << 20));

        let expert_bytes = 32 << 20;
        let geom = MoeHeatGeometry::with_default_granule(2, 8, 2, expert_bytes, 10_880);
        let cfg = MoeEvictConfig {
            enabled: true,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 3,
            min_resident_dwell_epochs: 3,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            staging_reserve_bytes: 64 << 20,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            ..MoeEvictConfig::default()
        };
        let mut ctrl = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![expert_bytes; 2],
            HardwareClass::DiscreteCuda,
        )
        .unwrap();
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .unwrap();
        let mut dec = vec![0u32; 16];
        for l in 0..2 {
            for e in 0..4 {
                dec[l * 8 + e] = 50;
            }
        }
        heat.ingest_epoch_deltas(&dec, &[0u32; 16]);

        let blocked = ctrl.plan(&heat, tight_demand);
        assert_eq!(blocked.reason, EvictPlanReason::BudgetCapped);
        assert!(blocked.to_evict.is_empty());

        // Under healthy host headroom, pressure evicts cold experts (gross > staging_reserve);
        // immediate oscillation back to slack within `min_evict_dwell_epochs` is resisted.
        let healthy_evict = MemoryPressureDemand {
            deficit_bytes: 128 << 20,
            host_available_bytes: Some(1 << 30),
            ..MemoryPressureDemand::default()
        };
        let p_evict = ctrl.plan(&heat, healthy_evict);
        assert!(!p_evict.to_evict.is_empty());
        ctrl.commit_plan_with_heat(&p_evict, &heat, 512);

        let osc_slack = MemoryPressureDemand {
            deficit_bytes: 0,
            slack_bytes: 1 << 30,
            host_available_bytes: Some(1 << 30),
            ..MemoryPressureDemand::default()
        };
        let p_hold = ctrl.plan(&heat, osc_slack);
        assert!(
            p_hold.to_restore.is_empty(),
            "hysteresis dwell must resist immediate pressure oscillation"
        );
        // Sustained wall-clock idle calm (`idle_calm: true`) bypasses frozen-epoch dwell deadlock.
        let calm_slack = MemoryPressureDemand {
            idle_calm: true,
            ..osc_slack
        };
        let p_calm = ctrl.plan(&heat, calm_slack);
        assert!(
            !p_calm.to_restore.is_empty(),
            "idle_calm must restore recently evicted experts even when no heat epochs advance while idle"
        );
        // Once dwell epochs elapse, active-mode slack also restores evicted experts cleanly.
        for _ in 0..3 {
            heat.ingest_epoch_deltas(&dec, &[0u32; 16]);
        }
        let p_restore = ctrl.plan(&heat, osc_slack);
        assert!(!p_restore.to_restore.is_empty());
    }

    #[test]
    fn high_entropy_uniform_prefill_suppresses_negative_roi_phase_aware_swap_churn() {
        let geom = MoeHeatGeometry::with_default_granule(1, 8, 2, 2 << 20, 10_880);
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        // Seed initial cold experts [6, 7] so eviction compacts them.
        heat.ingest_epoch_deltas(&[100, 100, 100, 100, 100, 100, 0, 0], &[0; 8]);
        let mut ctrl = MoeEvictController::new(
            geom,
            MoeEvictConfig {
                enabled: true,
                policy: MoeEvictPolicy::PhaseAware,
                staging_reserve_bytes: 0,
                max_evict_pct: 25,
                max_evicted_layers_pct: 100,
                min_epochs_before_evict: 1,
                min_swap_dwell_epochs: 0,
                swap_payback_epochs: 4.0,
                ..MoeEvictConfig::default()
            },
        )
        .expect("ctrl");
        let ev = ctrl.plan(
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 4 << 20,
                ..Default::default()
            },
        );
        assert_eq!(ev.to_evict.len(), 2);
        ctrl.commit_plan_with_heat(&ev, &heat, 512);

        // High-entropy uniform prefill hits ALL 8 experts on every chunk (`pre_chunk == 1.0`),
        // even if evicted experts have higher raw prefill counts (e.g. 20 vs 1): victim is hit in
        // 100% of chunks so swapping saves 0 reloads while paying 1x H2D upload!
        for _ in 0..4 {
            heat.ingest_epoch_deltas(&[0; 8], &[1, 1, 1, 1, 1, 1, 40, 40]);
        }
        let churn_plan = ctrl.plan_rebalance(&heat, true);
        assert!(
            churn_plan.swaps.is_empty(),
            "uniform high-entropy prefill (victim pre_chunk >= 0.75) must suppress negative-ROI swaps: {:?}",
            churn_plan.swaps
        );
    }

    #[test]
    fn unified_migration_feasibility_covers_all_eight_accounting_factors() {
        // Exact Qwen3.6-35B-A3B-Q4_K_M routed-layer geometry: 256 experts, top_k=8,
        // 1,769,472 B/expert (432.0 MiB full, 324.0 MiB at 192 kept, 108.0 MiB gross freed,
        // 1,024 B slot_row_dev, 60.75 MiB double-buffered cold staging).
        let expert_bytes = 1_769_472u64;
        let full_layer_bytes = expert_bytes * 256;
        let cold_stage_vram = expert_bytes * 18 * 2; // 63,700,992 B (60.75 MiB)
        let compact_layer = LayerMigrationCandidate {
            layer: 0,
            n_experts: 256,
            top_k: 8,
            already_full: false,
            target_slots: 192,
            old_vram_bytes: full_layer_bytes,
            expert_bytes,
            slot_row_bytes: 256 * 4,
            active_readers: 0,
            vmm_in_place: None,
        };
        let base_in = PlanFeasibilityInput {
            free_vram_bytes: 410 << 20, // Slice 2B tight-VRAM window: < 448.75 MiB, >= 388.0 MiB
            protected_commitment_bytes: 0,
            additional_staging_vram_bytes: cold_stage_vram,
            additional_staging_host_pinned_bytes: 16 << 20,
            released_staging_vram_bytes: 0,
            is_eviction_plan: true,
            low_vram_shrink: false,
            require_positive_net_recovery: true,
            min_useful_net_recovery_bytes: 10_880,
        };

        // 1. Compacting layer 0 before allocating cold staging lowers fast_d2d entry from
        //    448.75 MiB to 388.0 MiB and still clears post-compaction staging + 64 MiB headroom
        //    with +47.25 MiB net recovery.
        let ok = assess_migration_plan_feasibility(&[compact_layer], base_in, |_| true)
            .expect("410 MiB free must fit fast_d2d + post-compaction cold staging");
        assert_eq!(ok.executable_layers, 1);
        assert!(ok.graph_invalidation_required);
        assert_eq!(
            ok.expected_net_vram_delta_bytes,
            (full_layer_bytes - (expert_bytes * 192 + 1024)) as i64 - cold_stage_vram as i64
        );
        assert_eq!(
            decide_layer_migration_mode(compact_layer, 410 << 20, false, |_| true),
            Ok(LayerMigrationMode::FastD2dCompact)
        );

        // 2. Below fast_d2d threshold (360 MiB < 324 MiB + 1 KiB + 64 MiB) with low_vram_shrink=false
        //    refuses cleanly BEFORE graph invalidation or staging allocation.
        let mut tight = base_in;
        tight.free_vram_bytes = 360 << 20;
        let err = assess_migration_plan_feasibility(&[compact_layer], tight, |_| true)
            .expect_err("360 MiB free must fail fast_d2d when low_vram_shrink=false");
        assert!(matches!(
            err,
            MigrationInfeasibility::LowVramShrinkDisabled { layer: 0, .. }
        ));
        assert_eq!(err.reason_str(), "low_vram_shrink_disabled");

        // 3. Unrelated protected ResourceLedger commitments deduct from usable VRAM and refuse
        //    compaction rather than borrowing VRAM promised to peer owners.
        let mut peer_protected = base_in;
        peer_protected.free_vram_bytes = 500 << 20;
        peer_protected.protected_commitment_bytes = 200 << 20;
        assert!(matches!(
            assess_migration_plan_feasibility(&[compact_layer], peer_protected, |_| true),
            Err(MigrationInfeasibility::LowVramShrinkDisabled { layer: 0, .. })
        ));

        // 4. Active pinned readers block migration before graph invalidation.
        let mut pinned_layer = compact_layer;
        pinned_layer.active_readers = 2;
        assert_eq!(
            assess_migration_plan_feasibility(&[pinned_layer], base_in, |_| true),
            Err(MigrationInfeasibility::ActiveReaders {
                layer: 0,
                readers: 2,
            })
        );

        // 5. Host pinned staging admission failure blocks before disruption.
        assert_eq!(
            assess_migration_plan_feasibility(&[compact_layer], base_in, |_| false),
            Err(MigrationInfeasibility::InsufficientHostRamForStaging {
                required_bytes: 16 << 20,
            })
        );

        // 6. Negative or sub-threshold net VRAM recovery (e.g. evicting 30 experts = 50.6 MiB
        //    when cold staging costs 60.75 MiB) is refused cleanly.
        let mut negative_net = compact_layer;
        negative_net.target_slots = 226;
        let neg_in = PlanFeasibilityInput {
            free_vram_bytes: 700 << 20,
            ..base_in
        };
        assert!(matches!(
            assess_migration_plan_feasibility(&[negative_net], neg_in, |_| true),
            Err(MigrationInfeasibility::InsufficientNetRecovery { .. })
        ));

        let mut high_min = base_in;
        high_min.min_useful_net_recovery_bytes = 64 << 20;
        assert!(matches!(
            assess_migration_plan_feasibility(&[compact_layer], high_min, |_| true),
            Err(MigrationInfeasibility::MigrationCostExceedsBenefit { .. })
        ));

        // 7. Explicitly armed low_vram_shrink succeeds iff host pre-staging is admitted and
        //    avail + old >= dest + 16 MiB.
        let mut armed_low = tight;
        armed_low.low_vram_shrink = true;
        assert_eq!(
            decide_layer_migration_mode(compact_layer, 360 << 20, true, |_| true),
            Ok(LayerMigrationMode::HostStagedLowVramShrink)
        );
        assert!(assess_migration_plan_feasibility(&[compact_layer], armed_low, |_| true).is_ok());
        assert!(matches!(
            decide_layer_migration_mode(compact_layer, 360 << 20, true, |_| false),
            Err(MigrationInfeasibility::InsufficientHostRamForMigration { layer: 0, .. })
        ));

        // 8. Full restore accounts for released cold staging VRAM and host-staged delta fallback.
        let restore_layer = LayerMigrationCandidate {
            layer: 0,
            n_experts: 256,
            top_k: 8,
            already_full: false,
            target_slots: 256,
            old_vram_bytes: expert_bytes * 192,
            expert_bytes,
            slot_row_bytes: 256 * 4,
            active_readers: 0,
            vmm_in_place: None,
        };
        let restore_in = PlanFeasibilityInput {
            free_vram_bytes: 150 << 20, // + 60.75 MiB released staging = 210.75 MiB >= 108 + 64 MiB
            protected_commitment_bytes: 0,
            additional_staging_vram_bytes: 0,
            additional_staging_host_pinned_bytes: 0,
            released_staging_vram_bytes: cold_stage_vram,
            is_eviction_plan: false,
            low_vram_shrink: false,
            require_positive_net_recovery: false,
            min_useful_net_recovery_bytes: 0,
        };
        assert!(assess_migration_plan_feasibility(&[restore_layer], restore_in, |_| true).is_ok());
        assert!(matches!(
            assess_migration_plan_feasibility(&[restore_layer], restore_in, |_| false),
            Err(MigrationInfeasibility::InsufficientHostRamForMigration { layer: 0, .. })
        ));
    }

    #[test]
    fn bounded_replan_revalidates_staging_caps_failures_and_cancellation() {
        // 4 layers, 32 experts/layer, 1 MiB/expert, granule = 4 experts.
        // Layers 0..2 use quant A (staging 4 MiB); layers 2..4 use quant B (extra staging 4 MiB).
        // Configured `staging_reserve_bytes = 1 MiB` intentionally underestimates actual staging
        // to exercise single-quant and mixed-quant bounded replans.
        let layers = 4usize;
        let n_experts = 32usize;
        let top_k = 4usize;
        let expert_bytes = 1u64 << 20;
        let slot_row_bytes = (n_experts as u64) * 4;
        let geom =
            MoeHeatGeometry::with_default_granule(layers, n_experts, top_k, expert_bytes, 10_880);
        let cfg = MoeEvictConfig {
            enabled: true,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            max_evict_pct: 50, // 16 experts = 16 MiB max per layer
            max_evicted_layers_pct: 100,
            staging_reserve_bytes: 1 << 20,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            ..MoeEvictConfig::default()
        };
        let ctrl = MoeEvictController::with_hardware_and_layer_bytes(
            geom,
            cfg,
            vec![expert_bytes; layers],
            HardwareClass::DiscreteCuda,
        )
        .expect("ctrl");
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        // Keep experts 0..16 hot on every layer, 16..32 cold.
        let mut dec = vec![0u32; layers * n_experts];
        for l in 0..layers {
            for e in 0..16 {
                dec[l * n_experts + e] = 100;
            }
        }
        heat.ingest_epoch_deltas(&dec, &vec![0u32; layers * n_experts]);

        let build_geom = |plan: &EvictPlan,
                          stage_a: u64,
                          stage_b: u64,
                          pinned_per_quant: u64|
         -> Result<PlanStagingGeometry, MigrationInfeasibility> {
            let mut by_layer = std::collections::BTreeMap::<usize, usize>::new();
            for m in &plan.to_evict {
                *by_layer.entry(m.layer).or_insert(0) += 1;
            }
            let mut has_a = false;
            let mut has_b = false;
            let mut candidates = Vec::new();
            for (&layer, &evicted) in &by_layer {
                if layer < 2 {
                    has_a = true;
                } else {
                    has_b = true;
                }
                candidates.push(LayerMigrationCandidate {
                    layer,
                    n_experts,
                    top_k,
                    already_full: true,
                    target_slots: n_experts - evicted,
                    old_vram_bytes: expert_bytes * n_experts as u64,
                    expert_bytes,
                    slot_row_bytes,
                    active_readers: 0,
                    vmm_in_place: None,
                });
            }
            let add_vram = (if has_a { stage_a } else { 0 }) + (if has_b { stage_b } else { 0 });
            let add_pinned = (usize::from(has_a) + usize::from(has_b)) as u64 * pinned_per_quant;
            Ok(PlanStagingGeometry {
                candidates,
                additional_staging_vram_bytes: add_vram,
                additional_staging_host_pinned_bytes: add_pinned,
                released_staging_vram_bytes: 0,
            })
        };

        let base_ctx = DemandFeasibilityContext {
            free_vram_bytes: 256 << 20,
            protected_commitment_bytes: 0,
            low_vram_shrink: false,
            require_positive_net_recovery: true,
            min_useful_net_recovery_bytes: 10_880,
        };

        // 1. Single-quant staging shortfall + exact 1x `slot_row_dev` accounting:
        //    deficit = 3 MiB, cfg staging = 1 MiB, real quant-A staging = 4 MiB.
        //    Pass 1 picks 4 MiB gross -> net = -128 B (< 3 MiB).
        //    Pass 2 replans to 8 MiB gross -> net = 8 MiB - 128 B - 4 MiB = 4 MiB - 128 B >= 3 MiB.
        let mut geom_calls = 0usize;
        let (plan1, disp1) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| {
                geom_calls += 1;
                build_geom(p, 4 << 20, 4 << 20, 2 << 20)
            },
            |_| true,
            || false,
        );
        let plan1 = plan1.expect("bounded replan satisfies 3 MiB admission");
        assert!(
            geom_calls >= 2,
            "must have replanned past net-negative Pass 1"
        );
        let ReclaimDisposition::Feasible(rep1) = disp1 else {
            panic!("expected Feasible, got {disp1:?}");
        };
        assert_eq!(
            rep1.expected_net_vram_delta_bytes as u64,
            plan1.gross_evict_bytes - slot_row_bytes - (4 << 20),
            "slot_row_dev must be deducted exactly once"
        );
        assert!(rep1.expected_net_vram_delta_bytes as u64 >= (3 << 20));

        // 2. Replanned expert selection opens quant B (layer 2), raising staging from 4 -> 8 MiB:
        //    deficit = 30 MiB (layers 0+1 cap at 32 MiB gross; Pass 1 picks 31..32 MiB on layers
        //    0..2 with 4 MiB staging -> net ~28 MiB < 30 MiB; Pass 2 opens layer 2 (quant B)
        //    raising staging to 8 MiB -> Pass 3 covers BOTH staging banks and reaches >= 30 MiB!).
        let mut mixed_calls = 0usize;
        let (plan2, disp2) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 30 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| {
                mixed_calls += 1;
                build_geom(p, 4 << 20, 4 << 20, 2 << 20)
            },
            |_| true,
            || false,
        );
        assert!(plan2.is_some(), "mixed-quant bounded replan must converge");
        assert!(
            mixed_calls >= 3,
            "must revalidate after quant-B staging increase"
        );
        let ReclaimDisposition::Feasible(rep2) = disp2 else {
            panic!("expected Feasible, got {disp2:?}");
        };
        assert_eq!(rep2.additional_staging_vram_bytes, 8 << 20);
        assert!(rep2.expected_net_vram_delta_bytes as u64 >= (30 << 20));

        // 3. Budget cap (`max_evict_pct` caps total gross at 64 MiB -> net <= 56 MiB) prevents
        //    satisfying a 60 MiB admission even though net recovery is positive (56 MiB > 0):
        //    MUST refuse cleanly before graph invalidation or migration.
        let (plan3, disp3) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 60 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| true,
            || false,
        );
        assert!(plan3.is_none());
        assert!(matches!(
            disp3,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::MigrationCostExceedsBenefit {
                    min_useful_bytes,
                    ..
                }
            ) if min_useful_bytes == (60 << 20)
        ));

        // 4. Staging allocation failure (VRAM insufficient for staging + headroom AFTER layer
        //    compaction, VRAM insufficient for layer compaction itself, AND host pinned RAM
        //    admission refusal) refuses cleanly before disruption.
        let stage_vram_short_ctx = DemandFeasibilityContext {
            free_vram_bytes: 100 << 20, // >= 24 MiB dest + 64 MiB headroom (88 MiB), so layer fits
            ..base_ctx
        };
        let (plan4_stage_vram, disp4_stage_vram) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            stage_vram_short_ctx,
            // Pass 1 opens layer 0 freeing 4 MiB (avail -> 104 MiB), but staging 48 MiB + 64 MiB
            // headroom = 112 MiB > 104 MiB -> InsufficientVramForStaging!
            |p| build_geom(p, 48 << 20, 48 << 20, 2 << 20),
            |_| true,
            || false,
        );
        assert!(plan4_stage_vram.is_none());
        assert!(matches!(
            disp4_stage_vram,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::InsufficientVramForStaging { .. }
            )
        ));

        let tight_layer_ctx = DemandFeasibilityContext {
            free_vram_bytes: 80 << 20, // < 28 MiB dest + 64 MiB headroom (92 MiB)
            ..base_ctx
        };
        let (plan4a, disp4a) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            tight_layer_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| true,
            || false,
        );
        assert!(plan4a.is_none());
        assert!(matches!(
            disp4a,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::LowVramShrinkDisabled { .. }
            )
        ));

        let (plan4b, disp4b) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| false, // host RAM rejects pinned staging
            || false,
        );
        assert!(plan4b.is_none());
        assert!(matches!(
            disp4b,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::InsufficientHostRamForStaging { required_bytes }
            ) if required_bytes == (2 << 20)
        ));

        // 5. Cancellation (pre-plan and mid-replan) and concurrent protected commitments refuse
        //    cleanly before graph invalidation or migration.
        let (plan5a, disp5a) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| true,
            || true,
        );
        assert!(plan5a.is_none());
        assert_eq!(
            disp5a,
            ReclaimDisposition::ResourceConstrained {
                reason: "cancelled"
            }
        );

        let mut cancel_after_pass1 = 0usize;
        let (plan5b, disp5b) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            base_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| true,
            || {
                cancel_after_pass1 += 1;
                cancel_after_pass1 > 1
            },
        );
        assert!(plan5b.is_none());
        assert_eq!(
            disp5b,
            ReclaimDisposition::ResourceConstrained {
                reason: "cancelled"
            }
        );

        let protected_ctx = DemandFeasibilityContext {
            free_vram_bytes: 256 << 20,
            protected_commitment_bytes: 200 << 20, // only 56 MiB unprotected -> infeasible
            ..base_ctx
        };
        let (plan5c, disp5c) = plan_and_assess_eviction_demand(
            &ctrl,
            &heat,
            MemoryPressureDemand {
                deficit_bytes: 3 << 20,
                ..Default::default()
            },
            protected_ctx,
            |p| build_geom(p, 4 << 20, 4 << 20, 2 << 20),
            |_| true,
            || false,
        );
        assert!(plan5c.is_none());
        assert!(matches!(
            disp5c,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::LowVramShrinkDisabled { .. }
            )
        ));
    }

    #[test]
    fn c4_vmm_in_place_feasibility_clears_p1_tight_headroom_cliff_and_enforces_granularity() {
        // Exact Qwen3.6-35B-A3B-Q4_K_M routed-layer geometry (`[576 KiB, 576 KiB, 576 KiB]` per
        // expert = 1,769,472 B, 256 experts = 432 MiB) under RTX 3090 2 MiB VMM granule.
        let slice = 589_824u64;
        let expert_bytes = slice * 3;
        let granule = 2u64 << 20;
        let full_mapped = 432u64 << 20;
        let cold_stage_vram = expert_bytes * 18 * 2; // 60.75 MiB
        let full_vmm = VmmInPlaceLayerGeometry {
            granule_bytes: granule,
            stack_slice_bytes: [slice, slice, slice],
            current_slots: 256,
            current_mapped_bank_bytes: full_mapped,
        };
        assert_eq!(full_vmm.bank_mapped_bytes_for_slots(256), Some(full_mapped));
        // 232 experts -> 130.5 MiB/stack -> rounds to 132 MiB/stack = 396 MiB total (4.5 MiB stranded).
        assert_eq!(
            full_vmm.bank_mapped_bytes_for_slots(232),
            Some(396u64 << 20)
        );
        assert_eq!(
            full_vmm.stranded_bytes_for_slots(232),
            Some((396u64 << 20) - expert_bytes * 232)
        );
        // 255 experts -> 143.4375 MiB/stack -> STILL 144 MiB/stack = 432 MiB (0 granules freed!).
        assert_eq!(full_vmm.bank_mapped_bytes_for_slots(255), Some(full_mapped));

        // 1. P1 tight-VRAM refusal baseline: 120 MiB free (well below conventional ~455.5 MiB
        //    FastD2dCompact cliff). Conventional refuses with LowVramShrinkDisabled; VMM in-place
        //    succeeds across 3 layers (256 -> 232), freeing 3 * 36 MiB - 3 KiB - 60.75 MiB =
        //    +47.25 MiB net physical VRAM with zero replacement bank and zero host staging RAM.
        let make_cand =
            |layer: usize, target_slots: usize, vmm: Option<VmmInPlaceLayerGeometry>| {
                LayerMigrationCandidate {
                    layer,
                    n_experts: 256,
                    top_k: 8,
                    already_full: true,
                    target_slots,
                    old_vram_bytes: full_mapped,
                    expert_bytes,
                    slot_row_bytes: 256 * 4,
                    active_readers: 0,
                    vmm_in_place: vmm,
                }
            };
        let tight_in = PlanFeasibilityInput {
            free_vram_bytes: 120 << 20,
            protected_commitment_bytes: 0,
            additional_staging_vram_bytes: cold_stage_vram,
            additional_staging_host_pinned_bytes: 16 << 20,
            released_staging_vram_bytes: 0,
            is_eviction_plan: true,
            low_vram_shrink: false,
            require_positive_net_recovery: true,
            min_useful_net_recovery_bytes: 10_880,
        };

        let conv_cands = [
            make_cand(0, 232, None),
            make_cand(1, 232, None),
            make_cand(2, 232, None),
        ];
        assert!(matches!(
            assess_migration_plan_feasibility(&conv_cands, tight_in, |_| true),
            Err(MigrationInfeasibility::LowVramShrinkDisabled { layer: 0, .. })
        ));

        let vmm_cands = [
            make_cand(0, 232, Some(full_vmm)),
            make_cand(1, 232, Some(full_vmm)),
            make_cand(2, 232, Some(full_vmm)),
        ];
        assert_eq!(
            decide_layer_migration_mode(vmm_cands[0], 120 << 20, false, |_| false),
            Ok(LayerMigrationMode::VmmInPlaceCompact)
        );
        let rep = assess_migration_plan_feasibility(&vmm_cands, tight_in, |_| true)
            .expect("VMM in-place must clear 120 MiB tight-VRAM window");
        assert_eq!(rep.executable_layers, 3);
        assert_eq!(
            rep.expected_net_vram_delta_bytes,
            (3 * (36u64 << 20) - 3 * 1024) as i64 - cold_stage_vram as i64
        );
        // Moved bytes reflects delta (~24 experts/layer) instead of 3 * 396 MiB full copies.
        assert_eq!(rep.estimated_migration_bytes, 3 * 24 * expert_bytes);

        // 2. Single-layer 256 -> 232 frees only 36 MiB gross < 60.75 MiB cold staging: VMM
        //    still refuses cleanly BEFORE graph invalidation (net-negative recovery).
        assert!(matches!(
            assess_migration_plan_feasibility(&[vmm_cands[0]], tight_in, |_| true),
            Err(MigrationInfeasibility::InsufficientNetRecovery { .. })
        ));

        // 3. Evicting 1 expert (256 -> 255) crosses ZERO 2 MiB VMM granules -> refused cleanly
        //    before graph invalidation rather than causing zero-gain disruption.
        let one_evict = make_cand(0, 255, Some(full_vmm));
        assert!(matches!(
            decide_layer_migration_mode(one_evict, 512 << 20, false, |_| true),
            Err(MigrationInfeasibility::InsufficientNetRecovery {
                gross_freed_bytes: 0,
                ..
            })
        ));

        // 4. Protected commitments still block VMM shrink if post-compaction staging cannot fit.
        let mut protected_tight = tight_in;
        protected_tight.protected_commitment_bytes = 110 << 20; // only 10 MiB unprotected
        // 10 + 108 = 118 MiB < 60.75 + 64 = 124.75 MiB staging_req -> refused cleanly!
        assert!(matches!(
            assess_migration_plan_feasibility(&vmm_cands, protected_tight, |_| true),
            Err(MigrationInfeasibility::InsufficientVramForStaging { .. })
        ));

        // 5. VMM in-place full restoration (232 -> 256) needs ONLY 36 MiB delta + 64 MiB
        //    headroom = 100 MiB and ZERO host staging RAM (`host_admit = false` still succeeds!).
        let compacted_vmm = VmmInPlaceLayerGeometry {
            granule_bytes: granule,
            stack_slice_bytes: [slice, slice, slice],
            current_slots: 232,
            current_mapped_bank_bytes: 396u64 << 20,
        };
        let restore_cand = LayerMigrationCandidate {
            layer: 0,
            n_experts: 256,
            top_k: 8,
            already_full: false,
            target_slots: 256,
            old_vram_bytes: (396u64 << 20) + 1024,
            expert_bytes,
            slot_row_bytes: 1024,
            active_readers: 0,
            vmm_in_place: Some(compacted_vmm),
        };
        assert_eq!(
            decide_layer_migration_mode(restore_cand, 100 << 20, false, |_| false),
            Ok(LayerMigrationMode::VmmInPlaceFull)
        );
        assert!(matches!(
            decide_layer_migration_mode(restore_cand, 99 << 20, false, |_| true),
            Err(MigrationInfeasibility::InsufficientVramForRestore { layer: 0, .. })
        ));

        // 6. Partial growth inside stranded tail (232 -> 234 experts, 131.625 MiB <= 132 MiB
        //    already mapped) requires ZERO new physical VRAM granules!
        let stranded_grow = LayerMigrationCandidate {
            target_slots: 234,
            ..restore_cand
        };
        assert_eq!(
            decide_layer_migration_mode(stranded_grow, 0, false, |_| false),
            Ok(LayerMigrationMode::VmmInPlaceCompact)
        );

        // 7. Partial growth crossing a granule boundary (232 -> 240, 135 MiB -> 136 MiB/stack =
        //    +12 MiB delta) requires 12 MiB + 64 MiB = 76 MiB.
        let cross_grow = LayerMigrationCandidate {
            target_slots: 240,
            ..restore_cand
        };
        assert_eq!(
            decide_layer_migration_mode(cross_grow, 76 << 20, false, |_| false),
            Ok(LayerMigrationMode::VmmInPlaceCompact)
        );
        assert!(matches!(
            decide_layer_migration_mode(cross_grow, 75 << 20, false, |_| true),
            Err(MigrationInfeasibility::InsufficientVramForGrowth { layer: 0, .. })
        ));

        // 8. Fail-closed invalid VMM geometry (B1): granule_bytes == 0, overflowing stack_slice
        //    rounding, zero/mismatched stack_slice_bytes, and current_slots > n_experts MUST fail
        //    closed with InvalidVmmGeometry rather than falling through to FastD2d* / HostStaged*.
        let zero_granule = make_cand(
            0,
            232,
            Some(VmmInPlaceLayerGeometry {
                granule_bytes: 0,
                ..full_vmm
            }),
        );
        assert!(matches!(
            decide_layer_migration_mode(zero_granule, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));
        assert!(matches!(
            decide_layer_migration_mode(zero_granule, 120 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));

        let overflow_granule = make_cand(
            0,
            232,
            Some(VmmInPlaceLayerGeometry {
                granule_bytes: 1u64 << 63,
                ..full_vmm
            }),
        );
        assert!(matches!(
            decide_layer_migration_mode(overflow_granule, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));

        let zero_slices = make_cand(
            0,
            255,
            Some(VmmInPlaceLayerGeometry {
                stack_slice_bytes: [0, 0, 0],
                ..full_vmm
            }),
        );
        assert!(matches!(
            decide_layer_migration_mode(zero_slices, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));

        let mismatched_slices = make_cand(
            0,
            232,
            Some(VmmInPlaceLayerGeometry {
                stack_slice_bytes: [slice, slice, 0],
                ..full_vmm
            }),
        );
        assert!(matches!(
            decide_layer_migration_mode(mismatched_slices, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));

        let oob_current = make_cand(
            0,
            232,
            Some(VmmInPlaceLayerGeometry {
                current_slots: 257,
                ..full_vmm
            }),
        );
        assert!(matches!(
            decide_layer_migration_mode(oob_current, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::InvalidVmmGeometry { layer: 0, .. })
        ));

        // 9. Upper-bound target_slots > n_experts (B2) fails closed rather than allocating past
        //    the fixed [0..n_experts) VMM VA reservation.
        let oob_target = make_cand(0, 257, Some(full_vmm));
        assert!(matches!(
            decide_layer_migration_mode(oob_target, 500 << 20, false, |_| true),
            Err(MigrationInfeasibility::TargetSlotsExceedExperts {
                layer: 0,
                kept: 257,
                n_experts: 256,
            })
        ));

        // 10. 0-evicted non-identity full permutation (B2): current_slots == n_experts with
        //     already_full == false requires 1 external expert scratch buffer in VmmInPlaceFull.
        let full_perm_restore = LayerMigrationCandidate {
            already_full: false,
            target_slots: 256,
            ..make_cand(0, 256, Some(full_vmm))
        };
        let perm_req = expert_bytes + D2D_COMPACT_HEADROOM_BYTES;
        assert!(matches!(
            decide_layer_migration_mode(full_perm_restore, perm_req - 1, false, |_| true),
            Err(MigrationInfeasibility::InsufficientVramForRestore { layer: 0, .. })
        ));
        assert_eq!(
            decide_layer_migration_mode(full_perm_restore, perm_req, false, |_| false),
            Ok(LayerMigrationMode::VmmInPlaceFull)
        );

        // 11. Shrink metadata refusal uses dedicated InsufficientVramForShrinkMetadata (NB1).
        assert!(matches!(
            decide_layer_migration_mode(vmm_cands[0], 512, false, |_| true),
            Err(MigrationInfeasibility::InsufficientVramForShrinkMetadata {
                layer: 0,
                required_bytes: 1024,
                ..
            })
        ));

        // 12. Already-compacted VMM re-shrink (already_full: false, NB2/NB5): zero extra
        //     slot_row_bytes charged, 0-granule re-shrink refused (234 -> 232 stays in 132 MiB/
        //     stack), granule-crossing re-shrink approved even if caller's old_vram_bytes omitted
        //     slot_row_bytes.
        let reshrink_same_granule = LayerMigrationCandidate {
            target_slots: 232, // 234 * 576 KiB = 131.625 MiB -> 232 * 576 KiB = 130.5 MiB (still 132 MiB/stack)
            vmm_in_place: Some(VmmInPlaceLayerGeometry {
                current_slots: 234,
                ..compacted_vmm
            }),
            ..restore_cand
        };
        assert!(matches!(
            decide_layer_migration_mode(reshrink_same_granule, 0, false, |_| true),
            Err(MigrationInfeasibility::InsufficientNetRecovery {
                gross_freed_bytes: 0,
                staging_bytes: 0,
                net_recovery_bytes: 0,
            })
        ));
        let reshrink_cross = LayerMigrationCandidate {
            target_slots: 224, // 224 * 576 KiB = 126 MiB/stack -> frees 6 MiB/stack = 18 MiB!
            old_vram_bytes: 396u64 << 20, // intentionally omits slot_row_bytes to verify NB2
            ..restore_cand
        };
        let reshrink_in = PlanFeasibilityInput {
            free_vram_bytes: 0,
            protected_commitment_bytes: 0,
            additional_staging_vram_bytes: 0,
            additional_staging_host_pinned_bytes: 0,
            released_staging_vram_bytes: 0,
            is_eviction_plan: true,
            low_vram_shrink: false,
            require_positive_net_recovery: true,
            min_useful_net_recovery_bytes: 1,
        };
        let reshrink_rep =
            assess_migration_plan_feasibility(&[reshrink_cross], reshrink_in, |_| false)
                .expect("already-compacted VMM re-shrink crossing granule must succeed");
        assert_eq!(
            reshrink_rep.expected_net_vram_delta_bytes,
            (18u64 << 20) as i64
        );

        // 13. Non-2 MiB runtime granularities (64 KiB, 4 MiB, 16 MiB), 2-stack Situ MoE (Raon-1
        //     `[w13, w2, 0]`), and asymmetric 3-stack `[Q4_K, Q4_K, Q6_K]` (NB5).
        for granule_alt in [64u64 << 10, 4u64 << 20, 16u64 << 20] {
            let two_stack = VmmInPlaceLayerGeometry {
                granule_bytes: granule_alt,
                stack_slice_bytes: [1_048_576, 524_288, 0],
                current_slots: 64,
                current_mapped_bank_bytes: 0,
            };
            let full_two = two_stack.bank_mapped_bytes_for_slots(64).unwrap();
            let two_stack = VmmInPlaceLayerGeometry {
                current_mapped_bank_bytes: full_two,
                ..two_stack
            };
            let cand_two = LayerMigrationCandidate {
                layer: 0,
                n_experts: 64,
                top_k: 4,
                already_full: true,
                target_slots: 32,
                old_vram_bytes: full_two,
                expert_bytes: 1_048_576 + 524_288,
                slot_row_bytes: 256,
                active_readers: 0,
                vmm_in_place: Some(two_stack),
            };
            assert_eq!(
                decide_layer_migration_mode(cand_two, 4096, false, |_| false),
                Ok(LayerMigrationMode::VmmInPlaceCompact)
            );

            let asym_three = VmmInPlaceLayerGeometry {
                granule_bytes: granule_alt,
                stack_slice_bytes: [589_824, 589_824, 860_160],
                current_slots: 128,
                current_mapped_bank_bytes: 0,
            };
            let full_asym = asym_three.bank_mapped_bytes_for_slots(128).unwrap();
            let asym_three = VmmInPlaceLayerGeometry {
                current_mapped_bank_bytes: full_asym,
                ..asym_three
            };
            let cand_asym = LayerMigrationCandidate {
                layer: 1,
                n_experts: 128,
                top_k: 8,
                already_full: true,
                target_slots: 64,
                old_vram_bytes: full_asym,
                expert_bytes: 589_824 + 589_824 + 860_160,
                slot_row_bytes: 512,
                active_readers: 0,
                vmm_in_place: Some(asym_three),
            };
            assert_eq!(
                decide_layer_migration_mode(cand_asym, 4096, false, |_| false),
                Ok(LayerMigrationMode::VmmInPlaceCompact)
            );
        }

        // 14. Bounded replan (`plan_and_assess_eviction_demand`) with VMM candidates clears a
        //     tight-VRAM cliff and honors cancellation cleanly before disruption (NB5).
        let layers_rp = 4usize;
        let geom_rp =
            MoeHeatGeometry::with_default_granule(layers_rp, 256, 8, expert_bytes, 10_880);
        let cfg_rp = MoeEvictConfig {
            enabled: true,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            max_evict_pct: 50,
            max_evicted_layers_pct: 100,
            staging_reserve_bytes: 0,
            decode_reload_budget_us_per_token: 10_000.0,
            prefill_pcie_budget_bytes_per_k_tokens: 64 << 30,
            ..MoeEvictConfig::default()
        };
        let ctrl_rp = MoeEvictController::with_hardware_and_layer_bytes(
            geom_rp,
            cfg_rp,
            vec![expert_bytes; layers_rp],
            HardwareClass::DiscreteCuda,
        )
        .expect("ctrl");
        let mut heat_rp = MoeHeatEpochTracker::new(
            geom_rp,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: 0,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        let mut dec_rp = vec![0u32; layers_rp * 256];
        for l in 0..layers_rp {
            for e in 0..160 {
                dec_rp[l * 256 + e] = 100;
            }
        }
        heat_rp.ingest_epoch_deltas(&dec_rp, &vec![0u32; layers_rp * 256]);
        let demand_rp = MemoryPressureDemand {
            deficit_bytes: 32 << 20,
            ..Default::default()
        };
        let fctx_rp = DemandFeasibilityContext {
            free_vram_bytes: 120 << 20,
            protected_commitment_bytes: 0,
            low_vram_shrink: false,
            require_positive_net_recovery: true,
            min_useful_net_recovery_bytes: 10_880,
        };
        let build_vmm_geom =
            |plan: &EvictPlan| -> Result<PlanStagingGeometry, MigrationInfeasibility> {
                let mut by_layer = std::collections::BTreeMap::<usize, usize>::new();
                for m in &plan.to_evict {
                    *by_layer.entry(m.layer).or_insert(0) += 1;
                }
                let candidates = by_layer
                    .into_iter()
                    .map(|(layer, evicted)| make_cand(layer, 256 - evicted, Some(full_vmm)))
                    .collect();
                Ok(PlanStagingGeometry {
                    candidates,
                    additional_staging_vram_bytes: cold_stage_vram,
                    additional_staging_host_pinned_bytes: 16 << 20,
                    released_staging_vram_bytes: 0,
                })
            };
        let (plan_ok, disp_ok) = plan_and_assess_eviction_demand(
            &ctrl_rp,
            &heat_rp,
            demand_rp,
            fctx_rp,
            build_vmm_geom,
            |_| true,
            || false,
        );
        assert!(plan_ok.is_some());
        assert!(disp_ok.is_feasible());

        let (plan_cancel, disp_cancel) = plan_and_assess_eviction_demand(
            &ctrl_rp,
            &heat_rp,
            demand_rp,
            fctx_rp,
            build_vmm_geom,
            |_| true,
            || true,
        );
        assert!(plan_cancel.is_none());
        assert_eq!(disp_cancel.reason_str(), "cancelled");
    }

    #[test]
    fn moe_evict_controller_bridges_heterogeneous_bank_geometry_across_mixed_precisions() {
        // Mixed-precision 4-layer routed-MoE model (Q4_K, Q6_K, Q8_0, BF16) with 64 experts, top-8.
        let layer_bytes = vec![4_423_680u64, 6_451_200, 8_355_840, 15_728_640];
        let geom = MoeHeatGeometry::with_default_granule(4, 64, 8, 8_739_840, 1024);
        let cfg = MoeEvictConfig {
            enabled: true,
            ..Default::default()
        };
        let mut ctrl =
            MoeEvictController::with_layer_bytes(geom, cfg, layer_bytes.clone()).unwrap();

        // Initially full residency: bank_geometry reports [64, 64, 64, 64].
        let full = ctrl.bank_geometry().unwrap();
        assert_eq!(full.layer_slots, vec![64, 64, 64, 64]);
        assert_eq!(full.layer_record_bytes, layer_bytes);

        // Apply heterogeneous target [48, 32, 24, 16] with deterministic per-expert heat scores.
        let target =
            HeterogeneousBankGeometry::new(64, 8, vec![48, 32, 24, 16], layer_bytes.clone())
                .unwrap();
        let scores: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..64).map(|e| (64 - e) as f64).collect())
            .collect();
        let plan = ctrl
            .plan_heterogeneous_target(&target, Some(&scores), 1)
            .unwrap();
        assert_eq!(
            plan.to_evict.len(),
            (64 - 48) + (64 - 32) + (64 - 24) + (64 - 16)
        );
        assert!(plan.to_restore.is_empty());
        ctrl.commit_plan(&plan);

        let after = ctrl.bank_geometry().unwrap();
        assert_eq!(after, target);
        assert_eq!(
            after.total_device_bytes().unwrap(),
            target.total_device_bytes().unwrap()
        );

        // Bidirectional rebalance: grow layer 3 (16 -> 28) while shrinking layer 0 (48 -> 36).
        let target2 =
            HeterogeneousBankGeometry::new(64, 8, vec![36, 32, 24, 28], layer_bytes.clone())
                .unwrap();
        let plan2 = ctrl
            .plan_heterogeneous_target(&target2, Some(&scores), 2)
            .unwrap();
        assert_eq!(plan2.to_evict.len(), 12);
        assert_eq!(plan2.to_restore.len(), 12);
        ctrl.commit_plan(&plan2);
        assert_eq!(ctrl.bank_geometry().unwrap(), target2);

        // Mismatched layer record bytes must be refused fail-closed.
        let bad_target =
            HeterogeneousBankGeometry::new(64, 8, vec![36, 32, 24, 28], vec![4_423_680u64; 4])
                .unwrap();
        assert!(
            ctrl.plan_heterogeneous_target(&bad_target, None, 3)
                .is_err()
        );
    }

    #[test]
    fn plan_initial_compacted_slots_and_seed_cover_mixed_quant_geometry() {
        // 48-layer mixed-quant geometry matching UD-IQ3_XXS routed expert footprints:
        // 23*(2*524800+921600) + 3*(2*524800+460800) + 21*(2*627200+921600) + 1*(2*870400+921600)
        // = 98,227,200 B/slot (50,292,326,400 B full for 512 experts/layer).
        let mut layer_bytes = Vec::with_capacity(48);
        layer_bytes.extend(std::iter::repeat_n(1_971_200u64, 23));
        layer_bytes.extend(std::iter::repeat_n(1_510_400u64, 3));
        layer_bytes.extend(std::iter::repeat_n(2_176_000u64, 21));
        layer_bytes.push(2_662_400u64);
        assert_eq!(layer_bytes.iter().sum::<u64>(), 98_227_200u64);

        let full = plan_initial_compacted_slots(&layer_bytes, 512, 10, 11, 64 * (1 << 30))
            .expect("full fit");
        assert_eq!(full, vec![512; 48]);

        let budget_64 = 98_227_200u64 * 64;
        let slots_64 = plan_initial_compacted_slots(&layer_bytes, 512, 10, 11, budget_64)
            .expect("64-slot fit");
        assert_eq!(slots_64, vec![64; 48]);

        let budget_128 = 98_227_200u64 * 128 + 1234;
        let slots_128 = plan_initial_compacted_slots(&layer_bytes, 512, 10, 11, budget_128)
            .expect("128-slot fit");
        assert_eq!(slots_128, vec![128; 48]);

        assert!(matches!(
            plan_initial_compacted_slots(&layer_bytes, 512, 10, 10, 98_227_200u64 * 10),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_initial_compacted_slots(&layer_bytes, 512, 10, 11, 98_227_200u64 * 10),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(matches!(
            plan_initial_compacted_slots(&[], 512, 10, 11, 1 << 30),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_initial_compacted_slots(&layer_bytes, 512, 10, 0, 1 << 30),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_initial_compacted_slots(&layer_bytes, 512, 10, 513, 1 << 30),
            Err(EngError::BadRequest(_))
        ));
        let mut zero_layer = layer_bytes.clone();
        zero_layer[0] = 0;
        assert!(matches!(
            plan_initial_compacted_slots(&zero_layer, 512, 10, 11, 1 << 30),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_initial_compacted_slots(&[u64::MAX, 1], 512, 10, 11, u64::MAX),
            Err(EngError::MemoryPlan(_))
        ));

        let geom = MoeHeatGeometry::with_default_granule(48, 512, 10, 2_046_400, 10_000);
        let mut disabled = MoeEvictController::with_layer_bytes(
            geom,
            MoeEvictConfig::default(),
            layer_bytes.clone(),
        )
        .expect("disabled ctrl");
        assert!(matches!(
            disabled.seed_initial_compacted(&slots_64),
            Err(EngError::BadRequest(_))
        ));
        let mut ctrl =
            MoeEvictController::with_layer_bytes(geom, enabled_cfg(), layer_bytes.clone())
                .expect("ctrl");
        assert!(ctrl.seed_initial_compacted(&slots_64[..47]).is_err());
        let mut bad = slots_64.clone();
        bad[0] = 10;
        assert!(ctrl.seed_initial_compacted(&bad).is_err());

        ctrl.seed_initial_compacted(&slots_64).expect("seed 64");
        assert!(ctrl.has_evicted());
        assert_eq!(ctrl.report().evicted_experts, 48 * (512 - 64));
        assert_eq!(ctrl.report().evictions_committed_total, 0);
        assert_eq!(
            ctrl.report().gross_evicted_bytes,
            98_227_200u64 * (512 - 64)
        );
        assert_eq!(ctrl.potential_reclaimable_bytes(), 0);
        assert_eq!(ctrl.layer_resident_count(0), 64);
        assert!(ctrl.layer_keep_mask(0)[..64].iter().all(|&k| k));
        assert!(ctrl.layer_keep_mask(0)[64..].iter().all(|&k| !k));
        let geom_after = ctrl.bank_geometry().expect("geom");
        assert_eq!(geom_after.is_uniform(), Some(64));
        assert_eq!(geom_after.slots_for_layer(0), Some(64));
        assert_eq!(geom_after.slots_for_layer(47), Some(64));
        assert!(ctrl.seed_initial_compacted(&slots_64).is_err());
    }
}
