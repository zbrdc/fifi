//! Shared calibrated resource-cost estimator, standardized economic contract, and shadow-mode
//! audit counters for memory movement and placement decisions.
//!
//! Unifies hardware-, direction-, payload-size-, and contention-scoped calibration across:
//! - E1/E2 adaptive expert replacement and asynchronous cold staging (`moe_evict`),
//! - F3/F3d KV restoration breakeven gating (`kv_disk::cost` / storage profiles),
//! - Arm J phase-dependent residency transitions (`phase_residency`),
//! - Progressive KV / E3 memory redistribution and `ResourceCostEstimator`/`MemoryHeadroomInput`
//!   admission checks.
//!
//! Consumers keep their own specialized decision policies while reading one consistent economic
//! contract ([`OperationCostEstimate`]). Before activating unified cost-based decisions, they audit
//! predicted-vs-actual latency and counterfactual policy agreement in shadow mode
//! (`FIFI_COST_MODEL_SHADOW=1`, default OFF).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Instant;

use crate::EngError;
use crate::family::kv_disk::cost::{BULK_PREFILL_ROWS, RestoreCostModel};
use crate::family::mem::phase_residency::PhaseThroughput;

/// Opt-in shadow-mode audit switch shared with F3d (`FIFI_COST_MODEL_SHADOW=1`, default OFF).
pub(crate) const COST_MODEL_SHADOW_VAR: &str = "FIFI_COST_MODEL_SHADOW";

const MAX_WINDOW_SAMPLES: usize = 32;
const EWMA_ALPHA: f64 = 0.25;
const OVERLAP_EWMA_ALPHA: f64 = 0.20;
const MIN_RATE_BPS: f64 = 1.0e6; // 1 MB/s floor to prevent divide-by-zero blowups.
const MAX_RATE_BPS: f64 = 1.0e12; // 1 TB/s ceiling.
/// Nominal warm weight-upload rate of an integrated CUDA device (`bytes/sec`). On the AGX Xavier,
/// pinned-DMA promotion of whole layers ran at 474614000 bytes/sec (11275075584 bytes in 23756.3
/// ms). Thus this prior puts the first estimate 5.1 % below that measurement. The discrete prior is
/// 32 times faster (wa batch 8, lane 435cf0c8df/decode-slowdown-65).
const INTEGRATED_CUDA_WARM_BPS: f64 = 0.5e9;
const PRIOR_CONFIDENCE_SCORE: f64 = 0.25;
const PRIOR_RELATIVE_CI_WIDTH: f64 = 0.50;
const FULL_CONFIDENCE_SAMPLES: f64 = 16.0;
const STALE_DECAY_HALF_LIFE_SECS: f64 = 300.0;
const STALE_FRESHNESS_FLOOR: f64 = 0.35;
const Z_SCORE_95: f64 = 1.96;

const SMALL_PAYLOAD_MAX_BYTES: u64 = 4 << 20;
const MEDIUM_PAYLOAD_MAX_BYTES: u64 = 64 << 20;

/// Returns `Some(x.max(0.0))` only for a finite value (where `x.is_finite()` is true). Fails closed
/// (`None`) on `NaN`/`inf` so IEEE `NaN.max(0.0) == 0.0` never silently masks corrupted inputs.
#[inline]
fn finite_non_neg(x: f64) -> Option<f64> {
    x.is_finite().then_some(if x > 0.0 { x } else { 0.0 })
}

/// Parses `FIFI_COST_MODEL_SHADOW` fail-closed (default OFF for unset variable).
pub(crate) fn cost_model_shadow_enabled_from_env() -> Result<bool, EngError> {
    match std::env::var(COST_MODEL_SHADOW_VAR) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(format!(
            "{COST_MODEL_SHADOW_VAR} must be valid UTF-8 (0/1/true/false/on/off/yes/no)"
        ))),
        Ok(raw) => parse_bool_flag(COST_MODEL_SHADOW_VAR, &raw),
    }
}

pub(crate) fn parse_bool_flag(var: &str, raw: &str) -> Result<bool, EngError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Ok(false),
        "1" | "true" | "on" | "yes" => Ok(true),
        other => Err(EngError::BadRequest(format!(
            "{var}='{other}' is invalid; expected 0/1/true/false/on/off/yes/no"
        ))),
    }
}

/// Hardware execution domain for scoping transfer and compute calibrations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum HardwareClass {
    /// Discrete GPU connected over PCIe (e.g., CUDA RTX 3090 / 4050).
    #[default]
    DiscreteCuda,
    /// Unified-memory Apple Silicon Metal / MLX host.
    UnifiedMlx,
    /// CUDA device that shares its physical memory with the host (`cudaDevAttrIntegrated`, a
    /// Jetson): a weight upload is a copy from host memory, not a PCIe transfer.
    IntegratedCuda,
    /// Host CPU memory / local execution path.
    CpuHost,
    /// Custom or heterogeneous accelerator identifier.
    Custom(u16),
}

impl HardwareClass {
    /// The class of a CUDA device from its integrated flag.
    pub(crate) const fn cuda(integrated: bool) -> Self {
        if integrated {
            Self::IntegratedCuda
        } else {
            Self::DiscreteCuda
        }
    }

    /// Converts the authoritative hardware capability topology contract to a CUDA
    /// [`HardwareClass`], failing closed to [`Self::IntegratedCuda`] on unknown topology.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(dead_code)
    )]
    pub(crate) const fn from_cuda_topology(
        topology: crate::family::hardware_capability::MemoryTopologyClass,
    ) -> Self {
        use crate::family::hardware_capability::MemoryTopologyClass;
        match topology {
            MemoryTopologyClass::Discrete => Self::DiscreteCuda,
            MemoryTopologyClass::Unified | MemoryTopologyClass::Unknown => Self::IntegratedCuda,
            MemoryTopologyClass::CpuOnly => Self::CpuHost,
        }
    }
}

/// The warm weight-upload prior (`GiB/s`) before any measurement. Uses the negotiated link's rate
/// for a link found by the sysfs read, else 6.0 for a discrete device, else the class nominal.
pub(crate) fn warm_upload_prior_gib_s(link: Option<PcieLinkState>, hardware: HardwareClass) -> f64 {
    let gib = (1u64 << 30) as f64;
    link.map(|link| link.estimated_effective_gb_s() * 1e9 / gib)
        .unwrap_or(match hardware {
            HardwareClass::IntegratedCuda => INTEGRATED_CUDA_WARM_BPS / gib,
            _ => 6.0,
        })
}

/// Directed transfer channel so asymmetric paths (H2D vs D2H, NVMe read vs write) stay distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TransferChannel {
    HostToDevicePcie,
    DeviceToHostPcie,
    NvmeRead,
    NvmeWrite,
    PeerLink,
    UnifiedCopy,
}

impl TransferChannel {
    /// Nominal uncalibrated prior throughput (bytes/sec) for `hardware` before live samples arrive.
    pub(crate) const fn nominal_bps(self, hardware: HardwareClass) -> f64 {
        match (hardware, self) {
            (HardwareClass::DiscreteCuda, Self::HostToDevicePcie) => 16.0e9,
            (HardwareClass::DiscreteCuda, Self::DeviceToHostPcie) => 14.0e9,
            (HardwareClass::DiscreteCuda, Self::PeerLink) => 12.5e9,
            (HardwareClass::UnifiedMlx, Self::HostToDevicePcie)
            | (HardwareClass::UnifiedMlx, Self::DeviceToHostPcie)
            | (HardwareClass::UnifiedMlx, Self::UnifiedCopy) => 100.0e9,
            (HardwareClass::IntegratedCuda, Self::HostToDevicePcie)
            | (HardwareClass::IntegratedCuda, Self::DeviceToHostPcie) => INTEGRATED_CUDA_WARM_BPS,
            (_, Self::NvmeRead) => 2.5e9,
            (_, Self::NvmeWrite) => 1.5e9,
            (_, Self::HostToDevicePcie) | (_, Self::DeviceToHostPcie) => 12.0e9,
            (_, Self::PeerLink) => 10.0e9,
            (_, Self::UnifiedCopy) => 30.0e9,
        }
    }

    /// Fixed launch/setup overhead (milliseconds) applied ONLY to uncalibrated nominal priors
    /// (calibrated per-bucket effective throughput already includes launch/setup time).
    pub(crate) const fn prior_base_overhead_ms(self) -> f64 {
        match self {
            Self::HostToDevicePcie | Self::DeviceToHostPcie | Self::PeerLink => 0.05,
            Self::UnifiedCopy => 0.02,
            Self::NvmeRead | Self::NvmeWrite => 1.5,
        }
    }
}

/// Payload size bucket matching F3d's size-dependent throughput stratification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PayloadBucket {
    /// Small transfers (`< 4 MiB`, e.g., single expert slice or small KV page).
    Small,
    /// Medium transfers (`4 MiB .. 64 MiB`, e.g., cold expert batch or prefix chunk).
    Medium,
    /// Large transfers (`>= 64 MiB`, e.g., multi-layer migration or large snapshot).
    Large,
}

impl PayloadBucket {
    pub(crate) const fn of_bytes(bytes: u64) -> Self {
        if bytes < SMALL_PAYLOAD_MAX_BYTES {
            Self::Small
        } else if bytes < MEDIUM_PAYLOAD_MAX_BYTES {
            Self::Medium
        } else {
            Self::Large
        }
    }

    /// Fallback search order prioritizing the closest neighboring size bucket.
    const fn adjacent_fallbacks(self) -> [Self; 2] {
        match self {
            Self::Small => [Self::Medium, Self::Large],
            Self::Medium => [Self::Small, Self::Large],
            Self::Large => [Self::Medium, Self::Small],
        }
    }
}

/// Observed contention state on the storage or interconnect path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ContentionState {
    #[default]
    Idle,
    Moderate,
    Contended,
    Degraded,
}

impl ContentionState {
    /// Expected latency multiplier for falling back from an idle calibration to this state.
    pub(crate) const fn expected_latency_multiplier(self) -> f64 {
        match self {
            Self::Idle => 1.0,
            Self::Moderate => 1.25,
            Self::Contended => 1.75,
            Self::Degraded => 3.0,
        }
    }

    /// Extra conservative tail multiplier under contention or degradation.
    pub(crate) const fn conservative_multiplier(self) -> f64 {
        match self {
            Self::Idle => 1.15,
            Self::Moderate => 1.40,
            Self::Contended => 2.0,
            Self::Degraded => 3.5,
        }
    }
}

/// Full calibration scope key keeping hardware, transfer direction, payload geometry, and
/// contention state strictly separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CalibrationScope {
    pub(crate) hardware: HardwareClass,
    pub(crate) channel: TransferChannel,
    pub(crate) bucket: PayloadBucket,
    pub(crate) contention: ContentionState,
}

impl CalibrationScope {
    pub(crate) const fn new(
        hardware: HardwareClass,
        channel: TransferChannel,
        bytes: u64,
        contention: ContentionState,
    ) -> Self {
        Self {
            hardware,
            channel,
            bucket: PayloadBucket::of_bytes(bytes),
            contention,
        }
    }
}

/// Calibration confidence metadata carried on every [`OperationCostEstimate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CalibrationConfidence {
    /// Number of observed calibration samples backing this estimate (`0` = uncalibrated prior).
    pub(crate) sample_count: u32,
    /// Relative 95% confidence interval half-width (`0.0` = tight, `>= 0.5` = wide/uncertain).
    pub(crate) relative_ci_width: f64,
    /// Normalized confidence score in `[0.0, 1.0]` combining sample support, spread, and freshness.
    pub(crate) score: f64,
    /// True for a backing storage or interconnect path currently marked degraded.
    pub(crate) degraded: bool,
}

impl Default for CalibrationConfidence {
    fn default() -> Self {
        Self {
            sample_count: 0,
            relative_ci_width: PRIOR_RELATIVE_CI_WIDTH,
            score: PRIOR_CONFIDENCE_SCORE,
            degraded: false,
        }
    }
}

/// Provenance source category of a transfer or operation cost estimate, distinguishing
/// uncalibrated priors from live measured hardware samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TransferSource {
    /// Hardware-class nominal prior (`TransferChannel::nominal_bps`), before any live measurement.
    #[default]
    HardwareClassPrior,
    /// Active PCIe sysfs link-topology prior (`PcieLinkState`), not a measured transfer rate.
    PcieTopologyPrior,
    /// End-to-end persisted or external F3d storage profile throughput.
    ExternalProfile,
    /// Calibrated online from timed samples in the exact `(hardware, channel, bucket, contention)` scope.
    MeasuredExact,
    /// Calibrated online in the idle same-bucket scope and scaled by contention multipliers.
    MeasuredIdleFallback,
    /// Calibrated online from an adjacent payload-size bucket on the same hardware/channel.
    MeasuredAdjacentBucket,
    /// Zero-byte transfer or compute-only operation that does not consult a transfer bandwidth prior.
    DirectOrZeroCost,
}

impl TransferSource {
    pub(crate) const fn is_measured(self) -> bool {
        matches!(
            self,
            Self::ExternalProfile
                | Self::MeasuredExact
                | Self::MeasuredIdleFallback
                | Self::MeasuredAdjacentBucket
        )
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareClassPrior => "hardware_class_prior",
            Self::PcieTopologyPrior => "pcie_topology_prior",
            Self::ExternalProfile => "external_profile",
            Self::MeasuredExact => "measured_exact",
            Self::MeasuredIdleFallback => "measured_idle_fallback",
            Self::MeasuredAdjacentBucket => "measured_adjacent_bucket",
            Self::DirectOrZeroCost => "direct_or_zero_cost",
        }
    }
}

/// Explicit provenance metadata attached to [`OperationCostEstimate`] so callers never confuse an
/// uncalibrated prior estimate with a measured hardware transfer calibration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CostProvenance {
    pub(crate) source: TransferSource,
    pub(crate) hardware: HardwareClass,
    pub(crate) pcie_link: Option<PcieLinkState>,
}

/// Standardized economic contract returned by [`ResourceCostEstimator`] across all consumers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct OperationCostEstimate {
    /// Expected end-to-end exposed operation latency (`ms`).
    pub(crate) expected_latency_ms: f64,
    /// Conservative upper-bound latency (`ms`, guaranteed `>= expected_latency_ms`).
    pub(crate) conservative_latency_ms: f64,
    /// Expected energy consumption (`Joules`) including transfer DMA and exposed stall energy.
    pub(crate) expected_energy_j: f64,
    /// Steady-state net physical memory delta required (`bytes`, `0` for in-place swaps).
    pub(crate) physical_memory_bytes: u64,
    /// Total peak physical memory footprint required during execution (`bytes`, including any
    /// steady-state destination buffer that coexists with temporary staging).
    pub(crate) temporary_peak_memory_bytes: u64,
    /// Total physical data transfer volume (`bytes`).
    pub(crate) transfer_bytes: u64,
    /// Expected future latency savings (`ms`) from this operation.
    pub(crate) expected_future_savings_ms: f64,
    /// Sample support and uncertainty summary for gating decisions.
    pub(crate) confidence: CalibrationConfidence,
    /// Age of the freshest backing calibration sample (`seconds`, or `f64::INFINITY`
    /// for prior only).
    pub(crate) measurement_age_secs: f64,
    /// Provenance distinguishing priors from live measured transfer calibration.
    pub(crate) provenance: CostProvenance,
}

impl OperationCostEstimate {
    /// Expected net latency benefit (`T_future_savings - T_operation - T_disruption`) in `ms`.
    /// Returns `f64::NAN` for non-finite `disruption_ms` (failing closed).
    pub(crate) fn net_benefit_ms(&self, disruption_ms: f64) -> f64 {
        let Some(dis) = finite_non_neg(disruption_ms) else {
            return f64::NAN;
        };
        self.expected_future_savings_ms - self.expected_latency_ms - dis
    }

    /// Conservative net latency benefit using `conservative_latency_ms` (`ms`). Returns `f64::NAN`
    /// for non-finite `disruption_ms` (failing closed).
    pub(crate) fn conservative_net_benefit_ms(&self, disruption_ms: f64) -> f64 {
        let Some(dis) = finite_non_neg(disruption_ms) else {
            return f64::NAN;
        };
        self.expected_future_savings_ms - self.conservative_latency_ms - dis
    }

    /// One further pass over a looped core, from measured per-pass latencies (`mean` and `p95`,
    /// `ms`, over `samples` passes) and the state (`LayerVisitReport::replay_state_bytes`). The
    /// pass transfers no bytes. Its energy and the saving it would buy are unmeasured. Thus both
    /// read `0`, and `net_benefit_ms` stays negative until an evaluation supplies the saving.
    /// Returns `None` without a measured pass.
    pub(crate) fn recurrent_pass(
        mean_pass_ms: f64,
        p95_pass_ms: f64,
        samples: u32,
        replay_state_bytes: u64,
    ) -> Option<Self> {
        if samples == 0
            || !mean_pass_ms.is_finite()
            || !p95_pass_ms.is_finite()
            || mean_pass_ms < 0.0
        {
            return None;
        }
        let support = (samples as f64 / FULL_CONFIDENCE_SAMPLES).min(1.0);
        let spread = (1.0 - PRIOR_RELATIVE_CI_WIDTH).clamp(0.20, 1.0);
        let score = PRIOR_CONFIDENCE_SCORE + (1.0 - PRIOR_CONFIDENCE_SCORE) * support * spread;
        Some(Self {
            expected_latency_ms: mean_pass_ms,
            conservative_latency_ms: p95_pass_ms.max(mean_pass_ms),
            expected_energy_j: 0.0,
            physical_memory_bytes: replay_state_bytes,
            temporary_peak_memory_bytes: replay_state_bytes,
            transfer_bytes: 0,
            expected_future_savings_ms: 0.0,
            confidence: CalibrationConfidence {
                sample_count: samples,
                relative_ci_width: PRIOR_RELATIVE_CI_WIDTH,
                score: score.clamp(0.05, 1.0),
                degraded: false,
            },
            measurement_age_secs: 0.0,
            provenance: CostProvenance {
                source: TransferSource::DirectOrZeroCost,
                hardware: HardwareClass::DiscreteCuda,
                pcie_link: None,
            },
        })
    }

    /// True for conservative net benefit above `min_margin_ms` and confidence meeting
    /// `min_confidence` (failing closed on non-finite inputs or bounds).
    pub(crate) fn is_economically_beneficial(
        &self,
        disruption_ms: f64,
        min_margin_ms: f64,
        min_confidence: f64,
    ) -> bool {
        if !self.expected_latency_ms.is_finite()
            || !self.conservative_latency_ms.is_finite()
            || !self.expected_future_savings_ms.is_finite()
            || !self.confidence.score.is_finite()
            || !disruption_ms.is_finite()
            || !min_margin_ms.is_finite()
            || !min_confidence.is_finite()
        {
            return false;
        }
        self.confidence.score >= min_confidence
            && self.conservative_net_benefit_ms(disruption_ms) > min_margin_ms
    }
}

/// Hardware energy profile aligned with `kv_expert_arbitrage::EnergyModel` defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EnergyProfile {
    /// GPU/host power draw while stalled waiting on transfers (`Watts`).
    pub(crate) stall_watts: f64,
    /// Incremental PCIe DMA energy per transferred byte (`J/byte`).
    pub(crate) pcie_joules_per_byte: f64,
    /// Incremental NVMe I/O energy per transferred byte (`J/byte`).
    pub(crate) nvme_joules_per_byte: f64,
    /// Incremental peer-link DMA energy per transferred byte (`J/byte`).
    pub(crate) peer_joules_per_byte: f64,
}

impl Default for EnergyProfile {
    fn default() -> Self {
        Self {
            stall_watts: 180.0,
            pcie_joules_per_byte: 1.5e-9,
            nvme_joules_per_byte: 8.0e-9,
            peer_joules_per_byte: 3.5e-9,
        }
    }
}

impl EnergyProfile {
    pub(crate) fn transfer_joules_per_byte(&self, channel: TransferChannel) -> f64 {
        match channel {
            TransferChannel::HostToDevicePcie | TransferChannel::DeviceToHostPcie => {
                self.pcie_joules_per_byte
            }
            TransferChannel::NvmeRead | TransferChannel::NvmeWrite => self.nvme_joules_per_byte,
            TransferChannel::PeerLink => self.peer_joules_per_byte,
            TransferChannel::UnifiedCopy => self.pcie_joules_per_byte * 0.35,
        }
    }

    pub(crate) fn estimate_energy_j(
        &self,
        channel: TransferChannel,
        transfer_bytes: u64,
        exposed_latency_ms: f64,
    ) -> f64 {
        let stall_ms = finite_non_neg(exposed_latency_ms).unwrap_or(0.0);
        let stall_w = finite_non_neg(self.stall_watts).unwrap_or(0.0);
        let jpb = finite_non_neg(self.transfer_joules_per_byte(channel)).unwrap_or(0.0);
        (stall_ms / 1_000.0) * stall_w + (transfer_bytes as f64) * jpb
    }
}

/// Rolling per-scope throughput distribution tracking EWMA, empirical slow-tail rate, sample
/// spread, freshness, and external F3d tail/sample-count metadata.
#[derive(Clone, Debug)]
struct ChannelCalibration {
    ewma_bps: f64,
    samples_bps: VecDeque<f64>,
    sample_count: u32,
    external_p95_bps: Option<f64>,
    /// Can be negative relative to `clock_origin` for a persisted profile older than process
    /// startup. `f64::NEG_INFINITY` marks unknown/maximally stale age.
    last_updated_secs: f64,
    degraded: bool,
}

impl ChannelCalibration {
    fn new(initial_bps: f64, sample_time_secs: f64, degraded: bool) -> Self {
        let clamped = initial_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
        let mut samples = VecDeque::with_capacity(MAX_WINDOW_SAMPLES);
        samples.push_back(clamped);
        Self {
            ewma_bps: clamped,
            samples_bps: samples,
            sample_count: 1,
            external_p95_bps: None,
            last_updated_secs: sample_time_secs,
            degraded,
        }
    }

    fn record_rate(&mut self, rate_bps: f64, now_secs: f64, degraded: bool) {
        if !rate_bps.is_finite() || rate_bps <= 0.0 || !now_secs.is_finite() {
            return;
        }
        let clamped = rate_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
        self.ewma_bps = EWMA_ALPHA * clamped + (1.0 - EWMA_ALPHA) * self.ewma_bps;
        if self.samples_bps.len() >= MAX_WINDOW_SAMPLES {
            self.samples_bps.pop_front();
        }
        self.samples_bps.push_back(clamped);
        self.sample_count = self.sample_count.saturating_add(1);
        if self.last_updated_secs.is_finite() {
            self.last_updated_secs = now_secs.max(self.last_updated_secs);
        } else {
            self.last_updated_secs = now_secs;
        }
        self.degraded = degraded;
    }

    /// Empirical 5th-percentile throughput (corresponding to P95 slow-tail latency).
    fn slow_tail_bps(&self) -> f64 {
        let mut emp = self.ewma_bps;
        if self.samples_bps.len() >= 3 {
            let mut sorted: Vec<f64> = self.samples_bps.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            let idx = ((sorted.len() as f64) * 0.05).floor() as usize;
            emp = sorted[idx.min(sorted.len() - 1)].min(self.ewma_bps);
        }
        match self.external_p95_bps {
            Some(ext) if ext.is_finite() && ext > 0.0 => {
                emp.min(ext.clamp(MIN_RATE_BPS, MAX_RATE_BPS))
            }
            _ => emp,
        }
    }

    /// Relative 95% CI half-width of the rolling throughput window, or derived from external F3d
    /// P95 spread + sample count for a persisted `StorageDeviceProfile`.
    fn relative_ci_width(&self) -> f64 {
        let n = self.samples_bps.len();
        if n >= 2 {
            let mean = self.samples_bps.iter().sum::<f64>() / (n as f64);
            if mean <= 0.0 {
                return PRIOR_RELATIVE_CI_WIDTH;
            }
            let var = self
                .samples_bps
                .iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>()
                / ((n - 1) as f64);
            let cv = var.sqrt() / mean;
            return (Z_SCORE_95 * cv / (n as f64).sqrt()).clamp(0.02, 1.0);
        }
        // External profile with multiple observed samples: estimate CI from P95 spread & count.
        if self.sample_count >= 2 && self.ewma_bps > 0.0 {
            let tail = self.slow_tail_bps();
            let rel_spread = ((self.ewma_bps - tail) / self.ewma_bps).clamp(0.05, 0.90);
            let approx_cv = rel_spread / 1.645;
            return (Z_SCORE_95 * approx_cv / (self.sample_count as f64).sqrt()).clamp(0.03, 1.0);
        }
        PRIOR_RELATIVE_CI_WIDTH
    }

    fn age_secs(&self, now_secs: f64) -> f64 {
        if !now_secs.is_finite() || !self.last_updated_secs.is_finite() {
            return f64::INFINITY;
        }
        (now_secs - self.last_updated_secs).max(0.0)
    }

    fn confidence(&self, age_secs: f64, force_degraded: bool) -> CalibrationConfidence {
        let support = ((self.sample_count as f64) / FULL_CONFIDENCE_SAMPLES).min(1.0);
        let ci = self.relative_ci_width();
        let spread_factor = (1.0 - ci).clamp(0.20, 1.0);
        let freshness = if !age_secs.is_finite() {
            STALE_FRESHNESS_FLOOR
        } else if age_secs > 0.0 {
            (-age_secs / STALE_DECAY_HALF_LIFE_SECS * std::f64::consts::LN_2)
                .exp()
                .clamp(STALE_FRESHNESS_FLOOR, 1.0)
        } else {
            1.0
        };
        let degraded = self.degraded || force_degraded;
        let degraded_factor = if degraded { 0.5 } else { 1.0 };
        let score = (PRIOR_CONFIDENCE_SCORE
            + (1.0 - PRIOR_CONFIDENCE_SCORE) * support * spread_factor * freshness)
            * degraded_factor;
        CalibrationConfidence {
            sample_count: self.sample_count,
            relative_ci_width: ci,
            score: score.clamp(0.05, 1.0),
            degraded,
        }
    }
}

/// F3d storage-profile bridge input so [`ResourceCostEstimator`] ingests calibrated NVMe/H2D/D2H
/// measurements directly from F3d without duplicating storage probes or GC contention detection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StorageCalibrationInput {
    pub(crate) seq_read_bps: f64,
    pub(crate) seq_read_p95_bps: Option<f64>,
    pub(crate) seq_read_samples: u32,
    pub(crate) read_age_secs: f64,
    pub(crate) write_bps: Option<f64>,
    pub(crate) h2d_bps: Option<f64>,
    pub(crate) d2h_bps: Option<f64>,
    pub(crate) learned_overlap: Option<f64>,
    pub(crate) runtime_degraded: bool,
    /// Representative payload size (`bytes`). `0` defaults to `Medium` (`4 MiB`).
    pub(crate) payload_bytes_hint: u64,
}

/// Physical memory headroom bridge aligned with the cost-prediction contracts so cost estimates can
/// check both steady-state and temporary-peak admission envelopes without duplicating accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemoryHeadroomInput {
    /// Total physical capacity of the target memory domain (`bytes`).
    pub(crate) capacity_bytes: u64,
    /// Currently committed physical backing bytes in the target domain (`bytes`).
    pub(crate) committed_physical_bytes: u64,
    /// Reclaimable bytes available within the domain without OOM (`bytes`, capped at committed).
    pub(crate) reclaimable_bytes: u64,
    /// Existing transient peak bytes already reserved (`bytes`).
    pub(crate) transient_peak_bytes: u64,
    /// Number of concurrently active serving sessions sharing this domain.
    pub(crate) active_sessions: usize,
}

impl MemoryHeadroomInput {
    pub(crate) const fn free_physical_bytes(&self) -> u64 {
        self.capacity_bytes
            .saturating_sub(self.committed_physical_bytes)
    }

    pub(crate) const fn capped_reclaimable_bytes(&self) -> u64 {
        if self.reclaimable_bytes > self.committed_physical_bytes {
            self.committed_physical_bytes
        } else {
            self.reclaimable_bytes
        }
    }

    pub(crate) const fn available_with_reclaim_bytes(&self) -> u64 {
        let sum = self
            .free_physical_bytes()
            .saturating_add(self.capped_reclaimable_bytes());
        if sum > self.capacity_bytes {
            self.capacity_bytes
        } else {
            sum
        }
    }
}

/// Result of checking an [`OperationCostEstimate`] against [`MemoryHeadroomInput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryAdmissionOutcome {
    pub(crate) steady_state_fits: bool,
    pub(crate) temporary_peak_fits: bool,
    pub(crate) steady_deficit_bytes: u64,
    pub(crate) peak_deficit_bytes: u64,
}

impl MemoryAdmissionOutcome {
    pub(crate) const fn admitted(&self) -> bool {
        self.steady_state_fits && self.temporary_peak_fits
    }
}

/// Dual-regime compute throughput calibration (small-delta `< 512` prefill, bulk `>= 512` prefill,
/// and decode throughput) synchronized with `RestoreCostModel` and `PhaseThroughput`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ComputeThroughputCalibration {
    pub(crate) small_prefill_toks_per_ms: Option<f64>,
    pub(crate) bulk_prefill_toks_per_ms: Option<f64>,
    pub(crate) decode_toks_per_ms: Option<f64>,
    pub(crate) last_updated_secs: Option<f64>,
}

impl ComputeThroughputCalibration {
    /// Estimates prefill latency (`ms`), preserving `RestoreCostModel`'s invariant that bulk
    /// prefill (`>= BULK_PREFILL_ROWS`) never falls back to weight-bound small-delta samples.
    pub(crate) fn prefill_ms(&self, tokens: usize) -> Option<f64> {
        if tokens == 0 {
            return Some(0.0);
        }
        let rate = if tokens >= BULK_PREFILL_ROWS {
            self.bulk_prefill_toks_per_ms?
        } else {
            self.small_prefill_toks_per_ms
                .or(self.bulk_prefill_toks_per_ms)?
        };
        if rate > 0.0 && rate.is_finite() {
            Some((tokens as f64) / rate)
        } else {
            None
        }
    }

    pub(crate) fn decode_ms(&self, tokens: usize) -> Option<f64> {
        if tokens == 0 {
            return Some(0.0);
        }
        let rate = self.decode_toks_per_ms?;
        if rate > 0.0 && rate.is_finite() {
            Some((tokens as f64) / rate)
        } else {
            None
        }
    }
}

/// Input describing one candidate zero-net-VRAM in-place expert replacement (E1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpertReplacementRequest {
    pub(crate) expert_bytes: u64,
    /// Temporary host staging buffer required during in-place slot fill (`bytes`).
    pub(crate) host_stage_bytes: u64,
    /// Expected cold reloads per epoch for the promoted (currently evicted) expert.
    pub(crate) hot_reloads_per_epoch: f64,
    /// Expected cold reloads per epoch for the displaced (currently resident) expert.
    pub(crate) cold_reloads_per_epoch: f64,
    /// Payback horizon in epochs over which future miss savings are amortized.
    pub(crate) payback_epochs: f64,
    /// True for a promoted expert backed by cold NVMe rather than warm page-cache RAM.
    pub(crate) backing_is_nvme: bool,
    /// True for E2 asynchronous double-buffered cold staging overlapping cold reloads with compute.
    pub(crate) async_cold_staging_active: bool,
    /// Current interconnect/storage contention state.
    pub(crate) contention: ContentionState,
    /// Active sessions that experience a stream-sync disruption during an in-place slot swap.
    pub(crate) active_sessions: usize,
    /// Base compute-stream synchronization pause before overwriting a resident slot (`ms`).
    pub(crate) sync_disruption_base_ms: f64,
}

/// Input describing one cold expert staging reload batch (E2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ColdReloadRequest {
    pub(crate) transfer_bytes: u64,
    pub(crate) backing_is_nvme: bool,
    pub(crate) async_overlapped: bool,
    pub(crate) contention: ContentionState,
}

/// Input describing one KV snapshot restoration vs cold recomputation comparison (F3/F3d).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KvRestoreRequest {
    pub(crate) total_prompt_tokens: usize,
    pub(crate) ram_best_len: usize,
    pub(crate) candidate_key_len: usize,
    pub(crate) snapshot_bytes: u64,
    pub(crate) temporary_stage_bytes: u64,
    pub(crate) contention: ContentionState,
}

/// Input describing one phase-dependent residency transition (Arm J / E3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PhaseTransitionRequest {
    pub(crate) migrated_bytes: u64,
    pub(crate) backing_is_nvme: bool,
    pub(crate) physical_memory_delta_bytes: u64,
    pub(crate) temporary_peak_memory_bytes: u64,
    pub(crate) expected_turn_savings_ms: f64,
    pub(crate) structural_penalty_ms: f64,
    pub(crate) contention: ContentionState,
}

/// Negotiated PCIe link state (`generation`, `lane_width`) used to detect link speed shifts
/// (for example laptop Gen 1 ↔ Gen 4 transitions) and invalidate stale PCIe transfer calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PcieLinkState {
    pub(crate) generation: u32,
    pub(crate) width: u32,
}

impl PcieLinkState {
    /// Conservative usable H2D/D2H DMA throughput prior (`GB/s`) for a negotiated PCIe link.
    pub(crate) fn estimated_effective_gb_s(self) -> f64 {
        let per_lane_gb_s = match self.generation {
            1 => 0.18,
            2 => 0.36,
            3 => 0.72,
            4 => 1.40,
            5 => 2.75,
            _ => 0.50,
        };
        (per_lane_gb_s * (self.width.max(1) as f64)).clamp(0.5, 64.0)
    }
}

/// Resolves the live negotiated PCIe link `(generation, width)` via the authoritative
/// capability sysfs reader. Returns `None` for non-PCIe domains, unbound multi-GPU contexts,
/// or unavailable link attributes.
pub(crate) fn active_pcie_link_for(
    hardware: HardwareClass,
    bus_id: Option<&str>,
) -> Option<PcieLinkState> {
    if hardware != HardwareClass::DiscreteCuda {
        return None;
    }
    crate::capability::probe::active_nvidia_pcie_link(bus_id)
        .map(|(generation, width)| PcieLinkState { generation, width })
}

/// Resolves `(HardwareClass, Option<pci_bus_id>, Option<PcieLinkState>)` for a live CUDA
/// context through the authoritative `capability::probe` contract.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn resolve_cuda_context_link(
    ctx: &crate::kernels::cuda::CudaContext,
) -> (HardwareClass, Option<String>, Option<PcieLinkState>) {
    let (hardware, bus_id) = crate::capability::probe::cuda_hardware_profile_for_context(ctx);
    let link = active_pcie_link_for(hardware, bus_id.as_deref());
    (hardware, bus_id, link)
}

/// Builds a fresh [`ResourceCostEstimator`] seeded with the live CUDA hardware class and PCIe
/// link state reported by [`resolve_cuda_context_link`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn resolve_cuda_cost_estimator(
    ctx: &crate::kernels::cuda::CudaContext,
) -> ResourceCostEstimator {
    let (hardware, _, link) = resolve_cuda_context_link(ctx);
    let mut estimator = ResourceCostEstimator::new(hardware);
    let _ = estimator.observe_pcie_link(link);
    estimator
}

/// Returns the fraction `[0.0, 1.0]` of CUDA device memory currently occupied on `ctx`. On a memory
/// query failure, it fails safely to `0.0`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn cuda_memory_used_ratio(ctx: &crate::kernels::cuda::CudaContext) -> f64 {
    ctx.memory_info()
        .ok()
        .filter(|info| info.total > 0)
        .map_or(0.0, |info| {
            info.total.saturating_sub(info.free) as f64 / info.total as f64
        })
}

/// Builds an observation-only [`MemoryHeadroomInput`] snapshot from live CUDA device memory facts
/// (`ResourceLedger` remains authoritative for physical capacity and outstanding reservations).
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn cuda_memory_headroom_input(
    ctx: &crate::kernels::cuda::CudaContext,
    reclaimable_bytes: u64,
    transient_peak_bytes: u64,
    active_sessions: usize,
) -> Result<MemoryHeadroomInput, EngError> {
    let info = ctx.memory_info()?;
    let total = info.total as u64;
    let free = info.free as u64;
    Ok(MemoryHeadroomInput {
        capacity_bytes: total,
        committed_physical_bytes: total.saturating_sub(free),
        reclaimable_bytes,
        transient_peak_bytes,
        active_sessions: active_sessions.max(1),
    })
}

/// Shared calibrated estimator unifying latency, conservative bounds, energy, confidence,
/// contention, and learned transfer overlap across fifi's memory subsystems.
#[derive(Clone, Debug)]
pub(crate) struct ResourceCostEstimator {
    hardware: HardwareClass,
    channels: BTreeMap<CalibrationScope, ChannelCalibration>,
    /// Learned copy/compute overlap fraction in `[0.0, 0.95]` per `(hardware, channel, bucket)`.
    learned_overlap: BTreeMap<(HardwareClass, TransferChannel, PayloadBucket), f64>,
    /// Optional end-to-end KV snapshot restore throughput `(bps, synced_at_secs)` mirrored
    /// idempotently from `RestoreCostModel` without polluting raw `NvmeRead` buckets.
    end_to_end_restore_bps: Option<(f64, f64)>,
    /// True for an ingested F3d storage profile reporting active NVMe runtime degradation.
    storage_runtime_degraded: bool,
    /// Last observed negotiated PCIe link state. Changes invalidate stale PCIe H2D/D2H buckets.
    observed_pcie_link: Option<PcieLinkState>,
    compute: ComputeThroughputCalibration,
    energy: EnergyProfile,
}

impl Default for ResourceCostEstimator {
    fn default() -> Self {
        Self::new(HardwareClass::DiscreteCuda)
    }
}

impl ResourceCostEstimator {
    pub(crate) fn new(hardware: HardwareClass) -> Self {
        Self {
            hardware,
            channels: BTreeMap::new(),
            learned_overlap: BTreeMap::new(),
            end_to_end_restore_bps: None,
            storage_runtime_degraded: false,
            observed_pcie_link: None,
            compute: ComputeThroughputCalibration::default(),
            energy: EnergyProfile::default(),
        }
    }

    /// The estimator on `hardware`. Transfer calibrations are keyed by class, so the class is
    /// set before the first observation.
    pub(crate) fn with_hardware(mut self, hardware: HardwareClass) -> Self {
        self.hardware = hardware;
        self
    }

    /// Observes the negotiated PCIe link or its absence. A change or loss of an observed link
    /// invalidates PCIe H2D/D2H calibration, preserves NVMe calibration, and returns `true`.
    pub(crate) fn observe_pcie_link(&mut self, link: Option<PcieLinkState>) -> bool {
        if self.hardware != HardwareClass::DiscreteCuda {
            return false;
        }
        let changed = self.observed_pcie_link.is_some() && self.observed_pcie_link != link;
        if changed {
            self.channels.retain(|scope, _| {
                !matches!(
                    scope.channel,
                    TransferChannel::HostToDevicePcie | TransferChannel::DeviceToHostPcie
                )
            });
            self.learned_overlap.retain(|(_, ch, _), _| {
                !matches!(
                    ch,
                    TransferChannel::HostToDevicePcie | TransferChannel::DeviceToHostPcie
                )
            });
        }
        self.observed_pcie_link = link;
        changed
    }

    pub(crate) fn observed_pcie_link(&self) -> Option<PcieLinkState> {
        self.observed_pcie_link
    }

    pub(crate) fn with_energy_profile(mut self, energy: EnergyProfile) -> Self {
        self.energy = energy;
        self
    }

    pub(crate) fn hardware(&self) -> HardwareClass {
        self.hardware
    }

    pub(crate) fn energy_profile(&self) -> EnergyProfile {
        self.energy
    }

    pub(crate) fn is_storage_degraded(&self) -> bool {
        self.storage_runtime_degraded
    }

    pub(crate) fn compute_calibration(&self) -> ComputeThroughputCalibration {
        self.compute
    }

    /// Records one observed transfer completion into its exact `(hardware, channel, bucket,
    /// contention)` calibration scope.
    pub(crate) fn record_transfer(
        &mut self,
        channel: TransferChannel,
        bytes: u64,
        elapsed_ms: f64,
        contention: ContentionState,
        now_secs: f64,
    ) {
        if bytes == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 || !now_secs.is_finite() {
            return;
        }
        let rate_bps = (bytes as f64) / (elapsed_ms / 1_000.0);
        if !rate_bps.is_finite() || rate_bps <= 0.0 {
            return;
        }
        let degraded = contention == ContentionState::Degraded;
        let scope = CalibrationScope::new(self.hardware, channel, bytes, contention);
        self.channels
            .entry(scope)
            .and_modify(|cal| cal.record_rate(rate_bps, now_secs, degraded))
            .or_insert_with(|| ChannelCalibration::new(rate_bps, now_secs, degraded));
    }

    /// Records one observed copy/compute overlap fraction (`0.0` = fully serialized, `1.0` =
    /// completely hidden behind compute) for a `(channel, payload_bucket)` pair.
    pub(crate) fn record_transfer_overlap(
        &mut self,
        channel: TransferChannel,
        bytes: u64,
        overlap_ratio: f64,
    ) {
        if bytes == 0 || !overlap_ratio.is_finite() {
            return;
        }
        let clamped = overlap_ratio.clamp(0.0, 0.95);
        let key = (self.hardware, channel, PayloadBucket::of_bytes(bytes));
        self.learned_overlap
            .entry(key)
            .and_modify(|prev| {
                *prev = OVERLAP_EWMA_ALPHA * clamped + (1.0 - OVERLAP_EWMA_ALPHA) * *prev;
            })
            .or_insert(clamped);
    }

    /// Returns the learned copy/compute overlap ratio for `(channel, bytes)`, defaulting to `0.0`
    /// without observations.
    pub(crate) fn learned_overlap_ratio(&self, channel: TransferChannel, bytes: u64) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        let bucket = PayloadBucket::of_bytes(bytes);
        self.learned_overlap
            .get(&(self.hardware, channel, bucket))
            .copied()
            .unwrap_or(0.0)
    }

    /// Ingests F3d's calibrated `StorageDeviceProfile` fields without duplicating storage probes.
    pub(crate) fn ingest_storage_profile(&mut self, input: StorageCalibrationInput, now_secs: f64) {
        if !now_secs.is_finite() {
            return;
        }
        self.storage_runtime_degraded = input.runtime_degraded;
        let contention = if input.runtime_degraded {
            ContentionState::Degraded
        } else {
            ContentionState::Idle
        };
        let hint = if input.payload_bytes_hint == 0 {
            SMALL_PAYLOAD_MAX_BYTES
        } else {
            input.payload_bytes_hint
        };
        let sample_time = if input.read_age_secs.is_finite() {
            now_secs - input.read_age_secs.max(0.0)
        } else {
            f64::NEG_INFINITY
        };

        if input.seq_read_bps.is_finite() && input.seq_read_bps > 0.0 {
            let scope =
                CalibrationScope::new(self.hardware, TransferChannel::NvmeRead, hint, contention);
            let cal = self.channels.entry(scope).or_insert_with(|| {
                ChannelCalibration::new(input.seq_read_bps, sample_time, input.runtime_degraded)
            });
            cal.ewma_bps = input.seq_read_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            cal.sample_count = cal.sample_count.max(input.seq_read_samples);
            cal.external_p95_bps = input.seq_read_p95_bps;
            cal.last_updated_secs = sample_time;
            cal.degraded = input.runtime_degraded;
        }
        if let Some(write_bps) = input.write_bps
            && write_bps.is_finite()
            && write_bps > 0.0
        {
            let scope =
                CalibrationScope::new(self.hardware, TransferChannel::NvmeWrite, hint, contention);
            let cal = self.channels.entry(scope).or_insert_with(|| {
                ChannelCalibration::new(write_bps, now_secs, input.runtime_degraded)
            });
            cal.ewma_bps = write_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            cal.last_updated_secs = now_secs;
            cal.degraded = input.runtime_degraded;
        }
        if let Some(h2d_bps) = input.h2d_bps
            && h2d_bps.is_finite()
            && h2d_bps > 0.0
        {
            let scope = CalibrationScope::new(
                self.hardware,
                TransferChannel::HostToDevicePcie,
                hint,
                ContentionState::Idle,
            );
            let cal = self
                .channels
                .entry(scope)
                .or_insert_with(|| ChannelCalibration::new(h2d_bps, now_secs, false));
            cal.ewma_bps = h2d_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            cal.last_updated_secs = now_secs;
        }
        if let Some(d2h_bps) = input.d2h_bps
            && d2h_bps.is_finite()
            && d2h_bps > 0.0
        {
            let scope = CalibrationScope::new(
                self.hardware,
                TransferChannel::DeviceToHostPcie,
                hint,
                ContentionState::Idle,
            );
            let cal = self
                .channels
                .entry(scope)
                .or_insert_with(|| ChannelCalibration::new(d2h_bps, now_secs, false));
            cal.ewma_bps = d2h_bps.clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            cal.last_updated_secs = now_secs;
        }
        if let Some(ov) = input.learned_overlap {
            self.record_transfer_overlap(TransferChannel::NvmeRead, hint, ov);
        }
    }

    /// Synchronizes dual-regime prefill and end-to-end restore throughput idempotently from
    /// `kv_disk::cost::RestoreCostModel` without inflating sample counts or mutating raw NVMe
    /// read buckets.
    pub(crate) fn sync_from_restore_cost_model(&mut self, model: &RestoreCostModel, now_secs: f64) {
        if !now_secs.is_finite() {
            return;
        }
        if let Some(small) = model.small_prefill_toks_per_ms() {
            self.compute.small_prefill_toks_per_ms = Some(small);
            self.compute.last_updated_secs = Some(now_secs);
        }
        if let Some(bulk) = model.bulk_prefill_toks_per_ms() {
            self.compute.bulk_prefill_toks_per_ms = Some(bulk);
            self.compute.last_updated_secs = Some(now_secs);
        }
        if let Some(restore_bpms) = model.restore_bytes_per_ms()
            && restore_bpms.is_finite()
            && restore_bpms > 0.0
        {
            let bps = (restore_bpms * 1_000.0).clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            self.end_to_end_restore_bps = Some((bps, now_secs));
        }
    }

    /// Synchronizes bulk prefill and decode throughput from Arm J's [`PhaseThroughput`].
    pub(crate) fn sync_from_phase_throughput(&mut self, tp: PhaseThroughput, now_secs: f64) {
        if !now_secs.is_finite() {
            return;
        }
        if tp.prefill_tok_s.is_finite() && tp.prefill_tok_s > 0.0 {
            self.compute.bulk_prefill_toks_per_ms = Some(tp.prefill_tok_s / 1_000.0);
            self.compute.last_updated_secs = Some(now_secs);
        }
        if tp.decode_tok_s.is_finite() && tp.decode_tok_s > 0.0 {
            self.compute.decode_toks_per_ms = Some(tp.decode_tok_s / 1_000.0);
            self.compute.last_updated_secs = Some(now_secs);
        }
    }

    /// Resolves `(expected_bps, slow_tail_bps, confidence, age_secs, provenance)` for a transfer
    /// scope (`exact -> idle same bucket -> adjacent calibrated bucket -> topology/class prior`).
    fn resolve_transfer(
        &self,
        channel: TransferChannel,
        bytes: u64,
        contention: ContentionState,
        now_secs: f64,
    ) -> (f64, f64, CalibrationConfidence, f64, CostProvenance) {
        let effective_contention = if self.storage_runtime_degraded
            && matches!(
                channel,
                TransferChannel::NvmeRead | TransferChannel::NvmeWrite
            ) {
            ContentionState::Degraded
        } else {
            contention
        };
        let is_degraded = effective_contention == ContentionState::Degraded;
        let bucket = PayloadBucket::of_bytes(bytes);
        let active_link = if self.hardware == HardwareClass::DiscreteCuda
            && matches!(
                channel,
                TransferChannel::HostToDevicePcie | TransferChannel::DeviceToHostPcie
            ) {
            self.observed_pcie_link
        } else {
            None
        };
        let prov = |source: TransferSource| CostProvenance {
            source,
            hardware: self.hardware,
            pcie_link: active_link,
        };

        let exact = CalibrationScope {
            hardware: self.hardware,
            channel,
            bucket,
            contention: effective_contention,
        };
        if let Some(cal) = self.channels.get(&exact) {
            let age = cal.age_secs(now_secs);
            let conf = cal.confidence(age, is_degraded);
            return (
                cal.ewma_bps,
                cal.slow_tail_bps(),
                conf,
                age,
                prov(TransferSource::MeasuredExact),
            );
        }

        let idle_same_bucket = CalibrationScope {
            hardware: self.hardware,
            channel,
            bucket,
            contention: ContentionState::Idle,
        };
        if let Some(cal) = self.channels.get(&idle_same_bucket) {
            let age = cal.age_secs(now_secs);
            let exp_bps = (cal.ewma_bps / effective_contention.expected_latency_multiplier())
                .clamp(MIN_RATE_BPS, MAX_RATE_BPS);
            let tail_bps = (cal.slow_tail_bps() / effective_contention.conservative_multiplier())
                .clamp(MIN_RATE_BPS, exp_bps);
            let mut conf = cal.confidence(age, is_degraded);
            if effective_contention != ContentionState::Idle {
                conf.score = (conf.score * 0.85).clamp(0.05, 1.0);
            }
            return (
                exp_bps,
                tail_bps,
                conf,
                age,
                prov(TransferSource::MeasuredIdleFallback),
            );
        }

        // Fall back to the closest neighboring payload bucket on the same `(hardware, channel)`.
        for adj_bucket in bucket.adjacent_fallbacks() {
            let adj_exact = CalibrationScope {
                hardware: self.hardware,
                channel,
                bucket: adj_bucket,
                contention: effective_contention,
            };
            if let Some(cal) = self.channels.get(&adj_exact) {
                let age = cal.age_secs(now_secs);
                let mut conf = cal.confidence(age, is_degraded);
                conf.score = (conf.score * 0.80).clamp(0.05, 1.0);
                return (
                    cal.ewma_bps,
                    cal.slow_tail_bps(),
                    conf,
                    age,
                    prov(TransferSource::MeasuredAdjacentBucket),
                );
            }
            let adj_idle = CalibrationScope {
                hardware: self.hardware,
                channel,
                bucket: adj_bucket,
                contention: ContentionState::Idle,
            };
            if let Some(cal) = self.channels.get(&adj_idle) {
                let age = cal.age_secs(now_secs);
                let exp_bps = (cal.ewma_bps / effective_contention.expected_latency_multiplier())
                    .clamp(MIN_RATE_BPS, MAX_RATE_BPS);
                let tail_bps = (cal.slow_tail_bps()
                    / effective_contention.conservative_multiplier())
                .clamp(MIN_RATE_BPS, exp_bps);
                let mut conf = cal.confidence(age, is_degraded);
                conf.score = (conf.score * 0.75).clamp(0.05, 1.0);
                return (
                    exp_bps,
                    tail_bps,
                    conf,
                    age,
                    prov(TransferSource::MeasuredAdjacentBucket),
                );
            }
        }

        // Uncalibrated prior: prefer live device PCIe topology prior when observed on discrete
        // PCIe links over generic HardwareClass constants (still clearly flagged as prior).
        let (nominal, source) = if let Some(link) = active_link {
            (
                (link.estimated_effective_gb_s() * 1e9).clamp(MIN_RATE_BPS, MAX_RATE_BPS),
                TransferSource::PcieTopologyPrior,
            )
        } else {
            (
                channel.nominal_bps(self.hardware),
                TransferSource::HardwareClassPrior,
            )
        };
        let exp_bps = (nominal / effective_contention.expected_latency_multiplier())
            .clamp(MIN_RATE_BPS, MAX_RATE_BPS);
        let tail_bps =
            (nominal / effective_contention.conservative_multiplier()).clamp(MIN_RATE_BPS, exp_bps);
        let conf = CalibrationConfidence {
            sample_count: 0,
            relative_ci_width: PRIOR_RELATIVE_CI_WIDTH,
            score: if is_degraded {
                PRIOR_CONFIDENCE_SCORE * 0.5
            } else {
                PRIOR_CONFIDENCE_SCORE
            },
            degraded: is_degraded,
        };
        (exp_bps, tail_bps, conf, f64::INFINITY, prov(source))
    }

    /// Estimates raw transfer latency plus [`CostProvenance`] on `channel` without overlap.
    pub(crate) fn estimate_transfer_with_provenance(
        &self,
        channel: TransferChannel,
        bytes: u64,
        contention: ContentionState,
        now_secs: f64,
    ) -> (f64, f64, CalibrationConfidence, f64, CostProvenance) {
        if bytes == 0 {
            return (
                0.0,
                0.0,
                CalibrationConfidence {
                    sample_count: 1,
                    relative_ci_width: 0.0,
                    score: 1.0,
                    degraded: false,
                },
                0.0,
                CostProvenance {
                    source: TransferSource::DirectOrZeroCost,
                    hardware: self.hardware,
                    pcie_link: None,
                },
            );
        }
        let (exp_bps, tail_bps, conf, age, provenance) =
            self.resolve_transfer(channel, bytes, contention, now_secs);
        // Calibrated per-bucket throughput is already end-to-end effective throughput; add fixed
        // launch/setup overhead only for uncalibrated nominal priors so calibrated estimates have
        // zero systematic bias.
        let overhead = if provenance.source.is_measured() {
            0.0
        } else {
            channel.prior_base_overhead_ms()
        };
        let exp_ms = overhead + ((bytes as f64) / exp_bps) * 1_000.0;
        let ci_inflate = 1.0 + conf.relative_ci_width * 0.5;
        let tail_ms = overhead + ((bytes as f64) / tail_bps) * 1_000.0;
        let cons_ms = tail_ms.max(exp_ms * ci_inflate).max(exp_ms);
        (exp_ms, cons_ms, conf, age, provenance)
    }

    /// Estimates raw transfer latency `(expected_ms, conservative_ms, confidence, age_secs)` on
    /// `channel` without applying copy/compute overlap.
    pub(crate) fn estimate_transfer_ms(
        &self,
        channel: TransferChannel,
        bytes: u64,
        contention: ContentionState,
        now_secs: f64,
    ) -> (f64, f64, CalibrationConfidence, f64) {
        let (exp_ms, cons_ms, conf, age, _) =
            self.estimate_transfer_with_provenance(channel, bytes, contention, now_secs);
        (exp_ms, cons_ms, conf, age)
    }

    /// Estimates cost of an E2 cold-expert reload batch, applying learned copy/compute overlap
    /// to exposed latency while keeping full `transfer_bytes` and DMA energy.
    pub(crate) fn estimate_expert_cold_reload(
        &self,
        req: ColdReloadRequest,
        now_secs: f64,
    ) -> OperationCostEstimate {
        let (h2d_exp, h2d_cons, h2d_conf, h2d_age, h2d_prov) = self
            .estimate_transfer_with_provenance(
                TransferChannel::HostToDevicePcie,
                req.transfer_bytes,
                req.contention,
                now_secs,
            );
        let (raw_exp, raw_cons, conf, age, overlap, dma_energy_j, provenance) = if req
            .backing_is_nvme
        {
            let (nv_exp, nv_cons, nv_conf, nv_age, nv_prov) = self
                .estimate_transfer_with_provenance(
                    TransferChannel::NvmeRead,
                    req.transfer_bytes,
                    req.contention,
                    now_secs,
                );
            let exp = nv_exp.max(h2d_exp) + 0.15 * nv_exp.min(h2d_exp);
            let cons = nv_cons + h2d_cons;
            let ov = if req.async_overlapped {
                self.learned_overlap_ratio(TransferChannel::HostToDevicePcie, req.transfer_bytes)
                    .min(self.learned_overlap_ratio(TransferChannel::NvmeRead, req.transfer_bytes))
            } else {
                0.0
            };
            // Charge DMA energy for both NVMe read and PCIe H2D staging.
            let nv_jpb = finite_non_neg(
                self.energy
                    .transfer_joules_per_byte(TransferChannel::NvmeRead),
            )
            .unwrap_or(0.0);
            let h2d_jpb = finite_non_neg(
                self.energy
                    .transfer_joules_per_byte(TransferChannel::HostToDevicePcie),
            )
            .unwrap_or(0.0);
            let dma_j = (req.transfer_bytes as f64) * (nv_jpb + h2d_jpb);
            let prov = if nv_exp >= h2d_exp { nv_prov } else { h2d_prov };
            (
                exp,
                cons,
                combine_confidence(h2d_conf, nv_conf),
                h2d_age.max(nv_age),
                ov,
                dma_j,
                prov,
            )
        } else {
            let ov = if req.async_overlapped {
                self.learned_overlap_ratio(TransferChannel::HostToDevicePcie, req.transfer_bytes)
            } else {
                0.0
            };
            let h2d_jpb = finite_non_neg(
                self.energy
                    .transfer_joules_per_byte(TransferChannel::HostToDevicePcie),
            )
            .unwrap_or(0.0);
            let dma_j = (req.transfer_bytes as f64) * h2d_jpb;
            (h2d_exp, h2d_cons, h2d_conf, h2d_age, ov, dma_j, h2d_prov)
        };
        let exposed_exp = raw_exp * (1.0 - overlap);
        // Conservative bound discounts learned overlap by 50% so overlap jitter never hides stalls.
        let exposed_cons = (raw_cons * (1.0 - overlap * 0.5)).max(exposed_exp);
        let stall_j = (exposed_exp.max(0.0) / 1_000.0)
            * finite_non_neg(self.energy.stall_watts).unwrap_or(0.0);
        OperationCostEstimate {
            expected_latency_ms: exposed_exp,
            conservative_latency_ms: exposed_cons,
            expected_energy_j: stall_j + dma_energy_j,
            physical_memory_bytes: 0,
            temporary_peak_memory_bytes: 0,
            transfer_bytes: req.transfer_bytes,
            expected_future_savings_ms: 0.0,
            confidence: conf,
            measurement_age_secs: age,
            provenance,
        }
    }

    /// Evaluates one candidate zero-net-VRAM in-place expert replacement using Dan's standardized
    /// economic equation (`T_benefit = T_future_misses_avoided - T_replacement - T_disruption`).
    ///
    /// Returns `(estimate, disruption_ms)`. Non-finite inputs propagate `f64::NAN` so
    /// [`OperationCostEstimate::is_economically_beneficial`] fails closed.
    pub(crate) fn estimate_expert_replacement(
        &self,
        req: ExpertReplacementRequest,
        now_secs: f64,
    ) -> (OperationCostEstimate, f64) {
        let replace_est = self.estimate_expert_cold_reload(
            ColdReloadRequest {
                transfer_bytes: req.expert_bytes,
                backing_is_nvme: req.backing_is_nvme,
                async_overlapped: false,
                contention: req.contention,
            },
            now_secs,
        );
        let miss_est = self.estimate_expert_cold_reload(
            ColdReloadRequest {
                transfer_bytes: req.expert_bytes,
                backing_is_nvme: req.backing_is_nvme,
                async_overlapped: req.async_cold_staging_active,
                contention: req.contention,
            },
            now_secs,
        );
        let future_savings_ms = match (
            finite_non_neg(req.hot_reloads_per_epoch),
            finite_non_neg(req.cold_reloads_per_epoch),
            finite_non_neg(req.payback_epochs),
        ) {
            (Some(hot), Some(cold), Some(horizon)) => {
                (hot - cold).max(0.0) * horizon * miss_est.expected_latency_ms
            }
            _ => f64::NAN,
        };

        let session_factor = req.active_sessions.max(1) as f64;
        let disruption_ms = match finite_non_neg(req.sync_disruption_base_ms) {
            Some(base) => base * session_factor * req.contention.expected_latency_multiplier(),
            None => f64::NAN,
        };

        let est = OperationCostEstimate {
            expected_latency_ms: replace_est.expected_latency_ms,
            conservative_latency_ms: replace_est.conservative_latency_ms,
            expected_energy_j: replace_est.expected_energy_j,
            physical_memory_bytes: 0, // Zero-net-VRAM in-place slot overwrite.
            temporary_peak_memory_bytes: req.host_stage_bytes,
            transfer_bytes: req.expert_bytes,
            expected_future_savings_ms: future_savings_ms,
            confidence: replace_est.confidence,
            measurement_age_secs: replace_est.measurement_age_secs,
            provenance: replace_est.provenance,
        };
        (est, disruption_ms)
    }

    /// Evaluates KV disk snapshot restoration vs cold recomputation in the unified 9-field contract.
    pub(crate) fn estimate_kv_restore(
        &self,
        req: KvRestoreRequest,
        now_secs: f64,
    ) -> Option<OperationCostEstimate> {
        if req.candidate_key_len < 2
            || req.total_prompt_tokens < req.candidate_key_len
            || req.snapshot_bytes == 0
        {
            return None;
        }
        let positions = req.candidate_key_len - 1;
        let baseline_rows = if req.ram_best_len >= 2 {
            req.ram_best_len - 1
        } else {
            0
        };
        let bypassed_rows = positions.saturating_sub(baseline_rows);
        let bypassed_prefill_ms = self.compute.prefill_ms(bypassed_rows)?;
        let (mut nv_exp, mut nv_cons, conf, mut age, mut prov) = self
            .estimate_transfer_with_provenance(
                TransferChannel::NvmeRead,
                req.snapshot_bytes,
                req.contention,
                now_secs,
            );
        // If no raw F3d NVMe calibration exists yet, fall back to RestoreCostModel's end-to-end
        // snapshot restore throughput when available.
        if conf.sample_count == 0
            && let Some((e2e_bps, synced_at)) = self.end_to_end_restore_bps
        {
            let eff_cont = if self.storage_runtime_degraded {
                ContentionState::Degraded
            } else {
                req.contention
            };
            let base_ms = ((req.snapshot_bytes as f64) / e2e_bps) * 1_000.0;
            nv_exp = base_ms * eff_cont.expected_latency_multiplier();
            nv_cons = (base_ms * eff_cont.conservative_multiplier()).max(nv_exp);
            age = if now_secs.is_finite() {
                (now_secs - synced_at).max(0.0)
            } else {
                f64::INFINITY
            };
            prov.source = TransferSource::ExternalProfile;
        }
        let overlap = self.learned_overlap_ratio(TransferChannel::NvmeRead, req.snapshot_bytes);
        let exposed_exp = nv_exp * (1.0 - overlap);
        let exposed_cons = (nv_cons * (1.0 - overlap * 0.5)).max(exposed_exp);
        let energy_j = self.energy.estimate_energy_j(
            TransferChannel::NvmeRead,
            req.snapshot_bytes,
            exposed_exp,
        );
        // Temporary staging coexists with the destination KV allocation until restore completes.
        let total_peak = req.snapshot_bytes.saturating_add(req.temporary_stage_bytes);
        Some(OperationCostEstimate {
            expected_latency_ms: exposed_exp,
            conservative_latency_ms: exposed_cons,
            expected_energy_j: energy_j,
            physical_memory_bytes: req.snapshot_bytes,
            temporary_peak_memory_bytes: total_peak,
            transfer_bytes: req.snapshot_bytes,
            expected_future_savings_ms: bypassed_prefill_ms,
            confidence: conf,
            measurement_age_secs: age,
            provenance: prov,
        })
    }

    /// Evaluates a phase-dependent residency transition (Arm J / E3) in the unified 9-field contract.
    pub(crate) fn estimate_phase_transition(
        &self,
        req: PhaseTransitionRequest,
        now_secs: f64,
    ) -> (OperationCostEstimate, f64) {
        let channel = if req.backing_is_nvme {
            TransferChannel::NvmeRead
        } else {
            TransferChannel::HostToDevicePcie
        };
        let (exp_ms, cons_ms, conf, age, provenance) = self.estimate_transfer_with_provenance(
            channel,
            req.migrated_bytes,
            req.contention,
            now_secs,
        );
        let energy_j = self
            .energy
            .estimate_energy_j(channel, req.migrated_bytes, exp_ms);
        let savings_ms = finite_non_neg(req.expected_turn_savings_ms).unwrap_or(f64::NAN);
        let structural_ms = finite_non_neg(req.structural_penalty_ms).unwrap_or(f64::NAN);
        let est = OperationCostEstimate {
            expected_latency_ms: exp_ms,
            conservative_latency_ms: cons_ms,
            expected_energy_j: energy_j,
            physical_memory_bytes: req.physical_memory_delta_bytes,
            temporary_peak_memory_bytes: req
                .temporary_peak_memory_bytes
                .max(req.physical_memory_delta_bytes),
            transfer_bytes: req.migrated_bytes,
            expected_future_savings_ms: savings_ms,
            confidence: conf,
            measurement_age_secs: age,
            provenance,
        };
        (est, structural_ms)
    }

    /// Checks whether eagerly pre-seeding `preseed_bytes` of hot experts during an `I -> H` decode
    /// transition clears breakeven
    /// (`expected_miss_savings_ms >= breakeven_margin * conservative_h2d_ms + min_net_gain_ms`).
    /// Automatically disables pre-seeding on slow PCIe links or short decode turns (such as Gen
    /// 1 x8 128-token replies). Enables pre-seeding on fast links or long decode phases with
    /// well-amortized calibrated H2D transfer cost.
    pub(crate) fn should_preseed_decode_cache(
        &self,
        preseed_bytes: u64,
        expected_decode_tokens: usize,
        estimated_miss_savings_ms: f64,
        breakeven_margin: f64,
        now_secs: f64,
    ) -> bool {
        if preseed_bytes == 0
            || expected_decode_tokens < 64
            || !estimated_miss_savings_ms.is_finite()
            || estimated_miss_savings_ms <= 0.0
        {
            return false;
        }
        let (_exp_ms, cons_ms, _conf, _age) = self.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            preseed_bytes,
            ContentionState::Idle,
            now_secs,
        );
        if !cons_ms.is_finite() || cons_ms <= 0.0 {
            return false;
        }
        let margin = breakeven_margin.max(1.0);
        estimated_miss_savings_ms >= cons_ms * margin + 100.0
    }

    /// Checks whether both steady-state and total temporary-peak memory requirements of `estimate`
    /// fit within `headroom` (supplied as `MemoryHeadroomInput`).
    pub(crate) fn check_memory_admission(
        estimate: &OperationCostEstimate,
        headroom: MemoryHeadroomInput,
    ) -> MemoryAdmissionOutcome {
        let steady_avail = headroom.available_with_reclaim_bytes();
        let steady_deficit = estimate.physical_memory_bytes.saturating_sub(steady_avail);
        let peak_avail = headroom.capacity_bytes.saturating_sub(
            headroom
                .committed_physical_bytes
                .saturating_add(headroom.transient_peak_bytes),
        );
        let required_peak = estimate
            .temporary_peak_memory_bytes
            .max(estimate.physical_memory_bytes);
        let peak_deficit = required_peak.saturating_sub(peak_avail);
        MemoryAdmissionOutcome {
            steady_state_fits: steady_deficit == 0,
            temporary_peak_fits: peak_deficit == 0,
            steady_deficit_bytes: steady_deficit,
            peak_deficit_bytes: peak_deficit,
        }
    }
}

fn combine_confidence(a: CalibrationConfidence, b: CalibrationConfidence) -> CalibrationConfidence {
    CalibrationConfidence {
        sample_count: a.sample_count.min(b.sample_count),
        relative_ci_width: a.relative_ci_width.max(b.relative_ci_width),
        score: a.score.min(b.score),
        degraded: a.degraded || b.degraded,
    }
}

/// Shadow-mode calibration accuracy & counterfactual decision audit counters, aligned with F3d.3's
/// `ShadowAuditCounters` metrics (`conservative_coverage`, `mean_bias_ms`, `mape`, agreements).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CostShadowAuditor {
    pub(crate) observations: u64,
    pub(crate) conservative_covered: u64,
    pub(crate) conservative_missed: u64,
    pub(crate) sum_bias_ms: f64,
    pub(crate) sum_abs_pct_err: f64,
    pub(crate) decision_agreements: u64,
    pub(crate) decision_disagreements: u64,
    pub(crate) counterfactual_savings_ms: f64,
}

impl CostShadowAuditor {
    /// Records one completed operation's actual latency against its pre-execution estimate.
    pub(crate) fn record_latency_outcome(
        &mut self,
        estimate: &OperationCostEstimate,
        actual_ms: f64,
    ) {
        if !actual_ms.is_finite()
            || actual_ms <= 0.0
            || !estimate.expected_latency_ms.is_finite()
            || !estimate.conservative_latency_ms.is_finite()
        {
            return;
        }
        let err = actual_ms - estimate.expected_latency_ms;
        let pct_err = err.abs() / actual_ms;
        if !pct_err.is_finite() {
            return;
        }
        self.observations = self.observations.saturating_add(1);
        if actual_ms <= estimate.conservative_latency_ms {
            self.conservative_covered = self.conservative_covered.saturating_add(1);
        } else {
            self.conservative_missed = self.conservative_missed.saturating_add(1);
        }
        self.sum_bias_ms += err;
        self.sum_abs_pct_err += pct_err;
    }

    /// Records a shadow decision comparison between an existing legacy policy choice (`legacy_act`)
    /// and the unified estimator's economic recommendation (`unified_act`) without changing
    /// production behavior.
    pub(crate) fn record_decision_comparison(
        &mut self,
        legacy_act: bool,
        unified_act: bool,
        estimated_net_benefit_ms: f64,
    ) {
        if legacy_act == unified_act {
            self.decision_agreements = self.decision_agreements.saturating_add(1);
        } else {
            self.decision_disagreements = self.decision_disagreements.saturating_add(1);
            if estimated_net_benefit_ms.is_finite() {
                let delta = if unified_act {
                    estimated_net_benefit_ms
                } else {
                    -estimated_net_benefit_ms
                };
                self.counterfactual_savings_ms += delta;
            }
        }
    }

    /// Fraction of observed operations where `actual_ms <= conservative_latency_ms`, in `[0.0, 1.0]`.
    pub(crate) fn conservative_coverage(&self) -> f64 {
        if self.observations == 0 {
            1.0
        } else {
            (self.conservative_covered as f64) / (self.observations as f64)
        }
    }

    /// Mean signed prediction error (`actual_ms - expected_latency_ms`).
    pub(crate) fn mean_bias_ms(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.sum_bias_ms / (self.observations as f64)
        }
    }

    /// Mean absolute percentage error (`|actual_ms - expected_latency_ms| / actual_ms`).
    pub(crate) fn mape(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.sum_abs_pct_err / (self.observations as f64)
        }
    }

    /// Decision agreement rate between legacy and unified policies, in `[0.0, 1.0]`.
    pub(crate) fn agreement_rate(&self) -> f64 {
        let total = self
            .decision_agreements
            .saturating_add(self.decision_disagreements);
        if total == 0 {
            1.0
        } else {
            (self.decision_agreements as f64) / (total as f64)
        }
    }
}

/// Admitted host RAM warming and predictive-prefetch tier plan derived from physical host spare
/// bytes and calibrated NVMe/PCIe transfer costs.
#[derive(Debug, Clone)]
pub(crate) struct RamTierPlan {
    pub(crate) warm_indices: Vec<usize>,
    pub(crate) predictive_counts: Vec<(usize, usize)>,
    pub(crate) warmed_bytes: u64,
    pub(crate) metadata_bytes: u64,
    pub(crate) admitted_bytes: u64,
    pub(crate) max_advice_bytes_per_visit: u64,
    pub(crate) break_even_precision: f64,
    pub(crate) steady_state_fits: bool,
    pub(crate) temporary_peak_fits: bool,
    pub(crate) nvme_degraded: bool,
    pub(crate) provenance: &'static str,
}

/// Caller geometry and budget constraints for [`plan_host_ram_tier`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamTierBudget {
    pub(crate) limit: u64,
    pub(crate) host_reserve: u64,
    pub(crate) experts: usize,
    pub(crate) hidden: usize,
    pub(crate) top_k: usize,
}

impl RamTierBudget {
    /// Tri-state resolution for host-RAM expert warming. Explicit `Some(0)` disables warming
    /// for rollback. Explicit `Some(n)` caps warming at `n` bytes. `None` delegates automatically
    /// to [`plan_host_ram_tier`], bounded by authoritative host spare headroom
    /// and ledger admission.
    pub(crate) const fn resolve_requested_limit(requested: Option<u64>) -> u64 {
        match requested {
            Some(limit) => limit,
            None => u64::MAX,
        }
    }
}

/// Plans host-side layer warming versus bounded predictive prefetch under `payload_spare` and
/// calibrated `estimator` costs.
pub(crate) fn plan_host_ram_tier(
    payload_spare: u64,
    estimator: &ResourceCostEstimator,
    stack_bytes: &[u64],
    budget: RamTierBudget,
) -> RamTierPlan {
    let RamTierBudget {
        limit,
        host_reserve,
        experts,
        hidden,
        top_k,
    } = budget;
    let reserve = host_reserve.min(payload_spare);
    let spendable = payload_spare.saturating_sub(reserve);
    let cap = limit.min(spendable);
    let total: u64 = stack_bytes.iter().copied().fold(0u64, u64::saturating_add);
    let hidden_u64 = hidden as u64;
    let experts_u64 = experts as u64;
    let per_layer_meta = 4u64.saturating_mul(
        hidden_u64
            .saturating_mul(experts_u64)
            .saturating_add(hidden_u64)
            .saturating_add(experts_u64),
    );
    let total_meta = per_layer_meta.saturating_mul(stack_bytes.len() as u64);
    let wave = stack_bytes
        .iter()
        .map(|&b| (b / experts_u64.max(1)).saturating_mul(top_k as u64))
        .max()
        .unwrap_or(0);

    let need_predictive_headroom = total > cap;
    let transient_peak = if need_predictive_headroom {
        total_meta.saturating_add(wave)
    } else {
        0
    };
    let headroom = MemoryHeadroomInput {
        capacity_bytes: cap,
        committed_physical_bytes: 0,
        reclaimable_bytes: 0,
        transient_peak_bytes: transient_peak,
        active_sessions: 1,
    };

    let expert_sample_bytes = stack_bytes
        .iter()
        .map(|&b| b / experts.max(1) as u64)
        .max()
        .unwrap_or(0)
        .max(1);
    let cold_nvme = estimator.estimate_expert_cold_reload(
        ColdReloadRequest {
            transfer_bytes: expert_sample_bytes,
            backing_is_nvme: true,
            async_overlapped: false,
            contention: ContentionState::Idle,
        },
        0.0,
    );
    let warm_pcie = estimator.estimate_expert_cold_reload(
        ColdReloadRequest {
            transfer_bytes: expert_sample_bytes,
            backing_is_nvme: false,
            async_overlapped: true,
            contention: ContentionState::Idle,
        },
        0.0,
    );
    let (nvme_read_ms, _, nvme_conf, _, nvme_prov) = estimator.estimate_transfer_with_provenance(
        TransferChannel::NvmeRead,
        expert_sample_bytes,
        ContentionState::Idle,
        0.0,
    );
    let stall_saved_ms = (cold_nvme.expected_latency_ms - warm_pcie.expected_latency_ms).max(0.0);
    let raw_breakeven = nvme_read_ms.max(1e-6) / (nvme_read_ms.max(1e-6) + stall_saved_ms);
    let break_even_precision = if nvme_conf.degraded {
        raw_breakeven.clamp(0.50, 0.90)
    } else {
        raw_breakeven.clamp(0.10, 0.90)
    };

    let mut running_headroom = headroom;
    let mut warm_indices = Vec::new();
    let mut warmed_bytes = 0u64;
    let mut cold_indices = Vec::new();
    let mut all_steady_ok = true;
    let mut all_peak_ok = true;

    for (idx, &bytes) in stack_bytes.iter().enumerate() {
        if bytes == 0 {
            continue;
        }
        let est = OperationCostEstimate {
            expected_latency_ms: nvme_read_ms,
            conservative_latency_ms: nvme_read_ms,
            expected_energy_j: 0.0,
            physical_memory_bytes: bytes,
            temporary_peak_memory_bytes: bytes,
            transfer_bytes: bytes,
            expected_future_savings_ms: stall_saved_ms,
            confidence: nvme_conf,
            measurement_age_secs: 0.0,
            provenance: CostProvenance {
                source: TransferSource::HardwareClassPrior,
                hardware: estimator.hardware(),
                pcie_link: estimator.observed_pcie_link(),
            },
        };
        let adm = ResourceCostEstimator::check_memory_admission(&est, running_headroom);
        all_steady_ok &= adm.steady_state_fits;
        all_peak_ok &= adm.temporary_peak_fits;
        if adm.admitted() && bytes > 0 {
            running_headroom.committed_physical_bytes = running_headroom
                .committed_physical_bytes
                .saturating_add(bytes);
            warmed_bytes = warmed_bytes.saturating_add(bytes);
            warm_indices.push(idx);
        } else {
            cold_indices.push(idx);
        }
    }

    let window = cap
        .saturating_sub(warmed_bytes)
        .saturating_sub(if cold_indices.is_empty() {
            0
        } else {
            total_meta
        });
    let count_cap = if nvme_conf.degraded {
        top_k.min(1.max(top_k / 2))
    } else {
        top_k
    };
    let mut predictive_counts = Vec::new();
    for idx in cold_indices {
        let per_expert = (stack_bytes[idx] / experts_u64.max(1)).max(1);
        let max_by_window = usize::try_from(window / per_expert).unwrap_or(usize::MAX);
        let count = count_cap.min(max_by_window);
        if count > 0 {
            predictive_counts.push((idx, count));
        }
    }
    let metadata_bytes = per_layer_meta.saturating_mul(predictive_counts.len() as u64);
    let admitted_bytes = warmed_bytes.saturating_add(metadata_bytes);

    RamTierPlan {
        warm_indices,
        predictive_counts,
        warmed_bytes,
        metadata_bytes,
        admitted_bytes,
        max_advice_bytes_per_visit: window,
        break_even_precision,
        steady_state_fits: all_steady_ok,
        temporary_peak_fits: all_peak_ok,
        nvme_degraded: nvme_conf.degraded,
        provenance: nvme_prov.source.as_str(),
    }
}

impl RamTierPlan {
    /// True for any cold expert stack still backed by NVMe rather than warmed host RAM. Also true
    /// with no cold stacks at startup, so future compacted layers read un-warmed pages.
    pub(crate) fn has_cold_nvme_backing(&self, cold_stack_count: usize) -> bool {
        cold_stack_count == 0
            || self.warm_indices.len() < cold_stack_count
            || !self.predictive_counts.is_empty()
    }

    /// Renders a structured JSON diagnostic summary of host RAM tier admission and provenance.
    pub(crate) fn summary_json(
        &self,
        non_gpu_expert_bytes: u64,
        predictive_layers: usize,
        hardware_class: HardwareClass,
    ) -> serde_json::Value {
        serde_json::json!({
            "admitted_bytes": self.admitted_bytes,
            "non_gpu_expert_bytes": non_gpu_expert_bytes,
            "warmed_bytes": self.warmed_bytes,
            "predictive_metadata_bytes": self.metadata_bytes,
            "predictive_layers": predictive_layers,
            "max_advice_bytes_per_visit": self.max_advice_bytes_per_visit,
            "break_even_precision": (self.break_even_precision * 1000.0).round() / 1000.0,
            "nvme_degraded": self.nvme_degraded,
            "steady_state_fits": self.steady_state_fits,
            "temporary_peak_fits": self.temporary_peak_fits,
            "hardware_class": format!("{hardware_class:?}"),
            "provenance": self.provenance,
        })
    }
}

/// Gates host predictive prefetch after `warmup_samples` elapse, requiring recall to meet
/// `break_even_precision`. Skips that gate for non-degraded NVMe with zero observed predictions.
pub(crate) fn should_issue_predictive_prefetch(
    samples: u64,
    hits: u64,
    total: u64,
    warmup_samples: u64,
    break_even_precision: f64,
    nvme_degraded: bool,
) -> bool {
    if samples < warmup_samples {
        return true;
    }
    if total == 0 {
        return !nvme_degraded;
    }
    (hits as f64 / total as f64) >= break_even_precision
}

/// Snapshot of live lock-free interconnect and storage transfer contention counters shared
/// across expert residency (`MoeEvictController` / `CompactedExpertStore`), KV disk spill
/// (`HostStoreDisk`), and Honeycomb session parking (`SessionParkStore`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TransferContentionSnapshot {
    pub(crate) in_flight_pcie_h2d: usize,
    pub(crate) in_flight_pcie_d2h: usize,
    pub(crate) in_flight_nvme_read: usize,
    pub(crate) in_flight_nvme_write: usize,
    pub(crate) pcie_h2d_bytes_total: u64,
    pub(crate) pcie_d2h_bytes_total: u64,
    pub(crate) nvme_read_bytes_total: u64,
    pub(crate) nvme_write_bytes_total: u64,
    pub(crate) pcie_contention_events: u64,
    pub(crate) nvme_contention_events: u64,
}

/// RAII guard for an active transfer tracked by [`SharedResourceCost`]. Decrements the matching
/// in-flight counter unconditionally on drop so cancellations and unwinds never leak contention.
#[derive(Debug)]
pub(crate) struct TransferFlightGuard<'a> {
    shared: &'a SharedResourceCost,
    channel: TransferChannel,
    observed_contention: ContentionState,
}

impl TransferFlightGuard<'_> {
    /// Live contention observed at the instant this transfer entered flight.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn observed_contention(&self) -> ContentionState {
        self.observed_contention
    }
}

impl Drop for TransferFlightGuard<'_> {
    fn drop(&mut self) {
        self.shared.end_transfer(self.channel);
    }
}

/// Owned completion-bound RAII guard for asynchronous transfers tracked by [`SharedResourceCost`].
///
/// Stored directly inside asynchronous DMA ring slots so in-flight PCIe/NVMe telemetry spans
/// actual hardware completion (`DeviceEvent` wait/query, drain, or `Drop`) rather than host
/// submission/return.
#[derive(Debug)]
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "stored in CUDA asynchronous DMA ring slots for completion-bound flight tracking"
    )
)]
pub(crate) struct OwnedTransferFlightGuard {
    shared: Arc<SharedResourceCost>,
    channel: TransferChannel,
    observed_contention: ContentionState,
}

#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "stored in CUDA asynchronous DMA ring slots for completion-bound flight tracking"
    )
)]
impl OwnedTransferFlightGuard {
    /// Live contention observed at the instant this transfer entered flight.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn observed_contention(&self) -> ContentionState {
        self.observed_contention
    }
}

impl Drop for OwnedTransferFlightGuard {
    fn drop(&mut self) {
        self.shared.end_transfer(self.channel);
    }
}

/// Per-device shared handle unifying [`ResourceCostEstimator`] calibration with lock-free
/// in-flight PCIe and NVMe contention counters across expert staging, KV disk spill, and
/// Honeycomb session park/restore.
#[derive(Debug)]
pub(crate) struct SharedResourceCost {
    estimator: Mutex<ResourceCostEstimator>,
    origin: Instant,
    storage_degraded: AtomicBool,
    in_flight_pcie_h2d: AtomicUsize,
    in_flight_pcie_d2h: AtomicUsize,
    in_flight_nvme_read: AtomicUsize,
    in_flight_nvme_write: AtomicUsize,
    pcie_h2d_bytes_total: AtomicU64,
    pcie_d2h_bytes_total: AtomicU64,
    nvme_read_bytes_total: AtomicU64,
    nvme_write_bytes_total: AtomicU64,
    pcie_contention_events: AtomicU64,
    nvme_contention_events: AtomicU64,
}

impl SharedResourceCost {
    /// Resolves the compile-time default [`HardwareClass`] for this host build.
    pub(crate) const fn default_hardware_class() -> HardwareClass {
        #[cfg(all(
            target_os = "macos",
            target_arch = "aarch64",
            any(feature = "native-mlx", feature = "native-metal")
        ))]
        {
            HardwareClass::UnifiedMlx
        }
        #[cfg(all(
            feature = "native-cuda",
            not(all(
                target_os = "macos",
                target_arch = "aarch64",
                any(feature = "native-mlx", feature = "native-metal")
            ))
        ))]
        {
            HardwareClass::DiscreteCuda
        }
        #[cfg(not(any(
            feature = "native-cuda",
            all(
                target_os = "macos",
                target_arch = "aarch64",
                any(feature = "native-mlx", feature = "native-metal")
            )
        )))]
        {
            HardwareClass::CpuHost
        }
    }

    pub(crate) fn new(hardware: HardwareClass) -> Self {
        Self {
            estimator: Mutex::new(ResourceCostEstimator::new(hardware)),
            origin: Instant::now(),
            storage_degraded: AtomicBool::new(false),
            in_flight_pcie_h2d: AtomicUsize::new(0),
            in_flight_pcie_d2h: AtomicUsize::new(0),
            in_flight_nvme_read: AtomicUsize::new(0),
            in_flight_nvme_write: AtomicUsize::new(0),
            pcie_h2d_bytes_total: AtomicU64::new(0),
            pcie_d2h_bytes_total: AtomicU64::new(0),
            nvme_read_bytes_total: AtomicU64::new(0),
            nvme_write_bytes_total: AtomicU64::new(0),
            pcie_contention_events: AtomicU64::new(0),
            nvme_contention_events: AtomicU64::new(0),
        }
    }

    pub(crate) fn shared(hardware: HardwareClass) -> Arc<Self> {
        Arc::new(Self::new(hardware))
    }

    #[inline]
    fn elapsed_secs(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    #[inline]
    fn is_nvme_channel(channel: TransferChannel) -> bool {
        matches!(
            channel,
            TransferChannel::NvmeRead | TransferChannel::NvmeWrite
        )
    }

    fn channel_counter(&self, channel: TransferChannel) -> &AtomicUsize {
        match channel {
            TransferChannel::HostToDevicePcie
            | TransferChannel::PeerLink
            | TransferChannel::UnifiedCopy => &self.in_flight_pcie_h2d,
            TransferChannel::DeviceToHostPcie => &self.in_flight_pcie_d2h,
            TransferChannel::NvmeRead => &self.in_flight_nvme_read,
            TransferChannel::NvmeWrite => &self.in_flight_nvme_write,
        }
    }

    fn record_channel_bytes(&self, channel: TransferChannel, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let target = match channel {
            TransferChannel::HostToDevicePcie
            | TransferChannel::PeerLink
            | TransferChannel::UnifiedCopy => &self.pcie_h2d_bytes_total,
            TransferChannel::DeviceToHostPcie => &self.pcie_d2h_bytes_total,
            TransferChannel::NvmeRead => &self.nvme_read_bytes_total,
            TransferChannel::NvmeWrite => &self.nvme_write_bytes_total,
        };
        target.fetch_add(bytes, Ordering::Relaxed);
    }

    fn enter_transfer(&self, channel: TransferChannel) -> ContentionState {
        self.channel_counter(channel).fetch_add(1, Ordering::AcqRel);
        let domain_in_flight = if Self::is_nvme_channel(channel) {
            self.in_flight_nvme_read.load(Ordering::Acquire)
                + self.in_flight_nvme_write.load(Ordering::Acquire)
        } else {
            self.in_flight_pcie_h2d.load(Ordering::Acquire)
                + self.in_flight_pcie_d2h.load(Ordering::Acquire)
        };
        let other_in_flight = domain_in_flight.saturating_sub(1);
        if other_in_flight > 0 {
            if Self::is_nvme_channel(channel) {
                self.nvme_contention_events.fetch_add(1, Ordering::Relaxed);
            } else {
                self.pcie_contention_events.fetch_add(1, Ordering::Relaxed);
            }
        }
        if Self::is_nvme_channel(channel) && self.is_storage_degraded() {
            ContentionState::Degraded
        } else if other_in_flight >= 2 {
            ContentionState::Contended
        } else if other_in_flight == 1 {
            ContentionState::Moderate
        } else {
            ContentionState::Idle
        }
    }

    /// Registers a physical transfer on `channel` and returns a drop guard that clears the
    /// in-flight counter unconditionally. With another transfer already active on the
    /// same physical transport domain (PCIe or NVMe), increments the corresponding contention
    /// event counter and classifies the observed [`ContentionState`].
    pub(crate) fn begin_transfer(&self, channel: TransferChannel) -> TransferFlightGuard<'_> {
        let observed_contention = self.enter_transfer(channel);
        TransferFlightGuard {
            shared: self,
            channel,
            observed_contention,
        }
    }

    /// Owned variant of [`Self::begin_transfer`] for asynchronous DMA slots whose hardware
    /// completion outlives the host enqueue call.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by CUDA asynchronous DMA ring slots for completion-bound flight tracking"
        )
    )]
    pub(crate) fn begin_transfer_owned(
        self: &Arc<Self>,
        channel: TransferChannel,
    ) -> OwnedTransferFlightGuard {
        let observed_contention = self.enter_transfer(channel);
        OwnedTransferFlightGuard {
            shared: Arc::clone(self),
            channel,
            observed_contention,
        }
    }

    fn end_transfer(&self, channel: TransferChannel) {
        let counter = self.channel_counter(channel);
        let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some(cur.saturating_sub(1))
        });
    }

    /// Lock-free live contention state on `channel`'s transport domain, combining shared
    /// in-flight transfers with any caller-local `extra_in_flight` concurrency and degradation.
    pub(crate) fn live_contention(
        &self,
        channel: TransferChannel,
        extra_in_flight: usize,
        local_degraded: bool,
    ) -> ContentionState {
        let is_nvme = Self::is_nvme_channel(channel);
        if local_degraded || (is_nvme && self.is_storage_degraded()) {
            return ContentionState::Degraded;
        }
        let shared_in_flight = if is_nvme {
            self.in_flight_nvme_read.load(Ordering::Acquire)
                + self.in_flight_nvme_write.load(Ordering::Acquire)
        } else {
            self.in_flight_pcie_h2d.load(Ordering::Acquire)
                + self.in_flight_pcie_d2h.load(Ordering::Acquire)
        };
        let total = shared_in_flight.saturating_add(extra_in_flight);
        if total >= 2 {
            ContentionState::Contended
        } else if total == 1 {
            ContentionState::Moderate
        } else {
            ContentionState::Idle
        }
    }

    /// Lock-free check whether shared F3d/NVMe calibration currently marks storage degraded.
    pub(crate) fn is_storage_degraded(&self) -> bool {
        self.storage_degraded.load(Ordering::Acquire)
    }

    /// Lock-free snapshot of in-flight counts, cumulative transferred bytes, and contention events.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn snapshot_telemetry(&self) -> TransferContentionSnapshot {
        TransferContentionSnapshot {
            in_flight_pcie_h2d: self.in_flight_pcie_h2d.load(Ordering::Acquire),
            in_flight_pcie_d2h: self.in_flight_pcie_d2h.load(Ordering::Acquire),
            in_flight_nvme_read: self.in_flight_nvme_read.load(Ordering::Acquire),
            in_flight_nvme_write: self.in_flight_nvme_write.load(Ordering::Acquire),
            pcie_h2d_bytes_total: self.pcie_h2d_bytes_total.load(Ordering::Relaxed),
            pcie_d2h_bytes_total: self.pcie_d2h_bytes_total.load(Ordering::Relaxed),
            nvme_read_bytes_total: self.nvme_read_bytes_total.load(Ordering::Relaxed),
            nvme_write_bytes_total: self.nvme_write_bytes_total.load(Ordering::Relaxed),
            pcie_contention_events: self.pcie_contention_events.load(Ordering::Relaxed),
            nvme_contention_events: self.nvme_contention_events.load(Ordering::Relaxed),
        }
    }

    /// Records a completed transfer into the shared [`ResourceCostEstimator`] using the provided
    /// contention or the live lock-free contention state, and accumulates transferred bytes.
    pub(crate) fn record_transfer(
        &self,
        channel: TransferChannel,
        bytes: u64,
        elapsed_ms: f64,
        contention: Option<ContentionState>,
    ) {
        self.record_channel_bytes(channel, bytes);
        let resolved = contention.unwrap_or_else(|| self.live_contention(channel, 0, false));
        let now_secs = self.elapsed_secs();
        let mut est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.record_transfer(channel, bytes, elapsed_ms, resolved, now_secs);
    }

    pub(crate) fn record_transfer_overlap(
        &self,
        channel: TransferChannel,
        bytes: u64,
        overlap_ratio: f64,
    ) {
        let mut est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.record_transfer_overlap(channel, bytes, overlap_ratio);
    }

    /// Authoritative F3d storage profile ingestion (called only by `HostStoreDisk`). Updates the
    /// lock-free `storage_degraded` flag alongside the shared estimator's storage calibration.
    pub(crate) fn ingest_authoritative_storage_profile(&self, input: StorageCalibrationInput) {
        let now_secs = self.elapsed_secs();
        self.storage_degraded
            .store(input.runtime_degraded, Ordering::Release);
        let mut est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.ingest_storage_profile(input, now_secs);
    }

    pub(crate) fn sync_from_restore_cost_model(&self, model: &RestoreCostModel) {
        let now_secs = self.elapsed_secs();
        let mut est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.sync_from_restore_cost_model(model, now_secs);
    }

    pub(crate) fn observe_pcie_link(&self, link: Option<PcieLinkState>) -> bool {
        let mut est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.observe_pcie_link(link)
    }

    /// Production query path over the shared calibrated [`ResourceCostEstimator`] for directed
    /// transfer latency estimates (`expected_ms`, `conservative_ms`, `confidence`, `age_secs`).
    pub(crate) fn estimate_transfer_ms(
        &self,
        channel: TransferChannel,
        bytes: u64,
        contention: ContentionState,
    ) -> (f64, f64, CalibrationConfidence, f64) {
        let now_secs = self.elapsed_secs();
        let est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.estimate_transfer_ms(channel, bytes, contention, now_secs)
    }

    /// Production query path over the shared calibrated [`ResourceCostEstimator`] for expert cold
    /// reload cost estimates (incorporating F3d NVMe and Honeycomb PCIe calibration).
    pub(crate) fn estimate_expert_cold_reload(
        &self,
        req: ColdReloadRequest,
    ) -> OperationCostEstimate {
        let now_secs = self.elapsed_secs();
        let est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.estimate_expert_cold_reload(req, now_secs)
    }

    /// Production query path over the shared calibrated [`ResourceCostEstimator`] for expert
    /// replacement cost estimates and disruption bounds.
    pub(crate) fn estimate_expert_replacement(
        &self,
        req: ExpertReplacementRequest,
    ) -> (OperationCostEstimate, f64) {
        let now_secs = self.elapsed_secs();
        let est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        est.estimate_expert_replacement(req, now_secs)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_estimator<R>(&self, f: impl FnOnce(&ResourceCostEstimator) -> R) -> R {
        let est = self.estimator.lock().unwrap_or_else(|e| e.into_inner());
        f(&est)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recurrent_pass_costs_its_measured_latency_and_state_and_claims_no_saving() {
        let pass = OperationCostEstimate::recurrent_pass(1.5, 2.1, 8, 1 << 20).unwrap();
        assert_eq!(pass.expected_latency_ms, 1.5);
        assert_eq!(pass.conservative_latency_ms, 2.1);
        assert_eq!(pass.physical_memory_bytes, 1 << 20);
        assert_eq!(pass.transfer_bytes, 0);
        assert_eq!(pass.confidence.sample_count, 8);
        assert!(
            pass.net_benefit_ms(0.0) < 0.0,
            "no saving before an evaluation"
        );
        assert_eq!(
            OperationCostEstimate::recurrent_pass(1.5, 1.4, 8, 0)
                .unwrap()
                .conservative_latency_ms,
            1.5
        );
        assert!(OperationCostEstimate::recurrent_pass(f64::NAN, 2.1, 8, 0).is_none());
        assert!(OperationCostEstimate::recurrent_pass(1.5, 2.1, 0, 0).is_none());
    }

    #[test]
    fn scoped_calibration_separates_channels_buckets_and_contention_with_zero_overhead_bias() {
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        for i in 0..8 {
            let t = 10.0 + i as f64;
            est.record_transfer(
                TransferChannel::HostToDevicePcie,
                2_000_000,
                0.10, // 20 GB/s end-to-end
                ContentionState::Idle,
                t,
            );
            est.record_transfer(
                TransferChannel::NvmeRead,
                16_000_000,
                8.00, // 2 GB/s end-to-end
                ContentionState::Idle,
                t,
            );
            est.record_transfer(
                TransferChannel::HostToDevicePcie,
                2_000_000,
                0.25, // 8 GB/s contended
                ContentionState::Contended,
                t,
            );
        }
        let (h2d_idle, h2d_idle_cons, h2d_conf, age) = est.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            2_000_000,
            ContentionState::Idle,
            20.0,
        );
        let (nvme_idle, _, _, _) = est.estimate_transfer_ms(
            TransferChannel::NvmeRead,
            16_000_000,
            ContentionState::Idle,
            20.0,
        );
        let (h2d_contended, _, _, _) = est.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            2_000_000,
            ContentionState::Contended,
            20.0,
        );
        // Zero systematic bias: calibrated 2 MiB @ 0.10 ms predicts exactly ~0.10 ms.
        assert!((h2d_idle - 0.10).abs() < 1e-6, "got {h2d_idle}");
        assert!(h2d_idle_cons >= h2d_idle);
        assert!((nvme_idle - 8.0).abs() < 1e-6, "got {nvme_idle}");
        assert!((h2d_contended - 0.25).abs() < 1e-6, "got {h2d_contended}");
        assert_eq!(h2d_conf.sample_count, 8);
        assert!(h2d_conf.score > 0.5);
        assert!((age - 3.0).abs() < 1e-6);
    }

    #[test]
    fn expert_replacement_economics_accounts_for_overlap_disruption_and_fails_closed_on_nan() {
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        for i in 0..16 {
            est.record_transfer(
                TransferChannel::HostToDevicePcie,
                2_000_000,
                0.10,
                ContentionState::Idle,
                i as f64,
            );
        }
        let base_req = ExpertReplacementRequest {
            expert_bytes: 2_000_000,
            host_stage_bytes: 2_000_000,
            hot_reloads_per_epoch: 5.0,
            cold_reloads_per_epoch: 0.2,
            payback_epochs: 2.0,
            backing_is_nvme: false,
            async_cold_staging_active: false,
            contention: ContentionState::Idle,
            active_sessions: 1,
            sync_disruption_base_ms: 0.05,
        };
        let (est_no_ov, dis_no_ov) = est.estimate_expert_replacement(base_req, 16.0);
        assert_eq!(est_no_ov.physical_memory_bytes, 0);
        assert_eq!(est_no_ov.temporary_peak_memory_bytes, 2_000_000);
        assert!(est_no_ov.expected_energy_j > 0.0);
        assert!(est_no_ov.is_economically_beneficial(dis_no_ov, 0.05, 0.5));

        // NaN disruption or negative payback must fail closed (never flip sign or turn NaN->0).
        let (est_nan, dis_nan) = est.estimate_expert_replacement(
            ExpertReplacementRequest {
                sync_disruption_base_ms: f64::NAN,
                ..base_req
            },
            16.0,
        );
        assert!(dis_nan.is_nan());
        assert!(!est_nan.is_economically_beneficial(dis_nan, 0.0, 0.0));

        let (est_neg, dis_neg) = est.estimate_expert_replacement(
            ExpertReplacementRequest {
                hot_reloads_per_epoch: 0.1,
                cold_reloads_per_epoch: 5.0,
                payback_epochs: -2.0,
                ..base_req
            },
            16.0,
        );
        assert_eq!(est_neg.expected_future_savings_ms, 0.0);
        assert!(!est_neg.is_economically_beneficial(dis_neg, 0.0, 0.0));

        for _ in 0..16 {
            est.record_transfer_overlap(TransferChannel::HostToDevicePcie, 2_000_000, 0.90);
        }
        let overlapped_req = ExpertReplacementRequest {
            async_cold_staging_active: true,
            active_sessions: 8,
            sync_disruption_base_ms: 0.20,
            ..base_req
        };
        let (est_ov, dis_ov) = est.estimate_expert_replacement(overlapped_req, 16.0);
        assert!(est_ov.expected_future_savings_ms < est_no_ov.expected_future_savings_ms * 0.25);
        assert!(!est_ov.is_economically_beneficial(dis_ov, 0.05, 0.5));
    }

    #[test]
    fn bridges_f3d_storage_profile_staleness_degradation_and_resource_ledger_headroom() {
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        // Preserves startup staleness even when `now_secs < read_age_secs` and respects Small bucket.
        est.ingest_storage_profile(
            StorageCalibrationInput {
                seq_read_bps: 3.0e9,
                seq_read_p95_bps: Some(2.4e9),
                seq_read_samples: 20,
                read_age_secs: 600.0,
                write_bps: Some(1.8e9),
                h2d_bps: Some(20.0e9),
                d2h_bps: Some(18.0e9),
                learned_overlap: Some(0.40),
                runtime_degraded: false,
                payload_bytes_hint: 32 << 20,
            },
            10.0,
        );
        let (_, _, conf, age) = est.estimate_transfer_ms(
            TransferChannel::NvmeRead,
            32 << 20,
            ContentionState::Idle,
            10.0,
        );
        assert!(
            (age - 600.0).abs() < 1e-6,
            "startup staleness must be preserved (got {age})"
        );
        assert!(
            conf.relative_ci_width < 0.20,
            "20-sample external profile must tighten CI"
        );

        // Bulk prefill (>= 512) must NOT fall back to small-delta prefill calibration.
        let mut rcm_small_only = RestoreCostModel::default();
        rcm_small_only.record_prefill_sample(64, 50.0);
        est.sync_from_restore_cost_model(&rcm_small_only, 10.0);
        assert!(
            est.estimate_kv_restore(
                KvRestoreRequest {
                    total_prompt_tokens: 4096,
                    ram_best_len: 0,
                    candidate_key_len: 3072,
                    snapshot_bytes: 32 << 20,
                    temporary_stage_bytes: 16 << 20,
                    contention: ContentionState::Idle,
                },
                10.0,
            )
            .is_none(),
            "bulk prefill must require bulk calibration"
        );

        let mut rcm = RestoreCostModel::default();
        rcm.record_prefill_sample(1024, 250.0);
        rcm.record_restore_sample(32 << 20, 20.0);
        est.sync_from_restore_cost_model(&rcm, 10.0);

        let kv_est = est
            .estimate_kv_restore(
                KvRestoreRequest {
                    total_prompt_tokens: 4096,
                    ram_best_len: 0,
                    candidate_key_len: 3072,
                    snapshot_bytes: 32 << 20,
                    temporary_stage_bytes: 16 << 20,
                    contention: ContentionState::Idle,
                },
                10.0,
            )
            .expect("calibrated restore estimate");
        assert!(kv_est.expected_future_savings_ms > 700.0);
        assert_eq!(kv_est.temporary_peak_memory_bytes, 48 << 20);
        assert!(kv_est.is_economically_beneficial(0.0, 10.0, 0.35));

        // ResourceCostEstimator headroom checks combined peak (48 MiB) against free above transient peak.
        let tight = MemoryHeadroomInput {
            capacity_bytes: 24 << 30,
            committed_physical_bytes: (24 << 30) - (40 << 20),
            reclaimable_bytes: 64 << 20,
            transient_peak_bytes: 12 << 20,
            active_sessions: 4,
        };
        let adm = ResourceCostEstimator::check_memory_admission(&kv_est, tight);
        assert!(adm.steady_state_fits);
        assert!(!adm.temporary_peak_fits);
        assert_eq!(adm.peak_deficit_bytes, 20 << 20);

        // Runtime degradation on F3d profile must apply even when caller passes ContentionState::Idle.
        est.ingest_storage_profile(
            StorageCalibrationInput {
                seq_read_bps: 400.0e6,
                seq_read_p95_bps: Some(250.0e6),
                seq_read_samples: 10,
                read_age_secs: 1.0,
                runtime_degraded: true,
                payload_bytes_hint: 32 << 20,
                ..Default::default()
            },
            20.0,
        );
        let (deg_ms, _, deg_conf, _) = est.estimate_transfer_ms(
            TransferChannel::NvmeRead,
            32 << 20,
            ContentionState::Idle,
            20.0,
        );
        assert!(deg_conf.degraded);
        assert!(
            deg_ms > 70.0,
            "degraded NVMe rate must override Idle query (got {deg_ms} ms)"
        );
    }

    #[test]
    fn shadow_auditor_tracks_coverage_bias_mape_and_counterfactual_savings() {
        let mut audit = CostShadowAuditor::default();
        let est = OperationCostEstimate {
            expected_latency_ms: 10.0,
            conservative_latency_ms: 14.0,
            expected_future_savings_ms: 25.0,
            ..Default::default()
        };
        audit.record_latency_outcome(&est, 12.0);
        audit.record_latency_outcome(&est, 16.0);
        assert_eq!(audit.observations, 2);
        assert!((audit.conservative_coverage() - 0.5).abs() < 1e-9);
        assert!((audit.mean_bias_ms() - 4.0).abs() < 1e-9);
        assert!((audit.mape() - ((2.0 / 12.0 + 6.0 / 16.0) / 2.0)).abs() < 1e-9);

        audit.record_decision_comparison(true, true, 15.0);
        audit.record_decision_comparison(false, true, 15.0);
        audit.record_decision_comparison(true, false, -8.0);
        assert_eq!(audit.decision_agreements, 1);
        assert_eq!(audit.decision_disagreements, 2);
        assert!((audit.agreement_rate() - (1.0 / 3.0)).abs() < 1e-9);
        assert!((audit.counterfactual_savings_ms - 23.0).abs() < 1e-9);
    }

    #[test]
    fn shadow_flag_parser_fails_closed() {
        assert!(!parse_bool_flag(COST_MODEL_SHADOW_VAR, "0").unwrap());
        assert!(parse_bool_flag(COST_MODEL_SHADOW_VAR, "true").unwrap());
        assert!(parse_bool_flag(COST_MODEL_SHADOW_VAR, "maybe").is_err());
    }

    #[test]
    fn pcie_link_change_invalidates_pcie_calibration_only() {
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        assert!(!est.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8
        })));
        est.record_transfer(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            1000.0,
            ContentionState::Idle,
            10.0,
        );
        est.record_transfer(
            TransferChannel::NvmeRead,
            1 << 30,
            500.0,
            ContentionState::Idle,
            10.0,
        );
        // Same link must not invalidate calibration.
        assert!(!est.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8
        })));
        let (_, _, h2d_before, _) = est.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            12.0,
        );
        assert_eq!(h2d_before.sample_count, 1);

        // Negotiated link upshifts Gen 1 -> Gen 4: PCIe calibration clears, NVMe stays intact.
        assert!(est.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 8
        })));
        let (_, _, h2d_after, _) = est.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            15.0,
        );
        let (_, _, nvme_after, _) = est.estimate_transfer_ms(
            TransferChannel::NvmeRead,
            1 << 30,
            ContentionState::Idle,
            15.0,
        );
        assert_eq!(h2d_after.sample_count, 0);
        assert_eq!(nvme_after.sample_count, 1);

        est.record_transfer(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            80.0,
            ContentionState::Idle,
            16.0,
        );
        assert!(est.observe_pcie_link(None));
        assert!(!est.observe_pcie_link(None));
        let (_, _, confidence, _, provenance) = est.estimate_transfer_with_provenance(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            17.0,
        );
        assert_eq!(confidence.sample_count, 0);
        assert_eq!(provenance.pcie_link, None);
        assert_eq!(provenance.source, TransferSource::HardwareClassPrior);
        let (_, _, nvme_without_link, _) = est.estimate_transfer_ms(
            TransferChannel::NvmeRead,
            1 << 30,
            ContentionState::Idle,
            17.0,
        );
        assert_eq!(nvme_without_link.sample_count, 1);
    }

    #[test]
    fn adaptive_preseed_rejects_slow_pcie_short_decode_and_admits_fast_pcie_long_decode() {
        let mut slow = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        slow.record_transfer(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            1_000.0, // ~1.0 GB/s (Gen 1 x8)
            ContentionState::Idle,
            10.0,
        );
        // 1 GiB preseed on 1 GB/s link (~1000 ms transfer) cannot amortize ~350 ms savings.
        assert!(!slow.should_preseed_decode_cache(1 << 30, 128, 350.0, 1.25, 12.0));

        let mut fast = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        fast.record_transfer(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            100.0, // ~10.0 GB/s (Gen 4 x8)
            ContentionState::Idle,
            10.0,
        );
        // Same 1 GiB preseed on 10 GB/s link (~100 ms transfer) easily clears 500 ms savings.
        assert!(fast.should_preseed_decode_cache(1 << 30, 512, 500.0, 1.25, 12.0));
    }

    #[test]
    fn integrated_cuda_weights_travel_at_the_measured_pinned_rate_before_calibration() {
        // 11275075584 bytes promoted in 23756.3 ms on the AGX Xavier (lane
        // 435cf0c8df/decode-slowdown-65); the discrete prior made the first estimate 37.3 times
        // too fast.
        let bytes = 11_275_075_584;
        let integrated = ResourceCostEstimator::new(HardwareClass::DiscreteCuda)
            .with_hardware(HardwareClass::cuda(true));
        let discrete = ResourceCostEstimator::new(HardwareClass::cuda(false));
        let (exp_ms, cons_ms, confidence, age_secs) = integrated.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            bytes,
            ContentionState::Idle,
            0.0,
        );
        assert_eq!(confidence.score, PRIOR_CONFIDENCE_SCORE);
        assert!(age_secs.is_infinite(), "a prior has no sample age");
        assert!((22_550.0..=22_551.0).contains(&exp_ms), "{exp_ms}");
        assert!(cons_ms >= 23_756.3, "{cons_ms}");
        let (discrete_ms, ..) = discrete.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            bytes,
            ContentionState::Idle,
            0.0,
        );
        assert!(discrete_ms < exp_ms / 31.0, "{discrete_ms}");
        assert_eq!(HardwareClass::cuda(true), HardwareClass::IntegratedCuda);
    }

    #[test]
    fn warm_upload_prior_follows_the_link_then_the_class() {
        let gib = 1024.0 * 1024.0 * 1024.0;
        assert_eq!(
            warm_upload_prior_gib_s(None, HardwareClass::DiscreteCuda),
            6.0
        );
        let integrated = warm_upload_prior_gib_s(None, HardwareClass::IntegratedCuda);
        assert!((integrated - INTEGRATED_CUDA_WARM_BPS / gib).abs() < 1e-12);
        assert_eq!(
            warm_upload_prior_gib_s(
                Some(PcieLinkState {
                    generation: 4,
                    width: 16
                }),
                HardwareClass::DiscreteCuda
            ),
            22.4e9 / gib
        );
    }

    #[test]
    fn degraded_pcie_topology_drives_uncalibrated_prior_and_post_invalidation_fallback() {
        // Degraded laptop link (PCIe Gen1 x8 -> 1.44 GB/s) vs full Gen4 x8 (11.20 GB/s):
        // before online samples arrive, and immediately after link-change invalidation,
        // uncalibrated estimates must reflect the observed device topology rather than generic
        // DiscreteCuda class constants.
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        assert!(!est.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8,
        })));
        let (slow_exp_ms, slow_cons_ms, slow_conf, _, slow_prov) = est
            .estimate_transfer_with_provenance(
                TransferChannel::HostToDevicePcie,
                1 << 30,
                ContentionState::Idle,
                1.0,
            );
        assert_eq!(slow_conf.sample_count, 0);
        assert_eq!(slow_prov.source, TransferSource::PcieTopologyPrior);
        assert_eq!(
            slow_prov.pcie_link,
            Some(PcieLinkState {
                generation: 1,
                width: 8
            })
        );
        // 1 GiB / (1.44e9 B/s) * 1000 = 745.65 ms + base launch overhead.
        assert!(
            slow_exp_ms > 740.0 && slow_exp_ms < 760.0,
            "Gen1 x8 prior expected ~745.65 ms, got {slow_exp_ms}"
        );
        assert!(slow_cons_ms >= slow_exp_ms);

        // Record a fast sample, then observe link upshift to Gen4 x8 (11.20 GB/s):
        // switches provenance to MeasuredExact while valid, then invalidates stale PCIe sample and
        // immediately reverts provenance to PcieTopologyPrior(Gen4 x8, ~95.87 ms).
        est.record_transfer(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            700.0,
            ContentionState::Idle,
            2.0,
        );
        let (_, _, mid_conf, _, mid_prov) = est.estimate_transfer_with_provenance(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            2.5,
        );
        assert_eq!(mid_conf.sample_count, 1);
        assert_eq!(mid_prov.source, TransferSource::MeasuredExact);
        assert!(est.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 8,
        })));
        let (fast_exp_ms, _, fast_conf, _, fast_prov) = est.estimate_transfer_with_provenance(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            3.0,
        );
        assert_eq!(fast_conf.sample_count, 0);
        assert_eq!(fast_prov.source, TransferSource::PcieTopologyPrior);
        assert_eq!(
            fast_prov.pcie_link,
            Some(PcieLinkState {
                generation: 4,
                width: 8
            })
        );
        // 1 GiB / (11.20e9 B/s) * 1000 = 95.87 ms + base launch overhead.
        assert!(
            fast_exp_ms > 93.0 && fast_exp_ms < 105.0,
            "Gen4 x8 prior expected ~95.87 ms, got {fast_exp_ms}"
        );
        assert!(slow_exp_ms > fast_exp_ms * 7.0);
        // Integrated CUDA ignores PCIe link overrides in cost estimation and keeps HardwareClassPrior.
        assert_eq!(
            active_pcie_link_for(HardwareClass::IntegratedCuda, None),
            None
        );
        let integrated = ResourceCostEstimator::new(HardwareClass::IntegratedCuda);
        let (_, _, int_conf, _, int_prov) = integrated.estimate_transfer_with_provenance(
            TransferChannel::HostToDevicePcie,
            1 << 30,
            ContentionState::Idle,
            0.0,
        );
        assert_eq!(int_conf.sample_count, 0);
        assert_eq!(int_prov.source, TransferSource::HardwareClassPrior);
        assert_eq!(int_prov.hardware, HardwareClass::IntegratedCuda);
        assert_eq!(int_prov.pcie_link, None);

        // IntegratedCuda ignores PCIe link overrides and zero-byte checks report DirectOrZeroCost
        // with no PCIe link attribution.
        let mut int_mut = ResourceCostEstimator::new(HardwareClass::IntegratedCuda);
        assert!(!int_mut.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        assert_eq!(int_mut.observed_pcie_link(), None);
        let (_, _, _, _, zero_prov) = est.estimate_transfer_with_provenance(
            TransferChannel::HostToDevicePcie,
            0,
            ContentionState::Idle,
            4.0,
        );
        assert_eq!(zero_prov.source, TransferSource::DirectOrZeroCost);
        assert_eq!(zero_prov.pcie_link, None);
    }

    #[test]
    fn ram_tier_plan_enforces_host_headroom_and_degraded_nvme_breakeven() {
        let payload_spare = 96 << 20;
        let stack_bytes = vec![40 << 20; 4]; // 160 MiB > 96 MiB payload spare
        let mut estimator = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        let budget = RamTierBudget {
            limit: u64::MAX,
            host_reserve: 0,
            experts: 64,
            hidden: 256,
            top_k: 4,
        };
        let plan_idle = plan_host_ram_tier(payload_spare, &estimator, &stack_bytes, budget);
        assert!(
            plan_idle.warm_indices.len() < 4,
            "partial fit must warm only admitted stacks ({:?})",
            plan_idle.warm_indices
        );
        assert!(
            !plan_idle.predictive_counts.is_empty(),
            "overflow stacks must fall back to predictive prefetch within headroom"
        );
        assert!(plan_idle.admitted_bytes <= payload_spare);
        assert!(plan_idle.break_even_precision >= 0.10 && plan_idle.break_even_precision <= 0.90);

        estimator.ingest_storage_profile(
            StorageCalibrationInput {
                seq_read_bps: 350.0e6,
                seq_read_p95_bps: Some(150.0e6),
                seq_read_samples: 8,
                write_bps: None,
                h2d_bps: Some(16.0e9),
                d2h_bps: None,
                learned_overlap: None,
                read_age_secs: 0.0,
                runtime_degraded: true,
                payload_bytes_hint: 1 << 20,
            },
            1.0,
        );
        let plan_degraded = plan_host_ram_tier(payload_spare, &estimator, &stack_bytes, budget);
        assert!(plan_degraded.nvme_degraded);
        assert!(
            plan_degraded.break_even_precision >= 0.50,
            "degraded NVMe must raise precision gate (got {})",
            plan_degraded.break_even_precision
        );
        for &(_, cnt) in &plan_degraded.predictive_counts {
            assert!(cnt <= 2, "degraded NVMe must cap fanout (got {cnt})");
        }

        // Zero-byte stack entries must neither be warmed nor scheduled for predictive prefetch.
        let plan_with_zero = plan_host_ram_tier(
            payload_spare,
            &estimator,
            &[40 << 20, 0, 40 << 20, 40 << 20],
            budget,
        );
        assert!(!plan_with_zero.warm_indices.contains(&1));
        assert!(
            plan_with_zero
                .predictive_counts
                .iter()
                .all(|&(idx, _)| idx != 1)
        );
    }

    #[test]
    fn predictive_prefetch_throttles_below_breakeven_and_recovers() {
        assert!(should_issue_predictive_prefetch(0, 0, 0, 32, 0.50, false));
        assert!(should_issue_predictive_prefetch(31, 0, 62, 32, 0.50, false));
        assert!(!should_issue_predictive_prefetch(
            32, 0, 64, 32, 0.50, false
        ));
        assert!(should_issue_predictive_prefetch(
            96, 128, 192, 32, 0.50, false
        ));
        assert!(!should_issue_predictive_prefetch(32, 0, 0, 32, 0.50, true));
        assert!(should_issue_predictive_prefetch(32, 0, 0, 32, 0.50, false));
    }

    #[test]
    fn ram_tier_requested_limit_resolves_tristate_auto_and_rollback() {
        assert_eq!(RamTierBudget::resolve_requested_limit(None), u64::MAX);
        assert_eq!(RamTierBudget::resolve_requested_limit(Some(0)), 0);
        assert_eq!(
            RamTierBudget::resolve_requested_limit(Some(4 << 30)),
            4 << 30
        );
    }

    #[test]
    fn shared_resource_cost_tracks_lock_free_contention_unwind_safety_and_calibration() {
        let shared = SharedResourceCost::shared(HardwareClass::DiscreteCuda);
        assert_eq!(
            shared.live_contention(TransferChannel::HostToDevicePcie, 0, false),
            ContentionState::Idle
        );
        assert_eq!(
            shared.live_contention(TransferChannel::NvmeRead, 0, false),
            ContentionState::Idle
        );

        // Solo PCIe H2D transfer sees Idle and zero contention events.
        let g1 = shared.begin_transfer(TransferChannel::HostToDevicePcie);
        assert_eq!(g1.observed_contention(), ContentionState::Idle);
        assert_eq!(shared.snapshot_telemetry().pcie_contention_events, 0);

        // Concurrent PCIe transfer (e.g., KV restore overlapping expert staging) sees Moderate
        // and records a PCIe contention event without triggering NVMe contention.
        let g2 = shared.begin_transfer(TransferChannel::DeviceToHostPcie);
        assert_eq!(g2.observed_contention(), ContentionState::Moderate);
        let g3 = shared.begin_transfer(TransferChannel::HostToDevicePcie);
        assert_eq!(g3.observed_contention(), ContentionState::Contended);

        // Concurrent NVMe read does not share the PCIe domain, while a second NVMe write does.
        let n1 = shared.begin_transfer(TransferChannel::NvmeRead);
        assert_eq!(n1.observed_contention(), ContentionState::Idle);
        let n2 = shared.begin_transfer(TransferChannel::NvmeWrite);
        assert_eq!(n2.observed_contention(), ContentionState::Moderate);

        let snap = shared.snapshot_telemetry();
        assert_eq!(snap.in_flight_pcie_h2d, 2);
        assert_eq!(snap.in_flight_pcie_d2h, 1);
        assert_eq!(snap.in_flight_nvme_read, 1);
        assert_eq!(snap.in_flight_nvme_write, 1);
        assert_eq!(snap.pcie_contention_events, 2);
        assert_eq!(snap.nvme_contention_events, 1);

        // Recording a transfer while PCIe is contended tags the calibration with live contention
        // rather than hard-coded Idle.
        shared.record_transfer(TransferChannel::HostToDevicePcie, 8 << 20, 1.0, None);
        drop((g1, g2, g3, n1, n2));

        // Unwind / cancellation safety: a panic inside a flight guard must still release the slot.
        let shared_panic = Arc::clone(&shared);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = shared_panic.begin_transfer(TransferChannel::HostToDevicePcie);
            assert_eq!(shared_panic.snapshot_telemetry().in_flight_pcie_h2d, 1);
            panic!("simulated cancellation unwind");
        }));
        assert!(res.is_err());

        let post = shared.snapshot_telemetry();
        assert_eq!(post.in_flight_pcie_h2d, 0);
        assert_eq!(post.in_flight_pcie_d2h, 0);
        assert_eq!(post.in_flight_nvme_read, 0);
        assert_eq!(post.in_flight_nvme_write, 0);
        assert_eq!(post.pcie_h2d_bytes_total, 8 << 20);

        // Calibrated Contended bucket must be backed by the measured sample above.
        shared.with_estimator(|est| {
            let (_exp, _cons, conf, _age) = est.estimate_transfer_ms(
                TransferChannel::HostToDevicePcie,
                8 << 20,
                ContentionState::Contended,
                0.0,
            );
            assert_eq!(conf.sample_count, 1);
        });

        // Storage degradation propagates lock-free to NVMe contention without affecting PCIe.
        shared.ingest_authoritative_storage_profile(StorageCalibrationInput {
            seq_read_bps: 150.0e6,
            seq_read_samples: 4,
            runtime_degraded: true,
            ..Default::default()
        });
        assert!(shared.is_storage_degraded());
        assert_eq!(
            shared.live_contention(TransferChannel::NvmeRead, 0, false),
            ContentionState::Degraded
        );
        assert_eq!(
            shared.live_contention(TransferChannel::HostToDevicePcie, 0, false),
            ContentionState::Idle
        );
    }
}
