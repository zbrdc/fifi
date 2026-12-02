//! Shared confidence-aware storage and memory-tier resource-cost model (F3d / F3d.1).
//!
//! Models independent sequential-read, random-read, sequential-write, durable-write, verification,
//! and PCIe/unified-memory transfer performance across VRAM, host RAM, and local NVMe so
//! admission, breakeven (restore vs. recompute), and tier-placement policies share one calibrated
//! foundation across CUDA and MLX.
//!
//! Tracks empirical tail-latency quantiles (P50/P95/P99), measurement age, payload-scale
//! extrapolation uncertainty, recovery trend, and learned pipeline overlap rather than relying
//! solely on symmetric mean+variance or fixed overlap constants.
//!
//! All types here are host-only and platform-agnostic.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared F3d resource-cost model staged for shadow-mode and policy integration"
    )
)]

use std::collections::{BTreeMap, VecDeque};

use super::{
    CONCURRENT_READ_RATE_FLOOR, HEALTHY_DEFAULT_PROBE_FLOOR_BPS, WRITE_RATE_FLOOR,
    tier::SLOW_DISK_PERIODIC_FLOOR_BPS,
};

/// Minimum read throughput (220 MB/s) required to classify storage reads as healthy.
pub(crate) const HEALTHY_READ_FLOOR_BPS: f64 = 220_000_000.0;
/// Lower bound on effective read throughput (10 MB/s) to avoid division-by-zero blowups.
const MIN_EFFECTIVE_READ_BPS: f64 = 10_000_000.0;
/// Lower bound on effective host-to-device throughput (500 MB/s).
const MIN_EFFECTIVE_H2D_BPS: f64 = 500_000_000.0;
/// Default ratio of fragmented/random-block read throughput to sequential read throughput when
/// no separate random-read calibration exists yet.
const DEFAULT_RAND_READ_RATIO: f64 = 0.65;
/// Conservative default stage-overlap efficiency before empirical pipelined restores are observed.
const DEFAULT_PIPELINE_OVERLAP_RATIO: f64 = 0.70;
/// Default CPU SHA-256 + CRC32C verification ceiling (2.5 GB/s).
pub(crate) const DEFAULT_VERIFY_BYTES_PER_SEC: f64 = 2.5e9;
/// Default host-to-device transfer bandwidth (12 GB/s, PCIe 4.0 x16 practical sustained rate).
pub(crate) const DEFAULT_H2D_BYTES_PER_SEC: f64 = 12.0e9;
/// Default device-to-host transfer bandwidth (10 GB/s).
pub(crate) const DEFAULT_D2H_BYTES_PER_SEC: f64 = 10.0e9;
/// Default fixed manifest/open/setup overhead (ms) per disk restoration.
const BASE_DISK_OPEN_OVERHEAD_MS: f64 = 12.0;
/// Default fixed H2D launch/synchronization overhead (ms).
const BASE_H2D_OVERHEAD_MS: f64 = 1.5;
/// Reference profile staleness horizon (seconds) for measurement-age confidence decay.
const PROFILE_STALE_HORIZON_SECS: f64 = 900.0;
/// Maximum rolling read samples retained for empirical P50/P95/P99 tail-rate estimation.
const TAIL_WINDOW_CAPACITY: usize = 32;
/// Opt-in experimental env knob allowing healthy reads to stay concurrent during NAND write-GC
/// degradation (`!write_healthy && read_healthy`). Defaults to `false` (conservative clamp).
pub(crate) const GC_ALLOW_CONCURRENT_READS_VAR: &str = "FIFI_KV_CACHE_GC_ALLOW_CONCURRENT_READS";
/// Opt-in shadow-mode telemetry knob (`FIFI_COST_MODEL_SHADOW=1`): emits structured
/// `fifi: cost_model_shadow` JSON records comparing proposed F3d decisions and predicted costs
/// against actual outcomes and existing production decisions without changing allocation behavior.
pub(crate) const COST_MODEL_SHADOW_VAR: &str = "FIFI_COST_MODEL_SHADOW";

/// Returns whether the experimental GC read-concurrency override is enabled via environment.
pub(crate) fn gc_allow_concurrent_reads_from_env() -> bool {
    matches!(
        std::env::var(GC_ALLOW_CONCURRENT_READS_VAR)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "on")
    )
}

/// Returns whether F3d shadow-mode logging (`FIFI_COST_MODEL_SHADOW=1`) is enabled.
pub(crate) fn cost_model_shadow_enabled() -> bool {
    matches!(
        std::env::var(COST_MODEL_SHADOW_VAR)
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "on")
    )
}

/// Execution backend class used to scope learned pipeline overlap coefficients so overlap
/// measured on one backend (e.g. discrete CUDA PCIe) never leaks into another (e.g. unified MLX).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum OverlapBackend {
    #[default]
    Host,
    Cuda,
    Mlx,
}

/// Coarse payload-size bucket conditioning learned pipeline overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PayloadSizeBucket {
    /// `< 64 MiB` (fill/drain overhead significant).
    Small,
    /// `64 MiB .. 512 MiB`.
    Medium,
    /// `>= 512 MiB` (steady-state pipeline overlap dominates).
    Large,
}

impl PayloadSizeBucket {
    pub(crate) fn of_bytes(bytes: u64) -> Self {
        if bytes < (64 << 20) {
            Self::Small
        } else if bytes < (512 << 20) {
            Self::Medium
        } else {
            Self::Large
        }
    }
}

/// Conditioning key for learned effective pipeline overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct OverlapContext {
    pub(crate) backend: OverlapBackend,
    pub(crate) size_bucket: PayloadSizeBucket,
    pub(crate) contended: bool,
}

/// Direction of recent storage throughput change relative to the longer-horizon EWMA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RecoveryTrend {
    Improving,
    #[default]
    Stable,
    Worsening,
}

/// Rolling empirical distribution of observed verified read throughputs (`bytes/sec`) and
/// payload sizes, capturing asymmetric tail latency (P50 / P95 / P99 slow-tail throughput),
/// noise-resistant recovery trend (2-sample hysteresis), and context-conditioned pipeline overlap.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadDistributionTracker {
    /// Recent observed verified read throughputs (bytes/sec), newest at back.
    rates_bps: VecDeque<f64>,
    /// Largest payload size (bytes) observed in calibrated reads, for extrapolation confidence.
    max_observed_bytes: u64,
    /// Consecutive samples >= 15% above baseline EWMA (2-sample hysteresis against isolated blips).
    improving_streak: u32,
    /// Consecutive samples <= 15% below baseline EWMA (2-sample hysteresis against isolated blips).
    worsening_streak: u32,
    /// Learned pipelined stage-overlap ratio `(ewma_ratio, samples)` conditioned on execution
    /// backend, payload size bucket, and contention state.
    learned_overlap: BTreeMap<OverlapContext, (f64, u32)>,
}

/// Summary quantiles extracted from [`ReadDistributionTracker`] (expressed as throughput lower
/// bounds in `bytes/sec`, where P95/P99 latency corresponds to the 5th/1st percentile throughput).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ReadQuantiles {
    /// Median (P50) throughput (bytes/sec).
    pub(crate) p50_bps: Option<f64>,
    /// Slow-tail throughput corresponding to P95 latency (5th percentile throughput, bytes/sec).
    pub(crate) p95_tail_bps: Option<f64>,
    /// Extreme slow-tail throughput corresponding to P99 latency (1st percentile throughput, bytes/sec).
    pub(crate) p99_tail_bps: Option<f64>,
}

impl ReadDistributionTracker {
    /// Seeds max observed bytes and optional persisted P95 tail throughput loaded from disk.
    pub(crate) fn with_persisted(max_observed_bytes: u64, persisted_p95_bps: Option<f64>) -> Self {
        let mut tracker = Self {
            rates_bps: VecDeque::with_capacity(TAIL_WINDOW_CAPACITY),
            max_observed_bytes,
            improving_streak: 0,
            worsening_streak: 0,
            learned_overlap: BTreeMap::new(),
        };
        if let Some(p95) = persisted_p95_bps.filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR) {
            tracker.rates_bps.push_back(p95);
        }
        tracker
    }

    /// Records one observed verified read (`bytes`, `rate_bps`) against the prior baseline EWMA
    /// (`baseline_ewma_bps`) for noise-resistant trend hysteresis.
    pub(crate) fn record_read(&mut self, bytes: u64, rate_bps: f64, baseline_ewma_bps: f64) {
        if !rate_bps.is_finite() || rate_bps < WRITE_RATE_FLOOR {
            return;
        }
        if self.rates_bps.len() >= TAIL_WINDOW_CAPACITY {
            self.rates_bps.pop_front();
        }
        self.rates_bps.push_back(rate_bps);
        self.max_observed_bytes = self.max_observed_bytes.max(bytes);
        if baseline_ewma_bps.is_finite() && baseline_ewma_bps > 0.0 && self.rates_bps.len() >= 3 {
            let ratio = rate_bps / baseline_ewma_bps;
            if ratio >= 1.15 {
                self.improving_streak = self.improving_streak.saturating_add(1);
                self.worsening_streak = 0;
            } else if ratio <= 0.85 {
                self.worsening_streak = self.worsening_streak.saturating_add(1);
                self.improving_streak = 0;
            } else {
                self.improving_streak = 0;
                self.worsening_streak = 0;
            }
        }
    }

    /// Updates the learned pipeline overlap ratio for `ctx` from an observed pipelined restoration
    /// where `serial_sum_ms` is the sum of overlapped stage durations, `bottleneck_ms` is the max
    /// stage duration, and `actual_body_ms` is the observed wall body latency.
    pub(crate) fn record_pipeline_overlap(
        &mut self,
        ctx: OverlapContext,
        serial_sum_ms: f64,
        bottleneck_ms: f64,
        actual_body_ms: f64,
    ) {
        let max_savings = serial_sum_ms - bottleneck_ms;
        if !max_savings.is_finite()
            || max_savings <= 1.0
            || !actual_body_ms.is_finite()
            || actual_body_ms <= 0.0
        {
            return;
        }
        let observed_savings = serial_sum_ms - actual_body_ms;
        let ratio = (observed_savings / max_savings).clamp(0.0, 1.0);
        let entry = self.learned_overlap.entry(ctx).or_insert((ratio, 0));
        if entry.1 == 0 {
            entry.0 = ratio;
        } else {
            entry.0 = 0.30 * ratio + 0.70 * entry.0;
        }
        entry.1 = entry.1.saturating_add(1);
    }

    /// Empirical P50 / P95 / P99 slow-tail throughputs from the rolling sample window.
    /// Guarantees `p99_tail_bps <= p95_tail_bps <= p50_bps`.
    pub(crate) fn quantiles(&self) -> ReadQuantiles {
        if self.rates_bps.is_empty() {
            return ReadQuantiles::default();
        }
        let mut sorted: Vec<f64> = self.rates_bps.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let at_pct = |pct: f64| -> f64 {
            let idx = ((n.saturating_sub(1) as f64) * pct).floor() as usize;
            sorted[idx.min(n - 1)]
        };
        ReadQuantiles {
            p50_bps: Some(at_pct(0.50)),
            p95_tail_bps: Some(at_pct(0.05)),
            p99_tail_bps: Some(at_pct(0.01)),
        }
    }

    /// Noise-resistant recovery trend requiring at least 2 consecutive directional samples.
    pub(crate) fn recovery_trend(&self) -> RecoveryTrend {
        if self.worsening_streak >= 2 {
            RecoveryTrend::Worsening
        } else if self.improving_streak >= 2 {
            RecoveryTrend::Improving
        } else {
            RecoveryTrend::Stable
        }
    }

    pub(crate) fn max_observed_bytes(&self) -> u64 {
        self.max_observed_bytes
    }

    /// Returns the learned effective overlap ratio for an exact `OverlapContext`, if measured.
    pub(crate) fn learned_overlap_for(&self, ctx: OverlapContext) -> Option<f64> {
        self.learned_overlap
            .get(&ctx)
            .filter(|(_, samples)| *samples > 0)
            .map(|(ratio, _)| *ratio)
    }
}

/// Independent calibrated storage and bus performance profile for a cache directory's backing
/// device. Keeps read, write, random-read, durable-probe, tail-quantile, age, and scale
/// measurements separate so asymmetric states (such as SLC write-cache bursts or NAND write-GC
/// slowdowns) are modeled explicitly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StorageDeviceProfile {
    /// Calibrated (or provisional prior) sequential verified read throughput (bytes/sec).
    pub(crate) seq_read_bps: f64,
    /// EWMA mean absolute deviation of observed sequential read throughput (bytes/sec).
    pub(crate) seq_read_dev_bps: f64,
    /// Empirical P95 slow-tail read throughput (5th percentile throughput, bytes/sec), if observed.
    pub(crate) seq_read_p95_bps: Option<f64>,
    /// Empirical P99 slow-tail read throughput (1st percentile throughput, bytes/sec), if observed.
    pub(crate) seq_read_p99_bps: Option<f64>,
    /// Number of observed sequential read samples (`0` means provisional startup prior).
    pub(crate) seq_read_samples: u32,
    /// Age (seconds) of the latest read calibration sample (`0` for live/current).
    pub(crate) read_age_secs: u64,
    /// Largest payload size (bytes) observed during read calibration (`0` = unknown).
    pub(crate) max_calibrated_read_bytes: u64,
    /// Direction of recent read throughput change.
    pub(crate) recovery_trend: RecoveryTrend,
    /// Optional separate fragmented/random-block read throughput (bytes/sec).
    pub(crate) rand_read_bps: Option<f64>,
    /// Calibrated (or provisional prior) sustained sequential KV write throughput (bytes/sec).
    pub(crate) seq_write_bps: f64,
    /// EWMA mean absolute deviation of observed sustained write throughput (bytes/sec).
    pub(crate) seq_write_dev_bps: f64,
    /// Number of observed sustained sequential write samples.
    pub(crate) seq_write_samples: u32,
    /// Startup 8 MiB `O_DIRECT` + `fsync` durable write probe throughput (bytes/sec).
    pub(crate) probe_write_bps: f64,
    /// Latest single-sector `O_DIRECT` verification latency (ms), if measured.
    pub(crate) sector_verify_ms: Option<f64>,
    /// Persisted healthy single-sector verification latency baseline EWMA (ms), if established.
    pub(crate) sector_baseline_ms: Option<f64>,
    /// Learned effective pipeline overlap coefficient in `[0.0, 1.0]`, if measured.
    pub(crate) learned_overlap_ratio: Option<f64>,
    /// Host-to-device transfer bandwidth (bytes/sec). On unified-memory MLX hosts this reflects
    /// shared-memory copy/map throughput rather than discrete PCIe.
    pub(crate) h2d_bps: f64,
    /// Device-to-host transfer bandwidth (bytes/sec).
    pub(crate) d2h_bps: f64,
    /// CPU integrity verification ceiling (SHA-256 + CRC32C, bytes/sec).
    pub(crate) verify_bps: f64,
    /// Whether runtime degradation (sustained slow reads or write failures) is currently active.
    pub(crate) runtime_degraded: bool,
}

impl StorageDeviceProfile {
    /// Builds a profile from the startup durable write probe and optional persisted read/write
    /// calibration.
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit scalar telemetry fields avoid opaque intermediate wrappers"
    )]
    pub(crate) fn from_calibration(
        probe_write_bps: f64,
        calibrated_read_bps: Option<f64>,
        read_dev_bps: Option<f64>,
        read_p95_bps: Option<f64>,
        read_samples: u32,
        read_age_secs: u64,
        max_calibrated_read_bytes: u64,
        calibrated_write_bps: Option<f64>,
        write_dev_bps: Option<f64>,
        write_samples: u32,
        sector_verify_ms: Option<f64>,
        sector_baseline_ms: Option<f64>,
        runtime_degraded: bool,
    ) -> Self {
        let probe = sanitize_rate(probe_write_bps, WRITE_RATE_FLOOR);
        let (seq_read_bps, eff_read_samples) = match calibrated_read_bps {
            Some(r) if r.is_finite() && r >= WRITE_RATE_FLOOR => (r, read_samples.max(1)),
            _ => ((probe * 2.2).clamp(50_000_000.0, 1_800_000_000.0), 0),
        };
        let seq_read_dev_bps = read_dev_bps
            .filter(|d| d.is_finite() && *d >= 0.0)
            .unwrap_or(seq_read_bps * if eff_read_samples > 0 { 0.15 } else { 0.35 });
        let seq_read_p95_bps = read_p95_bps.filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR);
        let (seq_write_bps, eff_write_samples) = match calibrated_write_bps {
            Some(w) if w.is_finite() && w >= WRITE_RATE_FLOOR => (w, write_samples.max(1)),
            _ => (probe, 0),
        };
        let seq_write_dev_bps = write_dev_bps
            .filter(|d| d.is_finite() && *d >= 0.0)
            .unwrap_or(seq_write_bps * 0.25);
        Self {
            seq_read_bps,
            seq_read_dev_bps,
            seq_read_p95_bps,
            seq_read_p99_bps: None,
            seq_read_samples: eff_read_samples,
            read_age_secs: if eff_read_samples > 0 {
                read_age_secs
            } else {
                0
            },
            max_calibrated_read_bytes: if eff_read_samples > 0 {
                max_calibrated_read_bytes
            } else {
                0
            },
            recovery_trend: RecoveryTrend::Stable,
            rand_read_bps: None,
            seq_write_bps,
            seq_write_dev_bps,
            seq_write_samples: eff_write_samples,
            probe_write_bps: probe,
            sector_verify_ms,
            sector_baseline_ms,
            learned_overlap_ratio: None,
            h2d_bps: DEFAULT_H2D_BYTES_PER_SEC,
            d2h_bps: DEFAULT_D2H_BYTES_PER_SEC,
            verify_bps: DEFAULT_VERIFY_BYTES_PER_SEC,
            runtime_degraded,
        }
    }

    /// Whether sustained read performance is healthy independent of durable write probe health.
    pub(crate) fn read_healthy(&self) -> bool {
        !self.runtime_degraded && self.seq_read_bps >= HEALTHY_READ_FLOOR_BPS
    }

    /// Whether durable startup and sustained write performance are healthy.
    pub(crate) fn write_healthy(&self) -> bool {
        !self.runtime_degraded
            && self.probe_write_bps >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS
            && self.seq_write_bps >= SLOW_DISK_PERIODIC_FLOOR_BPS
    }

    /// True when durable writes are severely degraded (e.g. NAND GC on a nearly-full SSD) while
    /// calibrated reads have recovered above the healthy read floor.
    pub(crate) fn gc_write_degraded(&self) -> bool {
        !self.runtime_degraded && !self.write_healthy() && self.read_healthy()
    }

    /// Recommends maximum concurrent background NVMe readers.
    ///
    /// By default (`allow_gc_reads == false`), preserves the conservative GC clamp
    /// (`min(probe_write_bps, seq_read_bps) >= CONCURRENT_READ_RATE_FLOOR`). When
    /// `allow_gc_reads == true`, permits concurrent reads if reads are empirically calibrated and
    /// healthy even while durable writes remain in NAND GC recovery.
    pub(crate) fn recommended_read_concurrency(
        &self,
        max_workers: usize,
        allow_gc_reads: bool,
    ) -> usize {
        let cap = max_workers.max(1);
        if self.runtime_degraded {
            return 1;
        }
        if allow_gc_reads
            && self.seq_read_samples >= 2
            && self.gc_write_degraded()
            && self.seq_read_bps >= CONCURRENT_READ_RATE_FLOOR
        {
            return 2.min(cap);
        }
        let effective = self.seq_read_bps.min(self.probe_write_bps);
        if effective >= CONCURRENT_READ_RATE_FLOOR {
            2.min(cap)
        } else {
            1
        }
    }

    /// Sector-latency contention multiplier (`>= 1.0`) derived from `sector_verify_ms` relative to
    /// `sector_baseline_ms`.
    fn sector_contention_ratio(&self) -> f64 {
        match (self.sector_verify_ms, self.sector_baseline_ms) {
            (Some(cur), Some(base))
                if cur.is_finite() && base.is_finite() && base > 0.0 && cur > base =>
            {
                (cur / base).clamp(1.0, 20.0)
            }
            _ => 1.0,
        }
    }
}

/// Storage access pattern for a restoration payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StorageAccessPattern {
    /// Contiguous whole-entry or large-frame sequential reads.
    Sequential,
    /// Fragmented block-table reads (e.g. Honeycomb non-contiguous blocks).
    FragmentedBlocks { block_bytes: u64 },
}

/// How storage read, integrity verification, and device upload stages compose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestorePipelineMode {
    /// Legacy host-landed path: verified read completes into host RAM, then H2D transfer runs.
    /// Verification is already overlapped chunk-by-chunk with `O_DIRECT` reads in `KvDisk::read`.
    Serialized,
    /// Chunk-pipelined restoration (e.g. Honeycomb block pipeline): read, verification, and H2D
    /// overlap across chunks of `chunk_bytes`, paying fill/drain latency once and scaling ideal
    /// overlap by the learned (or conservative default) overlap coefficient.
    Pipelined {
        chunk_bytes: u64,
        overlaps_verify: bool,
        overlaps_h2d: bool,
    },
}

/// Competing storage and bus activity concurrent with a planned restoration or spill.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StorageWorkloadLoad {
    /// Number of other KV/Honeycomb restorations already active on the same device.
    pub(crate) active_restores: usize,
    /// Number of background incremental snapshot spills currently writing to the same device.
    pub(crate) active_spills: usize,
    /// Competing MoE expert streaming read rate (bytes/sec) sharing the same physical SSD.
    pub(crate) expert_stream_bps: f64,
    /// Competing H2D/D2H PCIe traffic (bytes/sec, e.g. expert uploads or active decode paging).
    pub(crate) pcie_competing_bps: f64,
}

/// Confidence-aware restoration latency estimate with stage breakdown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RestoreCostEstimate {
    /// Expected (EWMA/median) wall-clock restoration latency (ms).
    pub(crate) expected_ms: f64,
    /// Conservative upper-bound latency (ms) incorporating empirical P95/P99 slow tails,
    /// variance, small-sample uncertainty, staleness, payload-scale extrapolation, trend, and
    /// active contention — intended for breakeven and SLO admission decisions.
    pub(crate) conservative_ms: f64,
    /// Estimator confidence in `[0.0, 1.0]` (higher with more stable, fresh, in-scale samples).
    pub(crate) confidence: f64,
    /// Estimated storage transfer component (ms).
    pub(crate) storage_read_ms: f64,
    /// Estimated CPU integrity verification component (ms).
    pub(crate) verify_ms: f64,
    /// Estimated host-to-device transfer component (ms; `0.0` when `include_h2d == false`).
    pub(crate) h2d_ms: f64,
    /// Estimated queue / contention wait overhead (ms).
    pub(crate) queue_wait_ms: f64,
    /// Wall time saved by overlapping stages in `RestorePipelineMode::Pipelined` (ms).
    pub(crate) pipeline_overlap_savings_ms: f64,
    /// Effective read throughput (bytes/sec) used for `expected_ms`.
    pub(crate) effective_read_bps: f64,
}

/// Estimates expected and conservative restoration latency for `bytes` under the given device
/// profile, access pattern, pipeline mode, and concurrent workload load.
pub(crate) fn estimate_restore_cost(
    bytes: u64,
    profile: &StorageDeviceProfile,
    access: StorageAccessPattern,
    pipeline: RestorePipelineMode,
    load: StorageWorkloadLoad,
    include_h2d: bool,
) -> RestoreCostEstimate {
    if bytes == 0 {
        return RestoreCostEstimate {
            expected_ms: 0.0,
            conservative_ms: 0.0,
            confidence: 1.0,
            storage_read_ms: 0.0,
            verify_ms: 0.0,
            h2d_ms: 0.0,
            queue_wait_ms: 0.0,
            pipeline_overlap_savings_ms: 0.0,
            effective_read_bps: profile.seq_read_bps,
        };
    }

    let raw_read_bps = access_adjusted_rate(profile.seq_read_bps, profile.rand_read_bps, access);

    // Account for concurrent restores, incremental background spills, and MoE expert streaming
    // sharing the same physical SSD.
    let expert_load = load.expert_stream_bps.max(0.0);
    let ssd_concurrency = 1.0 + (load.active_restores as f64) + 0.60 * (load.active_spills as f64);
    let available_read_bps =
        ((raw_read_bps - expert_load * 0.85) / ssd_concurrency).max(MIN_EFFECTIVE_READ_BPS);

    let effective_h2d_bps = if include_h2d {
        (profile.h2d_bps - load.pcie_competing_bps.max(0.0)).max(MIN_EFFECTIVE_H2D_BPS)
    } else {
        profile.h2d_bps.max(MIN_EFFECTIVE_H2D_BPS)
    };
    let verify_bps = profile.verify_bps.max(MIN_EFFECTIVE_READ_BPS);

    let bytes_f = bytes as f64;
    let storage_read_ms = (bytes_f / available_read_bps) * 1_000.0;
    let verify_ms = (bytes_f / verify_bps) * 1_000.0;
    let h2d_ms = if include_h2d {
        BASE_H2D_OVERHEAD_MS + (bytes_f / effective_h2d_bps) * 1_000.0
    } else {
        0.0
    };

    let sector_ratio = profile.sector_contention_ratio();
    let contention_open_ms = if sector_ratio > 3.0 {
        profile.sector_verify_ms.unwrap_or(0.0).min(100.0)
    } else {
        0.0
    };
    let queue_wait_ms = BASE_DISK_OPEN_OVERHEAD_MS
        + (load.active_restores as f64) * (BASE_DISK_OPEN_OVERHEAD_MS * 0.75)
        + (load.active_spills as f64) * (BASE_DISK_OPEN_OVERHEAD_MS * 0.5)
        + contention_open_ms;

    let overlap_coeff = profile
        .learned_overlap_ratio
        .filter(|r| r.is_finite())
        .map_or(DEFAULT_PIPELINE_OVERLAP_RATIO, |r| r.clamp(0.0, 1.0));

    let (body_ms, pipeline_overlap_savings_ms) = compose_pipeline_body(
        bytes_f,
        storage_read_ms,
        verify_ms,
        h2d_ms,
        pipeline,
        overlap_coeff,
    );
    let expected_ms = queue_wait_ms + body_ms;

    // 1. Variance, sample saturation, staleness, workload-scale extrapolation, and trend.
    let rel_dev = (profile.seq_read_dev_bps / profile.seq_read_bps.max(WRITE_RATE_FLOOR))
        .clamp(0.05, 0.80);
    let sample_sat = (profile.seq_read_samples as f64) / ((profile.seq_read_samples as f64) + 4.0);
    let age_frac = ((profile.read_age_secs as f64) / PROFILE_STALE_HORIZON_SECS).clamp(0.0, 2.0);
    let freshness_factor = 1.0 / (1.0 + 0.5 * age_frac);

    // Extrapolation penalty when predicting much larger payloads than observed (e.g. 8 GiB
    // restore predicted from 100 MiB observations) or under heavy unseen competing workloads.
    let scale_penalty_octaves =
        if profile.max_calibrated_read_bytes > 0 && bytes > profile.max_calibrated_read_bytes {
            ((bytes as f64) / (profile.max_calibrated_read_bytes as f64))
                .log2()
                .max(0.0)
        } else {
            0.0
        };
    let extrapolation_factor = 1.0 / (1.0 + 0.22 * scale_penalty_octaves);
    let workload_unseen_pen = if expert_load > 0.0 || load.active_restores > 0 {
        0.85
    } else {
        1.0
    };
    let trend_pen = match profile.recovery_trend {
        RecoveryTrend::Improving | RecoveryTrend::Stable => 1.0,
        RecoveryTrend::Worsening => 0.75,
    };
    let contention_pen = if profile.runtime_degraded {
        0.55
    } else if profile.gc_write_degraded() || sector_ratio > 3.0 {
        0.75
    } else {
        1.0
    };
    let confidence = (sample_sat
        * (1.0 - 0.65 * rel_dev)
        * freshness_factor
        * extrapolation_factor
        * workload_unseen_pen
        * trend_pen
        * contention_pen)
        .clamp(0.05, 0.98);

    // 2. Parametric conservative upper bound.
    let small_sample_boost = if profile.seq_read_samples == 0 {
        0.45
    } else {
        0.35 / ((profile.seq_read_samples as f64) + 1.0)
    };
    let state_boost = if profile.runtime_degraded {
        0.35
    } else if profile.gc_write_degraded() || sector_ratio > 3.0 {
        0.20
    } else {
        0.0
    };
    let trend_boost = match profile.recovery_trend {
        RecoveryTrend::Worsening => 0.20,
        RecoveryTrend::Stable | RecoveryTrend::Improving => 0.0,
    };
    let age_boost = 0.25 * age_frac;
    let scale_boost = (0.08 * scale_penalty_octaves).min(0.60);
    let conservative_factor =
        1.0 + 1.4 * rel_dev + small_sample_boost + state_boost + trend_boost + age_boost + scale_boost;
    let parametric_conservative_ms =
        queue_wait_ms * (1.0 + state_boost + trend_boost) + body_ms * conservative_factor;

    // 3. Asymmetric empirical slow-tail bound (P95 / P99 throughput): catches skewed GC/contention
    //    spikes that symmetric mean+variance underestimates.
    let tail_rate = profile
        .seq_read_p95_bps
        .or(profile.seq_read_p99_bps)
        .filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR);
    let tail_conservative_ms = if let Some(p95_raw) = tail_rate {
        let p95_adj = access_adjusted_rate(p95_raw, profile.rand_read_bps, access);
        let p95_eff = ((p95_adj - expert_load * 0.85) / ssd_concurrency).max(MIN_EFFECTIVE_READ_BPS);
        let p95_read_ms = (bytes_f / p95_eff) * 1_000.0;
        let (p95_body_ms, _) = compose_pipeline_body(
            bytes_f,
            p95_read_ms,
            verify_ms,
            h2d_ms,
            pipeline,
            (overlap_coeff * 0.85).clamp(0.0, 1.0),
        );
        queue_wait_ms * (1.0 + state_boost) + p95_body_ms * (1.0 + scale_boost)
    } else {
        0.0
    };

    let conservative_ms = parametric_conservative_ms
        .max(tail_conservative_ms)
        .max(expected_ms);

    RestoreCostEstimate {
        expected_ms,
        conservative_ms,
        confidence,
        storage_read_ms,
        verify_ms,
        h2d_ms,
        queue_wait_ms,
        pipeline_overlap_savings_ms,
        effective_read_bps: available_read_bps,
    }
}

fn access_adjusted_rate(
    seq_bps: f64,
    rand_bps: Option<f64>,
    access: StorageAccessPattern,
) -> f64 {
    match access {
        StorageAccessPattern::Sequential => seq_bps,
        StorageAccessPattern::FragmentedBlocks { block_bytes } => {
            if let Some(rand) = rand_bps.filter(|r| r.is_finite() && *r > 0.0) {
                rand.min(seq_bps)
            } else {
                let seq_blend = ((block_bytes as f64) / (4.0 * 1024.0 * 1024.0)).clamp(0.0, 1.0);
                let ratio = DEFAULT_RAND_READ_RATIO + (1.0 - DEFAULT_RAND_READ_RATIO) * seq_blend;
                seq_bps * ratio
            }
        }
    }
}

fn compose_pipeline_body(
    bytes_f: f64,
    storage_read_ms: f64,
    verify_ms: f64,
    h2d_ms: f64,
    pipeline: RestorePipelineMode,
    overlap_coeff: f64,
) -> (f64, f64) {
    match pipeline {
        RestorePipelineMode::Serialized => {
            let read_stage = storage_read_ms.max(verify_ms);
            let body = read_stage + h2d_ms;
            let savings = (storage_read_ms + verify_ms - read_stage).max(0.0);
            (body, savings)
        }
        RestorePipelineMode::Pipelined {
            chunk_bytes,
            overlaps_verify,
            overlaps_h2d,
        } => {
            let chunk = (chunk_bytes.max(64 << 10)) as f64;
            let chunks = (bytes_f / chunk).max(1.0);
            let fill_frac = (1.0 / chunks).min(1.0);
            let steady_frac = (1.0 - fill_frac).max(0.0);

            let read_verify_base = if overlaps_verify {
                storage_read_ms.max(verify_ms)
            } else {
                storage_read_ms + verify_ms
            };
            let serial_baseline = read_verify_base + h2d_ms;
            let mut overlapped_max = storage_read_ms;
            let mut non_overlapped = 0.0;
            if overlaps_verify {
                overlapped_max = overlapped_max.max(verify_ms);
            } else {
                non_overlapped += verify_ms;
            }
            if overlaps_h2d {
                overlapped_max = overlapped_max.max(h2d_ms);
            } else {
                non_overlapped += h2d_ms;
            }
            let overlapped_sum = read_verify_base + if overlaps_h2d { h2d_ms } else { 0.0 };
            let ideal_body =
                overlapped_max * steady_frac + overlapped_sum * fill_frac + non_overlapped;
            let ideal_savings = (serial_baseline - ideal_body).max(0.0);
            let effective_savings = ideal_savings * overlap_coeff.clamp(0.0, 1.0);
            let body = (serial_baseline - effective_savings).max(ideal_body);
            (body, effective_savings)
        }
    }
}

/// Estimates sustained NVMe write persistence latency (ms) for `bytes` under `load`.
pub(crate) fn estimate_write_cost_ms(
    bytes: u64,
    profile: &StorageDeviceProfile,
    load: StorageWorkloadLoad,
    durable_sync: bool,
) -> f64 {
    if bytes == 0 {
        return 0.0;
    }
    let base_write = if durable_sync {
        profile.seq_write_bps.min(profile.probe_write_bps)
    } else {
        profile.seq_write_bps
    };
    let contention = 1.0 + (load.active_spills as f64) + 0.50 * (load.active_restores as f64);
    let eff = (base_write / contention).max(MIN_EFFECTIVE_READ_BPS);
    BASE_DISK_OPEN_OVERHEAD_MS + ((bytes as f64) / eff) * 1_000.0
}

/// Outcome of deciding whether to restore a parked/disk prefix or recompute it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreAction {
    Restore,
    Recompute,
}

/// Confidence-aware breakeven decision between restoring cached state and cold recomputation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BreakevenDecision {
    pub(crate) action: RestoreAction,
    pub(crate) recompute_ms: f64,
    pub(crate) expected_restore_ms: f64,
    pub(crate) conservative_restore_ms: f64,
    pub(crate) expected_savings_ms: f64,
    pub(crate) conservative_savings_ms: f64,
    pub(crate) confidence: f64,
    pub(crate) reason: &'static str,
}

/// Decides whether restoring a cached prefix beats cold prefill recomputation using the
/// conservative upper-bound restoration cost and optional TTFT SLO budget.
pub(crate) fn evaluate_restore_vs_recompute(
    prefix_tokens: usize,
    prefill_tok_per_s: f64,
    restore: RestoreCostEstimate,
    ttft_budget_ms: Option<f64>,
) -> BreakevenDecision {
    let recompute_ms = if prefix_tokens == 0 || !prefill_tok_per_s.is_finite() {
        0.0
    } else {
        (prefix_tokens as f64 / prefill_tok_per_s.max(1.0)) * 1_000.0
    };
    let expected_savings_ms = recompute_ms - restore.expected_ms;
    let conservative_savings_ms = recompute_ms - restore.conservative_ms;

    let (action, reason) = if prefix_tokens == 0 {
        (RestoreAction::Recompute, "no_prefix_tokens")
    } else if let Some(budget) = ttft_budget_ms
        && budget.is_finite()
        && restore.conservative_ms > budget
        && recompute_ms <= budget
    {
        (RestoreAction::Recompute, "conservative_restore_exceeds_slo")
    } else if restore.conservative_ms < recompute_ms {
        (RestoreAction::Restore, "conservative_restore_beats_recompute")
    } else {
        (RestoreAction::Recompute, "recompute_beats_conservative_restore")
    };

    BreakevenDecision {
        action,
        recompute_ms,
        expected_restore_ms: restore.expected_ms,
        conservative_restore_ms: restore.conservative_ms,
        expected_savings_ms,
        conservative_savings_ms,
        confidence: restore.confidence,
        reason,
    }
}

/// Available capacity headroom across memory tiers for placement decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TierHeadroom {
    pub(crate) vram_free_bytes: u64,
    pub(crate) ram_free_bytes: u64,
    pub(crate) nvme_free_bytes: u64,
    /// True when the active workload needs VRAM immediately for another running session.
    pub(crate) vram_contended: bool,
}

/// Recommended residency tier for a completed or idle session state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryTierChoice {
    /// Keep resident in GPU VRAM (zero restore latency).
    KeepVram,
    /// Park in host RAM (PCIe/unified-memory restore only, no SSD wear).
    ParkRam,
    /// Spill/persist to local NVMe (high-capacity durable tier for large/long-idle sessions).
    SpillNvme,
    /// Drop state and recompute on next turn (cheaper than parking/restoring).
    DropAndRecompute,
}

/// Unified tier-placement recommendation across VRAM, host RAM, and local NVMe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TierPlacementDecision {
    pub(crate) tier: MemoryTierChoice,
    pub(crate) ram_restore_ms: f64,
    pub(crate) nvme_restore_conservative_ms: f64,
    pub(crate) nvme_write_ms: f64,
    pub(crate) recompute_ms: f64,
    pub(crate) reason: &'static str,
}

/// Evaluates whether to keep a session in VRAM, park in host RAM, spill to local NVMe, or drop
/// and recompute — favoring GPU and RAM residency whenever capacity and measured costs justify it.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit inputs keep the shared tier-placement formula auditable and side-effect free"
)]
pub(crate) fn evaluate_tier_placement(
    payload_bytes: u64,
    prefix_tokens: usize,
    expected_reuse_prob: f64,
    prefill_tok_per_s: f64,
    headroom: TierHeadroom,
    profile: &StorageDeviceProfile,
    pipeline: RestorePipelineMode,
    load: StorageWorkloadLoad,
) -> TierPlacementDecision {
    let reuse = expected_reuse_prob.clamp(0.0, 1.0);
    let recompute_ms = (prefix_tokens as f64 / prefill_tok_per_s.max(1.0)) * 1_000.0;
    let eff_h2d = (profile.h2d_bps - load.pcie_competing_bps.max(0.0)).max(MIN_EFFECTIVE_H2D_BPS);
    let eff_d2h = (profile.d2h_bps - load.pcie_competing_bps.max(0.0)).max(MIN_EFFECTIVE_H2D_BPS);
    let ram_restore_ms = BASE_H2D_OVERHEAD_MS + ((payload_bytes as f64) / eff_h2d) * 1_000.0;
    let ram_park_write_ms = BASE_H2D_OVERHEAD_MS + ((payload_bytes as f64) / eff_d2h) * 1_000.0;

    let nvme_est = estimate_restore_cost(
        payload_bytes,
        profile,
        StorageAccessPattern::Sequential,
        pipeline,
        load,
        true,
    );
    let nvme_write_ms = estimate_write_cost_ms(payload_bytes, profile, load, false);

    // 1. Favor VRAM residency when headroom fits and VRAM is not contended by active sessions.
    if !headroom.vram_contended && headroom.vram_free_bytes >= payload_bytes && reuse > 0.05 {
        return TierPlacementDecision {
            tier: MemoryTierChoice::KeepVram,
            ram_restore_ms,
            nvme_restore_conservative_ms: nvme_est.conservative_ms,
            nvme_write_ms,
            recompute_ms,
            reason: "vram_uncontended_and_fits",
        };
    }

    // 2. Next favor host RAM parking when capacity fits and expected reuse repays D2H + H2D.
    if headroom.ram_free_bytes >= payload_bytes
        && reuse * (recompute_ms - ram_restore_ms) > ram_park_write_ms * 0.5
    {
        return TierPlacementDecision {
            tier: MemoryTierChoice::ParkRam,
            ram_restore_ms,
            nvme_restore_conservative_ms: nvme_est.conservative_ms,
            nvme_write_ms,
            recompute_ms,
            reason: "ram_fits_and_beats_recompute",
        };
    }

    // 3. Spill to local NVMe for high-capacity/large-context sessions when conservative restore
    //    beats recompute and expected savings justify write cost.
    let nvme_savings = recompute_ms - nvme_est.conservative_ms;
    if headroom.nvme_free_bytes >= payload_bytes
        && nvme_savings > 0.0
        && reuse * nvme_savings > nvme_write_ms * 0.5
    {
        return TierPlacementDecision {
            tier: MemoryTierChoice::SpillNvme,
            ram_restore_ms,
            nvme_restore_conservative_ms: nvme_est.conservative_ms,
            nvme_write_ms,
            recompute_ms,
            reason: "nvme_capacity_and_conservative_breakeven",
        };
    }

    TierPlacementDecision {
        tier: MemoryTierChoice::DropAndRecompute,
        ram_restore_ms,
        nvme_restore_conservative_ms: nvme_est.conservative_ms,
        nvme_write_ms,
        recompute_ms,
        reason: if headroom.nvme_free_bytes < payload_bytes {
            "insufficient_tier_capacity"
        } else {
            "recompute_cheaper_than_storage_tier"
        },
    }
}

fn sanitize_rate(rate: f64, floor: f64) -> f64 {
    if rate.is_finite() {
        rate.max(floor)
    } else {
        floor
    }
}

/// Running shadow-mode accuracy and counterfactual decision accumulator (F3d.3).
///
/// Tracks prediction bias, mean absolute percentage error (MAPE), conservative upper-bound
/// coverage (`actual_ms <= conservative_ms`), agreement/disagreement counts against existing
/// production policies, and counterfactual latency savings without modifying runtime behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ShadowAuditCounters {
    pub(crate) observations: u64,
    pub(crate) conservative_covered: u64,
    pub(crate) conservative_missed: u64,
    pub(crate) sum_bias_ms: f64,
    pub(crate) sum_abs_pct_err: f64,
    pub(crate) decision_agreements: u64,
    pub(crate) decision_disagreements: u64,
    pub(crate) counterfactual_savings_ms: f64,
}

impl ShadowAuditCounters {
    /// Records one completed restoration outcome against its pre-restore estimate.
    pub(crate) fn record_restore_outcome(
        &mut self,
        estimate: RestoreCostEstimate,
        actual_ms: f64,
        production_action: Option<RestoreAction>,
        proposed: Option<BreakevenDecision>,
    ) {
        if !actual_ms.is_finite() || actual_ms <= 0.0 {
            return;
        }
        self.observations = self.observations.saturating_add(1);
        if actual_ms <= estimate.conservative_ms {
            self.conservative_covered = self.conservative_covered.saturating_add(1);
        } else {
            self.conservative_missed = self.conservative_missed.saturating_add(1);
        }
        let err = actual_ms - estimate.expected_ms;
        self.sum_bias_ms += err;
        self.sum_abs_pct_err += err.abs() / actual_ms;

        if let (Some(prod), Some(prop)) = (production_action, proposed) {
            if prod == prop.action {
                self.decision_agreements = self.decision_agreements.saturating_add(1);
            } else {
                self.decision_disagreements = self.decision_disagreements.saturating_add(1);
                // Positive counterfactual savings when proposed action beat actual production choice.
                let delta = match (prod, prop.action) {
                    (RestoreAction::Restore, RestoreAction::Recompute) => {
                        actual_ms - prop.recompute_ms
                    }
                    (RestoreAction::Recompute, RestoreAction::Restore) => {
                        prop.recompute_ms - actual_ms
                    }
                    _ => 0.0,
                };
                self.counterfactual_savings_ms += delta;
            }
        }
    }

    /// Records a shadow tier-placement comparison against an existing production tier choice.
    pub(crate) fn record_tier_comparison(
        &mut self,
        production_tier: MemoryTierChoice,
        proposed: TierPlacementDecision,
    ) {
        if production_tier == proposed.tier {
            self.decision_agreements = self.decision_agreements.saturating_add(1);
        } else {
            self.decision_disagreements = self.decision_disagreements.saturating_add(1);
        }
    }

    /// Fraction of observed restores where `actual_ms <= conservative_ms`, in `[0.0, 1.0]`.
    pub(crate) fn conservative_coverage(&self) -> f64 {
        if self.observations == 0 {
            1.0
        } else {
            (self.conservative_covered as f64) / (self.observations as f64)
        }
    }

    /// Mean signed prediction error (`actual_ms - expected_ms`); positive means optimistic
    /// underestimation, negative means pessimistic overestimation.
    pub(crate) fn mean_bias_ms(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.sum_bias_ms / (self.observations as f64)
        }
    }

    /// Mean absolute percentage error (`|actual - expected| / actual`).
    pub(crate) fn mape(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.sum_abs_pct_err / (self.observations as f64)
        }
    }
}

/// Shadow-mode observer for completed restores: updates `audit` and emits a structured
/// `fifi: cost_model_shadow` JSON line when `FIFI_COST_MODEL_SHADOW=1`.
#[allow(
    clippy::too_many_arguments,
    reason = "shadow telemetry records explicit consumer, payload, prediction, and outcome fields"
)]
pub(crate) fn shadow_observe_restore(
    audit: &mut ShadowAuditCounters,
    consumer: &str,
    bytes: u64,
    prefix_tokens: usize,
    prefill_tok_per_s: Option<f64>,
    profile: &StorageDeviceProfile,
    estimate: RestoreCostEstimate,
    actual_ms: f64,
    production_action: Option<RestoreAction>,
) {
    let proposed = prefill_tok_per_s
        .filter(|r| r.is_finite() && *r > 0.0 && prefix_tokens > 0)
        .map(|rate| evaluate_restore_vs_recompute(prefix_tokens, rate, estimate, None));
    audit.record_restore_outcome(estimate, actual_ms, production_action, proposed);
    if cost_model_shadow_enabled() {
        let r = |v: f64| (v * 100.0).round() / 100.0;
        eprintln!(
            "fifi: cost_model_shadow {}",
            serde_json::json!({
                "consumer": consumer,
                "bytes": bytes,
                "prefix_tokens": prefix_tokens,
                "expected_ms": r(estimate.expected_ms),
                "conservative_ms": r(estimate.conservative_ms),
                "confidence": r(estimate.confidence),
                "actual_ms": r(actual_ms),
                "covered": actual_ms <= estimate.conservative_ms,
                "production_action": production_action.map(|a| format!("{a:?}")),
                "proposed_action": proposed.map(|p| format!("{:?}", p.action)),
                "proposed_reason": proposed.map(|p| p.reason),
                "gc_write_degraded": profile.gc_write_degraded(),
                "recovery_trend": format!("{:?}", profile.recovery_trend),
                "audit_coverage": r(audit.conservative_coverage()),
                "audit_mape": r(audit.mape()),
            })
        );
    }
}

/// Shadow-mode observer for tier placement across VRAM, RAM, and NVMe: updates `audit` and
/// logs `fifi: cost_model_shadow` when `FIFI_COST_MODEL_SHADOW=1` without altering production
/// placement.
#[allow(
    clippy::too_many_arguments,
    reason = "shadow tier observer mirrors evaluate_tier_placement inputs plus production choice"
)]
pub(crate) fn shadow_observe_tier_placement(
    audit: &mut ShadowAuditCounters,
    consumer: &str,
    payload_bytes: u64,
    prefix_tokens: usize,
    expected_reuse_prob: f64,
    prefill_tok_per_s: f64,
    headroom: TierHeadroom,
    profile: &StorageDeviceProfile,
    pipeline: RestorePipelineMode,
    load: StorageWorkloadLoad,
    production_tier: MemoryTierChoice,
) -> TierPlacementDecision {
    let proposed = evaluate_tier_placement(
        payload_bytes,
        prefix_tokens,
        expected_reuse_prob,
        prefill_tok_per_s,
        headroom,
        profile,
        pipeline,
        load,
    );
    audit.record_tier_comparison(production_tier, proposed);
    if cost_model_shadow_enabled() {
        let r = |v: f64| (v * 100.0).round() / 100.0;
        eprintln!(
            "fifi: cost_model_shadow {}",
            serde_json::json!({
                "consumer": consumer,
                "bytes": payload_bytes,
                "prefix_tokens": prefix_tokens,
                "production_tier": format!("{production_tier:?}"),
                "proposed_tier": format!("{:?}", proposed.tier),
                "agrees": production_tier == proposed.tier,
                "reason": proposed.reason,
                "ram_restore_ms": r(proposed.ram_restore_ms),
                "nvme_restore_conservative_ms": r(proposed.nvme_restore_conservative_ms),
                "recompute_ms": r(proposed.recompute_ms),
            })
        );
    }
    proposed
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn samsung_profile() -> StorageDeviceProfile {
        StorageDeviceProfile::from_calibration(
            466.3 * (MIB as f64),
            Some(730_000_000.0),
            Some(55_000_000.0),
            Some(640_000_000.0),
            6,
            10,
            4 * GIB,
            Some(302_000_000.0),
            Some(25_000_000.0),
            4,
            Some(0.28),
            Some(0.28),
            false,
        )
    }

    fn kingston_gc_profile() -> StorageDeviceProfile {
        StorageDeviceProfile::from_calibration(
            4.3 * (MIB as f64),
            Some(350_000_000.0),
            Some(70_000_000.0),
            Some(160_000_000.0),
            6,
            15,
            128 * MIB,
            Some(190_000_000.0),
            Some(40_000_000.0),
            5,
            Some(0.15),
            Some(0.13),
            false,
        )
    }

    #[test]
    fn independent_read_and_write_health_distinguishes_nand_gc_and_concurrency_policy() {
        let sam = samsung_profile();
        assert!(sam.read_healthy());
        assert!(sam.write_healthy());
        assert!(!sam.gc_write_degraded());
        assert_eq!(sam.recommended_read_concurrency(2, false), 2);

        let gc = kingston_gc_profile();
        assert!(gc.read_healthy(), "350 MB/s reads are healthy");
        assert!(!gc.write_healthy(), "4.3 MiB/s fsync write probe is degraded");
        assert!(gc.gc_write_degraded());
        assert_eq!(gc.recommended_read_concurrency(2, false), 1);
        assert_eq!(gc.recommended_read_concurrency(2, true), 2);
    }

    #[test]
    fn pipelined_honeycomb_restore_learns_effective_overlap_and_beats_serialized() {
        let mut fast = samsung_profile();
        fast.seq_read_bps = 4_000_000_000.0;
        fast.seq_read_dev_bps = 200_000_000.0;
        fast.seq_read_p95_bps = Some(3_600_000_000.0);
        fast.verify_bps = 3_000_000_000.0;
        fast.h2d_bps = 12_000_000_000.0;

        let bytes = 4 * GIB;
        let serial = estimate_restore_cost(
            bytes,
            &fast,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            true,
        );
        let pipe_mode = RestorePipelineMode::Pipelined {
            chunk_bytes: 8 * MIB,
            overlaps_verify: true,
            overlaps_h2d: true,
        };
        let default_pipe = estimate_restore_cost(
            bytes,
            &fast,
            StorageAccessPattern::Sequential,
            pipe_mode,
            StorageWorkloadLoad::default(),
            true,
        );
        assert!(default_pipe.expected_ms < serial.expected_ms);
        assert!(
            default_pipe.pipeline_overlap_savings_ms > 200.0,
            "4 GiB pipelined H2D overlap must save >200 ms, got {:.1} ms",
            default_pipe.pipeline_overlap_savings_ms
        );

        // Learn an empirical 50% overlap ratio on large CUDA idle restores (serial 850 ms,
        // bottleneck 450 ms, actual 650 ms -> savings 200 / 400 = 0.50) and verify it does NOT
        // leak into an unmeasured small MLX context.
        let cuda_large = OverlapContext {
            backend: OverlapBackend::Cuda,
            size_bucket: PayloadSizeBucket::of_bytes(bytes),
            contended: false,
        };
        let mlx_small = OverlapContext {
            backend: OverlapBackend::Mlx,
            size_bucket: PayloadSizeBucket::of_bytes(16 * MIB),
            contended: false,
        };
        let mut tracker = ReadDistributionTracker::default();
        for _ in 0..4 {
            tracker.record_pipeline_overlap(cuda_large, 850.0, 450.0, 650.0);
        }
        let learned = tracker.learned_overlap_for(cuda_large).unwrap();
        assert!((learned - 0.50).abs() < 0.01, "learned={learned}");
        assert!(
            tracker.learned_overlap_for(mlx_small).is_none(),
            "large CUDA overlap must not leak into small MLX context"
        );
        fast.learned_overlap_ratio = Some(learned);
        let learned_pipe = estimate_restore_cost(
            bytes,
            &fast,
            StorageAccessPattern::Sequential,
            pipe_mode,
            StorageWorkloadLoad::default(),
            true,
        );
        assert!(
            learned_pipe.expected_ms > default_pipe.expected_ms,
            "lower empirical overlap (50% vs 70% default) must increase predicted wall time"
        );
    }

    #[test]
    fn asymmetric_tail_spikes_staleness_scale_extrapolation_and_trend_adjust_confidence() {
        // 1. Asymmetric tail latency + noise-resistant recovery trend:
        //    20 fast 700 MB/s reads -> 1 isolated slow blip must keep trend Stable;
        //    2nd consecutive slow sample flips trend to Worsening and pulls P95/P99 slow-tail down.
        let mut tracker = ReadDistributionTracker::default();
        for _ in 0..20 {
            tracker.record_read(100 * MIB, 700_000_000.0, 700_000_000.0);
        }
        tracker.record_read(100 * MIB, 80_000_000.0, 700_000_000.0);
        assert_eq!(
            tracker.recovery_trend(),
            RecoveryTrend::Stable,
            "single isolated noisy sample must not flip recovery trend"
        );
        tracker.record_read(100 * MIB, 85_000_000.0, 650_000_000.0);
        let q = tracker.quantiles();
        assert!(q.p50_bps.unwrap() > 650_000_000.0);
        assert!(q.p95_tail_bps.unwrap() < 100_000_000.0, "{q:?}");
        assert!(
            q.p99_tail_bps.unwrap() <= q.p95_tail_bps.unwrap()
                && q.p95_tail_bps.unwrap() <= q.p50_bps.unwrap(),
            "slow-tail throughput percentiles must satisfy p99 <= p95 <= p50: {q:?}"
        );
        assert_eq!(tracker.recovery_trend(), RecoveryTrend::Worsening);

        let mut asym = samsung_profile();
        asym.seq_read_p95_bps = q.p95_tail_bps;
        asym.recovery_trend = RecoveryTrend::Worsening;
        let base_est = estimate_restore_cost(
            100 * MIB,
            &samsung_profile(),
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        let asym_est = estimate_restore_cost(
            100 * MIB,
            &asym,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(
            asym_est.conservative_ms > base_est.conservative_ms * 3.0,
            "P95 slow tail must dominate conservative bound: base={base_est:?}, asym={asym_est:?}"
        );

        // 2. Payload-scale extrapolation: 100 MiB calibration predicting 8 GiB must have lower
        //    confidence and higher conservative latency than an 8 GiB-calibrated profile.
        let mut small_cal = samsung_profile();
        small_cal.max_calibrated_read_bytes = 100 * MIB;
        let mut large_cal = samsung_profile();
        large_cal.max_calibrated_read_bytes = 8 * GIB;
        let extrap = estimate_restore_cost(
            8 * GIB,
            &small_cal,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        let in_scale = estimate_restore_cost(
            8 * GIB,
            &large_cal,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(extrap.confidence < in_scale.confidence * 0.6);
        assert!(extrap.conservative_ms > in_scale.conservative_ms * 1.2);

        // 3. Stale profile (age = 900s) lowers confidence and widens conservative bound.
        let mut stale = samsung_profile();
        stale.read_age_secs = 900;
        let stale_est = estimate_restore_cost(
            100 * MIB,
            &stale,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(stale_est.confidence < base_est.confidence);
        assert!(stale_est.conservative_ms > base_est.conservative_ms);

        // 4. Missing measurements (uncalibrated) have low confidence and wide conservative bound.
        let uncal = StorageDeviceProfile::from_calibration(
            500.0 * (MIB as f64),
            None,
            None,
            None,
            0,
            0,
            0,
            None,
            None,
            0,
            None,
            None,
            false,
        );
        let uncal_est = estimate_restore_cost(
            100 * MIB,
            &uncal,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(uncal_est.confidence <= 0.10, "uncal={uncal_est:?}");
        assert!(uncal_est.conservative_ms > uncal_est.expected_ms * 1.7);
    }

    #[test]
    fn concurrent_expert_streaming_and_spills_degrade_restore_estimate_and_flip_breakeven() {
        let sam = samsung_profile();
        let bytes = 512 * MIB;
        let prefix_tokens = 16_384;
        let prefill_tok_per_s = 12_000.0; // ~1,365 ms cold recompute

        let idle_est = estimate_restore_cost(
            bytes,
            &sam,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Pipelined {
                chunk_bytes: 8 * MIB,
                overlaps_verify: true,
                overlaps_h2d: true,
            },
            StorageWorkloadLoad::default(),
            true,
        );
        let idle_dec = evaluate_restore_vs_recompute(prefix_tokens, prefill_tok_per_s, idle_est, None);
        assert_eq!(idle_dec.action, RestoreAction::Restore, "{idle_dec:?}");

        let contended_est = estimate_restore_cost(
            bytes,
            &sam,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Pipelined {
                chunk_bytes: 8 * MIB,
                overlaps_verify: true,
                overlaps_h2d: true,
            },
            StorageWorkloadLoad {
                active_restores: 1,
                active_spills: 1,
                expert_stream_bps: 500_000_000.0,
                pcie_competing_bps: 4_000_000_000.0,
            },
            true,
        );
        assert!(contended_est.conservative_ms > idle_est.conservative_ms * 3.0);
        let contended_dec =
            evaluate_restore_vs_recompute(prefix_tokens, prefill_tok_per_s, contended_est, None);
        assert_eq!(contended_dec.action, RestoreAction::Recompute, "{contended_dec:?}");
    }

    #[test]
    fn unified_tier_placement_favors_vram_then_ram_then_nvme_for_large_sessions() {
        let sam = samsung_profile();
        let pipeline = RestorePipelineMode::Pipelined {
            chunk_bytes: 8 * MIB,
            overlaps_verify: true,
            overlaps_h2d: true,
        };
        let payload = 4 * GIB;
        let tokens = 262_144;
        let prefill_tok_per_s = 10_000.0; // 26.2 s cold recompute

        let vram_dec = evaluate_tier_placement(
            payload,
            tokens,
            0.8,
            prefill_tok_per_s,
            TierHeadroom {
                vram_free_bytes: 8 * GIB,
                ram_free_bytes: 32 * GIB,
                nvme_free_bytes: 128 * GIB,
                vram_contended: false,
            },
            &sam,
            pipeline,
            StorageWorkloadLoad::default(),
        );
        assert_eq!(vram_dec.tier, MemoryTierChoice::KeepVram);

        let ram_dec = evaluate_tier_placement(
            payload,
            tokens,
            0.8,
            prefill_tok_per_s,
            TierHeadroom {
                vram_free_bytes: 8 * GIB,
                ram_free_bytes: 16 * GIB,
                nvme_free_bytes: 128 * GIB,
                vram_contended: true,
            },
            &sam,
            pipeline,
            StorageWorkloadLoad::default(),
        );
        assert_eq!(ram_dec.tier, MemoryTierChoice::ParkRam);

        let nvme_dec = evaluate_tier_placement(
            payload,
            tokens,
            0.8,
            prefill_tok_per_s,
            TierHeadroom {
                vram_free_bytes: GIB,
                ram_free_bytes: GIB,
                nvme_free_bytes: 128 * GIB,
                vram_contended: true,
            },
            &sam,
            pipeline,
            StorageWorkloadLoad::default(),
        );
        assert_eq!(nvme_dec.tier, MemoryTierChoice::SpillNvme, "{nvme_dec:?}");

        let mut degraded = sam;
        degraded.seq_read_bps = 50_000_000.0;
        degraded.seq_read_p95_bps = Some(40_000_000.0);
        degraded.runtime_degraded = true;
        let drop_dec = evaluate_tier_placement(
            payload,
            tokens,
            0.8,
            prefill_tok_per_s,
            TierHeadroom {
                vram_free_bytes: GIB,
                ram_free_bytes: GIB,
                nvme_free_bytes: 128 * GIB,
                vram_contended: true,
            },
            &degraded,
            pipeline,
            StorageWorkloadLoad::default(),
        );
        assert_eq!(drop_dec.tier, MemoryTierChoice::DropAndRecompute, "{drop_dec:?}");
    }

    #[test]
    fn shadow_audit_tracks_coverage_bias_mape_and_counterfactual_savings() {
        let sam = samsung_profile();
        let mut audit = ShadowAuditCounters::default();
        let est_ok = estimate_restore_cost(
            256 * MIB,
            &sam,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        // Observation 1: actual matches expected within conservative bound -> covered & agrees.
        shadow_observe_restore(
            &mut audit,
            "host_store_restore",
            256 * MIB,
            16_384,
            Some(10_000.0),
            &sam,
            est_ok,
            est_ok.expected_ms * 1.05,
            Some(RestoreAction::Restore),
        );
        assert_eq!(audit.observations, 1);
        assert_eq!(audit.conservative_covered, 1);
        assert_eq!(audit.decision_agreements, 1);
        assert_eq!(audit.decision_disagreements, 0);

        // Observation 2: severely degraded SSD where production restored (took 2,500 ms) while
        // F3d proposed Recompute (1,638 ms) -> disagreement with positive counterfactual savings!
        let mut slow = sam;
        slow.seq_read_bps = 120_000_000.0;
        slow.seq_read_p95_bps = Some(100_000_000.0);
        slow.runtime_degraded = true;
        let est_slow = estimate_restore_cost(
            256 * MIB,
            &slow,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        shadow_observe_restore(
            &mut audit,
            "honeycomb_restore",
            256 * MIB,
            16_384,
            Some(10_000.0),
            &slow,
            est_slow,
            2_500.0,
            Some(RestoreAction::Restore),
        );
        assert_eq!(audit.observations, 2);
        assert_eq!(audit.decision_disagreements, 1);
        assert!(
            audit.counterfactual_savings_ms > 800.0,
            "expected >800 ms counterfactual savings from avoiding slow restore, got {}",
            audit.counterfactual_savings_ms
        );
        assert!(audit.conservative_coverage() >= 0.5);
        assert!(audit.mape() >= 0.0);

        // Shadow tier comparison leaves production behavior untouched and records agreement.
        let prop = shadow_observe_tier_placement(
            &mut audit,
            "session_park",
            4 * GIB,
            262_144,
            0.8,
            10_000.0,
            TierHeadroom {
                vram_free_bytes: 8 * GIB,
                ram_free_bytes: 32 * GIB,
                nvme_free_bytes: 128 * GIB,
                vram_contended: true,
            },
            &sam,
            RestorePipelineMode::Pipelined {
                chunk_bytes: 8 * MIB,
                overlaps_verify: true,
                overlaps_h2d: true,
            },
            StorageWorkloadLoad::default(),
            MemoryTierChoice::ParkRam,
        );
        assert_eq!(prop.tier, MemoryTierChoice::ParkRam);
        assert_eq!(audit.decision_agreements, 2);
    }
}
