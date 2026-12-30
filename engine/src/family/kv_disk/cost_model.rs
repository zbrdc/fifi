//! Shared confidence-aware storage and memory-tier resource-cost model (F3d / F3d.1).
//!
//! Models independent sequential-read, random-read, sequential-write, durable-write, verification,
//! and PCIe/unified-memory transfer performance across VRAM, host RAM, and local NVMe.
//! Thus admission, breakeven (restore vs. recompute), and tier-placement policies share one
//! calibrated foundation across CUDA and MLX.
//!
//! Tracks empirical tail-latency quantiles (P50/P95/P99), measurement age, payload-scale
//! extrapolation uncertainty, recovery trend, and learned pipeline overlap. It does not rely solely
//! on symmetric mean+variance or fixed overlap constants.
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
/// Default ratio of fragmented/random-block read throughput to sequential read throughput without a
/// separate random-read calibration.
const DEFAULT_RAND_READ_RATIO: f64 = 0.65;
/// Conservative default stage-overlap efficiency before empirical pipelined restores are observed.
const DEFAULT_PIPELINE_OVERLAP_RATIO: f64 = 0.70;
/// Default CPU SHA-256 + CRC32C verification ceiling (2.5 GB/s).
pub(crate) const DEFAULT_VERIFY_BYTES_PER_SEC: f64 = 2.5e9;
/// Default host-to-device transfer bandwidth (12 GB/s, owned by [`crate::capability::probe::MeasuredTransportDesc`]).
pub(crate) const DEFAULT_H2D_BYTES_PER_SEC: f64 =
    crate::capability::probe::MeasuredTransportDesc::DEFAULT_H2D_BYTES_PER_SEC;
/// Default device-to-host transfer bandwidth (10 GB/s, owned by [`crate::capability::probe::MeasuredTransportDesc`]).
pub(crate) const DEFAULT_D2H_BYTES_PER_SEC: f64 =
    crate::capability::probe::MeasuredTransportDesc::DEFAULT_D2H_BYTES_PER_SEC;
/// Default fixed manifest/open/setup overhead (ms) per disk restoration (`>= 16 MiB`).
const BASE_DISK_OPEN_OVERHEAD_MS: f64 = 10.0;
/// Lower fixed manifest/open overhead (ms) for small single-object restores (`< 16 MiB`).
const SMALL_DISK_OPEN_OVERHEAD_MS: f64 = 3.0;
/// Sustained read ceiling (450 MB/s) toward which optimistic pre-GC read buckets are damped
/// while `gc_write_degraded()` indicates active NAND write-GC on a nearly-full SSD.
const GC_SUSTAINED_READ_CEILING_BPS: f64 = 450_000_000.0;
/// Default fixed H2D launch/synchronization overhead (ms).
const BASE_H2D_OVERHEAD_MS: f64 = 1.5;
/// Reference profile staleness horizon (seconds) for measurement-age confidence decay.
const PROFILE_STALE_HORIZON_SECS: f64 = 900.0;
/// Maximum rolling read samples retained for empirical P50/P95/P99 tail-rate estimation.
const TAIL_WINDOW_CAPACITY: usize = 32;
/// Opt-in experimental env knob allowing healthy reads to stay concurrent during NAND write-GC
/// degradation (`!write_healthy && read_healthy`). Defaults to `false` (conservative clamp).
pub(crate) const GC_ALLOW_CONCURRENT_READS_VAR: &str = "FIFI_KV_CACHE_GC_ALLOW_CONCURRENT_READS";

/// Tri-state parser for `FIFI_KV_CACHE_GC_ALLOW_CONCURRENT_READS` (`Some(true)` = explicit opt-in,
/// `Some(false)` = explicit rollback, `None` = follow capability-qualified default).
pub(crate) fn gc_allow_concurrent_reads_override() -> Option<bool> {
    let raw = std::env::var(GC_ALLOW_CONCURRENT_READS_VAR).ok()?;
    crate::family::mem::resource_cost::parse_bool_flag(GC_ALLOW_CONCURRENT_READS_VAR, &raw).ok()
}

/// Resolves GC read-concurrency policy via tri-state `env_override.unwrap_or(qualified_default)`.
/// Currently `qualified_default = false` pending dedicated serving qualification under NAND GC.
/// After qualification, `qualified_default` promotes to `true` for calibrated drives
/// while retaining explicit `=0` rollback.
pub(crate) fn gc_allow_concurrent_reads_from_env() -> bool {
    let qualified_default = false;
    gc_allow_concurrent_reads_override().unwrap_or(qualified_default)
}

/// Returns whether shadow-mode JSON logging (`FIFI_COST_MODEL_SHADOW=1`) is enabled via the shared
/// fail-closed tri-state parser (`env_override.unwrap_or(false)`).
pub(crate) fn cost_model_shadow_enabled() -> bool {
    crate::family::mem::resource_cost::cost_model_shadow_enabled_from_env().unwrap_or(false)
}

/// Execution backend class used to scope learned pipeline overlap coefficients. It prevents overlap
/// measured on one backend (e.g. discrete CUDA PCIe) from leaking into another (e.g. unified MLX).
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

/// Rolling per-payload-size-bucket read distribution keeping single-object (`< 512 MiB`) and
/// multi-object parallel (`>= 512 MiB`) read regimes strictly separate.
#[derive(Clone, Debug, Default)]
struct BucketReadStats {
    rates_bps: VecDeque<f64>,
    ewma_bps: f64,
    dev_bps: f64,
    samples: u32,
}

/// Snapshot of calibrated read statistics for one [`PayloadSizeBucket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BucketReadCalibration {
    pub(crate) ewma_bps: f64,
    pub(crate) dev_bps: f64,
    pub(crate) quantiles: ReadQuantiles,
    pub(crate) samples: u32,
}

/// Rolling empirical distribution of observed verified read throughputs (`bytes/sec`) and payload
/// sizes. It captures asymmetric tail latency (P50 / P95 / P99 slow-tail throughput),
/// payload-bucket separation, noise-resistant recovery trend (2-sample hysteresis),
/// and context-conditioned pipeline overlap.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadDistributionTracker {
    /// Recent observed verified read throughputs (bytes/sec), newest at back.
    rates_bps: VecDeque<f64>,
    /// Per-payload-size-bucket read distributions preventing large multi-object reads from
    /// poisoning single-object restore predictions (and vice versa).
    by_bucket: BTreeMap<PayloadSizeBucket, BucketReadStats>,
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
            by_bucket: BTreeMap::new(),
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
    /// (`baseline_ewma_bps`) for noise-resistant trend hysteresis and per-size-bucket tracking.
    pub(crate) fn record_read(&mut self, bytes: u64, rate_bps: f64, baseline_ewma_bps: f64) {
        if !rate_bps.is_finite() || rate_bps < WRITE_RATE_FLOOR {
            return;
        }
        if self.rates_bps.len() >= TAIL_WINDOW_CAPACITY {
            self.rates_bps.pop_front();
        }
        self.rates_bps.push_back(rate_bps);
        let bucket = PayloadSizeBucket::of_bytes(bytes);
        let entry = self.by_bucket.entry(bucket).or_default();
        if entry.rates_bps.len() >= TAIL_WINDOW_CAPACITY {
            entry.rates_bps.pop_front();
        }
        entry.rates_bps.push_back(rate_bps);
        if entry.samples == 0 {
            entry.ewma_bps = rate_bps;
            entry.dev_bps = rate_bps * 0.15;
        } else {
            let abs_err = (rate_bps - entry.ewma_bps).abs();
            entry.ewma_bps = 0.30 * rate_bps + 0.70 * entry.ewma_bps;
            entry.dev_bps = 0.30 * abs_err + 0.70 * entry.dev_bps;
        }
        entry.samples = entry.samples.saturating_add(1);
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

    /// Updates the learned pipeline overlap ratio for `ctx` from an observed pipelined restoration.
    /// `serial_sum_ms` is the sum of overlapped stage durations. `bottleneck_ms` is the max stage
    /// duration, and `actual_body_ms` is the observed wall body latency.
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
        Self::quantiles_of(&self.rates_bps)
    }

    /// Size-bucket-scoped read calibration for `bytes`. For a bucket with samples, it isolates
    /// single-object (`< 512 MiB`) and multi-object parallel (`>= 512 MiB`) read regimes.
    pub(crate) fn bucket_calibration(&self, bytes: u64) -> Option<BucketReadCalibration> {
        let bucket = PayloadSizeBucket::of_bytes(bytes);
        let entry = self.by_bucket.get(&bucket)?;
        if entry.samples == 0 {
            return None;
        }
        Some(BucketReadCalibration {
            ewma_bps: entry.ewma_bps,
            dev_bps: entry.dev_bps,
            quantiles: Self::quantiles_of(&entry.rates_bps),
            samples: entry.samples,
        })
    }

    fn quantiles_of(samples: &VecDeque<f64>) -> ReadQuantiles {
        if samples.is_empty() {
            return ReadQuantiles::default();
        }
        let mut sorted: Vec<f64> = samples.iter().copied().collect();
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

    /// Returns any measured effective overlap ratio for an exact `OverlapContext`.
    pub(crate) fn learned_overlap_for(&self, ctx: OverlapContext) -> Option<f64> {
        self.learned_overlap
            .get(&ctx)
            .filter(|(_, samples)| *samples > 0)
            .map(|(ratio, _)| *ratio)
    }
}

/// Independent calibrated storage and bus performance profile for a cache directory's backing
/// device. It keeps read, write, random-read, durable-probe, tail-quantile, age, and scale
/// measurements separate. Thus asymmetric states (such as SLC write-cache bursts or NAND write-GC
/// slowdowns) are modeled explicitly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StorageDeviceProfile {
    /// Calibrated (or provisional prior) sequential verified read throughput (bytes/sec).
    pub(crate) seq_read_bps: f64,
    /// EWMA mean absolute deviation of observed sequential read throughput (bytes/sec).
    pub(crate) seq_read_dev_bps: f64,
    /// Empirical P95 slow-tail read throughput (5th percentile throughput, bytes/sec), absent
    /// until observed.
    pub(crate) seq_read_p95_bps: Option<f64>,
    /// Empirical P99 slow-tail read throughput (1st percentile throughput, bytes/sec), absent
    /// until observed.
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
    /// Latest single-sector `O_DIRECT` verification latency (ms), absent until measured.
    pub(crate) sector_verify_ms: Option<f64>,
    /// Persisted healthy single-sector verification latency baseline EWMA (ms), absent
    /// until established.
    pub(crate) sector_baseline_ms: Option<f64>,
    /// Learned effective pipeline overlap coefficient in `[0.0, 1.0]`, absent until measured.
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

    /// Applies an empirically measured [`crate::capability::probe::MeasuredTransportDesc`] to this
    /// cost model. Leaves existing values unchanged for `ConservativeDefault`.
    pub(crate) fn apply_transport_desc(
        &mut self,
        desc: crate::capability::probe::MeasuredTransportDesc,
    ) {
        if desc.is_measured() {
            self.h2d_bps = desc.h2d_bytes_per_sec;
            self.d2h_bps = desc.d2h_bytes_per_sec;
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

    /// True while durable writes are severely degraded (e.g. NAND GC on a nearly-full SSD)
    /// and calibrated reads stay above the healthy read floor.
    pub(crate) fn gc_write_degraded(&self) -> bool {
        !self.runtime_degraded && !self.write_healthy() && self.read_healthy()
    }

    /// Recommends maximum concurrent background NVMe readers.
    ///
    /// By default (`allow_gc_reads == false`), preserves the conservative GC clamp
    /// (`min(probe_write_bps, seq_read_bps) >= CONCURRENT_READ_RATE_FLOOR`).
    /// For `allow_gc_reads == true`, permits concurrent reads given empirically calibrated
    /// and healthy reads, even while durable writes remain in NAND GC recovery.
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

    /// Projects this calibrated storage profile into the shared `family::mem::resource_cost`
    /// ingestion contract without duplicating storage probes or rolling quantile tracking.
    pub(crate) fn to_resource_calibration_input(
        self,
        payload_bytes_hint: u64,
    ) -> crate::family::mem::resource_cost::StorageCalibrationInput {
        crate::family::mem::resource_cost::StorageCalibrationInput {
            seq_read_bps: self.seq_read_bps,
            seq_read_p95_bps: self.seq_read_p95_bps,
            seq_read_samples: self.seq_read_samples,
            read_age_secs: self.read_age_secs as f64,
            write_bps: Some(self.seq_write_bps),
            h2d_bps: Some(self.h2d_bps),
            d2h_bps: Some(self.d2h_bps),
            learned_overlap: self.learned_overlap_ratio,
            runtime_degraded: self.runtime_degraded,
            payload_bytes_hint: if payload_bytes_hint > 0 {
                payload_bytes_hint
            } else {
                self.max_calibrated_read_bytes
            },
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
    /// overlap across chunks of `chunk_bytes`. It pays fill/drain latency once and scales ideal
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
    /// Conservative upper-bound latency (ms) for breakeven and SLO admission decisions. It
    /// incorporates empirical P95/P99 slow tails, variance, small-sample uncertainty, staleness,
    /// payload-scale extrapolation, trend, and active contention.
    pub(crate) conservative_ms: f64,
    /// Estimator confidence in `[0.0, 1.0]` (higher with more stable, fresh, in-scale samples).
    pub(crate) confidence: f64,
    /// Estimated storage transfer component (ms).
    pub(crate) storage_read_ms: f64,
    /// Estimated CPU integrity verification component (ms).
    pub(crate) verify_ms: f64,
    /// Estimated host-to-device transfer component in ms (`0.0` for `include_h2d == false`).
    pub(crate) h2d_ms: f64,
    /// Estimated queue / contention wait overhead (ms).
    pub(crate) queue_wait_ms: f64,
    /// Wall time saved by overlapping stages in `RestorePipelineMode::Pipelined` (ms).
    pub(crate) pipeline_overlap_savings_ms: f64,
    /// Effective read throughput (bytes/sec) used for `expected_ms`.
    pub(crate) effective_read_bps: f64,
}

fn gc_damped_rate(rate_bps: f64, gc_ln_ratio: f64) -> f64 {
    if gc_ln_ratio > 0.0 && rate_bps > GC_SUSTAINED_READ_CEILING_BPS {
        GC_SUSTAINED_READ_CEILING_BPS
            + (rate_bps - GC_SUSTAINED_READ_CEILING_BPS) / (1.0 + 2.0 * gc_ln_ratio)
    } else {
        rate_bps
    }
}

struct RestoreUncertaintyInputs {
    rel_dev: f64,
    age_frac: f64,
    scale_penalty_octaves: f64,
    gc_ln_ratio: f64,
    sector_ratio: f64,
    has_competing_load: bool,
}

fn restore_confidence(profile: &StorageDeviceProfile, u: &RestoreUncertaintyInputs) -> f64 {
    let sample_sat = (profile.seq_read_samples as f64) / ((profile.seq_read_samples as f64) + 4.0);
    let freshness_factor = 1.0 / (1.0 + 0.5 * u.age_frac);
    let extrapolation_factor = 1.0 / (1.0 + 0.22 * u.scale_penalty_octaves);
    let workload_unseen_pen = if u.has_competing_load { 0.85 } else { 1.0 };
    let trend_pen = match profile.recovery_trend {
        RecoveryTrend::Improving | RecoveryTrend::Stable => 1.0,
        RecoveryTrend::Worsening => 0.75,
    };
    let contention_pen = if profile.runtime_degraded {
        0.55
    } else if profile.gc_write_degraded() || u.sector_ratio > 3.0 {
        0.75
    } else {
        1.0
    };
    (sample_sat
        * (1.0 - 0.65 * u.rel_dev)
        * freshness_factor
        * extrapolation_factor
        * workload_unseen_pen
        * trend_pen
        * contention_pen)
        .clamp(0.05, 0.98)
}

fn restore_conservative_ms(
    profile: &StorageDeviceProfile,
    u: &RestoreUncertaintyInputs,
    queue_wait_ms: f64,
    body_ms: f64,
    expected_ms: f64,
    any_load: bool,
    tail_body_ms: Option<f64>,
) -> f64 {
    let small_sample_boost = if profile.seq_read_samples == 0 {
        0.45
    } else {
        0.35 / ((profile.seq_read_samples as f64) + 1.0)
    };
    let gc_severity_boost = if profile.gc_write_degraded() {
        // Physical calibration on a 95%-full client NVMe SSD showed bimodal 3x-4.7x
        // read stalls when durable write probes fall far below healthy (31-35 MiB/s vs 100 MiB/s).
        // Scale conservative headroom smoothly with ln(healthy_floor / probe_write_bps).
        0.75 + 1.15 * u.gc_ln_ratio
    } else {
        0.0
    };
    let state_boost = if profile.runtime_degraded {
        0.55_f64.max(gc_severity_boost)
    } else if profile.gc_write_degraded() {
        gc_severity_boost
    } else if u.sector_ratio > 3.0 {
        0.25
    } else {
        0.0
    };
    let load_boost = if any_load { 0.20 } else { 0.0 };
    let trend_boost = match profile.recovery_trend {
        RecoveryTrend::Worsening => 0.20,
        RecoveryTrend::Stable | RecoveryTrend::Improving => 0.0,
    };
    let age_boost = 0.25 * u.age_frac;
    let scale_boost = (0.12 * u.scale_penalty_octaves).min(0.65);
    let tail_uncertainty = 1.0 + scale_boost + age_boost + state_boost + trend_boost + load_boost;
    let conservative_factor = 1.0
        + 1.4 * u.rel_dev
        + small_sample_boost
        + state_boost
        + load_boost
        + trend_boost
        + age_boost
        + scale_boost;
    let q_scaled = queue_wait_ms * (1.0 + state_boost + trend_boost);
    let parametric_conservative_ms = q_scaled + body_ms * conservative_factor;
    let tail_conservative_ms =
        tail_body_ms.map_or(0.0, |p95_body_ms| q_scaled + p95_body_ms * tail_uncertainty);
    parametric_conservative_ms
        .max(tail_conservative_ms)
        .max(expected_ms)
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

    let gc_ln_ratio = if profile.gc_write_degraded() {
        (HEALTHY_DEFAULT_PROBE_FLOOR_BPS / profile.probe_write_bps.max(WRITE_RATE_FLOOR))
            .clamp(1.0, 10.0)
            .ln()
    } else {
        0.0
    };
    let raw_read_bps = gc_damped_rate(
        access_adjusted_rate(profile.seq_read_bps, profile.rand_read_bps, access),
        gc_ln_ratio,
    );

    // Account for concurrent restores, incremental background spills, and MoE expert streaming
    // sharing the same physical SSD.
    //
    // Physical NVMe calibration across both high-end and nearly-full client SSDs shows:
    // - Concurrent readers share deep internal NAND channel queues sub-linearly (~0.35 per extra
    //   reader when healthy, ~0.55 under NAND write-GC or runtime degradation).
    // - Competing sequential read streams (MoE expert streaming) share bandwidth proportionally
    //   rather than subtracting an absolute floor that can collapse P95 slow-tail estimates to
    //   `MIN_EFFECTIVE_READ_BPS`.
    let expert_load = load.expert_stream_bps.max(0.0);
    let per_reader_overhead = if profile.runtime_degraded || profile.gc_write_degraded() {
        0.55
    } else {
        0.35
    };
    let ssd_concurrency = 1.0
        + per_reader_overhead * (load.active_restores as f64)
        + 0.60 * (load.active_spills as f64);
    let expert_share_ratio = (expert_load / raw_read_bps.max(MIN_EFFECTIVE_READ_BPS)).min(2.5);
    let available_read_bps =
        (raw_read_bps / (ssd_concurrency + 0.85 * expert_share_ratio)).max(MIN_EFFECTIVE_READ_BPS);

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
    let base_open_ms = if bytes < (16 << 20) {
        SMALL_DISK_OPEN_OVERHEAD_MS
    } else {
        BASE_DISK_OPEN_OVERHEAD_MS
    };
    let queue_wait_ms = base_open_ms
        + (load.active_restores as f64) * (base_open_ms * 0.75)
        + (load.active_spills as f64) * (base_open_ms * 0.5)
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

    let uncertainty = RestoreUncertaintyInputs {
        rel_dev: (profile.seq_read_dev_bps / profile.seq_read_bps.max(WRITE_RATE_FLOOR))
            .clamp(0.05, 0.80),
        age_frac: ((profile.read_age_secs as f64) / PROFILE_STALE_HORIZON_SECS).clamp(0.0, 2.0),
        scale_penalty_octaves: if profile.max_calibrated_read_bytes > 0
            && bytes > profile.max_calibrated_read_bytes
        {
            ((bytes as f64) / (profile.max_calibrated_read_bytes as f64))
                .log2()
                .max(0.0)
        } else {
            0.0
        },
        gc_ln_ratio,
        sector_ratio,
        has_competing_load: expert_load > 0.0 || load.active_restores > 0,
    };
    let confidence = restore_confidence(profile, &uncertainty);

    let tail_body_ms = profile
        .seq_read_p95_bps
        .or(profile.seq_read_p99_bps)
        .filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR)
        .map(|p95_raw| {
            let p95_adj = gc_damped_rate(
                access_adjusted_rate(p95_raw, profile.rand_read_bps, access),
                gc_ln_ratio,
            );
            let p95_expert_ratio = (expert_load / p95_adj.max(MIN_EFFECTIVE_READ_BPS)).min(2.5);
            let p95_eff =
                (p95_adj / (ssd_concurrency + 0.85 * p95_expert_ratio)).max(MIN_EFFECTIVE_READ_BPS);
            let p95_read_ms = (bytes_f / p95_eff) * 1_000.0;
            compose_pipeline_body(
                bytes_f,
                p95_read_ms,
                verify_ms,
                h2d_ms,
                pipeline,
                (overlap_coeff * 0.85).clamp(0.0, 1.0),
            )
            .0
        });
    let any_load = uncertainty.has_competing_load || load.active_spills > 0;
    let conservative_ms = restore_conservative_ms(
        profile,
        &uncertainty,
        queue_wait_ms,
        body_ms,
        expected_ms,
        any_load,
        tail_body_ms,
    );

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

fn access_adjusted_rate(seq_bps: f64, rand_bps: Option<f64>, access: StorageAccessPattern) -> f64 {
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

/// Decides whether restoring a cached prefix beats cold prefill recomputation using a
/// confidence-weighted risk-adjusted restoration cost. It hedges more toward `conservative_ms` at
/// low calibration confidence, while enforcing full `conservative_ms` against any explicit
/// `ttft_budget_ms` SLO.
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
    let risk_weight = 0.20 + 0.30 * (1.0 - restore.confidence.clamp(0.0, 1.0));
    let risk_adjusted_ms = restore.expected_ms
        + risk_weight * (restore.conservative_ms - restore.expected_ms).max(0.0);

    let (action, reason) = if prefix_tokens == 0 {
        (RestoreAction::Recompute, "no_prefix_tokens")
    } else if let Some(budget) = ttft_budget_ms
        && budget.is_finite()
        && restore.conservative_ms > budget
        && recompute_ms <= budget
    {
        (RestoreAction::Recompute, "conservative_restore_exceeds_slo")
    } else if risk_adjusted_ms < recompute_ms {
        (
            RestoreAction::Restore,
            "risk_adjusted_restore_beats_recompute",
        )
    } else {
        (
            RestoreAction::Recompute,
            "recompute_beats_risk_adjusted_restore",
        )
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
    /// True while the active workload needs VRAM immediately for another running session.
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
/// and recompute. It favors GPU and RAM residency as long as capacity and measured costs
/// justify it.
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
/// Tracks prediction bias, mean absolute percentage error (MAPE), and conservative upper-bound
/// coverage (`actual_ms <= conservative_ms`). It also tracks agreement/disagreement counts
/// against existing production policies, and counterfactual latency savings without changing
/// runtime behavior.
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
    /// Latency regret (ms) incurred for a Restore proposal by F3d where actual restore
    /// exceeded recompute.
    pub(crate) false_restore_regret_ms: f64,
    /// Latency regret (ms) incurred for a Recompute proposal by F3d where actual restore
    /// was faster.
    pub(crate) false_recompute_regret_ms: f64,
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

        if let Some(prop) = proposed
            && prop.recompute_ms.is_finite()
            && prop.recompute_ms > 0.0
        {
            match prop.action {
                RestoreAction::Restore if actual_ms > prop.recompute_ms => {
                    self.false_restore_regret_ms += actual_ms - prop.recompute_ms;
                }
                RestoreAction::Recompute if actual_ms < prop.recompute_ms => {
                    self.false_recompute_regret_ms += prop.recompute_ms - actual_ms;
                }
                _ => {}
            }
        }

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

    /// Mean signed prediction error (`actual_ms - expected_ms`). Positive values mean optimistic
    /// underestimation, and negative values mean pessimistic overestimation.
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

    pub(crate) fn total_regret_ms(&self) -> f64 {
        self.false_restore_regret_ms + self.false_recompute_regret_ms
    }

    pub(crate) fn mean_regret_ms(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.total_regret_ms() / (self.observations as f64)
        }
    }
}

/// Shadow-mode observer for completed restores. It updates `audit` and, with
/// `FIFI_COST_MODEL_SHADOW=1`, emits a structured `fifi: cost_model_shadow` JSON line.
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

/// Shadow-mode observer for tier placement across VRAM, RAM, and NVMe. It updates `audit`
/// and, with `FIFI_COST_MODEL_SHADOW=1`, logs `fifi: cost_model_shadow` without changing
/// production placement.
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
        assert!(
            !gc.write_healthy(),
            "4.3 MiB/s fsync write probe is degraded"
        );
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
        let idle_dec =
            evaluate_restore_vs_recompute(prefix_tokens, prefill_tok_per_s, idle_est, None);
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
        assert_eq!(
            contended_dec.action,
            RestoreAction::Recompute,
            "{contended_dec:?}"
        );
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
        assert_eq!(
            drop_dec.tier,
            MemoryTierChoice::DropAndRecompute,
            "{drop_dec:?}"
        );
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

    #[test]
    fn storage_profile_bridges_cleanly_into_resource_cost_estimator() {
        use crate::family::mem::phase_residency::PhaseThroughput;
        use crate::family::mem::resource_cost::{
            ContentionState, HardwareClass, KvRestoreRequest, ResourceCostEstimator,
        };

        let sam = samsung_profile();
        let mut est = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        est.ingest_storage_profile(sam.to_resource_calibration_input(256 * MIB), 100.0);
        est.sync_from_phase_throughput(
            PhaseThroughput {
                prefill_tok_s: 4_000.0,
                decode_tok_s: 80.0,
            },
            100.0,
        );

        let kv_eval = est
            .estimate_kv_restore(
                KvRestoreRequest {
                    total_prompt_tokens: 32_768,
                    ram_best_len: 0,
                    candidate_key_len: 32_768,
                    snapshot_bytes: 256 * MIB,
                    temporary_stage_bytes: 32 * MIB,
                    contention: ContentionState::Idle,
                },
                100.0,
            )
            .expect("calibrated storage profile must produce a KvRestore evaluation");
        assert!(kv_eval.expected_latency_ms > 100.0);
        assert!(kv_eval.conservative_latency_ms >= kv_eval.expected_latency_ms);
        assert!(kv_eval.confidence.sample_count >= 6);
        assert!(!kv_eval.confidence.degraded);
        assert!(kv_eval.expected_future_savings_ms > 0.0);
    }

    #[test]
    fn payload_bucket_isolation_and_proportional_expert_sharing_avoid_p95_collapse() {
        // 1. Multi-object 4 GiB reads (3.7 GB/s) must NOT poison single-object 256 MiB calibration
        //    (940 MB/s), matching Samsung 990 PRO F3d.2 physical calibration measurements.
        let mut tracker = ReadDistributionTracker::default();
        tracker.record_read(256 * MIB, 940_000_000.0, 940_000_000.0);
        tracker.record_read(256 * MIB, 950_000_000.0, 940_000_000.0);
        tracker.record_read(4 * GIB, 3_750_000_000.0, 945_000_000.0);
        tracker.record_read(4 * GIB, 3_640_000_000.0, 2_000_000_000.0);

        let med = tracker
            .bucket_calibration(256 * MIB)
            .expect("medium bucket");
        let large = tracker.bucket_calibration(4 * GIB).expect("large bucket");
        assert!(
            med.ewma_bps < 1_100_000_000.0,
            "256 MiB bucket must stay near 940 MB/s, got {}",
            med.ewma_bps
        );
        assert!(
            large.ewma_bps > 3_500_000_000.0,
            "4 GiB bucket must stay near 3.7 GB/s, got {}",
            large.ewma_bps
        );

        // 2. Heavy competing expert streaming (2.1 GB/s) against a 945 MB/s profile with a 620 MB/s
        //    P95 slow tail must share bandwidth proportionally instead of clamping to 10 MB/s.
        let mut sam = samsung_profile();
        sam.seq_read_bps = 945_000_000.0;
        sam.seq_read_p95_bps = Some(620_000_000.0);
        let est = estimate_restore_cost(
            256 * MIB,
            &sam,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad {
                active_restores: 0,
                active_spills: 0,
                expert_stream_bps: 2_150_000_000.0,
                pcie_competing_bps: 0.0,
            },
            false,
        );
        assert!(
            est.conservative_ms < 2_500.0,
            "proportional sharing must avoid 26s floor collapse, got {} ms",
            est.conservative_ms
        );
        assert!(est.conservative_ms > est.expected_ms);

        // 3. Stale profile (1800s) must strictly widen conservative_ms even when P95 dominates.
        let fresh_est = estimate_restore_cost(
            256 * MIB,
            &sam,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        let mut stale = sam;
        stale.read_age_secs = 1_800;
        let stale_est = estimate_restore_cost(
            256 * MIB,
            &stale,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(stale_est.confidence < fresh_est.confidence);
        assert!(
            stale_est.conservative_ms > fresh_est.conservative_ms * 1.25,
            "stale profile must widen P95-backed conservative bound: fresh={} stale={}",
            fresh_est.conservative_ms,
            stale_est.conservative_ms
        );

        // 4. Severe NAND write-GC (probe 20 MiB/s) must widen conservative_ms significantly more
        //    than mild GC (probe 80 MiB/s) to cover bimodal GC read stalls on nearly-full SSDs.
        let mut mild_gc = sam;
        mild_gc.probe_write_bps = 80.0 * (MIB as f64);
        let mut severe_gc = sam;
        severe_gc.probe_write_bps = 20.0 * (MIB as f64);
        let mild_est = estimate_restore_cost(
            256 * MIB,
            &mild_gc,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        let severe_est = estimate_restore_cost(
            256 * MIB,
            &severe_gc,
            StorageAccessPattern::Sequential,
            RestorePipelineMode::Serialized,
            StorageWorkloadLoad::default(),
            false,
        );
        assert!(mild_gc.gc_write_degraded() && severe_gc.gc_write_degraded());
        assert!(
            severe_est.conservative_ms > mild_est.conservative_ms * 1.5,
            "severe GC probe must widen conservative bound over mild GC: mild={} severe={}",
            mild_est.conservative_ms,
            severe_est.conservative_ms
        );
    }

    /// Physical NVMe calibration campaign (F3d.2) exercising real `KvDisk` `O_DIRECT` + CRC32C +
    /// SHA-256 writes/reads across two distinct physical NVMe drives.
    ///
    /// Invoked explicitly via:
    /// `F3D2_SAMSUNG_DIR=... F3D2_KINGSTON_DIR=... F3D2_CAL_OUT_JSON=... cargo test --lib \
    ///   family::kv_disk::cost_model::tests::f3d2_physical_calibration_campaign -- --ignored --nocapture --test-threads=1`
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "physical NVMe multi-GiB calibration campaign; run explicitly with F3D2_* env vars"]
    fn f3d2_physical_calibration_campaign() {
        use super::super::{
            Capture, FamilyContract, KvDisk, LoadIdentity, ObjectRole, Push, WriteSpec,
        };
        use std::io::Read as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        use std::path::{Path, PathBuf};
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, Ordering},
        };
        use std::time::{Duration, Instant};

        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn make_load(tag: &str) -> LoadIdentity {
            LoadIdentity {
                weights: format!("f3d2-cal-{tag}"),
                tokenizer: "tok".to_owned(),
                template: "tpl".to_owned(),
                numeric_path: "steps-fp16".to_owned(),
                layout: "f3d2-cal".to_owned(),
                family: FamilyContract {
                    adapter: "f3d2.cal",
                    backend: "linux.nvme",
                    snapshot_schema: "f3d2.v1",
                    payload_abi: "f3d2.payload.v1",
                    position_policy: "absolute",
                    render_mode: "chat",
                },
                tenant_scope: String::new(),
                recurrence: crate::family::kv_disk::RecurrenceDescriptor::stock(),
            }
        }

        fn split_objects(total_bytes: u64) -> Vec<u64> {
            const MAX_OBJ: u64 = 256 * MIB;
            let mut out = Vec::new();
            let mut rem = total_bytes;
            while rem > 0 {
                let n = rem.min(MAX_OBJ);
                out.push(n);
                rem -= n;
            }
            out
        }

        fn write_streaming_entry(
            cache: &mut KvDisk,
            key: &[u32],
            total_bytes: u64,
            seed: u8,
        ) -> f64 {
            let obj_bytes = split_objects(total_bytes);
            let obj_roles = vec![ObjectRole::Pages; obj_bytes.len()];
            let spec = WriteSpec {
                tokens: key.to_vec(),
                capture: Capture::Tip,
                object_bytes: obj_bytes,
                object_roles: obj_roles,
                reused_objects: Vec::new(),
            };
            let t0 = Instant::now();
            let job = cache.begin_write(spec).expect("begin_write");
            let chunk_size: usize = 8 << 20;
            let mut pattern = vec![0u8; chunk_size];
            for (i, b) in pattern.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(31) ^ (seed as usize)) & 0xff) as u8;
            }
            let mut remaining = total_bytes;
            let mut chunk_idx: u64 = 0;
            while remaining > 0 {
                let n = (remaining as usize).min(chunk_size);
                let mut buf = pattern[..n].to_vec();
                // Stamp each 8 MiB chunk uniquely so multi-object entries never content-dedup.
                let tag = chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(seed);
                buf[..8].copy_from_slice(&tag.to_le_bytes());
                chunk_idx += 1;
                loop {
                    match cache.push(&job, buf) {
                        Push::Sent => break,
                        Push::Full(back) => {
                            buf = back;
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Push::Dead => panic!("kv_disk writer thread died"),
                    }
                }
                remaining -= n as u64;
            }
            assert!(
                cache.wait_idle(Duration::from_secs(600)),
                "kv_disk writer timed out"
            );
            let events = cache.poll();
            let mut saw_done = false;
            for ev in events {
                match ev {
                    super::super::WriteEvent::Done { .. } => saw_done = true,
                    super::super::WriteEvent::Failed { reason, .. } => {
                        panic!("kv_disk write failed: {reason}");
                    }
                }
            }
            assert!(
                saw_done,
                "kv_disk writer completed without WriteEvent::Done"
            );
            t0.elapsed().as_secs_f64() * 1_000.0
        }

        fn read_verified_entry(cache: &mut KvDisk, key: &[u32], total_bytes: u64) -> f64 {
            let mut prompt = key.to_vec();
            prompt.push(0xFFFF_FFFF);
            let obj_bytes = split_objects(total_bytes);
            let cand = cache.lookup(&prompt).expect("written entry must exist");
            let t0 = Instant::now();
            let mut seen = 0u64;
            let stats = cache
                .read(&cand, &prompt, &obj_bytes, &mut |_obj, _off, bytes| {
                    seen += bytes.len() as u64;
                    Ok(())
                })
                .expect("verified KvDisk read");
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(seen, total_bytes);
            assert_eq!(stats.bytes, total_bytes);
            ms
        }

        fn make_profile(
            cache: &KvDisk,
            tracker: &ReadDistributionTracker,
            ewma_bps: Option<f64>,
            dev_bps: Option<f64>,
            samples: u32,
            age_secs: u64,
            target_bytes: u64,
        ) -> StorageDeviceProfile {
            let bucket = tracker.bucket_calibration(target_bytes);
            let q = bucket
                .map(|b| b.quantiles)
                .unwrap_or_else(|| tracker.quantiles());
            let (eff_ewma, eff_dev, eff_samples) = match bucket {
                Some(b) => (Some(b.ewma_bps), Some(b.dev_bps), b.samples),
                None => (ewma_bps, dev_bps, samples),
            };
            let mut prof = StorageDeviceProfile::from_calibration(
                cache.probe_rate(),
                eff_ewma.or_else(|| cache.calibrated_read_bps()),
                eff_dev.or_else(|| cache.calibrated_read_dev_bps()),
                q.p95_tail_bps.or_else(|| cache.calibrated_read_p95_bps()),
                eff_samples,
                age_secs,
                tracker.max_observed_bytes(),
                cache.calibrated_write_bps(),
                cache.calibrated_write_dev_bps,
                u32::from(cache.calibrated_write_bps().is_some()),
                cache.sector_verify_ms,
                cache.sector_baseline_ms,
                cache.is_runtime_degraded(),
            );
            prof.seq_read_p99_bps = q.p99_tail_bps;
            prof.recovery_trend = tracker.recovery_trend();
            prof
        }

        fn update_online_read(
            tracker: &mut ReadDistributionTracker,
            ewma_bps: &mut Option<f64>,
            dev_bps: &mut Option<f64>,
            samples: &mut u32,
            bytes: u64,
            actual_ms: f64,
        ) {
            let rate_bps = (bytes as f64) / (actual_ms / 1_000.0);
            let baseline = ewma_bps.unwrap_or(rate_bps);
            tracker.record_read(bytes, rate_bps, baseline);
            match *ewma_bps {
                Some(prev) => {
                    let abs_err = (rate_bps - prev).abs();
                    *ewma_bps = Some(0.30 * rate_bps + 0.70 * prev);
                    *dev_bps = Some(match *dev_bps {
                        Some(d) => 0.30 * abs_err + 0.70 * d,
                        None => abs_err,
                    });
                }
                None => {
                    *ewma_bps = Some(rate_bps);
                    *dev_bps = Some(rate_bps * 0.15);
                }
            }
            *samples = samples.saturating_add(1);
        }

        fn eval_decision_errors(
            bytes: u64,
            est: RestoreCostEstimate,
            actual_ms: f64,
        ) -> (u64, u64, u64, u64, f64, f64) {
            // 16 KiB/token KV density across 6 realistic prefill speeds (500..16000 tok/s).
            let prefix_tokens = ((bytes / (16 << 10)).max(256)) as usize;
            let rates = [500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0];
            let mut total = 0u64;
            let mut wrong = 0u64;
            let mut false_restore = 0u64;
            let mut false_recompute = 0u64;
            let mut false_restore_regret_ms = 0.0;
            let mut false_recompute_regret_ms = 0.0;
            for rate in rates {
                let recompute_ms = (prefix_tokens as f64 / rate) * 1_000.0;
                let truth_restore = actual_ms <= recompute_ms;
                let pred = evaluate_restore_vs_recompute(prefix_tokens, rate, est, None);
                let pred_restore = pred.action == RestoreAction::Restore;
                total += 1;
                if pred_restore != truth_restore {
                    wrong += 1;
                    if pred_restore {
                        false_restore += 1;
                        false_restore_regret_ms += (actual_ms - recompute_ms).max(0.0);
                    } else {
                        false_recompute += 1;
                        false_recompute_regret_ms += (recompute_ms - actual_ms).max(0.0);
                    }
                }
            }
            (
                total,
                wrong,
                false_restore,
                false_recompute,
                false_restore_regret_ms,
                false_recompute_regret_ms,
            )
        }

        fn measure_buffered_read_ms(path: &Path, drop_cache: bool) -> (f64, u64) {
            let mut file = std::fs::File::open(path).expect("open buffered file");
            if drop_cache {
                let _ = rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed);
            }
            let mut buf = vec![0u8; 4 << 20];
            let mut total = 0u64;
            let t0 = Instant::now();
            loop {
                let n = file.read(&mut buf).expect("buffered read");
                if n == 0 {
                    break;
                }
                total += n as u64;
            }
            (t0.elapsed().as_secs_f64() * 1_000.0, total)
        }

        fn run_drive_campaign(
            name: &str,
            root: &Path,
            include_8gib: bool,
            validation_mode: bool,
        ) -> serde_json::Value {
            let _guard = CleanupDir(root.to_path_buf());
            let _ = std::fs::remove_dir_all(root);
            std::fs::create_dir_all(root).expect("create drive scratch");

            let mut records: Vec<serde_json::Value> = Vec::new();
            let mut audit = ShadowAuditCounters::default();
            let mut dec_total = 0u64;
            let mut dec_wrong = 0u64;
            let mut dec_false_restore = 0u64;
            let mut dec_false_recompute = 0u64;
            let mut dec_false_restore_regret_ms = 0.0;
            let mut dec_false_recompute_regret_ms = 0.0;

            let quota = if include_8gib { 12 * GIB } else { 8 * GIB };
            let main_dir = root.join("main_cache");
            let (mut cache, _) = KvDisk::open(&main_dir, quota, &make_load(name)).expect("open");
            let startup_probe_mib_s = cache.probe_rate() / (MIB as f64);

            let mut tracker = ReadDistributionTracker::default();
            let mut ewma_bps: Option<f64> = None;
            let mut dev_bps: Option<f64> = None;
            let mut samples: u32 = 0;

            let mut record_case = |scenario: &str,
                                   bytes: u64,
                                   est: RestoreCostEstimate,
                                   actual_ms: f64,
                                   profile: &StorageDeviceProfile,
                                   extra: serde_json::Value| {
                let bias = est.expected_ms / actual_ms.max(0.01);
                let ape = (est.expected_ms - actual_ms).abs() / actual_ms.max(0.01);
                let covered = actual_ms <= est.conservative_ms;
                let (dt, dw, dfr, dfrec, fr_reg_ms, frec_reg_ms) =
                    eval_decision_errors(bytes, est, actual_ms);
                dec_total += dt;
                dec_wrong += dw;
                dec_false_restore += dfr;
                dec_false_recompute += dfrec;
                dec_false_restore_regret_ms += fr_reg_ms;
                dec_false_recompute_regret_ms += frec_reg_ms;
                shadow_observe_restore(
                    &mut audit,
                    name,
                    bytes,
                    ((bytes / (16 << 10)).max(256)) as usize,
                    Some(4_000.0),
                    profile,
                    est,
                    actual_ms,
                    Some(RestoreAction::Restore),
                );
                let size_range = match PayloadSizeBucket::of_bytes(bytes) {
                    PayloadSizeBucket::Small => "Small",
                    PayloadSizeBucket::Medium => "Medium",
                    PayloadSizeBucket::Large => "Large",
                };
                records.push(serde_json::json!({
                    "drive": name,
                    "scenario": scenario,
                    "size_range": size_range,
                    "bytes": bytes,
                    "mib": bytes as f64 / (MIB as f64),
                    "expected_ms": (est.expected_ms * 100.0).round() / 100.0,
                    "conservative_ms": (est.conservative_ms * 100.0).round() / 100.0,
                    "actual_ms": (actual_ms * 100.0).round() / 100.0,
                    "actual_mb_s": ((bytes as f64 / (actual_ms / 1_000.0)) / 1e6 * 10.0).round() / 10.0,
                    "bias_ratio": (bias * 1000.0).round() / 1000.0,
                    "ape": (ape * 1000.0).round() / 1000.0,
                    "covered": covered,
                    "confidence": (est.confidence * 1000.0).round() / 1000.0,
                    "gc_write_degraded": profile.gc_write_degraded(),
                    "decision_wrong": dw,
                    "decision_false_restore": dfr,
                    "decision_false_recompute": dfrec,
                    "false_restore_regret_ms": (fr_reg_ms * 10.0).round() / 10.0,
                    "false_recompute_regret_ms": (frec_reg_ms * 10.0).round() / 10.0,
                    "total_regret_ms": ((fr_reg_ms + frec_reg_ms) * 10.0).round() / 10.0,
                    "decision_total": dt,
                    "extra": extra,
                }));
            };

            // 1. Healthy idle payload size sweep (standard vs independent held-out validation).
            let mut sizes = if validation_mode {
                vec![
                    8 * MIB,
                    32 * MIB,
                    128 * MIB,
                    512 * MIB,
                    1_536 * MIB,
                    3 * GIB,
                ]
            } else {
                vec![4 * MIB, 64 * MIB, 256 * MIB, GIB, 2 * GIB, 4 * GIB]
            };
            if include_8gib && !validation_mode {
                sizes.push(8 * GIB);
            }
            for (idx, &sz) in sizes.iter().enumerate() {
                let key: Vec<u32> = (0..2_049u32).map(|i| i + (idx as u32) * 10_000).collect();
                let write_ms = write_streaming_entry(&mut cache, &key, sz, idx as u8 + 1);
                let prof = make_profile(&cache, &tracker, ewma_bps, dev_bps, samples, 0, sz);
                let est = estimate_restore_cost(
                    sz,
                    &prof,
                    StorageAccessPattern::Sequential,
                    RestorePipelineMode::Serialized,
                    StorageWorkloadLoad::default(),
                    false,
                );
                let actual_ms = read_verified_entry(&mut cache, &key, sz);
                record_case(
                    "idle_size_sweep",
                    sz,
                    est,
                    actual_ms,
                    &prof,
                    serde_json::json!({ "write_ms": (write_ms * 10.0).round() / 10.0 }),
                );
                update_online_read(
                    &mut tracker,
                    &mut ewma_bps,
                    &mut dev_bps,
                    &mut samples,
                    sz,
                    actual_ms,
                );
                // Reclaim multi-GiB entries immediately to keep disk headroom safe.
                if sz >= GIB {
                    drop(cache);
                    let _ = std::fs::remove_dir_all(&main_dir);
                    let (reopened, _) =
                        KvDisk::open(&main_dir, quota, &make_load(name)).expect("reopen");
                    cache = reopened;
                }
            }

            // 2. Cold O_DIRECT vs cold buffered vs warm page cache on 256 MiB & 1 GiB.
            let mut cache_mode_results = Vec::new();
            for &sz in &[256 * MIB, GIB] {
                let raw_path = root.join(format!("pagecache_{sz}.bin"));
                {
                    let mut f = std::fs::File::create(&raw_path).expect("create raw");
                    let block = vec![0xA5u8; 8 << 20];
                    let mut rem = sz;
                    while rem > 0 {
                        let n = (rem as usize).min(block.len());
                        std::io::Write::write_all(&mut f, &block[..n]).expect("write raw");
                        rem -= n as u64;
                    }
                    f.sync_all().expect("sync raw");
                }
                let (cold_buf_ms, n1) = measure_buffered_read_ms(&raw_path, true);
                let (warm_buf_ms, n2) = measure_buffered_read_ms(&raw_path, false);
                assert_eq!(n1, sz);
                assert_eq!(n2, sz);
                let _ = std::fs::remove_file(&raw_path);

                let key: Vec<u32> = (0..2_049u32)
                    .map(|i| i + 900_000 + (sz / MIB) as u32)
                    .collect();
                let _ = write_streaming_entry(&mut cache, &key, sz, 77);
                let odirect_verified_ms = read_verified_entry(&mut cache, &key, sz);
                cache_mode_results.push(serde_json::json!({
                    "mib": sz / MIB,
                    "cold_odirect_verified_ms": (odirect_verified_ms * 10.0).round() / 10.0,
                    "cold_buffered_ms": (cold_buf_ms * 10.0).round() / 10.0,
                    "warm_pagecache_ms": (warm_buf_ms * 10.0).round() / 10.0,
                    "warm_vs_odirect_speedup": (odirect_verified_ms / warm_buf_ms.max(0.1) * 100.0).round() / 100.0,
                }));
                if sz >= GIB {
                    drop(cache);
                    let _ = std::fs::remove_dir_all(&main_dir);
                    let (reopened, _) =
                        KvDisk::open(&main_dir, quota, &make_load(name)).expect("reopen");
                    cache = reopened;
                }
            }

            // 3. Concurrent readers (1, 2, 4; reversed + 192 MiB in independent validation mode).
            let conc_sz = if validation_mode {
                192 * MIB
            } else {
                256 * MIB
            };
            let reader_counts: &[usize] = if validation_mode {
                &[4, 2, 1]
            } else {
                &[1, 2, 4]
            };
            for &readers in reader_counts {
                let mut dirs = Vec::new();
                for r in 0..readers {
                    let d = root.join(format!("conc_{readers}_{r}"));
                    let (mut c, _) =
                        KvDisk::open(&d, 2 * GIB, &make_load(name)).expect("open conc");
                    let k: Vec<u32> = (0..2_049u32)
                        .map(|i| i + (r as u32) * 5_000 + 50_000)
                        .collect();
                    let _ = write_streaming_entry(&mut c, &k, conc_sz, r as u8 + 10);
                    dirs.push((d, k, c));
                }
                let prof = make_profile(&cache, &tracker, ewma_bps, dev_bps, samples, 0, conc_sz);
                let est = estimate_restore_cost(
                    conc_sz,
                    &prof,
                    StorageAccessPattern::Sequential,
                    RestorePipelineMode::Serialized,
                    StorageWorkloadLoad {
                        active_restores: readers - 1,
                        active_spills: 0,
                        expert_stream_bps: 0.0,
                        pcie_competing_bps: 0.0,
                    },
                    false,
                );
                let barrier = Arc::new(std::sync::Barrier::new(readers));
                let handles: Vec<_> = dirs
                    .into_iter()
                    .map(|(d, k, mut c)| {
                        let b = Arc::clone(&barrier);
                        std::thread::spawn(move || {
                            b.wait();
                            let ms = read_verified_entry(&mut c, &k, conc_sz);
                            drop(c);
                            let _ = std::fs::remove_dir_all(&d);
                            ms
                        })
                    })
                    .collect();
                let mut latencies: Vec<f64> =
                    handles.into_iter().map(|h| h.join().unwrap()).collect();
                latencies.sort_by(|a, b| a.total_cmp(b));
                let worst_ms = *latencies.last().unwrap();
                record_case(
                    &format!("concurrent_readers_{readers}"),
                    conc_sz,
                    est,
                    worst_ms,
                    &prof,
                    serde_json::json!({ "readers": readers, "latencies_ms": latencies }),
                );
                if readers == 1 {
                    update_online_read(
                        &mut tracker,
                        &mut ewma_bps,
                        &mut dev_bps,
                        &mut samples,
                        conc_sz,
                        worst_ms,
                    );
                }
            }

            // 4. Sustained background write contention (O_DIRECT + fsync writer) + spill accounting.
            {
                let stop = Arc::new(AtomicBool::new(false));
                let stop_w = Arc::clone(&stop);
                let dd_path = root.join("dd_contention.bin");
                let dd_path_w = dd_path.clone();
                let writer = std::thread::spawn(move || {
                    let mut opts = std::fs::OpenOptions::new();
                    opts.create(true)
                        .write(true)
                        .truncate(true)
                        .custom_flags(rustix::fs::OFlags::DIRECT.bits() as i32);
                    if let Ok(mut f) = opts.open(&dd_path_w) {
                        let len = 4 << 20;
                        let raw = vec![0x77u8; len + 4096];
                        let off = (4096 - ((raw.as_ptr() as usize) % 4096)) % 4096;
                        let slice = &raw[off..off + len];
                        let mut chunks = 0usize;
                        while !stop_w.load(Ordering::Relaxed) {
                            let _ = std::io::Write::write_all(&mut f, slice);
                            let _ = f.sync_data();
                            chunks += 1;
                            if chunks >= 64 {
                                let _ = std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(0));
                                chunks = 0;
                            }
                        }
                    }
                });
                std::thread::sleep(Duration::from_millis(250));
                let key: Vec<u32> = (0..2_049u32).map(|i| i + 700_000).collect();
                let _ = write_streaming_entry(&mut cache, &key, 256 * MIB, 33);
                let prof = make_profile(&cache, &tracker, ewma_bps, dev_bps, samples, 0, 256 * MIB);
                let est = estimate_restore_cost(
                    256 * MIB,
                    &prof,
                    StorageAccessPattern::Sequential,
                    RestorePipelineMode::Serialized,
                    StorageWorkloadLoad {
                        active_restores: 0,
                        active_spills: 1,
                        expert_stream_bps: 0.0,
                        pcie_competing_bps: 0.0,
                    },
                    false,
                );
                let actual_ms = read_verified_entry(&mut cache, &key, 256 * MIB);
                stop.store(true, Ordering::Relaxed);
                let _ = writer.join();
                let _ = std::fs::remove_file(&dd_path);
                record_case(
                    "sustained_write_contention",
                    256 * MIB,
                    est,
                    actual_ms,
                    &prof,
                    serde_json::json!({ "active_spills": 1 }),
                );
            }

            // 5. Competing simulated MoE expert streaming (background sequential read load).
            {
                let expert_path = root.join("expert_stream.bin");
                {
                    let mut f = std::fs::File::create(&expert_path).expect("create expert file");
                    let block = vec![0x5Au8; 8 << 20];
                    for _ in 0..64 {
                        std::io::Write::write_all(&mut f, &block).expect("write expert");
                    }
                    f.sync_all().expect("sync expert");
                }
                let stop = Arc::new(AtomicBool::new(false));
                let bytes_streamed = Arc::new(AtomicU64::new(0));
                let stop_r = Arc::clone(&stop);
                let streamed_r = Arc::clone(&bytes_streamed);
                let ep = expert_path.clone();
                let t_stream_start = Instant::now();
                let streamer = std::thread::spawn(move || {
                    let mut buf = vec![0u8; 4 << 20];
                    while !stop_r.load(Ordering::Relaxed) {
                        if let Ok(mut f) = std::fs::File::open(&ep) {
                            let _ = rustix::fs::fadvise(&f, 0, None, rustix::fs::Advice::DontNeed);
                            while !stop_r.load(Ordering::Relaxed) {
                                match f.read(&mut buf) {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        streamed_r.fetch_add(n as u64, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                    }
                });
                std::thread::sleep(Duration::from_millis(200));
                let elapsed_pre = t_stream_start.elapsed().as_secs_f64().max(0.05);
                let est_expert_bps = (bytes_streamed.load(Ordering::Relaxed) as f64) / elapsed_pre;
                let key: Vec<u32> = (0..2_049u32).map(|i| i + 750_000).collect();
                let _ = write_streaming_entry(&mut cache, &key, 256 * MIB, 44);
                let prof = make_profile(&cache, &tracker, ewma_bps, dev_bps, samples, 0, 256 * MIB);
                let est = estimate_restore_cost(
                    256 * MIB,
                    &prof,
                    StorageAccessPattern::Sequential,
                    RestorePipelineMode::Serialized,
                    StorageWorkloadLoad {
                        active_restores: 0,
                        active_spills: 0,
                        expert_stream_bps: est_expert_bps.min(prof.seq_read_bps * 0.5),
                        pcie_competing_bps: 0.0,
                    },
                    false,
                );
                let actual_ms = read_verified_entry(&mut cache, &key, 256 * MIB);
                stop.store(true, Ordering::Relaxed);
                let _ = streamer.join();
                let _ = std::fs::remove_file(&expert_path);
                record_case(
                    "competing_expert_streaming",
                    256 * MIB,
                    est,
                    actual_ms,
                    &prof,
                    serde_json::json!({ "expert_stream_mb_s": (est_expert_bps / 1e6 * 10.0).round() / 10.0 }),
                );
            }

            // 6. Fresh vs stale profile comparison on reopen (0s vs 1800s stale).
            let key_reopen: Vec<u32> = (0..2_049u32).map(|i| i + 800_000).collect();
            let _ = write_streaming_entry(&mut cache, &key_reopen, 256 * MIB, 55);
            drop(cache);
            let (mut reopened, _) =
                KvDisk::open(&main_dir, quota, &make_load(name)).expect("reopen fresh");
            let fresh_prof = make_profile(
                &reopened,
                &tracker,
                ewma_bps,
                dev_bps,
                samples,
                0,
                256 * MIB,
            );
            let stale_prof = make_profile(
                &reopened,
                &tracker,
                ewma_bps,
                dev_bps,
                samples,
                1_800,
                256 * MIB,
            );
            let fresh_est = estimate_restore_cost(
                256 * MIB,
                &fresh_prof,
                StorageAccessPattern::Sequential,
                RestorePipelineMode::Serialized,
                StorageWorkloadLoad::default(),
                false,
            );
            let stale_est = estimate_restore_cost(
                256 * MIB,
                &stale_prof,
                StorageAccessPattern::Sequential,
                RestorePipelineMode::Serialized,
                StorageWorkloadLoad::default(),
                false,
            );
            let reopen_actual_ms = read_verified_entry(&mut reopened, &key_reopen, 256 * MIB);
            record_case(
                "reopen_fresh_profile",
                256 * MIB,
                fresh_est,
                reopen_actual_ms,
                &fresh_prof,
                serde_json::json!({ "age_secs": 0 }),
            );
            record_case(
                "reopen_stale_profile_1800s",
                256 * MIB,
                stale_est,
                reopen_actual_ms,
                &stale_prof,
                serde_json::json!({ "age_secs": 1800 }),
            );
            assert!(stale_est.confidence < fresh_est.confidence);
            assert!(stale_est.conservative_ms >= fresh_est.conservative_ms);
            drop(reopened);

            // 7. Post-burst NAND GC recovery probe + Arm A (1 reader) vs Arm B (2 readers).
            let burst_path = root.join("gc_burst.bin");
            {
                let mut f = std::fs::File::create(&burst_path).expect("create burst");
                let block = vec![0x3Cu8; 8 << 20];
                for _ in 0..256 {
                    std::io::Write::write_all(&mut f, &block).expect("write burst");
                }
                f.sync_all().expect("sync burst");
            }
            let _ = std::fs::remove_file(&burst_path);
            let gc_dir_a = root.join("gc_arm_a");
            let gc_dir_b = root.join("gc_arm_b");
            let (mut gc_a, _) =
                KvDisk::open(&gc_dir_a, 2 * GIB, &make_load(name)).expect("open gc a");
            let (mut gc_b, _) =
                KvDisk::open(&gc_dir_b, 2 * GIB, &make_load(name)).expect("open gc b");
            let ka: Vec<u32> = (0..2_049u32).map(|i| i + 850_000).collect();
            let kb: Vec<u32> = (0..2_049u32).map(|i| i + 860_000).collect();
            let _ = write_streaming_entry(&mut gc_a, &ka, 256 * MIB, 61);
            let _ = write_streaming_entry(&mut gc_b, &kb, 256 * MIB, 62);
            let gc_prof = make_profile(&gc_a, &tracker, ewma_bps, dev_bps, samples, 0, 256 * MIB);
            let arm_a_cap = gc_prof.recommended_read_concurrency(2, false);
            let arm_b_cap = gc_prof.recommended_read_concurrency(2, true);
            let t_arm_a = Instant::now();
            let a1 = read_verified_entry(&mut gc_a, &ka, 256 * MIB);
            let a2 = read_verified_entry(&mut gc_b, &kb, 256 * MIB);
            let arm_a_total_ms = t_arm_a.elapsed().as_secs_f64() * 1_000.0;

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let t_arm_b = Instant::now();
            let h1 = std::thread::spawn(move || {
                b1.wait();
                read_verified_entry(&mut gc_a, &ka, 256 * MIB)
            });
            let h2 = std::thread::spawn(move || {
                barrier.wait();
                read_verified_entry(&mut gc_b, &kb, 256 * MIB)
            });
            let b_r1 = h1.join().unwrap();
            let b_r2 = h2.join().unwrap();
            let arm_b_total_ms = t_arm_b.elapsed().as_secs_f64() * 1_000.0;

            fn summarize_subset(subset: &[&serde_json::Value]) -> serde_json::Value {
                let n = subset.len();
                if n == 0 {
                    return serde_json::json!({ "observations": 0 });
                }
                let nf = n as f64;
                let mean_bias = subset
                    .iter()
                    .map(|r| r["bias_ratio"].as_f64().unwrap())
                    .sum::<f64>()
                    / nf;
                let mape = subset
                    .iter()
                    .map(|r| r["ape"].as_f64().unwrap())
                    .sum::<f64>()
                    / nf;
                let mean_conf = subset
                    .iter()
                    .map(|r| r["confidence"].as_f64().unwrap())
                    .sum::<f64>()
                    / nf;
                let cov_cnt = subset
                    .iter()
                    .filter(|r| r["covered"].as_bool().unwrap_or(false))
                    .count();
                let dt: u64 = subset
                    .iter()
                    .map(|r| r["decision_total"].as_u64().unwrap_or(0))
                    .sum();
                let dw: u64 = subset
                    .iter()
                    .map(|r| r["decision_wrong"].as_u64().unwrap_or(0))
                    .sum();
                let dfr: u64 = subset
                    .iter()
                    .map(|r| r["decision_false_restore"].as_u64().unwrap_or(0))
                    .sum();
                let dfrec: u64 = subset
                    .iter()
                    .map(|r| r["decision_false_recompute"].as_u64().unwrap_or(0))
                    .sum();
                let fr_reg: f64 = subset
                    .iter()
                    .map(|r| r["false_restore_regret_ms"].as_f64().unwrap_or(0.0))
                    .sum();
                let frec_reg: f64 = subset
                    .iter()
                    .map(|r| r["false_recompute_regret_ms"].as_f64().unwrap_or(0.0))
                    .sum();
                let tot_reg = fr_reg + frec_reg;
                serde_json::json!({
                    "observations": n,
                    "mean_bias_ratio": (mean_bias * 1000.0).round() / 1000.0,
                    "mape": (mape * 1000.0).round() / 1000.0,
                    "mean_confidence": (mean_conf * 1000.0).round() / 1000.0,
                    "conservative_coverage": (cov_cnt as f64 / nf * 1000.0).round() / 1000.0,
                    "covered_count": cov_cnt,
                    "decision_total": dt,
                    "decision_wrong": dw,
                    "decision_wrong_rate": (dw as f64 / dt.max(1) as f64 * 1000.0).round() / 1000.0,
                    "decision_false_restore": dfr,
                    "decision_false_recompute": dfrec,
                    "false_restore_regret_ms": (fr_reg * 10.0).round() / 10.0,
                    "false_recompute_regret_ms": (frec_reg * 10.0).round() / 10.0,
                    "total_regret_ms": (tot_reg * 10.0).round() / 10.0,
                    "mean_regret_ms": (tot_reg / dt.max(1) as f64 * 10.0).round() / 10.0,
                })
            }

            let gc_subset: Vec<&serde_json::Value> = records
                .iter()
                .filter(|r| r["gc_write_degraded"].as_bool().unwrap_or(false))
                .collect();
            let by_size_range = serde_json::json!({
                "Small": summarize_subset(&records.iter().filter(|r| r["size_range"] == "Small").collect::<Vec<_>>()),
                "Medium": summarize_subset(&records.iter().filter(|r| r["size_range"] == "Medium").collect::<Vec<_>>()),
                "Large": summarize_subset(&records.iter().filter(|r| r["size_range"] == "Large").collect::<Vec<_>>()),
            });

            let n_rec = records.len().max(1) as f64;
            let mean_bias: f64 = records
                .iter()
                .map(|r| r["bias_ratio"].as_f64().unwrap())
                .sum::<f64>()
                / n_rec;
            let mape: f64 = records
                .iter()
                .map(|r| r["ape"].as_f64().unwrap())
                .sum::<f64>()
                / n_rec;
            let covered_count = records
                .iter()
                .filter(|r| r["covered"].as_bool().unwrap_or(false))
                .count();
            let coverage = covered_count as f64 / n_rec;

            serde_json::json!({
                "drive": name,
                "validation_mode": validation_mode,
                "startup_probe_mib_s": (startup_probe_mib_s * 100.0).round() / 100.0,
                "post_burst_probe_mib_s": (gc_prof.probe_write_bps / (MIB as f64) * 100.0).round() / 100.0,
                "post_burst_gc_write_degraded": gc_prof.gc_write_degraded(),
                "summary": {
                    "observations": records.len(),
                    "mean_bias_ratio": (mean_bias * 1000.0).round() / 1000.0,
                    "mape": (mape * 1000.0).round() / 1000.0,
                    "conservative_coverage": (coverage * 1000.0).round() / 1000.0,
                    "covered_count": covered_count,
                    "decision_total": dec_total,
                    "decision_wrong": dec_wrong,
                    "decision_wrong_rate": (dec_wrong as f64 / dec_total.max(1) as f64 * 1000.0).round() / 1000.0,
                    "decision_false_restore": dec_false_restore,
                    "decision_false_recompute": dec_false_recompute,
                    "false_restore_regret_ms": (dec_false_restore_regret_ms * 10.0).round() / 10.0,
                    "false_recompute_regret_ms": (dec_false_recompute_regret_ms * 10.0).round() / 10.0,
                    "total_regret_ms": ((dec_false_restore_regret_ms + dec_false_recompute_regret_ms) * 10.0).round() / 10.0,
                    "mean_regret_ms": ((dec_false_restore_regret_ms + dec_false_recompute_regret_ms) / dec_total.max(1) as f64 * 10.0).round() / 10.0,
                    "shadow_audit_coverage": (audit.conservative_coverage() * 1000.0).round() / 1000.0,
                    "shadow_audit_mape": (audit.mape() * 1000.0).round() / 1000.0,
                    "shadow_audit_total_regret_ms": (audit.total_regret_ms() * 10.0).round() / 10.0,
                },
                "gc_only_summary": summarize_subset(&gc_subset),
                "by_size_range": by_size_range,
                "gc_arms": {
                    "arm_a_recommended_concurrency": arm_a_cap,
                    "arm_b_recommended_concurrency": arm_b_cap,
                    "arm_a_serial_2x256m_wall_ms": (arm_a_total_ms * 10.0).round() / 10.0,
                    "arm_a_read1_ms": (a1 * 10.0).round() / 10.0,
                    "arm_a_read2_ms": (a2 * 10.0).round() / 10.0,
                    "arm_b_parallel_2x256m_wall_ms": (arm_b_total_ms * 10.0).round() / 10.0,
                    "arm_b_read1_ms": (b_r1 * 10.0).round() / 10.0,
                    "arm_b_read2_ms": (b_r2 * 10.0).round() / 10.0,
                    "arm_b_speedup": (arm_a_total_ms / arm_b_total_ms.max(0.1) * 100.0).round() / 100.0,
                },
                "pagecache_comparison": cache_mode_results,
                "records": records,
            })
        }

        let samsung_dir = std::env::var_os("F3D2_SAMSUNG_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("f3d2-cal-samsung"));
        let kingston_dir = std::env::var_os("F3D2_KINGSTON_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("f3d2-cal-kingston"));
        let include_8gib_samsung = std::env::var("F3D2_SAMSUNG_8GIB").ok().as_deref() == Some("1");
        let validation_mode = std::env::var("F3D2_VALIDATION_MODE").ok().as_deref() == Some("1");
        let sam = run_drive_campaign(
            "samsung_990_pro",
            &samsung_dir,
            include_8gib_samsung,
            validation_mode,
        );
        let king = run_drive_campaign(
            "kingston_om8pcp31024f",
            &kingston_dir,
            false,
            validation_mode,
        );
        let report = serde_json::json!({
            "campaign": if validation_mode { "f3d2_independent_validation" } else { "f3d2_physical_calibration" },
            "validation_mode": validation_mode,
            "drives": [sam, king],
        });
        let pretty = serde_json::to_string_pretty(&report).expect("serialize report");
        if let Ok(out_path) = std::env::var("F3D2_CAL_OUT_JSON") {
            if let Some(parent) = Path::new(&out_path).parent() {
                std::fs::create_dir_all(parent).expect("create output dir");
            }
            std::fs::write(&out_path, &pretty).expect("write report json");
        }
        println!("{pretty}");
        assert_eq!(report["drives"].as_array().unwrap().len(), 2);
    }
}
