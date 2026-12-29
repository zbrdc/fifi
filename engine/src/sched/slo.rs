//! Opt-in SLO-aware admission control, observe-only tracking, queue-head
//! deadline expiration, and adaptive time-budgeted prefill chunking.
//!
//! Operates in four explicit modes (default [`SloMode::Off`]):
//! - [`SloMode::Off`]: zero-lock disabled fast-path (`AtomicBool`/`AtomicUsize`) preserving
//!   existing queueing and scheduling behavior verbatim.
//! - [`SloMode::Observe`]: maintains continuous lightweight telemetry without ever rejecting
//!   requests. The telemetry covers pending prefill tokens, active decode sessions, EWMA prefill
//!   throughput, decode-step latency by concurrency bucket, predicted queue wait, and shadow
//!   would-reject counters.
//! - [`SloMode::Enforce`]: everything in `Observe` plus always-on HTTP `503` ingress admission
//!   shedding and queue-head deadline expiration against configured `ttft_slo_ms` /
//!   `tpot_slo_ms` contracts.
//! - [`SloMode::Auto`]: dynamic admission control that requires an explicit `ttft_slo_ms`
//!   or `tpot_slo_ms` contract. The mode starts in `Observe` behavior (absorbing momentary
//!   single-request jitter with zero 503s). It engages HTTP `503` enforcement only on sustained
//!   or severe overload, and automatically disengages back to observing after minimum dwell
//!   and load recovery.
//!
//! Adaptive prefill chunking (`adaptive_chunk: true`) runs independently of HTTP rejection. With
//! active decode streams (`decode_rows > 0`), it computes a time-budgeted chunk size from observed
//! prefill throughput. It applies engage/disengage hysteresis and minimum dwell times to prevent
//! flapping, and never penalizes uncontended prefill (`decode_rows == 0`). A tightening that would
//! violate an admitted cold slot's TTFT deadline makes it relax the chunk size.

use crate::family::prefix_index::TokenPrefixIndex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Conservative prefill throughput estimate (tokens/s) used during predictor warmup
/// before real prefill pieces have been timed.
const WARMUP_PREFILL_TOK_PER_S: f64 = 3_500.0;

/// Conservative decode step latency estimate (ms/step) used during predictor warmup
/// at full concurrency before real decode windows have been timed.
const WARMUP_DECODE_STEP_MS: f64 = 25.0;

/// Conservative host-to-device prefix state restoration latency (ms) used for unavailable byte
/// sizes before the first observed prefix restore completes.
const WARMUP_RESTORE_MS: f64 = 25.0;

/// Base overhead (ms) added to byte-proportional host-to-device snapshot transfers.
const RESTORE_H2D_BASE_MS: f64 = 8.0;

/// Conservative solo GPU setup + H2D transfer throughput prior (bytes/ms, 5.0 GB/s effective)
/// and bounds.
const WARMUP_H2D_BYTES_PER_MS: f64 = 5_000_000.0;
const MIN_H2D_BYTES_PER_MS: f64 = 500_000.0;
const MAX_H2D_BYTES_PER_MS: f64 = 25_000_000.0;

/// Conservative post-restore Tip snapshot D2H throughput (3.0 GB/s) added to disk-restored
/// prefixes whose chat turns persist an updated Tip before emitting token 1.
const TIP_SAVE_D2H_BYTES_PER_MS: f64 = 3_000_000.0;

/// Per-tick concurrent async H2D staging slice (`2 x 8 MiB` in `batch_worker`).
const CONCURRENT_H2D_BYTES_PER_TICK: f64 = 16.0 * 1024.0 * 1024.0;

/// Physical payload-byte and predicted copy-time ceiling. It lets a RAM-resident prefix root burst
/// H2D on the copy stream in one tick instead of 16 MiB/tick pacing. Physical transfer cost (not
/// token count) bounds it, so dense models and wider KV dtypes stay decode-safe.
pub(crate) const FAST_RAM_BURST_MAX_BYTES: u64 = 160 * 1024 * 1024;
const FAST_RAM_BURST_MAX_H2D_MS: f64 = 35.0;

/// EWMA smoothing factor for observed prefix state restoration latency and H2D throughput.
const RESTORE_EWMA_ALPHA: f64 = 0.25;

/// Bounds for clamped observed prefix restoration latency samples (ms).
const MIN_RESTORE_SAMPLE_MS: f64 = 0.5;
const MAX_RESTORE_SAMPLE_MS: f64 = 5_000.0;

/// Default target decode-interference pause budget (ms) for adaptive prefill chunking,
/// derived from RTX 3090 mixed-load measurements.
pub const DEFAULT_ADAPTIVE_ITL_TARGET_MS: f64 = 120.0;

/// Minimum allowed `itl_target_ms` budget (ms).
const MIN_ITL_TARGET_MS: f64 = 10.0;

/// Reserved scheduling/stream headroom (ms) subtracted alongside active `decode_step_ms` in the
/// conversion of `itl_target_ms` into a per-tick prefill budget.
const ADAPTIVE_ITL_HEADROOM_MS: f64 = 8.0;

/// Minimum prefill time slice (ms) retained in the sizing of adaptive chunks.
const MIN_ADAPTIVE_PREFILL_BUDGET_MS: f64 = 15.0;

/// Lower bound on adaptive chunk size (tokens) so prefill GEMM stays on the 256-token lattice
/// while protecting decode ITL. Staying on the lattice preserves 100% greedy parity
/// and prefill throughput.
const MIN_ADAPTIVE_CHUNK_TOKENS: usize = 256;

/// Alignment quantum for adaptive prefill chunk widths (tokens).
const ADAPTIVE_CHUNK_QUANTUM: usize = 64;

/// Hysteresis ratios around `itl_target_ms`: engage tighter chunking for a predicted tick ITL
/// (`decode_step_ms + prefill_ms`) that exceeds `1.15x` target. Disengage after sustained
/// `< 0.80x`.
const ADAPTIVE_ENGAGE_RATIO: f64 = 1.15;
const ADAPTIVE_DISENGAGE_RATIO: f64 = 0.80;

/// Consecutive low-interference ticks required before restoring normal chunk budget.
const ADAPTIVE_DISENGAGE_STREAK: u32 = 4;

/// Minimum dwell time between relaxing adaptive chunk size or disengaging back to Normal.
const ADAPTIVE_MIN_DWELL: Duration = Duration::from_millis(250);

/// Minimum token delta before relaxing an already-active tight chunk size.
const ADAPTIVE_RETUNE_DELTA_TOKENS: usize = 64;

/// Consecutive overload breaches within `AUTO_BREACH_WINDOW` required to engage
/// dynamic admission shedding (`Observing -> Enforcing`) in [`SloMode::Auto`].
const AUTO_ENGAGE_BREACHES: u32 = 2;

/// Recency window for counting consecutive overload breaches in [`SloMode::Auto`].
const AUTO_BREACH_WINDOW: Duration = Duration::from_secs(5);

/// Severe overload multiplier (`est_ms >= budget_ms * AUTO_SEVERE_RATIO`) that
/// engages [`SloMode::Auto`] immediately rather than admitting doomed overload.
const AUTO_SEVERE_RATIO: f64 = 1.50;

/// Minimum dwell time in `Enforcing` before [`SloMode::Auto`] may disengage back
/// to `Observing`, preventing per-request flapping under active bursts.
const AUTO_MIN_DWELL: Duration = Duration::from_secs(2);

/// Quiet period without overload breaches required before [`SloMode::Auto`]
/// disengages back to `Observing`.
const AUTO_QUIET_RECOVERY: Duration = Duration::from_secs(2);

/// Headroom ratios below which [`SloMode::Auto`] treats backlog/decode latency as
/// recovered enough to disengage enforcement back to observing.
const AUTO_DISENGAGE_TTFT_RATIO: f64 = 0.70;
const AUTO_DISENGAGE_TPOT_RATIO: f64 = 0.80;

/// Conservative remaining output-token assumption for a request with no explicit `max_tokens` cap.
const DEFAULT_EST_OUTPUT_TOKENS: usize = 128;

/// Upper cap on assumed remaining output tokens per active request so a single
/// huge `max_tokens` (e.g. 32K) does not poison `Retry-After` into minutes.
const MAX_EST_OUTPUT_TOKENS: usize = 512;

/// Positive floor on remaining output tokens for an active long/capped generation
/// so `est_slot_wait_ms` never collapses to zero while all slots remain occupied.
const MIN_CAPPED_REMAINING_DECODE: usize = 16;

/// Bounds on inferred GPU prefill throughput (tokens/s) and minimum positive
/// inferred prefill duration (ms) on mixed prefill+decode ticks.
const MIN_MIXED_INFERRED_PREFILL_MS: f64 = 1.0;
const MIN_MIXED_PREFILL_TOK_PER_S: f64 = 100.0;
const MAX_MIXED_PREFILL_TOK_PER_S: f64 = 200_000.0;

/// Minimum prefill piece length used to update the throughput EWMA. Tiny tail or dispatch-bound
/// pieces (e.g. short prefix-hit suffixes) thus do not distort the bulk prefill rate.
const MIN_EWMA_PREFILL_TOKENS: usize = 128;

/// EWMA smoothing factor for observed prefill throughput.
const PREFILL_EWMA_ALPHA: f64 = 0.30;

/// EWMA smoothing factor for observed decode window latency.
const DECODE_EWMA_ALPHA: f64 = 0.25;

/// Floor and ceiling on `retry_after_ms` returned on SLO overload.
const MIN_RETRY_AFTER_MS: u64 = 250;
const MAX_RETRY_AFTER_MS: u64 = 30_000;

/// Number of concurrency buckets for per-concurrency decode-step latency tracking:
/// `[0]: 1`, `[1]: 2`, `[2]: 3..=4`, `[3]: 5..=8`, `[4]: 9+`.
const DECODE_BUCKETS: usize = 5;

fn decode_bucket(rows: usize) -> usize {
    match rows {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

fn bucket_rep_rows(bucket: usize) -> f64 {
    match bucket {
        0 => 1.0,
        1 => 2.0,
        2 => 4.0,
        3 => 8.0,
        _ => 12.0,
    }
}

/// Operating mode of the per-engine SLO controller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SloMode {
    /// Completely disabled (default): zero-lock fast-path, zero tracking overhead.
    #[default]
    Off = 0,
    /// Observe-only mode: tracks pending prefill, active decode sessions, prefill
    /// throughput, bucketed decode latency, queue wait, and shadow would-reject
    /// counts without ever returning HTTP 503.
    Observe = 1,
    /// Enforcement mode: full tracking plus always-on HTTP 503 ingress shedding and
    /// queue-head deadline expiration against configured TTFT/TPOT deadlines.
    Enforce = 2,
    /// Dynamic admission mode (requires explicit TTFT/TPOT contract). The mode starts in observing
    /// behavior, engages HTTP 503 enforcement only on sustained/severe overload, and disengages
    /// back to observing after minimum dwell and recovery.
    Auto = 3,
}

impl SloMode {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Enforce => "enforce",
            Self::Auto => "auto",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" => Ok(Self::Off),
            "observe" | "shadow" => Ok(Self::Observe),
            "enforce" | "on" => Ok(Self::Enforce),
            "auto" | "dynamic" => Ok(Self::Auto),
            other => Err(format!(
                "slo.mode must be 'off', 'observe', 'enforce', or 'auto', got '{other}'"
            )),
        }
    }
}

/// Opt-in per-engine SLO admission, observation, and prefill-chunking configuration.
///
/// All fields default to disabled (`SloMode::Off`, `adaptive_chunk: false`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SloConfig {
    /// Tracking/enforcement mode (`Off`, `Observe`, `Enforce`, or `Auto`).
    pub mode: SloMode,
    /// Target time-to-first-token deadline from request arrival (ms).
    pub ttft_slo_ms: Option<f64>,
    /// Target time-per-output-token deadline during active decode (ms).
    pub tpot_slo_ms: Option<f64>,
    /// Optional static cap on prefill chunk width (tokens per tick while decodes are active).
    pub prefill_chunk_cap: Option<usize>,
    /// Opt-in automatic time-budgeted prefill chunking while decodes are active.
    pub adaptive_chunk: bool,
    /// Target decode-interference pause budget (ms) for adaptive prefill chunking.
    pub itl_target_ms: Option<f64>,
}

impl SloConfig {
    /// Explicit disabled configuration (default).
    pub const fn disabled() -> Self {
        Self {
            mode: SloMode::Off,
            ttft_slo_ms: None,
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        }
    }

    /// True for a tracker that actively maintains live reservations and EWMA telemetry (`Observe`,
    /// `Enforce`, `Auto`, or adaptive chunking that requires throughput estimates).
    pub fn tracking_enabled(&self) -> bool {
        self.mode != SloMode::Off || self.adaptive_chunk
    }

    /// True with an explicit TTFT or TPOT deadline contract configured.
    pub fn has_deadline(&self) -> bool {
        self.ttft_slo_ms.is_some() || self.tpot_slo_ms.is_some()
    }

    /// True for a configuration in which HTTP 503 admission shedding / queue-head expiration may
    /// trigger (`Enforce` unconditionally, or `Auto` dynamically under sustained overload).
    pub fn admission_enabled(&self) -> bool {
        matches!(self.mode, SloMode::Enforce | SloMode::Auto) && self.has_deadline()
    }

    /// True with any SLO feature (tracking, enforcement, static cap, or adaptive chunking) on.
    pub fn any_enabled(&self) -> bool {
        self.tracking_enabled() || self.prefill_chunk_cap.is_some()
    }

    /// Effective ITL pause target (ms) for active adaptive chunking.
    pub fn resolved_itl_target_ms(&self) -> f64 {
        self.itl_target_ms.unwrap_or(DEFAULT_ADAPTIVE_ITL_TARGET_MS)
    }

    /// Validates that any configured SLO thresholds are positive, finite, and consistent.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(ms) = self.ttft_slo_ms
            && (!ms.is_finite() || ms <= 0.0)
        {
            return Err(format!("slo.ttft_ms must be positive and finite, got {ms}"));
        }
        if let Some(ms) = self.tpot_slo_ms
            && (!ms.is_finite() || ms <= 0.0)
        {
            return Err(format!("slo.tpot_ms must be positive and finite, got {ms}"));
        }
        if let Some(chunk) = self.prefill_chunk_cap
            && chunk == 0
        {
            return Err("slo.prefill_chunk must be at least 1".to_string());
        }
        if let Some(ms) = self.itl_target_ms
            && (!ms.is_finite() || ms < MIN_ITL_TARGET_MS)
        {
            return Err(format!(
                "slo.itl_target_ms must be finite and >= {MIN_ITL_TARGET_MS}, got {ms}"
            ));
        }
        if self.itl_target_ms.is_some() && !self.adaptive_chunk {
            return Err("slo.itl_target_ms requires slo.adaptive_chunk=true".to_string());
        }
        if self.mode == SloMode::Off && self.adaptive_chunk {
            return Err(
                "slo.adaptive_chunk requires slo.mode='observe', 'enforce', or 'auto' (cannot combine with 'off')"
                    .to_string(),
            );
        }
        if matches!(self.mode, SloMode::Enforce | SloMode::Auto) && !self.has_deadline() {
            return Err(format!(
                "slo.mode='{}' requires slo.ttft_ms or slo.tpot_ms to be set",
                self.mode.as_str()
            ));
        }
        Ok(())
    }
}

/// Reason a request was shed by SLO admission control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SloRejectKind {
    /// Predicted TTFT at ingress exceeded `ttft_slo_ms`.
    IngressTtft,
    /// Predicted TPOT at ingress exceeded `tpot_slo_ms`.
    IngressTpot,
    /// Elapsed queue wait plus own prefill exceeded `ttft_slo_ms` before GPU start.
    QueueDeadline,
}

/// Structured SLO overload refusal with a defensible `Retry-After` hint.
#[derive(Clone, Debug, PartialEq)]
pub struct SloReject {
    pub kind: SloRejectKind,
    pub est_ms: f64,
    pub budget_ms: f64,
    pub retry_after_ms: u64,
}

impl SloReject {
    /// Whole seconds for the HTTP `Retry-After` response header (always >= 1).
    pub fn retry_after_secs(&self) -> u64 {
        self.retry_after_ms.div_ceil(1_000).max(1)
    }

    /// Client-facing overload message (never leaks internal paths or state).
    pub fn message(&self) -> String {
        let secs = self.retry_after_secs();
        match self.kind {
            SloRejectKind::IngressTtft => format!(
                "SLO admission rejected: predicted TTFT {:.0} ms exceeds {:.0} ms budget; retry after {}s",
                self.est_ms, self.budget_ms, secs
            ),
            SloRejectKind::IngressTpot => format!(
                "SLO admission rejected: predicted TPOT {:.1} ms exceeds {:.1} ms budget; retry after {}s",
                self.est_ms, self.budget_ms, secs
            ),
            SloRejectKind::QueueDeadline => format!(
                "SLO deadline expired in queue: projected TTFT {:.0} ms exceeds {:.0} ms budget; retry after {}s",
                self.est_ms, self.budget_ms, secs
            ),
        }
    }
}

/// Live cached prefix entry published by an executor for prefix-aware SLO admission.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PrefixCatalogEntry {
    /// Committed prompt prefix token sequence currently resident in the store.
    pub(crate) key: Arc<[u32]>,
    /// True for a pinned snapshot (`SaveKind::Root`), false for an LRU-evictable one.
    pub(crate) pinned: bool,
    /// Optional cache/tier-supplied estimated tier-read latency (ms), providing a
    /// direct integration seam for multi-tier (device / host-RAM / peer / NVMe) stores.
    pub(crate) restore_ms_hint: Option<f64>,
    /// Snapshot payload bytes to transfer host-to-device for a known size (`0` falls back to
    /// `restore_ms_hint` or the scalar `ewma_restore_ms`).
    pub(crate) restore_bytes: u64,
}

/// Prefix admission prediction class used for predicted-vs-actual TTFT calibration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefixPredClass {
    #[default]
    ColdMiss = 0,
    PinnedHit = 1,
    LruHit = 2,
}

/// Running predicted-vs-actual TTFT calibration accumulator for one prediction class.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefixCalibrationBucket {
    pub(crate) count: u64,
    pub(crate) sum_pred_ms: f64,
    pub(crate) sum_actual_ms: f64,
    pub(crate) sum_abs_err_ms: f64,
    pub(crate) max_abs_err_ms: f64,
}

impl PrefixCalibrationBucket {
    fn record(&mut self, pred_ms: f64, actual_ms: f64) {
        let abs_err = (pred_ms - actual_ms).abs();
        self.count = self.count.saturating_add(1);
        self.sum_pred_ms += pred_ms;
        self.sum_actual_ms += actual_ms;
        self.sum_abs_err_ms += abs_err;
        self.max_abs_err_ms = self.max_abs_err_ms.max(abs_err);
    }

    #[cfg(test)]
    pub(crate) fn mean_predicted_ms(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum_pred_ms / self.count as f64
        }
    }

    #[cfg(test)]
    pub(crate) fn mean_actual_ms(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum_actual_ms / self.count as f64
        }
    }

    fn format(&self, label: &str) -> String {
        if self.count == 0 {
            return format!("{label}=(n=0)");
        }
        let n = self.count as f64;
        format!(
            "{label}=(n={} pred={:.1}ms actual={:.1}ms mae={:.1}ms max_err={:.1}ms)",
            self.count,
            self.sum_pred_ms / n,
            self.sum_actual_ms / n,
            self.sum_abs_err_ms / n,
            self.max_abs_err_ms,
        )
    }
}

/// Summary of prefix-aware admission calibration and `predicted_hit -> actual_miss` counts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefixCalibrationReport {
    pub(crate) predicted_hit_actual_miss: u64,
    pub(crate) cold_miss: PrefixCalibrationBucket,
    pub(crate) pinned_hit: PrefixCalibrationBucket,
    pub(crate) lru_hit: PrefixCalibrationBucket,
}

/// Prefix-aware admission hint resolved for an incoming or queued prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PrefixAdmissionHint {
    /// Verified reusable prompt tokens already covered by a cached prefix (`< prompt_tokens`).
    pub(crate) reused_tokens: usize,
    /// Estimated state-restoration transfer latency in milliseconds (`T_restore`).
    pub(crate) restore_ms: f64,
    /// Whether the matched snapshot is pinned (`Root`) vs LRU-evictable.
    pub(crate) pinned: bool,
}

/// Consistent snapshot of one live job provided by the worker during a live
/// configuration transition (`Off -> Observe/Enforce/Auto` or config reload).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveJobSnapshot {
    pub prompt_tokens: usize,
    pub max_output_tokens: Option<u32>,
    pub remaining_prefill: usize,
    pub remaining_decode: usize,
    pub min_remaining_decode: usize,
    pub decoding: bool,
}

impl LiveJobSnapshot {
    pub(crate) fn from_job_state(
        remaining_prefill: usize,
        max_output_tokens: Option<u32>,
        decoding: bool,
    ) -> Self {
        let (est_output, min_remaining_decode) = estimate_output_tokens(max_output_tokens);
        Self {
            prompt_tokens: remaining_prefill,
            max_output_tokens,
            remaining_prefill,
            remaining_decode: est_output,
            min_remaining_decode,
            decoding,
        }
    }

    pub(crate) fn with_prompt(mut self, prompt_tokens: usize) -> Self {
        self.prompt_tokens = prompt_tokens;
        self
    }
}

/// Context the batch scheduler passes each tick to select the effective prefill chunk budget.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrefillTickContext {
    pub decode_rows: usize,
    pub base_chunk: usize,
    pub max_slot_remaining: usize,
    pub earliest_cold: Option<(Instant, usize)>,
}

/// Point-in-time snapshot of SLO admission, observation, and adaptive chunking
/// counters/gauges for `/metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SloSnapshot {
    /// Active mode: `0` = off, `1` = observe, `2` = enforce, `3` = auto.
    pub mode: u64,
    /// `1` for currently active HTTP 503 admission enforcement (`Enforce`, or `Auto` while engaged
    /// under overload), `0` otherwise.
    pub enforcing_active: u64,
    /// Total `Observing <-> Enforcing` state transitions in `Auto` mode.
    pub auto_transitions: u64,
    /// Monotonic configuration generation number.
    pub config_generation: u64,
    pub rejected_ingress: u64,
    pub rejected_deadline: u64,
    /// Requests that would have been shed under an active `Enforce` mode (populated in `Observe`
    /// and while `Auto` is in its observing phase).
    pub shadow_would_reject: u64,
    pub pending_prefill_tokens: u64,
    pub in_flight_jobs: u64,
    pub active_decode_sessions: u64,
    pub predicted_queue_wait_ms: u64,
    pub est_prefill_tok_per_s: u64,
    /// Estimated decode step latency in tenths of a millisecond (e.g. `198` = `19.8 ms`).
    pub est_decode_step_ms_x10: u64,
    /// Active adaptive tight chunk width (`0` for normal/unchunked or disabled chunking).
    pub adaptive_chunk_tokens: u64,
    /// Total adaptive chunk state transitions / retunes.
    pub adaptive_chunk_transitions: u64,
}

/// Atomic operator inspection view of an engine's SLO configuration and live status.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SloInspect {
    pub(crate) config: SloConfig,
    pub(crate) pending_config: Option<SloConfig>,
    pub(crate) snapshot: SloSnapshot,
}

#[derive(Clone, Debug)]
struct TrackedJob {
    id: u64,
    generation: u64,
    remaining_prefill: usize,
    remaining_decode: usize,
    min_remaining_decode: usize,
    decoding: bool,
    /// True while queued in the submission channel before worker dequeue. Retained across live
    /// config snapshots so queued-in-channel jobs are never dropped with active slots at the
    /// `max_seqs` limit.
    queued: bool,
    /// True for a job that already recorded an ingress SLO breach in `Observe`
    /// or `Auto::Observing`, preventing queue-head tests on the same job from double-counting
    /// `shadow_would_reject` or self-tripping `breach_streak`.
    ingress_breached: bool,
    /// Estimated prefix state-restoration latency (ms) still pending before prefill.
    /// Cleared to `0.0` once `reconcile_after_restore` or `mark_decoding` runs.
    remaining_restore_ms: f64,
    /// Prefix tokens predicted reusable at ingress (for `predicted_hit -> actual_miss` telemetry).
    predicted_reused: usize,
    /// Prediction class assigned at ingress (`ColdMiss`, `PinnedHit`, or `LruHit`).
    predicted_class: PrefixPredClass,
    /// Ingress predicted TTFT (ms) for predicted-vs-actual calibration on `mark_decoding`.
    predicted_ttft_ms: f64,
    /// Ingress timestamp for computing realized TTFT on `mark_decoding`.
    arrived_at: Instant,
    /// Guards `predicted_hit -> actual_miss` so repeated eviction restarts never double-count.
    reconciled_miss_counted: bool,
    /// Initial KV cell lease reserved by this job against `kv_capacity_cells` (`0` for an
    /// unset lease).
    reserved_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdaptivePhase {
    Normal,
    Tight { chunk: usize },
}

struct AdaptiveChunkController {
    phase: AdaptivePhase,
    low_streak: u32,
    last_transition: Option<Instant>,
    transitions: u64,
}

impl Default for AdaptiveChunkController {
    fn default() -> Self {
        Self {
            phase: AdaptivePhase::Normal,
            low_streak: 0,
            last_transition: None,
            transitions: 0,
        }
    }
}

impl AdaptiveChunkController {
    fn active_tokens(&self) -> u64 {
        match self.phase {
            AdaptivePhase::Normal => 0,
            AdaptivePhase::Tight { chunk } => chunk as u64,
        }
    }

    fn reset(&mut self) {
        self.phase = AdaptivePhase::Normal;
        self.low_streak = 0;
        self.last_transition = None;
    }

    fn dwell_satisfied(&self, now: Instant) -> bool {
        self.last_transition
            .is_none_or(|prev| now.saturating_duration_since(prev) >= ADAPTIVE_MIN_DWELL)
    }

    fn transition(&mut self, phase: AdaptivePhase, reset_streak: bool, now: Instant) {
        self.phase = phase;
        if reset_streak {
            self.low_streak = 0;
        }
        self.last_transition = Some(now);
        self.transitions = self.transitions.saturating_add(1);
    }

    fn step_low_streak_disengage(&mut self, now: Instant) {
        self.low_streak = self.low_streak.saturating_add(1);
        if self.low_streak >= ADAPTIVE_DISENGAGE_STREAK && self.dwell_satisfied(now) {
            self.transition(AdaptivePhase::Normal, true, now);
        }
    }

    fn update_phase(
        &mut self,
        candidate: usize,
        base_chunk: usize,
        pred_pause_ms: f64,
        target_ms: f64,
        now: Instant,
    ) {
        match self.phase {
            AdaptivePhase::Normal => {
                // Engage immediately when predicted unchunked prefill pause exceeds target so
                // a sudden arrival never executes an uncapped spike.
                if pred_pause_ms > target_ms * ADAPTIVE_ENGAGE_RATIO && candidate < base_chunk {
                    self.transition(AdaptivePhase::Tight { chunk: candidate }, true, now);
                }
            }
            AdaptivePhase::Tight { chunk } => {
                if candidate >= base_chunk {
                    if self.dwell_satisfied(now) {
                        self.transition(AdaptivePhase::Normal, true, now);
                    }
                } else if pred_pause_ms < target_ms * ADAPTIVE_DISENGAGE_RATIO {
                    self.step_low_streak_disengage(now);
                } else {
                    self.low_streak = 0;
                    // Tighten immediately when prefill rate drops or decode concurrency grows;
                    // apply dwell hysteresis only when relaxing upward to prevent flapping.
                    let tighten_now = candidate < chunk;
                    let relax_ready = candidate.abs_diff(chunk) >= ADAPTIVE_RETUNE_DELTA_TOKENS
                        && self.dwell_satisfied(now);
                    if tighten_now || relax_ready {
                        self.transition(AdaptivePhase::Tight { chunk: candidate }, false, now);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct AutoAdmissionController {
    enforcing: bool,
    breach_streak: u32,
    last_breach: Option<Instant>,
    last_transition: Option<Instant>,
    transitions: u64,
}

impl AutoAdmissionController {
    fn reset(&mut self) {
        self.enforcing = false;
        self.breach_streak = 0;
        self.last_breach = None;
        self.last_transition = None;
    }

    fn dwell_satisfied(&self, now: Instant) -> bool {
        self.last_transition
            .is_none_or(|prev| now.saturating_duration_since(prev) >= AUTO_MIN_DWELL)
    }

    fn quiet_satisfied(&self, now: Instant) -> bool {
        self.last_breach
            .is_none_or(|prev| now.saturating_duration_since(prev) >= AUTO_QUIET_RECOVERY)
    }

    fn maybe_disengage(&mut self, now: Instant, recovered: bool) {
        if self.enforcing && recovered && self.dwell_satisfied(now) && self.quiet_satisfied(now) {
            self.enforcing = false;
            self.breach_streak = 0;
            self.last_transition = Some(now);
            self.transitions = self.transitions.saturating_add(1);
        }
    }

    fn on_healthy(&mut self, recovered: bool) {
        if !self.enforcing && recovered {
            self.breach_streak = 0;
        }
    }

    /// Records an overload breach and returns `true` for a request that enforcement should shed
    /// (`503`), or `false` while still observing mild transient jitter.
    fn on_breach(&mut self, now: Instant, est_ms: f64, budget_ms: f64) -> bool {
        if let Some(prev) = self.last_breach
            && now.saturating_duration_since(prev) > AUTO_BREACH_WINDOW
        {
            self.breach_streak = 0;
        }
        self.last_breach = Some(now);
        self.breach_streak = self.breach_streak.saturating_add(1);
        if self.enforcing {
            return true;
        }
        let severe = budget_ms > 0.0 && est_ms >= budget_ms * AUTO_SEVERE_RATIO;
        if severe || self.breach_streak >= AUTO_ENGAGE_BREACHES {
            self.enforcing = true;
            self.last_transition = Some(now);
            self.transitions = self.transitions.saturating_add(1);
            return true;
        }
        false
    }
}

struct SloState {
    config: SloConfig,
    /// Staged configuration waiting for worker live-job snapshot reconciliation.
    pending_config: Option<SloConfig>,
    config_gen: u64,
    max_seqs: usize,
    kv_capacity_cells: Option<usize>,
    next_id: u64,
    pending_prefill_tokens: usize,
    entries: Vec<TrackedJob>,
    ewma_prefill_tok_per_s: Option<f64>,
    ewma_decode_step_ms: Option<f64>,
    ewma_decode_rows: f64,
    /// Per-concurrency-bucket decode-step latency EWMA (ms).
    ewma_decode_by_bucket: [Option<f64>; DECODE_BUCKETS],
    /// Observed prefix state-restoration latency EWMA (ms) for absent byte sizes.
    ewma_restore_ms: Option<f64>,
    /// Observed solo H2D snapshot transfer throughput EWMA (bytes/ms).
    ewma_h2d_bytes_per_ms: Option<f64>,
    /// Live snapshot of cached prefix entries synced from the worker's executor.
    prefix_catalog: Vec<PrefixCatalogEntry>,
    /// Compressed radix indices over `prefix_catalog` indices (all, pinned-only, and RAM-only).
    prefix_index_all: TokenPrefixIndex<usize>,
    prefix_index_pinned: TokenPrefixIndex<usize>,
    prefix_index_ram: TokenPrefixIndex<usize>,
    /// LRU slot capacity of the executor's prefix store (used for eviction-risk gating).
    prefix_lru_cap: usize,
    /// Count of requests predicted as a prefix hit at ingress that missed at restore time.
    prefix_predicted_hit_actual_miss: u64,
    /// Predicted-vs-actual TTFT calibration buckets (`ColdMiss`, `PinnedHit`, `LruHit`).
    prefix_calibration: [PrefixCalibrationBucket; 3],
    adaptive: AdaptiveChunkController,
    auto: AutoAdmissionController,
    rejected_ingress: u64,
    rejected_deadline: u64,
    shadow_would_reject: u64,
}

impl SloState {
    fn new(config: SloConfig) -> Self {
        Self {
            config,
            pending_config: None,
            config_gen: 1,
            max_seqs: 1,
            kv_capacity_cells: None,
            next_id: 1,
            pending_prefill_tokens: 0,
            entries: Vec::new(),
            ewma_prefill_tok_per_s: None,
            ewma_decode_step_ms: None,
            ewma_decode_rows: 1.0,
            ewma_decode_by_bucket: [None; DECODE_BUCKETS],
            ewma_restore_ms: None,
            ewma_h2d_bytes_per_ms: None,
            prefix_catalog: Vec::new(),
            prefix_index_all: TokenPrefixIndex::new(),
            prefix_index_pinned: TokenPrefixIndex::new(),
            prefix_index_ram: TokenPrefixIndex::new(),
            prefix_lru_cap: 0,
            prefix_predicted_hit_actual_miss: 0,
            prefix_calibration: [PrefixCalibrationBucket::default(); 3],
            adaptive: AdaptiveChunkController::default(),
            auto: AutoAdmissionController::default(),
            rejected_ingress: 0,
            rejected_deadline: 0,
            shadow_would_reject: 0,
        }
    }

    fn est_restore_ms(&self) -> f64 {
        self.ewma_restore_ms
            .unwrap_or(WARMUP_RESTORE_MS)
            .clamp(MIN_RESTORE_SAMPLE_MS, MAX_RESTORE_SAMPLE_MS)
    }

    fn est_h2d_bytes_per_ms(&self) -> f64 {
        self.ewma_h2d_bytes_per_ms
            .unwrap_or(WARMUP_H2D_BYTES_PER_MS)
            .clamp(MIN_H2D_BYTES_PER_MS, MAX_H2D_BYTES_PER_MS)
    }

    fn est_h2d_ms(&self, bytes: u64, active_decoding: usize, paced: bool) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        let solo_ms = (bytes as f64) / self.est_h2d_bytes_per_ms();
        if active_decoding == 0 || !paced {
            return solo_ms;
        }
        // Under active concurrent decoding, incremental copy-stream H2D transfers one bounded
        // 16 MiB staging slice per decode tick, so transfer wall time scales with decode cadence.
        let ticks = (bytes as f64) / CONCURRENT_H2D_BYTES_PER_TICK;
        let paced_ms = ticks * self.est_decode_step_ms(active_decoding) * 0.75;
        solo_ms.max(paced_ms)
    }

    fn allows_fast_ram_burst_bytes(
        &self,
        bytes: u64,
        is_disk: bool,
        active_decoding: usize,
    ) -> bool {
        if is_disk || bytes == 0 || bytes > FAST_RAM_BURST_MAX_BYTES {
            return false;
        }
        let mut max_ms = FAST_RAM_BURST_MAX_H2D_MS;
        if active_decoding > 0 && self.config.adaptive_chunk {
            let target_ms = self
                .config
                .itl_target_ms
                .unwrap_or(DEFAULT_ADAPTIVE_ITL_TARGET_MS)
                .max(MIN_ITL_TARGET_MS);
            let decode_ms = self.est_decode_step_ms(active_decoding);
            let avail_ms = (target_ms - decode_ms - ADAPTIVE_ITL_HEADROOM_MS).max(0.0);
            max_ms = max_ms.min(avail_ms);
        }
        let solo_ms = (bytes as f64) / self.est_h2d_bytes_per_ms();
        solo_ms <= max_ms
    }

    fn pending_restore_ms(&self, now: Instant) -> f64 {
        self.entries
            .iter()
            .map(|e| {
                if e.remaining_restore_ms <= 0.0 {
                    0.0
                } else {
                    let elapsed_ms =
                        now.saturating_duration_since(e.arrived_at).as_secs_f64() * 1_000.0;
                    (e.remaining_restore_ms - elapsed_ms).max(0.0)
                }
            })
            .sum()
    }

    /// Resolves verified reusable prefix tokens and restoration cost for `prompt`.
    ///
    /// Safeguards:
    /// - Only strict prefixes (`key.len() < prompt.len()`) present in the live catalog match.
    /// - Pinned (`Root`) entries are always eligible.
    /// - Unpinned (`Lru`) entries are ONLY eligible for a true `allow_lru`. At ingress, eligibility
    ///   needs an immediately open GPU slot (`entries.len() < max_seqs`). At queue-head, the
    ///   entries are eligible right before restore. Under queue contention, LRU conservatively
    ///   falls back to pinned/cold.
    /// - Unknown/unmatched prompts return `PrefixAdmissionHint::default()` (cold estimator).
    fn match_prefix(
        &self,
        prompt: Option<&[u32]>,
        allow_lru: bool,
        active_decoding: usize,
    ) -> PrefixAdmissionHint {
        let Some(prompt) = prompt else {
            return PrefixAdmissionHint::default();
        };
        if prompt.len() <= 1 || self.prefix_catalog.is_empty() {
            return PrefixAdmissionHint::default();
        }
        let allow_lru = allow_lru && self.prefix_lru_cap > 0;
        let max_len = prompt.len() - 1;
        let idx = if allow_lru {
            &self.prefix_index_all
        } else {
            &self.prefix_index_pinned
        };
        let Some((_, &entry_idx)) = idx.longest_prefix(prompt, max_len) else {
            return PrefixAdmissionHint::default();
        };
        let entry = &self.prefix_catalog[entry_idx];
        let hint_ms = entry
            .restore_ms_hint
            .filter(|ms| ms.is_finite() && *ms >= 0.0);
        let restore_ms = if entry.restore_bytes > 0 {
            let is_disk = hint_ms.is_some();
            let paced =
                !self.allows_fast_ram_burst_bytes(entry.restore_bytes, is_disk, active_decoding);
            let h2d_ms = self.est_h2d_ms(entry.restore_bytes, active_decoding, paced);
            match hint_ms {
                Some(disk_ms) => {
                    // Disk-restored chat turns pay NVMe wall read + H2D transfer + updated Tip
                    // snapshot D2H before emitting token 1.
                    let tip_save_ms = (entry.restore_bytes as f64) / TIP_SAVE_D2H_BYTES_PER_MS;
                    disk_ms + RESTORE_H2D_BASE_MS + h2d_ms + tip_save_ms
                }
                None => RESTORE_H2D_BASE_MS + h2d_ms,
            }
        } else {
            hint_ms.unwrap_or_else(|| self.est_restore_ms())
        };
        PrefixAdmissionHint {
            reused_tokens: entry.key.len(),
            restore_ms,
            pinned: entry.pinned,
        }
    }

    fn enforcing_active(&self) -> bool {
        match self.config.mode {
            SloMode::Off | SloMode::Observe => false,
            SloMode::Enforce => self.config.has_deadline(),
            SloMode::Auto => self.config.has_deadline() && self.auto.enforcing,
        }
    }

    fn is_auto_load_recovered(&self, now: Instant) -> bool {
        if self.entries.is_empty() {
            return true;
        }
        let cap = self.max_seqs.max(1);
        if self.entries.len() >= cap {
            return false;
        }
        if let Some(kv_cap) = self.kv_capacity_cells
            && kv_cap > 0
        {
            let used_cells: usize = self.entries.iter().map(|e| e.reserved_cells).sum();
            if used_cells.saturating_mul(4) >= kv_cap.saturating_mul(3) {
                return false;
            }
        }
        let prefill_rate = self.est_prefill_tok_per_s();
        let active_decoding = self.entries.iter().filter(|e| e.decoding).count();
        if let Some(ttft_budget) = self.config.ttft_slo_ms {
            let backlog_ms = (self.pending_prefill_tokens as f64 / prefill_rate) * 1_000.0
                + self.pending_restore_ms(now)
                + self.est_decode_interference_ms(self.pending_prefill_tokens, active_decoding);
            if backlog_ms > ttft_budget * AUTO_DISENGAGE_TTFT_RATIO {
                return false;
            }
        }
        if let Some(tpot_budget) = self.config.tpot_slo_ms
            && self.ewma_decode_step_ms.is_some()
        {
            let active_rows = self.entries.len().clamp(1, cap);
            if self.est_decode_step_ms(active_rows) > tpot_budget * AUTO_DISENGAGE_TPOT_RATIO {
                return false;
            }
        }
        true
    }

    fn est_prefill_tok_per_s(&self) -> f64 {
        self.ewma_prefill_tok_per_s
            .unwrap_or(WARMUP_PREFILL_TOK_PER_S)
            .max(100.0)
    }

    /// Estimates decode-step latency (ms) at `active_rows`. The estimate prefers the exact observed
    /// concurrency bucket EWMA and, without one, scales from the nearest observed bucket (or global
    /// EWMA / conservative warmup).
    fn est_decode_step_ms(&self, active_rows: usize) -> f64 {
        let rows = active_rows.max(1);
        let target_bucket = decode_bucket(rows);
        if let Some(exact) = self.ewma_decode_by_bucket[target_bucket] {
            return exact.max(1.0);
        }
        // Nearest populated bucket scaled sub-linearly to `rows`.
        let mut best: Option<(usize, f64)> = None;
        for (idx, val) in self.ewma_decode_by_bucket.iter().enumerate() {
            if let Some(ms) = *val {
                let dist = idx.abs_diff(target_bucket);
                if best.is_none_or(|(b_idx, _)| dist < b_idx.abs_diff(target_bucket)) {
                    best = Some((idx, ms));
                }
            }
        }
        if let Some((idx, ms)) = best {
            let ref_rows = bucket_rep_rows(idx);
            let scale = 0.75 + 0.25 * (rows as f64 / ref_rows);
            return (ms * scale).max(1.0);
        }
        match self.ewma_decode_step_ms {
            Some(ms) => {
                let ref_rows = self.ewma_decode_rows.max(1.0);
                let scale = 0.75 + 0.25 * (rows as f64 / ref_rows);
                (ms * scale).max(1.0)
            }
            None => {
                let cap = self.max_seqs.max(1) as f64;
                let frac = (rows as f64 / cap).clamp(0.25, 1.0);
                (WARMUP_DECODE_STEP_MS * (0.4 + 0.6 * frac)).max(5.0)
            }
        }
    }

    fn est_slot_wait_ms(
        &self,
        prefill_rate: f64,
        exclude_id: Option<u64>,
        incoming_min_cells: usize,
    ) -> f64 {
        let cap = self.max_seqs.max(1);
        let live: Vec<&TrackedJob> = self
            .entries
            .iter()
            .filter(|e| exclude_id != Some(e.id))
            .collect();
        let in_flight = live.len();
        if in_flight == 0 {
            return 0.0;
        }
        let kv_contended = self.kv_capacity_cells.is_some_and(|kv_cap| {
            incoming_min_cells > 0
                && incoming_min_cells <= kv_cap
                && live
                    .iter()
                    .map(|e| e.reserved_cells)
                    .sum::<usize>()
                    .saturating_add(incoming_min_cells)
                    > kv_cap
        });
        if in_flight < cap && !kv_contended {
            return 0.0;
        }
        let active_len = in_flight.min(cap);
        let step_ms = self.est_decode_step_ms(active_len.max(1));
        let active = &live[..active_len];
        let active_prefill_tokens: usize = active.iter().map(|e| e.remaining_prefill).sum();
        let active_restore_ms: f64 = active.iter().map(|e| e.remaining_restore_ms).sum();
        let active_prefill_ms =
            active_restore_ms + (active_prefill_tokens as f64 / prefill_rate) * 1_000.0;
        let chunk = self.effective_chunk_for_interference();
        let active_prefill_chunks = if active_prefill_tokens > 0 {
            active_prefill_tokens.div_ceil(chunk) as f64
        } else {
            0.0
        };
        let mut cum_prefill: usize = 0;
        let mut cum_restore_ms: f64 = 0.0;
        let mut finish_pairs: Vec<(f64, usize)> = active
            .iter()
            .map(|e| {
                cum_prefill = cum_prefill.saturating_add(e.remaining_prefill);
                cum_restore_ms += e.remaining_restore_ms;
                let own_pf_ms = if e.remaining_prefill > 0 || e.remaining_restore_ms > 0.0 {
                    cum_restore_ms + (cum_prefill as f64 / prefill_rate) * 1_000.0
                } else {
                    0.0
                };
                let dec_steps = e.remaining_decode.max(e.min_remaining_decode) as f64;
                let dec_ms = dec_steps * step_ms;
                // All active slots share one GPU worker: while other active slots prefill
                // in chunks interleaved with decode ticks, a decoding slot advances roughly
                // one decode step per chunk and absorbs min(1, dec_steps / active_chunks)
                // of the active cohort's remaining prefill/restore time before exiting.
                let shared_pf_ms = if active_prefill_ms > 0.0 {
                    let frac = if active_prefill_chunks > 0.0 {
                        (dec_steps / active_prefill_chunks).min(1.0)
                    } else {
                        1.0
                    };
                    (active_prefill_ms * frac).max(own_pf_ms)
                } else {
                    own_pf_ms
                };
                (shared_pf_ms + dec_ms, e.reserved_cells.max(1))
            })
            .collect();
        finish_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let seq_wait_ms = if in_flight >= cap {
            let overflow_rank = in_flight - cap;
            let wave = overflow_rank / cap;
            let slot_idx = overflow_rank % finish_pairs.len().max(1);
            let first_wave_wait = finish_pairs.get(slot_idx).map_or(0.0, |p| p.0);
            let extra_waves = if wave == 0 {
                0.0
            } else {
                let typical_wave = finish_pairs.last().map_or(first_wave_wait, |p| p.0);
                (wave as f64) * typical_wave
            };
            first_wave_wait + extra_waves
        } else {
            0.0
        };
        let kv_wait_ms = if let Some(kv_cap) = self.kv_capacity_cells
            && kv_contended
        {
            let total_used: usize = live.iter().map(|e| e.reserved_cells).sum();
            let deficit = total_used
                .saturating_add(incoming_min_cells)
                .saturating_sub(kv_cap);
            let wave_cells: usize = finish_pairs.iter().map(|(_, c)| *c).sum::<usize>().max(1);
            let extra_kv_waves = deficit.saturating_sub(1) / wave_cells;
            let rem_deficit = deficit.saturating_sub(extra_kv_waves.saturating_mul(wave_cells));
            let mut freed = 0usize;
            let mut wave_wait = finish_pairs.last().map_or(0.0, |p| p.0);
            for &(fin_ms, cells) in &finish_pairs {
                freed = freed.saturating_add(cells);
                if freed >= rem_deficit {
                    wave_wait = fin_ms;
                    break;
                }
            }
            let typical_wave = finish_pairs.last().map_or(wave_wait, |p| p.0);
            wave_wait + (extra_kv_waves as f64) * typical_wave
        } else {
            0.0
        };
        seq_wait_ms.max(kv_wait_ms)
    }

    fn effective_chunk_for_interference(&self) -> usize {
        let adaptive = match self.adaptive.phase {
            AdaptivePhase::Normal => None,
            AdaptivePhase::Tight { chunk } => Some(chunk),
        };
        match (self.config.prefill_chunk_cap, adaptive) {
            (Some(a), Some(b)) => a.min(b).max(1),
            (Some(a), None) => a.max(1),
            (None, Some(b)) => b.max(1),
            (None, None) => 2_048,
        }
    }

    fn est_decode_interference_ms(&self, prefill_tokens: usize, active_decoding: usize) -> f64 {
        if active_decoding == 0 || prefill_tokens == 0 {
            return 0.0;
        }
        let chunk = self.effective_chunk_for_interference();
        let chunks = prefill_tokens.div_ceil(chunk);
        let step_ms = self.est_decode_step_ms(active_decoding);
        (chunks.saturating_sub(1) as f64) * step_ms
    }

    fn reserved_cells_for(&self, prompt_tokens: usize, max_output_tokens: Option<u32>) -> usize {
        self.kv_capacity_cells.map_or(0, |kv_cap| {
            crate::family::cell_pool::target_session_cells(prompt_tokens, max_output_tokens, kv_cap)
        })
    }

    fn evaluate_ingress(
        &self,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
        hint: PrefixAdmissionHint,
        now: Instant,
    ) -> Result<f64, SloReject> {
        let fresh_tokens = prompt_tokens.saturating_sub(hint.reused_tokens);
        let own_restore_ms = if hint.reused_tokens > 0 {
            hint.restore_ms
        } else {
            0.0
        };
        let prefill_rate = self.est_prefill_tok_per_s();
        let own_prefill_ms = own_restore_ms + (fresh_tokens as f64 / prefill_rate) * 1_000.0;
        let next_active = (self.entries.len() + 1).min(self.max_seqs.max(1));
        let first_token_ms = if hint.reused_tokens > 0 {
            self.est_decode_step_ms(next_active)
        } else {
            0.0
        };
        if self.entries.is_empty() {
            return Ok(own_prefill_ms + first_token_ms);
        }
        let total_prefill = self.pending_prefill_tokens.saturating_add(fresh_tokens);
        let total_restore_ms = self.pending_restore_ms(now) + own_restore_ms;
        let backlog_prefill_ms = total_restore_ms + (total_prefill as f64 / prefill_rate) * 1_000.0;
        let incoming_min_cells = self
            .kv_capacity_cells
            .and_then(|kv_cap| {
                crate::family::cell_pool::min_session_cells(
                    prompt_tokens,
                    max_output_tokens,
                    kv_cap,
                )
            })
            .unwrap_or(0);
        let slot_wait_ms = self.est_slot_wait_ms(prefill_rate, None, incoming_min_cells);

        let active_decoding = self.entries.iter().filter(|e| e.decoding).count();
        let decode_interference_ms =
            self.est_decode_interference_ms(total_prefill, active_decoding);

        let est_ttft_ms = if slot_wait_ms > 0.0 {
            let cap = self.max_seqs.max(1);
            let queued_ahead_prefill: usize = self
                .entries
                .iter()
                .skip(cap)
                .map(|e| e.remaining_prefill)
                .sum();
            let queued_ahead_restore_ms: f64 = self
                .entries
                .iter()
                .skip(cap)
                .map(|e| e.remaining_restore_ms)
                .sum();
            let queued_prefill_ms = queued_ahead_restore_ms
                + own_restore_ms
                + ((queued_ahead_prefill.saturating_add(fresh_tokens)) as f64 / prefill_rate)
                    * 1_000.0;
            backlog_prefill_ms.max(slot_wait_ms + queued_prefill_ms)
                + decode_interference_ms
                + first_token_ms
        } else {
            backlog_prefill_ms + decode_interference_ms + first_token_ms
        };

        if let Some(budget) = self.config.ttft_slo_ms
            && est_ttft_ms > budget
        {
            let retry_raw = if slot_wait_ms > 0.0 {
                slot_wait_ms.max(own_prefill_ms)
            } else {
                (est_ttft_ms - budget + own_prefill_ms).max(own_prefill_ms)
            };
            return Err(SloReject {
                kind: SloRejectKind::IngressTtft,
                est_ms: est_ttft_ms,
                budget_ms: budget,
                retry_after_ms: clamp_retry_ms(retry_raw),
            });
        }

        if let Some(tpot_budget) = self.config.tpot_slo_ms
            && self.ewma_decode_step_ms.is_some()
        {
            let est_tpot_ms = self.est_decode_step_ms(next_active);
            if est_tpot_ms > tpot_budget {
                let retry_after_ms = clamp_retry_ms(
                    self.est_slot_wait_ms(prefill_rate, None, incoming_min_cells)
                        .max(est_tpot_ms * 16.0),
                );
                return Err(SloReject {
                    kind: SloRejectKind::IngressTpot,
                    est_ms: est_tpot_ms,
                    budget_ms: tpot_budget,
                    retry_after_ms,
                });
            }
        }
        Ok(est_ttft_ms)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_entry(
        &mut self,
        remaining_prefill: usize,
        remaining_restore_ms: f64,
        remaining_decode: usize,
        min_remaining_decode: usize,
        decoding: bool,
        queued: bool,
        ingress_breached: bool,
        predicted_reused: usize,
        predicted_class: PrefixPredClass,
        predicted_ttft_ms: f64,
        arrived_at: Instant,
        reserved_cells: usize,
    ) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let generation = self.config_gen;
        self.pending_prefill_tokens = self
            .pending_prefill_tokens
            .saturating_add(remaining_prefill);
        self.entries.push(TrackedJob {
            id,
            generation,
            remaining_prefill,
            remaining_decode,
            min_remaining_decode,
            decoding,
            queued,
            ingress_breached,
            remaining_restore_ms,
            predicted_reused,
            predicted_class,
            predicted_ttft_ms,
            arrived_at,
            reconciled_miss_counted: false,
            reserved_cells,
        });
        id
    }

    /// Projects TTFT for a request at the queue head.
    fn project_head_ttft(
        &self,
        elapsed_ms: f64,
        prompt: Option<&[u32]>,
        prompt_tokens: usize,
        exclude_id: Option<u64>,
    ) -> HeadTtftProjection {
        let prefill_rate = self.est_prefill_tok_per_s();
        let active_decoding = self
            .entries
            .iter()
            .filter(|e| e.decoding && exclude_id != Some(e.id))
            .count();
        // At the queue head, restore runs immediately with no intervening jobs ahead.
        let hint = self.match_prefix(prompt, true, active_decoding);
        let fresh_tokens = prompt_tokens.saturating_sub(hint.reused_tokens);
        let own_restore_ms = if hint.reused_tokens > 0 {
            hint.restore_ms
        } else {
            0.0
        };
        let own_prefill_ms = own_restore_ms + (fresh_tokens as f64 / prefill_rate) * 1_000.0;
        let decode_interference_ms = self.est_decode_interference_ms(fresh_tokens, active_decoding);
        let first_token_ms = if hint.reused_tokens > 0 {
            let active_rows = (active_decoding + 1).clamp(1, self.max_seqs.max(1));
            self.est_decode_step_ms(active_rows)
        } else {
            0.0
        };
        let projected_ttft_ms =
            elapsed_ms + own_prefill_ms + decode_interference_ms + first_token_ms;
        HeadTtftProjection {
            prefill_rate,
            own_prefill_ms,
            first_token_ms,
            projected_ttft_ms,
        }
    }

    /// Reports whether an excluded request qualifies for solo-in-flight grace.
    fn allows_solo_grace(
        &self,
        exclude_id: Option<u64>,
        solo_own_ms: f64,
        budget: f64,
        elapsed_ms: f64,
    ) -> bool {
        let has_other_in_flight = self.entries.iter().any(|e| exclude_id != Some(e.id));
        !has_other_in_flight
            && exclude_id.is_some()
            && solo_own_ms > budget
            && elapsed_ms <= budget * 0.25
    }

    /// Evaluates whether a deadline breach rejects the request.
    fn should_reject_deadline_breach(
        &mut self,
        now: Instant,
        projected_ttft_ms: f64,
        budget: f64,
        count_shadow: bool,
        already_breached: bool,
    ) -> bool {
        match self.config.mode {
            SloMode::Enforce => true,
            SloMode::Auto => {
                if !count_shadow {
                    return self.auto.enforcing;
                }
                if !already_breached {
                    return self.auto.on_breach(now, projected_ttft_ms, budget);
                }
                if !self.auto.enforcing
                    && budget > 0.0
                    && projected_ttft_ms >= budget * AUTO_SEVERE_RATIO
                {
                    // Realized queue wait pushed a previously mild request into severe
                    // overload (>= 1.50x): engage enforcement now rather than burning GPU.
                    self.auto.on_breach(now, projected_ttft_ms, budget)
                } else {
                    self.auto.enforcing
                }
            }
            SloMode::Observe | SloMode::Off => false,
        }
    }
}

struct HeadTtftProjection {
    prefill_rate: f64,
    own_prefill_ms: f64,
    first_token_ms: f64,
    projected_ttft_ms: f64,
}

/// Shared, thread-safe SLO admission, observation, and adaptive chunking tracker
/// owned by an engine's `Shared` state.
///
/// Uses atomic fast-paths in the disabled state (zero mutex traffic on `SloMode::Off`)
/// and short-lived O(N) (`N <= max_seqs + QUEUE_CAPACITY`) CPU-only arithmetic in the active state.
/// The tracker never touches or synchronizes the GPU.
pub(crate) struct SloTracker {
    tracking_enabled: AtomicBool,
    adaptive_enabled: AtomicBool,
    pending_reconcile: AtomicBool,
    prefill_chunk_cap: AtomicUsize,
    inner: Arc<Mutex<SloState>>,
}

impl Default for SloTracker {
    fn default() -> Self {
        Self::new(SloConfig::disabled())
    }
}

impl SloTracker {
    pub(crate) fn new(config: SloConfig) -> Self {
        Self {
            tracking_enabled: AtomicBool::new(config.tracking_enabled()),
            adaptive_enabled: AtomicBool::new(config.adaptive_chunk),
            pending_reconcile: AtomicBool::new(false),
            prefill_chunk_cap: AtomicUsize::new(config.prefill_chunk_cap.unwrap_or(0)),
            inner: Arc::new(Mutex::new(SloState::new(config))),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SloState> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn publish_atomics(&self, config: &SloConfig, has_pending: bool) {
        self.tracking_enabled
            .store(config.tracking_enabled(), Ordering::SeqCst);
        self.adaptive_enabled
            .store(config.adaptive_chunk, Ordering::Release);
        self.prefill_chunk_cap
            .store(config.prefill_chunk_cap.unwrap_or(0), Ordering::Release);
        self.pending_reconcile.store(has_pending, Ordering::Release);
    }

    fn apply_idle_locked(&self, state: &mut SloState, config: SloConfig) {
        state.config_gen = state.config_gen.wrapping_add(1).max(1);
        state.config = config;
        state.pending_config = None;
        state.entries.clear();
        state.pending_prefill_tokens = 0;
        if !config.adaptive_chunk {
            state.adaptive.reset();
        }
        if config.mode != SloMode::Auto {
            state.auto.reset();
        }
        self.publish_atomics(&config, false);
    }

    /// Lock-free test for whether adaptive prefill chunking is currently enabled.
    pub(crate) fn adaptive_enabled(&self) -> bool {
        self.adaptive_enabled.load(Ordering::Acquire)
    }

    /// Configures SLO parameters before startup (or with the engine idle).
    ///
    /// Bumps the configuration generation and clears any entries from prior generations so stale
    /// reservations become harmless no-ops. For an engine with live or queued jobs, prefer
    /// [`Self::stage_live_config`] + worker [`Self::apply_pending_config`] so live slots are
    /// snapshotted consistently before enforcing a new policy.
    #[cfg(test)]
    pub(crate) fn configure(&self, config: SloConfig) {
        let mut state = self.lock();
        self.apply_idle_locked(&mut state, config);
    }

    /// Stages a live configuration change to be reconciled atomically on the worker's
    /// next tick with a consistent snapshot of all live slots and waiting jobs.
    ///
    /// Evaluates `state.entries.is_empty() && is_idle()` **while holding `SloState`'s mutex**
    /// so concurrent submissions cannot slip between the idle test and `apply_idle_locked`. Returns
    /// `(applied_immediately, inspect)` atomically.
    pub(crate) fn stage_live_config(
        &self,
        config: SloConfig,
        is_idle: impl FnOnce() -> bool,
    ) -> (bool, SloInspect) {
        let mut state = self.lock();
        let immediate = if state.entries.is_empty() && is_idle() {
            self.apply_idle_locked(&mut state, config);
            true
        } else {
            state.pending_config = Some(config);
            self.pending_reconcile.store(true, Ordering::Release);
            false
        };
        let inspect = Self::inspect_locked(&mut state, Instant::now());
        (immediate, inspect)
    }

    /// Atomically transforms the current effective SLO config (`pending_config` for a staged
    /// change, else the active `config`) under `SloState`'s mutex, and validates it. It applies
    /// immediately (`true`) for an idle engine, or stages (`false`) for a busy one.
    pub(crate) fn update_live_config<F>(
        &self,
        is_idle: impl FnOnce() -> bool,
        transform: F,
    ) -> Result<(SloConfig, bool, SloInspect), String>
    where
        F: FnOnce(SloConfig) -> Result<SloConfig, String>,
    {
        let mut state = self.lock();
        let base = state.pending_config.unwrap_or(state.config);
        let next = transform(base)?;
        next.validate()?;
        let immediate = if state.entries.is_empty() && is_idle() {
            self.apply_idle_locked(&mut state, next);
            true
        } else {
            state.pending_config = Some(next);
            self.pending_reconcile.store(true, Ordering::Release);
            false
        };
        let inspect = Self::inspect_locked(&mut state, Instant::now());
        Ok((next, immediate, inspect))
    }

    /// Lock-free test for whether a staged live config awaits worker reconciliation.
    pub(crate) fn has_pending_config(&self) -> bool {
        self.pending_reconcile.load(Ordering::Acquire)
    }

    /// Atomically applies any staged configuration using a consistent snapshot of
    /// live jobs from the worker thread, returning fresh generation-bound
    /// [`PrefillReserve`] guards in the same order as `live`.
    pub(crate) fn apply_pending_config(
        &self,
        live: &[LiveJobSnapshot],
    ) -> Option<Vec<PrefillReserve>> {
        if !self.pending_reconcile.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.lock();
        let config = state.pending_config.take()?;
        let reserves = self.install_reconciled_locked(&mut state, config, live);
        Some(reserves)
    }

    /// Immediately installs `config` with a consistent live-job snapshot (for unit tests).
    #[cfg(test)]
    pub(crate) fn reconcile_live_jobs(
        &self,
        config: SloConfig,
        live: &[LiveJobSnapshot],
    ) -> Vec<PrefillReserve> {
        let mut state = self.lock();
        state.pending_config = None;
        self.install_reconciled_locked(&mut state, config, live)
    }

    fn install_reconciled_locked(
        &self,
        state: &mut SloState,
        config: SloConfig,
        live: &[LiveJobSnapshot],
    ) -> Vec<PrefillReserve> {
        state.config_gen = state.config_gen.wrapping_add(1).max(1);
        let generation = state.config_gen;
        state.config = config;
        if !config.adaptive_chunk {
            state.adaptive.reset();
        }
        if config.mode != SloMode::Auto {
            state.auto.reset();
        }
        let mut reserves = Vec::with_capacity(live.len());
        if config.tracking_enabled() {
            // Preserve queued-in-channel entries (still holding their original
            // generation-tagged reserves in `mpsc`), placing fresh worker-owned
            // (`!queued`) live slots first (`0..live.len()`) and retained queued
            // entries behind them so `.take(cap)` / `.skip(cap)` slot-wait math
            // always sees active slots ahead of queued jobs.
            let retained: Vec<TrackedJob> = state.entries.drain(..).filter(|e| e.queued).collect();
            state.pending_prefill_tokens = 0;
            let now = Instant::now();
            for snap in live {
                let reserved_cells =
                    state.reserved_cells_for(snap.prompt_tokens, snap.max_output_tokens);
                let id = state.insert_entry(
                    snap.remaining_prefill,
                    0.0,
                    snap.remaining_decode,
                    snap.min_remaining_decode,
                    snap.decoding,
                    false,
                    false,
                    0,
                    PrefixPredClass::ColdMiss,
                    0.0,
                    now,
                    reserved_cells,
                );
                reserves.push(PrefillReserve {
                    inner: Some(Arc::clone(&self.inner)),
                    generation,
                    id,
                    remaining_prefill: snap.remaining_prefill,
                });
            }
            for entry in retained {
                state.pending_prefill_tokens = state
                    .pending_prefill_tokens
                    .saturating_add(entry.remaining_prefill);
                state.entries.push(entry);
            }
        } else {
            state.entries.clear();
            state.pending_prefill_tokens = 0;
            for _ in live {
                reserves.push(PrefillReserve::disabled());
            }
        }
        self.publish_atomics(&config, false);
        reserves
    }

    /// Binds a dequeued job's reservation to the worker's live set (`queued = false`). It upgrades
    /// any retained queued entry to the current generation. For a job queued while tracking was off
    /// or cleared, it registers a fresh entry.
    pub(crate) fn bind_dequeued_reserve(
        &self,
        reserve: &mut PrefillReserve,
        remaining_prefill: usize,
        max_output_tokens: Option<u32>,
    ) {
        if !self.tracking_enabled.load(Ordering::Acquire) {
            if reserve.inner.is_some() {
                *reserve = PrefillReserve::disabled();
            }
            return;
        }
        let mut state = self.lock();
        if !state.config.tracking_enabled() {
            drop(state);
            *reserve = PrefillReserve::disabled();
            return;
        }
        let generation = state.config_gen;
        let fresh_cells = state.reserved_cells_for(remaining_prefill, max_output_tokens);
        if reserve.inner.is_some()
            && let Some(entry) = state
                .entries
                .iter_mut()
                .find(|e| e.id == reserve.id && e.generation == reserve.generation)
        {
            entry.generation = generation;
            entry.queued = false;
            if entry.reserved_cells == 0 {
                entry.reserved_cells = fresh_cells;
            }
            reserve.generation = generation;
            reserve.remaining_prefill = entry.remaining_prefill;
            return;
        }
        let (est_output, min_remaining_decode) = estimate_output_tokens(max_output_tokens);
        let id = state.insert_entry(
            remaining_prefill,
            0.0,
            est_output,
            min_remaining_decode,
            false,
            false,
            false,
            0,
            PrefixPredClass::ColdMiss,
            0.0,
            Instant::now(),
            fresh_cells,
        );
        // Disarm any stale inner handle before replacing `*reserve` while `state` is locked.
        reserve.inner = None;
        *reserve = PrefillReserve {
            inner: Some(Arc::clone(&self.inner)),
            generation,
            id,
            remaining_prefill,
        };
    }

    /// Records the live session concurrency cap (`max_seqs`) once the worker starts.
    pub(crate) fn set_max_seqs(&self, max_seqs: usize) {
        self.lock().max_seqs = max_seqs.max(1);
    }

    /// Publishes total concurrent KV cell capacity (`None` for non-pooled executors).
    pub(crate) fn set_kv_capacity_cells(&self, cells: Option<usize>) {
        self.lock().kv_capacity_cells = cells.filter(|&c| c > 0);
    }

    /// Fast lock-free test for whether SLO tracking is active.
    pub(crate) fn is_tracking_enabled(&self) -> bool {
        self.tracking_enabled.load(Ordering::Acquire)
    }

    /// Publishes the executor's current live prefix catalog and LRU capacity so ingress
    /// and queue-head SLO tests discount only verified reusable prefixes. Lock-free no-op for
    /// disabled SLO tracking.
    pub(crate) fn sync_prefix_catalog(&self, catalog: Vec<PrefixCatalogEntry>, lru_cap: usize) {
        if !self.tracking_enabled.load(Ordering::Acquire) {
            return;
        }
        let mut prefix_index_all = TokenPrefixIndex::new();
        let mut prefix_index_pinned = TokenPrefixIndex::new();
        let mut prefix_index_ram = TokenPrefixIndex::new();
        for (idx, entry) in catalog.iter().enumerate() {
            if entry.key.is_empty() {
                continue;
            }
            prefix_index_all.insert(Arc::clone(&entry.key), idx);
            if entry.pinned {
                prefix_index_pinned.insert(Arc::clone(&entry.key), idx);
            }
            if entry.restore_ms_hint.is_none() {
                prefix_index_ram.insert(Arc::clone(&entry.key), idx);
            }
        }
        let mut state = self.lock();
        state.prefix_catalog = catalog;
        state.prefix_index_all = prefix_index_all;
        state.prefix_index_pinned = prefix_index_pinned;
        state.prefix_index_ram = prefix_index_ram;
        state.prefix_lru_cap = lru_cap;
    }

    /// Returns true only for a RAM-resident prefix restore of `restored` tokens with a verified
    /// physical payload size `<= FAST_RAM_BURST_MAX_BYTES` (`160 MiB`) and predicted solo H2D copy
    /// time `<= 35 ms`. Such a restore allows one-tick copy-stream burst instead of `16 MiB/tick`
    /// pacing. Disk-sourced, large, or unknown-size restores always stay decode-paced.
    pub(crate) fn allows_fast_ram_burst(
        &self,
        prompt: &[u32],
        restored: usize,
        is_disk: bool,
    ) -> bool {
        if is_disk || restored == 0 || !self.tracking_enabled.load(Ordering::Acquire) {
            return false;
        }
        let Some(prefix) = prompt.get(..restored) else {
            return false;
        };
        let state = self.lock();
        let bytes = state
            .prefix_index_ram
            .get(prefix)
            .map_or(0, |&idx| state.prefix_catalog[idx].restore_bytes);
        let active_decoding = state.entries.iter().filter(|e| e.decoding).count();
        state.allows_fast_ram_burst_bytes(bytes, false, active_decoding)
    }

    /// Resolves the live prefix-admission hint for `prompt` (for diagnostics and tests).
    #[cfg(test)]
    pub(crate) fn prefix_hint_for(&self, prompt: &[u32], allow_lru: bool) -> PrefixAdmissionHint {
        let state = self.lock();
        let active_decoding = state.entries.iter().filter(|e| e.decoding).count();
        state.match_prefix(Some(prompt), allow_lru, active_decoding)
    }

    /// Snapshot of predicted-vs-actual TTFT calibration and `predicted_hit -> actual_miss` counts.
    pub(crate) fn prefix_calibration_report(&self) -> PrefixCalibrationReport {
        let state = self.lock();
        PrefixCalibrationReport {
            predicted_hit_actual_miss: state.prefix_predicted_hit_actual_miss,
            cold_miss: state.prefix_calibration[PrefixPredClass::ColdMiss as usize],
            pinned_hit: state.prefix_calibration[PrefixPredClass::PinnedHit as usize],
            lru_hit: state.prefix_calibration[PrefixPredClass::LruHit as usize],
        }
    }

    /// For the calibrated jobs that ran, formats a one-line predicted-vs-actual TTFT
    /// calibration summary.
    pub(crate) fn prefix_calibration_line(&self) -> Option<String> {
        if !self.tracking_enabled.load(Ordering::Acquire) {
            return None;
        }
        let r = self.prefix_calibration_report();
        if r.cold_miss.count == 0 && r.pinned_hit.count == 0 && r.lru_hit.count == 0 {
            return None;
        }
        Some(format!(
            "slo prefix calibration: predicted_hit_actual_miss={} {} {} {}",
            r.predicted_hit_actual_miss,
            r.pinned_hit.format("pinned_hit"),
            r.lru_hit.format("lru_hit"),
            r.cold_miss.format("cold_miss"),
        ))
    }

    /// Updates the prefix state-restoration latency EWMA (ms) from one observed hit.
    pub(crate) fn record_prefix_restore_sample(&self, reused_tokens: usize, elapsed: Duration) {
        self.record_prefix_restore_sample_bytes(reused_tokens, 0, elapsed, false);
    }

    /// Updates prefix restoration latency and, for `bytes > 0` on a solo (unpaced) H2D transfer,
    /// calibrates the byte-proportional H2D throughput EWMA (bytes/ms).
    pub(crate) fn record_prefix_restore_sample_bytes(
        &self,
        reused_tokens: usize,
        bytes: u64,
        elapsed: Duration,
        concurrent_decode: bool,
    ) {
        if !self.tracking_enabled.load(Ordering::Acquire) || reused_tokens == 0 {
            return;
        }
        let ms = elapsed.as_secs_f64() * 1_000.0;
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let sample = ms.clamp(MIN_RESTORE_SAMPLE_MS, MAX_RESTORE_SAMPLE_MS);
        let mut state = self.lock();
        state.ewma_restore_ms = Some(match state.ewma_restore_ms {
            Some(prev) => RESTORE_EWMA_ALPHA * sample + (1.0 - RESTORE_EWMA_ALPHA) * prev,
            None => sample,
        });
        if bytes > 0 && !concurrent_decode {
            let transfer_ms = (ms - RESTORE_H2D_BASE_MS).max(1.0);
            let rate =
                ((bytes as f64) / transfer_ms).clamp(MIN_H2D_BYTES_PER_MS, MAX_H2D_BYTES_PER_MS);
            state.ewma_h2d_bytes_per_ms = Some(match state.ewma_h2d_bytes_per_ms {
                Some(prev) => RESTORE_EWMA_ALPHA * rate + (1.0 - RESTORE_EWMA_ALPHA) * prev,
                None => rate,
            });
        }
    }

    /// Static prefill chunk cap while decode streams are active (lock-free read).
    pub(crate) fn prefill_chunk_cap(&self) -> Option<usize> {
        let cap = self.prefill_chunk_cap.load(Ordering::Acquire);
        (cap > 0).then_some(cap)
    }

    /// Selects the effective prefill chunk cap for the current batch tick.
    ///
    /// - Lock-free `None` with both static cap and adaptive chunking off.
    /// - Always `None` for `ctx.decode_rows == 0` (zero solo TTFT penalty), with disengage
    ///   hysteresis still advanced for enabled adaptive chunking.
    /// - For `ctx.decode_rows > 0` with adaptive chunking enabled: computes a time-budgeted chunk
    ///   width from EWMA prefill throughput and applies engage/disengage hysteresis + minimum dwell
    ///   time. It also relaxes the cap for a tightening that would push the earliest admitted cold
    ///   slot past the `ttft_slo_ms` deadline.
    pub(crate) fn effective_prefill_chunk_cap(&self, ctx: PrefillTickContext) -> Option<usize> {
        let adaptive_on = self.adaptive_enabled.load(Ordering::Acquire);
        let static_cap = self.prefill_chunk_cap();
        if !adaptive_on {
            return (ctx.decode_rows > 0).then_some(static_cap).flatten();
        }
        self.effective_prefill_chunk_cap_at(ctx, Instant::now())
    }

    pub(crate) fn effective_prefill_chunk_cap_at(
        &self,
        ctx: PrefillTickContext,
        now: Instant,
    ) -> Option<usize> {
        let mut state = self.lock();
        let static_cap = state.config.prefill_chunk_cap.filter(|&c| c > 0);
        if !state.config.adaptive_chunk {
            return (ctx.decode_rows > 0).then_some(static_cap).flatten();
        }
        let base_chunk = ctx.base_chunk.max(1);
        if ctx.decode_rows == 0 {
            if matches!(state.adaptive.phase, AdaptivePhase::Tight { .. }) {
                state.adaptive.step_low_streak_disengage(now);
            }
            return None;
        }

        let target_ms = state.config.resolved_itl_target_ms();
        let decode_step_ms = state.est_decode_step_ms(ctx.decode_rows);
        let prefill_budget_ms = target_ms.max(MIN_ADAPTIVE_PREFILL_BUDGET_MS);
        let prefill_rate = state.est_prefill_tok_per_s();
        let next_rows = ctx.max_slot_remaining.min(base_chunk);
        let pred_pause_ms = (next_rows as f64 / prefill_rate) * 1_000.0;
        let candidate = quantize_adaptive_chunk(prefill_budget_ms, prefill_rate, base_chunk);

        state
            .adaptive
            .update_phase(candidate, base_chunk, pred_pause_ms, target_ms, now);

        let initial_cap = match state.adaptive.phase {
            AdaptivePhase::Normal => None,
            AdaptivePhase::Tight { chunk } => Some(chunk),
        };
        let adaptive_cap = relax_adaptive_cap_for_deadline(
            initial_cap,
            state.config.ttft_slo_ms,
            ctx.earliest_cold,
            base_chunk,
            prefill_rate,
            decode_step_ms,
            now,
        );

        match (static_cap, adaptive_cap) {
            (Some(s), Some(a)) => Some(s.min(a).max(1)),
            (Some(s), None) => Some(s.max(1)),
            (None, Some(a)) => Some(a.max(1)),
            (None, None) => None,
        }
    }

    /// Evaluates ingress admission for a newly arriving request and, for active tracking, returns
    /// an RAII [`PrefillReserve`] bound to the current generation.
    ///
    /// - `SloMode::Off`: lock-free no-op returning an inert reservation.
    /// - `SloMode::Observe`: records reservation and increments shadow would-reject counters
    ///   for deadlines that would be violated, but ALWAYS returns `Ok(...)`.
    /// - `SloMode::Enforce`: rejects with `Err(SloReject)` for violated deadlines.
    /// - `SloMode::Auto`: starts in observing behavior, engages HTTP 503 enforcement only on
    ///   sustained or severe overload, and automatically disengages after minimum dwell
    ///   and load recovery.
    #[cfg(test)]
    pub(crate) fn try_admit(
        &self,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
    ) -> Result<PrefillReserve, SloReject> {
        self.try_admit_for_prompt(None, prompt_tokens, max_output_tokens)
    }

    /// Prefix-aware ingress admission. With `prompt` as `Some(tokens)` (caller marked a prefix
    /// boundary), it discounts verified reusable cached prefix tokens. In that case, it also
    /// includes estimated restoration latency `T_restore` in the TTFT estimate and reservation.
    pub(crate) fn try_admit_for_prompt(
        &self,
        prompt: Option<&[u32]>,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
    ) -> Result<PrefillReserve, SloReject> {
        if !self.tracking_enabled.load(Ordering::SeqCst) {
            return Ok(PrefillReserve::disabled());
        }
        self.try_admit_for_prompt_at(prompt, prompt_tokens, max_output_tokens, Instant::now())
    }

    #[cfg(test)]
    pub(crate) fn try_admit_at(
        &self,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
        now: Instant,
    ) -> Result<PrefillReserve, SloReject> {
        self.try_admit_for_prompt_at(None, prompt_tokens, max_output_tokens, now)
    }

    pub(crate) fn try_admit_for_prompt_at(
        &self,
        prompt: Option<&[u32]>,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
        now: Instant,
    ) -> Result<PrefillReserve, SloReject> {
        let mut state = self.lock();
        if !state.config.tracking_enabled() {
            return Ok(PrefillReserve::disabled());
        }
        if state.config.mode == SloMode::Auto && state.auto.enforcing {
            let recovered = state.is_auto_load_recovered(now);
            state.auto.maybe_disengage(now, recovered);
        }
        // Conservative LRU safeguard: only discount unpinned LRU entries when an open GPU slot
        // exists (`entries.len() < max_seqs`) so no queued wait can churn LRU before restore.
        let allow_lru = state.entries.len() < state.max_seqs.max(1);
        let active_decoding = state.entries.iter().filter(|e| e.decoding).count();
        let hint = state.match_prefix(prompt, allow_lru, active_decoding);
        let fresh_tokens = prompt_tokens.saturating_sub(hint.reused_tokens);
        let own_restore_ms = if hint.reused_tokens > 0 {
            hint.restore_ms
        } else {
            0.0
        };
        let pred_class = if hint.reused_tokens == 0 {
            PrefixPredClass::ColdMiss
        } else if hint.pinned {
            PrefixPredClass::PinnedHit
        } else {
            PrefixPredClass::LruHit
        };
        let mut ingress_breached = false;
        let predicted_ttft_ms =
            match state.evaluate_ingress(prompt_tokens, max_output_tokens, hint, now) {
                Ok(est_ms) => {
                    if state.config.mode == SloMode::Auto && !state.auto.enforcing {
                        let recovered = state.is_auto_load_recovered(now);
                        state.auto.on_healthy(recovered);
                    }
                    est_ms
                }
                Err(reject) => match state.config.mode {
                    SloMode::Enforce if state.config.has_deadline() => {
                        state.rejected_ingress = state.rejected_ingress.saturating_add(1);
                        return Err(reject);
                    }
                    SloMode::Auto if state.config.has_deadline() => {
                        if state.auto.on_breach(now, reject.est_ms, reject.budget_ms) {
                            state.rejected_ingress = state.rejected_ingress.saturating_add(1);
                            return Err(reject);
                        }
                        ingress_breached = true;
                        state.shadow_would_reject = state.shadow_would_reject.saturating_add(1);
                        reject.est_ms
                    }
                    _ => {
                        ingress_breached = true;
                        state.shadow_would_reject = state.shadow_would_reject.saturating_add(1);
                        reject.est_ms
                    }
                },
            };

        let (est_output, min_remaining_decode) = estimate_output_tokens(max_output_tokens);
        let reserved_cells = state.reserved_cells_for(prompt_tokens, max_output_tokens);
        let generation = state.config_gen;
        let id = state.insert_entry(
            fresh_tokens,
            own_restore_ms,
            est_output,
            min_remaining_decode,
            false,
            true,
            ingress_breached,
            hint.reused_tokens,
            pred_class,
            predicted_ttft_ms,
            now,
            reserved_cells,
        );
        Ok(PrefillReserve {
            inner: Some(Arc::clone(&self.inner)),
            generation,
            id,
            remaining_prefill: fresh_tokens,
        })
    }

    /// Queue-head deadline test run immediately before GPU admission (`admit()`).
    ///
    /// - `Off`: lock-free `None`.
    /// - `Observe`: increments `shadow_would_reject` (for a true `count_shadow`, avoiding
    ///   double-counting retried `Waiting` jobs) for an already missed deadline, returns `None`.
    /// - `Enforce`: increments `rejected_deadline` and returns `Some(SloReject)`.
    /// - `Auto`: records breach hysteresis and returns `Some(SloReject)` as soon as enforcement is
    ///   engaged. Otherwise it increments `shadow_would_reject`.
    #[cfg(test)]
    pub(crate) fn check_queue_deadline(
        &self,
        arrived_at: Instant,
        remaining_prefill_tokens: usize,
        exclude_id: Option<u64>,
        count_shadow: bool,
    ) -> Option<SloReject> {
        self.check_queue_deadline_for_prompt(
            arrived_at,
            None,
            remaining_prefill_tokens,
            exclude_id,
            count_shadow,
        )
    }

    pub(crate) fn check_queue_deadline_for_prompt(
        &self,
        arrived_at: Instant,
        prompt: Option<&[u32]>,
        prompt_tokens: usize,
        exclude_id: Option<u64>,
        count_shadow: bool,
    ) -> Option<SloReject> {
        if !self.tracking_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.check_queue_deadline_for_prompt_at(
            arrived_at,
            prompt,
            prompt_tokens,
            exclude_id,
            count_shadow,
            Instant::now(),
        )
    }

    #[cfg(test)]
    pub(crate) fn check_queue_deadline_at(
        &self,
        arrived_at: Instant,
        remaining_prefill_tokens: usize,
        exclude_id: Option<u64>,
        count_shadow: bool,
        now: Instant,
    ) -> Option<SloReject> {
        self.check_queue_deadline_for_prompt_at(
            arrived_at,
            None,
            remaining_prefill_tokens,
            exclude_id,
            count_shadow,
            now,
        )
    }

    pub(crate) fn check_queue_deadline_for_prompt_at(
        &self,
        arrived_at: Instant,
        prompt: Option<&[u32]>,
        prompt_tokens: usize,
        exclude_id: Option<u64>,
        count_shadow: bool,
        now: Instant,
    ) -> Option<SloReject> {
        let mut state = self.lock();
        let budget = state.config.ttft_slo_ms?;
        let elapsed_ms = now.saturating_duration_since(arrived_at).as_secs_f64() * 1_000.0;
        let projection = state.project_head_ttft(elapsed_ms, prompt, prompt_tokens, exclude_id);
        let is_breach = projection.projected_ttft_ms > budget;
        if !is_breach {
            return None;
        }
        let solo_own_ms = projection.own_prefill_ms + projection.first_token_ms;
        if state.allows_solo_grace(exclude_id, solo_own_ms, budget, elapsed_ms) {
            return None;
        }
        let already_breached = exclude_id.is_some_and(|id| {
            state
                .entries
                .iter()
                .any(|e| e.id == id && e.ingress_breached)
        });
        let should_reject = state.should_reject_deadline_breach(
            now,
            projection.projected_ttft_ms,
            budget,
            count_shadow,
            already_breached,
        );
        if !should_reject {
            if count_shadow && !already_breached {
                state.shadow_would_reject = state.shadow_would_reject.saturating_add(1);
            }
            return None;
        }
        let retry_after_ms = clamp_retry_ms(
            state
                .est_slot_wait_ms(projection.prefill_rate, exclude_id, 0)
                .max(projection.own_prefill_ms)
                .max(500.0),
        );
        state.rejected_deadline = state.rejected_deadline.saturating_add(1);
        Some(SloReject {
            kind: SloRejectKind::QueueDeadline,
            est_ms: projection.projected_ttft_ms,
            budget_ms: budget,
            retry_after_ms,
        })
    }

    /// Updates the prefill throughput EWMA from one completed prefill piece.
    pub(crate) fn record_prefill_sample(&self, tokens: usize, elapsed: Duration) {
        if !self.tracking_enabled.load(Ordering::Acquire) || tokens < MIN_EWMA_PREFILL_TOKENS {
            return;
        }
        let secs = elapsed.as_secs_f64();
        if !secs.is_finite() || secs <= 1e-6 {
            return;
        }
        let rate = (tokens as f64) / secs;
        if !rate.is_finite() || rate <= 0.0 {
            return;
        }
        let mut state = self.lock();
        state.ewma_prefill_tok_per_s = Some(match state.ewma_prefill_tok_per_s {
            Some(prev) => PREFILL_EWMA_ALPHA * rate + (1.0 - PREFILL_EWMA_ALPHA) * prev,
            None => rate,
        });
    }

    /// Records a mixed prefill+decode tick without poisoning decode-step TPOT EWMAs.
    ///
    /// On async GPU executors (e.g., CUDA `CardHost`), `executor.prefill` returns after kernel
    /// enqueue and the stream synchronizes inside `decode_window`. Combining
    /// `prefill_wall + decode_elapsed - est_decode_step_ms(decode_rows)` recovers true GPU
    /// prefill throughput for both async and synchronous executors while keeping
    /// `ewma_decode_step_ms` / `ewma_decode_by_bucket` pure.
    pub(crate) fn record_mixed_tick(
        &self,
        prefill_tokens: usize,
        prefill_wall: Duration,
        decode_rows: usize,
        decode_elapsed: Duration,
    ) {
        if !self.tracking_enabled.load(Ordering::Acquire) || decode_rows == 0 {
            return;
        }
        let mut state = self.lock();
        for entry in &mut state.entries {
            if entry.decoding {
                entry.remaining_decode = entry
                    .remaining_decode
                    .saturating_sub(1)
                    .max(entry.min_remaining_decode);
            }
        }
        if prefill_tokens < MIN_EWMA_PREFILL_TOKENS {
            return;
        }
        // Require at least one pure-decode observation before inferring prefill rate from a
        // mixed tick so poorly calibrated warmup baselines never corrupt ewma_prefill_tok_per_s.
        if state.ewma_decode_step_ms.is_none() {
            return;
        }
        let total_ms = (prefill_wall + decode_elapsed).as_secs_f64() * 1_000.0;
        let est_dec_ms = state.est_decode_step_ms(decode_rows);
        if !total_ms.is_finite() || !est_dec_ms.is_finite() {
            return;
        }
        let inferred_pf_ms = total_ms - est_dec_ms;
        if inferred_pf_ms < MIN_MIXED_INFERRED_PREFILL_MS {
            return;
        }
        let raw_rate = (prefill_tokens as f64) / (inferred_pf_ms / 1_000.0);
        if !raw_rate.is_finite() || raw_rate <= 0.0 {
            return;
        }
        let rate = raw_rate.clamp(MIN_MIXED_PREFILL_TOK_PER_S, MAX_MIXED_PREFILL_TOK_PER_S);
        let overshoot =
            state.config.adaptive_chunk && total_ms > state.config.resolved_itl_target_ms();
        state.ewma_prefill_tok_per_s = Some(match state.ewma_prefill_tok_per_s {
            Some(prev) => {
                // Pull prefill throughput down faster when a mixed tick actually overshoots the
                // ITL target (e.g., long-context quadratic attention slowing prefill mid-batch).
                let alpha = if overshoot && rate < prev {
                    0.45
                } else {
                    PREFILL_EWMA_ALPHA
                };
                alpha * rate + (1.0 - alpha) * prev
            }
            None => rate,
        });
    }

    /// Updates the decode step latency EWMA (global + concurrency bucket) from one
    /// completed pure-decode window and decrements active decoding slots' remaining output
    /// token estimates.
    pub(crate) fn record_decode_window(&self, rows: usize, elapsed: Duration) {
        if !self.tracking_enabled.load(Ordering::Acquire) || rows == 0 {
            return;
        }
        let ms = elapsed.as_secs_f64() * 1_000.0;
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let mut state = self.lock();
        for entry in &mut state.entries {
            if entry.decoding {
                entry.remaining_decode = entry
                    .remaining_decode
                    .saturating_sub(1)
                    .max(entry.min_remaining_decode);
            }
        }
        let rf = rows as f64;
        match state.ewma_decode_step_ms {
            Some(prev) => {
                state.ewma_decode_step_ms =
                    Some(DECODE_EWMA_ALPHA * ms + (1.0 - DECODE_EWMA_ALPHA) * prev);
                state.ewma_decode_rows =
                    DECODE_EWMA_ALPHA * rf + (1.0 - DECODE_EWMA_ALPHA) * state.ewma_decode_rows;
            }
            None => {
                state.ewma_decode_step_ms = Some(ms);
                state.ewma_decode_rows = rf;
            }
        }
        let bucket = decode_bucket(rows);
        state.ewma_decode_by_bucket[bucket] = Some(match state.ewma_decode_by_bucket[bucket] {
            Some(prev) => DECODE_EWMA_ALPHA * ms + (1.0 - DECODE_EWMA_ALPHA) * prev,
            None => ms,
        });
    }

    /// Point-in-time counters and predictor gauges for `/metrics`.
    pub(crate) fn snapshot(&self) -> SloSnapshot {
        self.snapshot_at(Instant::now())
    }

    pub(crate) fn snapshot_at(&self, now: Instant) -> SloSnapshot {
        self.inspect_at(now).snapshot
    }

    /// Atomic inspection of active config, any staged pending config, and live telemetry.
    pub(crate) fn inspect(&self) -> SloInspect {
        self.inspect_at(Instant::now())
    }

    pub(crate) fn inspect_at(&self, now: Instant) -> SloInspect {
        let mut state = self.lock();
        Self::inspect_locked(&mut state, now)
    }

    fn inspect_locked(state: &mut SloState, now: Instant) -> SloInspect {
        if state.config.mode == SloMode::Auto && state.auto.enforcing {
            let recovered = state.is_auto_load_recovered(now);
            state.auto.maybe_disengage(now, recovered);
        }
        let active_rows = state.entries.len().clamp(1, state.max_seqs.max(1));
        let active_decode_sessions = state.entries.iter().filter(|e| e.decoding).count() as u64;
        let prefill_rate = state.est_prefill_tok_per_s();
        let queue_wait_ms = state.est_slot_wait_ms(prefill_rate, None, 0);
        let snapshot = SloSnapshot {
            mode: u64::from(state.config.mode.as_u8()),
            enforcing_active: u64::from(state.enforcing_active()),
            auto_transitions: state.auto.transitions,
            config_generation: state.config_gen,
            rejected_ingress: state.rejected_ingress,
            rejected_deadline: state.rejected_deadline,
            shadow_would_reject: state.shadow_would_reject,
            pending_prefill_tokens: state.pending_prefill_tokens as u64,
            in_flight_jobs: state.entries.len() as u64,
            active_decode_sessions,
            predicted_queue_wait_ms: queue_wait_ms.round().max(0.0) as u64,
            est_prefill_tok_per_s: prefill_rate.round().max(0.0) as u64,
            est_decode_step_ms_x10: (state.est_decode_step_ms(active_rows) * 10.0)
                .round()
                .max(0.0) as u64,
            adaptive_chunk_tokens: state.adaptive.active_tokens(),
            adaptive_chunk_transitions: state.adaptive.transitions,
        };
        SloInspect {
            config: state.config,
            pending_config: state.pending_config,
            snapshot,
        }
    }
}

/// RAII reservation held by every tracked job from ingress until exit.
///
/// Bound to the `config_gen` value active at creation. After a live configuration reload bumps
/// `config_gen` and reconciles live jobs, dropping an old-generation guard is an explicit no-op.
/// Such a drop can never underflow or corrupt the new generation.
pub(crate) struct PrefillReserve {
    inner: Option<Arc<Mutex<SloState>>>,
    generation: u64,
    id: u64,
    remaining_prefill: usize,
}

impl PrefillReserve {
    pub(crate) fn disabled() -> Self {
        Self {
            inner: None,
            generation: 0,
            id: 0,
            remaining_prefill: 0,
        }
    }

    pub(crate) fn job_id(&self) -> Option<u64> {
        self.inner.as_ref().map(|_| self.id)
    }

    /// Decrements reserved pending prefill tokens after `fed` prompt tokens complete
    /// (or after a prefix restore skips `fed` tokens).
    pub(crate) fn consume_prefill(&mut self, fed: usize) {
        let Some(inner) = &self.inner else {
            return;
        };
        if fed == 0 || self.remaining_prefill == 0 {
            return;
        }
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state
            .entries
            .iter_mut()
            .find(|e| e.id == self.id && e.generation == self.generation)
        else {
            return;
        };
        let delta = fed.min(entry.remaining_prefill);
        entry.remaining_prefill -= delta;
        self.remaining_prefill = entry.remaining_prefill;
        state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_sub(delta);
    }

    /// Adjusts reserved pending prefill tokens after a slot eviction restart resets
    /// its prefill cursor back to `remaining`.
    #[cfg(test)]
    pub(crate) fn set_remaining_prefill(&mut self, remaining: usize) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state
            .entries
            .iter_mut()
            .find(|e| e.id == self.id && e.generation == self.generation)
        else {
            return;
        };
        let prev = entry.remaining_prefill;
        entry.remaining_prefill = remaining;
        entry.remaining_restore_ms = 0.0;
        entry.decoding = false;
        self.remaining_prefill = remaining;
        if remaining >= prev {
            state.pending_prefill_tokens = state
                .pending_prefill_tokens
                .saturating_add(remaining - prev);
        } else {
            state.pending_prefill_tokens = state
                .pending_prefill_tokens
                .saturating_sub(prev - remaining);
        }
    }

    /// Reconciles this reservation after prefix restoration completes (or misses). It enforces the
    /// exact invariant `remaining_prefill = prompt_len - actual_reused`, clears
    /// `remaining_restore_ms`, and counts `predicted_hit -> actual_miss` at most once (idempotent
    /// across repeated eviction restarts and partial-prefix matches).
    pub(crate) fn reconcile_after_restore(&mut self, prompt_len: usize, actual_reused: usize) {
        let Some(inner) = &self.inner else {
            return;
        };
        let actual_remaining = prompt_len.saturating_sub(actual_reused);
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(idx) = state
            .entries
            .iter()
            .position(|e| e.id == self.id && e.generation == self.generation)
        else {
            return;
        };
        let entry = &mut state.entries[idx];
        let prev = entry.remaining_prefill;
        let count_miss = entry.predicted_reused > 0
            && actual_reused < entry.predicted_reused
            && !entry.reconciled_miss_counted;
        if count_miss {
            entry.reconciled_miss_counted = true;
        }
        entry.remaining_prefill = actual_remaining;
        entry.remaining_restore_ms = 0.0;
        entry.decoding = false;
        self.remaining_prefill = actual_remaining;
        if count_miss {
            state.prefix_predicted_hit_actual_miss =
                state.prefix_predicted_hit_actual_miss.saturating_add(1);
        }
        if actual_remaining >= prev {
            state.pending_prefill_tokens = state
                .pending_prefill_tokens
                .saturating_add(actual_remaining - prev);
        } else {
            state.pending_prefill_tokens = state
                .pending_prefill_tokens
                .saturating_sub(prev - actual_remaining);
        }
    }

    /// Marks this request as actively decoding (zeros any residual prefill/restore and records
    /// predicted-vs-actual TTFT calibration once).
    pub(crate) fn mark_decoding(&mut self) {
        self.mark_decoding_at(Instant::now());
    }

    pub(crate) fn mark_decoding_at(&mut self, now: Instant) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(idx) = state
            .entries
            .iter()
            .position(|e| e.id == self.id && e.generation == self.generation)
        else {
            return;
        };
        let entry = &mut state.entries[idx];
        let rem = entry.remaining_prefill;
        let was_decoding = entry.decoding;
        let pred_ms = entry.predicted_ttft_ms;
        let pred_class = entry.predicted_class;
        let arrived_at = entry.arrived_at;
        entry.remaining_prefill = 0;
        entry.remaining_restore_ms = 0.0;
        entry.decoding = true;
        self.remaining_prefill = 0;
        state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_sub(rem);
        if !was_decoding && pred_ms > 0.0 {
            let actual_ms = now.saturating_duration_since(arrived_at).as_secs_f64() * 1_000.0;
            if actual_ms.is_finite() {
                state.prefix_calibration[pred_class as usize].record(pred_ms, actual_ms);
            }
        }
    }
}

impl Drop for PrefillReserve {
    fn drop(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = state
            .entries
            .iter()
            .position(|e| e.id == self.id && e.generation == self.generation)
        {
            let removed = state.entries.remove(pos);
            state.pending_prefill_tokens = state
                .pending_prefill_tokens
                .saturating_sub(removed.remaining_prefill);
            if state.config.mode == SloMode::Auto && state.auto.enforcing {
                let now = Instant::now();
                let recovered = state.is_auto_load_recovered(now);
                state.auto.maybe_disengage(now, recovered);
            }
        }
        self.remaining_prefill = 0;
    }
}

fn estimate_output_tokens(max_output_tokens: Option<u32>) -> (usize, usize) {
    match max_output_tokens {
        Some(n) if (n as usize) <= MAX_EST_OUTPUT_TOKENS => ((n as usize).max(1), 1),
        Some(_) => (MAX_EST_OUTPUT_TOKENS, MIN_CAPPED_REMAINING_DECODE),
        None => (DEFAULT_EST_OUTPUT_TOKENS, MIN_CAPPED_REMAINING_DECODE),
    }
}

fn quantize_adaptive_chunk(target_ms: f64, prefill_rate: f64, base_chunk: usize) -> usize {
    let raw = ((target_ms / 1_000.0) * prefill_rate).floor().max(0.0) as usize;
    let aligned = (raw / ADAPTIVE_CHUNK_QUANTUM) * ADAPTIVE_CHUNK_QUANTUM;
    let floor = MIN_ADAPTIVE_CHUNK_TOKENS.min(base_chunk);
    aligned.clamp(floor, base_chunk)
}

fn relax_chunk_for_deadline(
    tight: usize,
    base_chunk: usize,
    rem_tokens: usize,
    base_elapsed_plus_pf_ms: f64,
    step_ms: f64,
    ttft_budget_ms: f64,
) -> usize {
    let slack_ms = ttft_budget_ms - base_elapsed_plus_pf_ms;
    if slack_ms <= 0.0 || step_ms <= 0.0 {
        return base_chunk;
    }
    // We need (rem_tokens.div_ceil(chunk) - 1) * step_ms <= slack_ms
    let max_chunks = (slack_ms / step_ms).floor() as usize + 1;
    if max_chunks <= 1 {
        return base_chunk;
    }
    let min_chunk = rem_tokens.div_ceil(max_chunks);
    let aligned = min_chunk.div_ceil(ADAPTIVE_CHUNK_QUANTUM) * ADAPTIVE_CHUNK_QUANTUM;
    aligned.clamp(tight, base_chunk)
}

fn relax_adaptive_cap_for_deadline(
    adaptive_cap: Option<usize>,
    ttft_slo_ms: Option<f64>,
    earliest_cold: Option<(Instant, usize)>,
    base_chunk: usize,
    prefill_rate: f64,
    decode_step_ms: f64,
    now: Instant,
) -> Option<usize> {
    // Deadline protection: never force a tighter chunk if its interleaved decode
    // overhead would push an admitted cold slot past a still-achievable TTFT
    // budget. If the deadline is already impossible even unchunked
    // (`proj_base > ttft_budget`), keep active-decode ITL protection intact.
    // Under heavy concurrent decode (`decode_rows >= 5`), cap deadline relaxation to
    // preserve bounded ITL across the active batch.
    if let (Some(tight), Some(ttft_budget), Some((arrived_at, rem_tokens))) =
        (adaptive_cap, ttft_slo_ms, earliest_cold)
        && tight < base_chunk
        && rem_tokens > tight
    {
        let elapsed_ms = now.saturating_duration_since(arrived_at).as_secs_f64() * 1_000.0;
        let pf_ms = (rem_tokens as f64 / prefill_rate) * 1_000.0;
        let step_ms = decode_step_ms;
        let proj_base = elapsed_ms
            + pf_ms
            + (rem_tokens.div_ceil(base_chunk).saturating_sub(1) as f64) * step_ms;
        let proj_tight =
            elapsed_ms + pf_ms + (rem_tokens.div_ceil(tight).saturating_sub(1) as f64) * step_ms;
        if proj_base <= ttft_budget && proj_tight > ttft_budget {
            let relaxed = relax_chunk_for_deadline(
                tight,
                base_chunk,
                rem_tokens,
                elapsed_ms + pf_ms,
                step_ms,
                ttft_budget,
            );
            return (relaxed < base_chunk).then_some(relaxed);
        }
    }
    adaptive_cap
}

fn clamp_retry_ms(raw: f64) -> u64 {
    if raw.is_nan() || raw <= 0.0 {
        return MIN_RETRY_AFTER_MS;
    }
    if !raw.is_finite() {
        return MAX_RETRY_AFTER_MS;
    }
    let rounded = raw.ceil() as u64;
    rounded.clamp(MIN_RETRY_AFTER_MS, MAX_RETRY_AFTER_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enforce_config(ttft_ms: Option<f64>, tpot_ms: Option<f64>) -> SloConfig {
        SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: ttft_ms,
            tpot_slo_ms: tpot_ms,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        }
    }

    #[test]
    fn disabled_config_accepts_everything_with_zero_accounting() {
        let tracker = SloTracker::default();
        tracker.set_max_seqs(2);
        let mut guards = Vec::new();
        for _ in 0..32 {
            let guard = tracker
                .try_admit(8_192, Some(256))
                .expect("disabled SLO admits all requests");
            guards.push(guard);
        }
        let snap = tracker.snapshot();
        assert_eq!(snap.mode, 0);
        assert_eq!(snap.rejected_ingress, 0);
        assert_eq!(snap.pending_prefill_tokens, 0);
        assert_eq!(snap.in_flight_jobs, 0);
        assert!(
            tracker
                .check_queue_deadline(Instant::now(), 8_192, None, true)
                .is_none()
        );
    }

    #[test]
    fn observe_only_mode_tracks_state_and_shadow_rejections_without_503() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(1_000.0),
            tpot_slo_ms: Some(50.0),
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        });
        tracker.set_max_seqs(4);
        let mut guards = Vec::new();
        // Even under a heavy burst exceeding 1,000 ms predicted TTFT, Observe NEVER rejects.
        for _ in 0..8 {
            let g = tracker
                .try_admit(2_000, Some(64))
                .expect("observe mode must never reject");
            guards.push(g);
        }
        guards[0].mark_decoding();
        let snap = tracker.snapshot();
        assert_eq!(snap.mode, 1);
        assert_eq!(snap.rejected_ingress, 0);
        assert!(snap.shadow_would_reject >= 6, "snap={snap:?}");
        assert_eq!(snap.in_flight_jobs, 8);
        assert_eq!(snap.active_decode_sessions, 1);
        assert_eq!(snap.pending_prefill_tokens, 14_000);
        assert!(snap.predicted_queue_wait_ms > 0);

        // Stale queue-head check in Observe records shadow_would_reject when count_shadow=true,
        // skips duplicate counting when count_shadow=false, and never returns Some.
        let before = snap.shadow_would_reject;
        let stale = Instant::now() - Duration::from_millis(1_500);
        assert!(
            tracker
                .check_queue_deadline(stale, 2_000, None, true)
                .is_none()
        );
        assert_eq!(tracker.snapshot().shadow_would_reject, before + 1);
        assert!(
            tracker
                .check_queue_deadline(stale, 2_000, None, false)
                .is_none()
        );
        assert_eq!(tracker.snapshot().shadow_would_reject, before + 1);
        assert_eq!(tracker.snapshot().rejected_deadline, 0);

        drop(guards);
        let after = tracker.snapshot();
        assert_eq!(after.in_flight_jobs, 0);
        assert_eq!(after.pending_prefill_tokens, 0);
        assert_eq!(after.active_decode_sessions, 0);
    }

    #[test]
    fn decode_latency_is_tracked_per_concurrency_bucket() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: None,
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        });
        tracker.set_max_seqs(8);
        tracker.record_decode_window(1, Duration::from_millis(6));
        tracker.record_decode_window(4, Duration::from_millis(14));
        tracker.record_decode_window(8, Duration::from_millis(22));
        let state = tracker.lock();
        assert!((state.est_decode_step_ms(1) - 6.0).abs() < 0.01);
        assert!((state.est_decode_step_ms(4) - 14.0).abs() < 0.01);
        assert!((state.est_decode_step_ms(8) - 22.0).abs() < 0.01);
    }

    #[test]
    fn adaptive_chunking_uses_observed_timing_hysteresis_dwell_and_deadline_guard() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(1_500.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        });
        tracker.set_max_seqs(8);
        // Measured RTX 3090 Qwen3.6 throughput: ~6,000 tok/s, 4-stream decode ~12.5 ms.
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));
        tracker.record_decode_window(4, Duration::from_millis(12));

        let t0 = Instant::now();
        // 1) Uncontended (decode_rows == 0): ALWAYS returns None (no solo TTFT regression).
        assert_eq!(
            tracker.effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 0,
                    base_chunk: 2_048,
                    max_slot_remaining: 8_192,
                    earliest_cold: Some((t0, 8_192)),
                },
                t0,
            ),
            None
        );

        // 2) Active decode + 8K cold prefill: target=120ms, prefill=6006 tok/s
        // -> floor(0.120 * 6006 / 64) * 64 = 704!
        let tight = tracker
            .effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 4,
                    base_chunk: 2_048,
                    max_slot_remaining: 8_192,
                    earliest_cold: Some((t0, 2_000)),
                },
                t0,
            )
            .expect("must engage adaptive tight chunk under decode contention");
        assert_eq!(tight, 704);
        assert_eq!(tracker.snapshot().adaptive_chunk_tokens, 704);
        assert_eq!(tracker.snapshot().adaptive_chunk_transitions, 1);

        // 3) Hysteresis + dwell: 3 low-interference ticks (< 4) or < 250 ms do NOT disengage yet.
        for k in 1..=3 {
            let cap = tracker.effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 4,
                    base_chunk: 2_048,
                    max_slot_remaining: 200, // 33 ms pause < 0.80 * 120 ms
                    earliest_cold: None,
                },
                t0 + Duration::from_millis(k * 50),
            );
            assert_eq!(cap, Some(704), "must stay tight during hysteresis tick {k}");
        }
        // 4th low tick past 250 ms dwell -> cleanly disengages back to Normal!
        let restored = tracker.effective_prefill_chunk_cap_at(
            PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 200,
                earliest_cold: None,
            },
            t0 + Duration::from_millis(300),
        );
        assert_eq!(restored, None);
        assert_eq!(tracker.snapshot().adaptive_chunk_tokens, 0);
        assert_eq!(tracker.snapshot().adaptive_chunk_transitions, 2);

        // 4) TTFT deadline guard: re-engage at t1 with a cold slot that has already
        // waited 1,060 ms with 2,400 tokens left (~400 ms prefill + 1,060 ms wait = 1,460 ms,
        // leaving 40 ms slack < 3 * 40 ms EWMA decode overhead at 704 chunk). Must relax chunk!
        let t1 = t0 + Duration::from_millis(600);
        tracker.record_decode_window(4, Duration::from_millis(40));
        let relaxed = tracker.effective_prefill_chunk_cap_at(
            PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 2_400,
                earliest_cold: Some((t1 - Duration::from_millis(1_060), 2_400)),
            },
            t1,
        );
        // Relaxed chunk must be strictly larger than 704 (or None = full 2,048) to save deadline.
        assert!(
            relaxed.is_none_or(|c| c > 704),
            "expected relaxed chunk > 704 to protect TTFT deadline, got {relaxed:?}"
        );
    }

    #[test]
    fn live_reconciliation_and_config_generation_prevent_leaks_across_rapid_toggles() {
        let tracker = SloTracker::default();
        tracker.set_max_seqs(8);

        // Start in Off: two jobs admitted with disabled reserves.
        let r1 = tracker.try_admit(2_000, Some(64)).expect("off");
        let r2 = tracker.try_admit(1_000, Some(64)).expect("off");
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);

        // Live toggle Off -> Enforce with consistent snapshot of the 2 live jobs!
        let enforce = enforce_config(Some(2_000.0), Some(50.0));
        let mut fresh = tracker.reconcile_live_jobs(
            enforce,
            &[
                LiveJobSnapshot::from_job_state(1_500, Some(64), false),
                LiveJobSnapshot::from_job_state(0, Some(64), true),
            ],
        );
        assert_eq!(fresh.len(), 2);
        let snap = tracker.snapshot();
        assert_eq!(snap.mode, 2);
        assert_eq!(snap.config_generation, 2);
        assert_eq!(snap.in_flight_jobs, 2);
        assert_eq!(snap.pending_prefill_tokens, 1_500);
        assert_eq!(snap.active_decode_sessions, 1);

        // Dropping old disabled reserves does not disturb generation 2.
        drop((r1, r2));
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_500);
        assert_eq!(tracker.snapshot().in_flight_jobs, 2);

        // Rapid toggle Enforce -> Observe -> Enforce while holding gen-2 reserves!
        let gen2_a = fresh.remove(0);
        let gen2_b = fresh.remove(0);
        let observe = SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        };
        let gen3 = tracker.reconcile_live_jobs(
            observe,
            &[LiveJobSnapshot::from_job_state(500, Some(32), false)],
        );
        assert_eq!(tracker.snapshot().config_generation, 3);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 500);
        assert_eq!(tracker.snapshot().in_flight_jobs, 1);

        // Dropping stale gen-2 reserves must NOT underflow or remove gen-3 entries!
        drop((gen2_a, gen2_b));
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 500);
        assert_eq!(tracker.snapshot().in_flight_jobs, 1);

        // Dropping gen-3 reserve cleanly drains to 0.
        drop(gen3);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);

        // Stale in-transit queued reserve refreshed cleanly on dequeue.
        let mut stale_queued = PrefillReserve::disabled();
        tracker.bind_dequeued_reserve(&mut stale_queued, 800, Some(32));
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 800);
        assert_eq!(tracker.snapshot().in_flight_jobs, 1);
        drop(stale_queued);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
    }

    #[test]
    fn queued_jobs_survive_live_reconciliation_and_configure_clears_stale_entries() {
        let observe = SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        };
        let tracker = SloTracker::new(observe);
        tracker.set_max_seqs(2);

        // Two jobs dequeued into live slots (`queued = false`), plus two queued in mpsc (`queued = true`).
        let mut live0 = tracker.try_admit(1_000, Some(64)).expect("live0");
        let mut live1 = tracker.try_admit(0, Some(64)).expect("live1");
        tracker.bind_dequeued_reserve(&mut live0, 1_000, Some(64));
        tracker.bind_dequeued_reserve(&mut live1, 0, Some(64));
        live1.mark_decoding();

        let mut queued0 = tracker.try_admit(1_200, Some(64)).expect("queued0");
        let queued1 = tracker.try_admit(800, Some(64)).expect("queued1");
        assert_eq!(tracker.snapshot().in_flight_jobs, 4);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 3_000);

        // Live toggle Observe -> Enforce while slots are full and 2 jobs remain queued in mpsc!
        let enforce = enforce_config(Some(2_000.0), Some(50.0));
        let fresh_live = tracker.reconcile_live_jobs(
            enforce,
            &[
                LiveJobSnapshot::from_job_state(600, Some(64), false),
                LiveJobSnapshot::from_job_state(0, Some(64), true),
            ],
        );
        // Old live0/live1 reserves dropped after swap -> must NOT affect reconciled entries.
        drop((live0, live1));
        let snap = tracker.snapshot();
        // 2 reconciled live slots (600 + 0) ahead of 2 retained queued entries (1200 + 800) = 4 jobs, 2600 tokens!
        assert_eq!(snap.in_flight_jobs, 4, "snap={snap:?}");
        assert_eq!(snap.pending_prefill_tokens, 2_600, "snap={snap:?}");
        {
            let st = tracker.lock();
            assert!(!st.entries[0].queued && !st.entries[1].queued);
            assert!(st.entries[2].queued && st.entries[3].queued);
        }

        // Dropping a queued job while still in mpsc cleanly releases its retained entry!
        drop(queued1);
        assert_eq!(tracker.snapshot().in_flight_jobs, 3);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_800);

        // Dequeuing the other queued job upgrades its entry in place without deadlocking or duplicating!
        tracker.bind_dequeued_reserve(&mut queued0, 1_200, Some(64));
        assert_eq!(tracker.snapshot().in_flight_jobs, 3);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_800);
        queued0.consume_prefill(500);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_300);

        // Idle/direct `configure()` always clears stale entries and drops become harmless no-ops.
        tracker.configure(observe);
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        drop((fresh_live, queued0));
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
    }

    #[test]
    fn adaptive_chunk_reengages_immediately_exits_on_high_rate_and_keeps_protection_on_impossible_ttft()
     {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(1_500.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        });
        tracker.set_max_seqs(8);
        tracker.record_prefill_sample(2_000, Duration::from_millis(333)); // ~6,006 tok/s
        tracker.record_decode_window(4, Duration::from_millis(12));

        let t0 = Instant::now();
        // Engage tight (704) at t0 (4K prompt easily fits inside 1,500 ms TTFT budget).
        assert_eq!(
            tracker.effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 4,
                    base_chunk: 2_048,
                    max_slot_remaining: 4_096,
                    earliest_cold: Some((t0, 4_096)),
                },
                t0,
            ),
            Some(704)
        );

        // Disengage after 4 pure-decode ticks + >= 250 ms dwell.
        for k in 1..=4 {
            let _ = tracker.effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 4,
                    base_chunk: 2_048,
                    max_slot_remaining: 0,
                    earliest_cold: None,
                },
                t0 + Duration::from_millis(k * 75),
            );
        }
        assert_eq!(tracker.snapshot().adaptive_chunk_tokens, 0);

        // 1) Sudden 4K cold arrival just 10 ms after disengage MUST re-engage immediately (no 250 ms lockout!).
        let t_reengage = t0 + Duration::from_millis(310);
        let reengaged = tracker.effective_prefill_chunk_cap_at(
            PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 4_096,
                earliest_cold: Some((t_reengage, 4_096)),
            },
            t_reengage,
        );
        assert_eq!(reengaged, Some(704));

        // 2) Already-impossible TTFT deadline (`elapsed = 1,000 ms`, `rem = 8,192` -> `proj_base ~ 2,400 ms > 1,500 ms`):
        // must NOT relax tight chunk because even base_chunk cannot save the deadline!
        let kept_tight = tracker.effective_prefill_chunk_cap_at(
            PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 8_192,
                earliest_cold: Some((t_reengage - Duration::from_millis(1_000), 8_192)),
            },
            t_reengage + Duration::from_millis(20),
        );
        assert_eq!(kept_tight, Some(704));

        // 3) Throughput rises enough that candidate >= base_chunk:
        // after dwell elapses, Tight must cleanly exit back to Normal.
        for _ in 0..16 {
            tracker.record_prefill_sample(2_048, Duration::from_millis(85)); // ~24,094 tok/s -> 2048 fits in 85ms (<96ms budget!)
        }
        let exited = tracker.effective_prefill_chunk_cap_at(
            PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 8_192,
                earliest_cold: None,
            },
            t_reengage + Duration::from_millis(300),
        );
        assert_eq!(exited, None);
        assert_eq!(tracker.snapshot().adaptive_chunk_tokens, 0);
    }

    #[test]
    fn validate_rejects_off_mode_with_adaptive_chunk() {
        let invalid = SloConfig {
            mode: SloMode::Off,
            adaptive_chunk: true,
            ..SloConfig::disabled()
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn idle_engine_admits_long_prompt_during_warmup_without_deadlock() {
        let tracker = SloTracker::new(enforce_config(Some(2_000.0), Some(50.0)));
        tracker.set_max_seqs(8);
        let g0 = tracker
            .try_admit(8_192, Some(16))
            .expect("idle engine must admit first request even during warmup");
        let err = tracker
            .try_admit(8_192, Some(16))
            .err()
            .expect("second concurrent 8K prompt must be shed");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        drop(g0);
    }

    #[test]
    fn est_ttft_stays_monotonic_across_max_seqs_with_short_outputs_and_long_decode_floor() {
        let tracker = SloTracker::new(enforce_config(Some(2_000.0), None));
        tracker.set_max_seqs(4);
        let mut guards = Vec::new();
        for _ in 0..4 {
            guards.push(tracker.try_admit(1_500, Some(1)).expect("fits wave 1"));
        }
        let err = tracker
            .try_admit(1_500, Some(1))
            .err()
            .expect("5th prompt must not underestimate TTFT across max_seqs boundary");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        assert!(err.est_ms >= 2_100.0, "est_ms={}", err.est_ms);
        drop(guards);

        let tracker_tight = SloTracker::new(enforce_config(Some(200.0), None));
        tracker_tight.set_max_seqs(2);
        tracker_tight.record_decode_window(2, Duration::from_millis(20));
        let mut a = tracker_tight.try_admit(10, None).expect("a");
        a.mark_decoding();
        let mut b = tracker_tight.try_admit(10, None).expect("b");
        b.mark_decoding();
        for _ in 0..600 {
            tracker_tight.record_decode_window(2, Duration::from_millis(20));
        }
        let err_long = tracker_tight
            .try_admit(10, Some(4))
            .err()
            .expect("saturated long streams must keep positive slot wait");
        assert_eq!(err_long.kind, SloRejectKind::IngressTtft);
        assert!(err_long.est_ms >= 300.0, "est_ms={}", err_long.est_ms);
        drop((a, b));
    }

    #[test]
    fn first_decode_window_snaps_ewma_rows_without_overshoot() {
        let tracker = SloTracker::new(enforce_config(None, Some(25.0)));
        tracker.set_max_seqs(8);
        tracker.record_decode_window(8, Duration::from_millis(20));
        let g0 = tracker.try_admit(100, Some(64)).expect("first");
        let g1 = tracker
            .try_admit(100, Some(64))
            .expect("second must not trip false TPOT rejection");
        drop((g0, g1));
    }

    #[test]
    fn conservative_warmup_caps_cold_burst_and_releases_on_drop() {
        let tracker = SloTracker::new(enforce_config(Some(2_000.0), Some(50.0)));
        tracker.set_max_seqs(8);
        let mut accepted = Vec::new();
        for _ in 0..3 {
            accepted.push(
                tracker
                    .try_admit(2_000, Some(256))
                    .expect("fits warmup budget"),
            );
        }
        let err = tracker
            .try_admit(2_000, Some(256))
            .err()
            .expect("4th prompt must be rejected during conservative warmup");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        assert!(err.retry_after_secs() >= 1);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 6_000);
        assert_eq!(tracker.snapshot().rejected_ingress, 1);
        drop(accepted);
        let snap = tracker.snapshot();
        assert_eq!(snap.pending_prefill_tokens, 0);
        assert_eq!(snap.in_flight_jobs, 0);
    }

    #[test]
    fn ewma_prefill_and_slot_wait_shed_wave_two_under_16_stream_burst() {
        let tracker = SloTracker::new(enforce_config(Some(2_000.0), Some(50.0)));
        tracker.set_max_seqs(8);
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));
        tracker.record_decode_window(8, Duration::from_millis(20));

        let mut accepted = Vec::new();
        let mut rejected = Vec::new();
        for _ in 0..16 {
            match tracker.try_admit(2_000, Some(256)) {
                Ok(g) => accepted.push(g),
                Err(r) => rejected.push(r),
            }
        }
        assert_eq!(accepted.len(), 6, "expected 6 admitted in 2s TTFT budget");
        assert_eq!(rejected.len(), 10, "expected 10 shed under 16-stream burst");
        for g in &mut accepted {
            g.consume_prefill(2_000);
            g.mark_decoding();
        }
        let g7 = tracker.try_admit(2_000, Some(256)).expect("slot 7 fits");
        let g8 = tracker.try_admit(2_000, Some(256)).expect("slot 8 fits");
        let r9 = tracker
            .try_admit(2_000, Some(256))
            .err()
            .expect("9th job must be rejected on full 8-slot pool");
        assert_eq!(r9.kind, SloRejectKind::IngressTtft);
        assert!(r9.est_ms > 4_000.0, "est_ms={}", r9.est_ms);
        assert!(r9.retry_after_secs() >= 4);
        drop((g7, g8, accepted));
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
    }

    #[test]
    fn queue_head_deadline_expires_stale_job_before_gpu_admit() {
        let tracker = SloTracker::new(enforce_config(Some(500.0), None));
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));
        let arrived = Instant::now() - Duration::from_millis(300);
        let expired = tracker
            .check_queue_deadline(arrived, 2_000, None, true)
            .expect("must expire at queue head");
        assert_eq!(expired.kind, SloRejectKind::QueueDeadline);
        assert!(expired.est_ms > 500.0);
        assert_eq!(tracker.snapshot().rejected_deadline, 1);
        assert!(
            tracker
                .check_queue_deadline(Instant::now(), 500, None, true)
                .is_none()
        );
    }

    #[test]
    fn eviction_restart_restores_pending_prefill_accounting_exactly() {
        let tracker = SloTracker::new(enforce_config(Some(5_000.0), None));
        tracker.set_max_seqs(4);
        let mut g = tracker.try_admit(1_000, Some(64)).expect("admit");
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_000);
        g.consume_prefill(600);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 400);
        g.set_remaining_prefill(1_000);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_000);
        drop(g);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
    }

    #[test]
    fn tpot_slo_rejects_when_observed_decode_step_exceeds_budget() {
        let tracker = SloTracker::new(enforce_config(None, Some(20.0)));
        tracker.set_max_seqs(8);
        tracker.record_decode_window(4, Duration::from_millis(25));
        let g0 = tracker
            .try_admit(512, Some(64))
            .expect("idle engine admits first request");
        tracker.record_decode_window(2, Duration::from_millis(25));
        let err = tracker
            .try_admit(512, Some(64))
            .err()
            .expect("must reject when observed decode step exceeds tpot_slo_ms");
        assert_eq!(err.kind, SloRejectKind::IngressTpot);
        assert_eq!(tracker.snapshot().rejected_ingress, 1);
        drop(g0);
    }

    #[test]
    fn observe_vs_off_cpu_overhead_is_bounded_and_measurable() {
        const ITERS: usize = 20_000;
        let off = SloTracker::default();
        off.set_max_seqs(8);
        let t_off = Instant::now();
        for _ in 0..ITERS {
            let mut g = off.try_admit(2_000, Some(64)).expect("off");
            g.consume_prefill(512);
            g.mark_decoding();
            off.record_prefill_sample(512, Duration::from_millis(85));
            off.record_decode_window(4, Duration::from_millis(12));
            let _ = off.effective_prefill_chunk_cap(PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 1_500,
                earliest_cold: None,
            });
            drop(g);
        }
        let off_ns_per_op = t_off.elapsed().as_nanos() as f64 / ITERS as f64;

        let obs = SloTracker::new(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: Some(50.0),
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        });
        obs.set_max_seqs(8);
        let t_obs = Instant::now();
        for _ in 0..ITERS {
            let mut g = obs.try_admit(2_000, Some(64)).expect("obs");
            g.consume_prefill(512);
            g.mark_decoding();
            obs.record_prefill_sample(512, Duration::from_millis(85));
            obs.record_decode_window(4, Duration::from_millis(12));
            let _ = obs.effective_prefill_chunk_cap(PrefillTickContext {
                decode_rows: 4,
                base_chunk: 2_048,
                max_slot_remaining: 1_500,
                earliest_cold: None,
            });
            drop(g);
        }
        let obs_ns_per_op = t_obs.elapsed().as_nanos() as f64 / ITERS as f64;
        eprintln!(
            "SLO CPU overhead benchmark ({ITERS} full cycles): Off={off_ns_per_op:.1} ns/cycle, Observe+Adaptive={obs_ns_per_op:.1} ns/cycle"
        );
        assert_eq!(obs.snapshot().in_flight_jobs, 0);
        assert_eq!(obs.snapshot().pending_prefill_tokens, 0);
        // Even in unoptimized debug builds, observe+adaptive must stay well under 50 us/cycle.
        assert!(obs_ns_per_op < 50_000.0, "obs_ns_per_op={obs_ns_per_op}");
    }

    #[test]
    fn auto_mode_requires_explicit_slo_contract() {
        let missing = SloConfig {
            mode: SloMode::Auto,
            ..SloConfig::disabled()
        };
        assert!(missing.validate().is_err());

        let valid = SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: Some(50.0),
            adaptive_chunk: true,
            ..SloConfig::disabled()
        };
        assert!(valid.validate().is_ok());
    }

    #[test]
    fn auto_mode_absorbs_transient_jitter_engages_on_sustained_overload_and_disengages() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        });
        tracker.set_max_seqs(8);
        // 6,000 tok/s -> 2,000 tokens = 333.3 ms -> 6 prompts = 2,000 ms, 7th = 2,333 ms (1.17x mild!).
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));

        let t0 = Instant::now();
        let mut wave = Vec::new();
        for _ in 0..6 {
            wave.push(tracker.try_admit_at(2_000, Some(64), t0).expect("fits"));
        }
        assert_eq!(tracker.snapshot_at(t0).mode, 3);
        assert_eq!(tracker.snapshot_at(t0).enforcing_active, 0);
        assert_eq!(tracker.snapshot_at(t0).auto_transitions, 0);

        // Breach #1 (mild 1.17x < 1.50x severe): stays Observing, absorbs jitter without 503!
        let mild1 = tracker
            .try_admit_at(2_000, Some(64), t0 + Duration::from_millis(10))
            .expect("single mild breach must be absorbed in observing state");
        let s1 = tracker.snapshot_at(t0 + Duration::from_millis(10));
        assert_eq!(s1.enforcing_active, 0);
        assert_eq!(s1.rejected_ingress, 0);
        assert_eq!(s1.shadow_would_reject, 1);

        // Load clears -> healthy request resets breach_streak so another single mild breach
        // still does not falsely trigger enforcement.
        drop((wave, mild1));
        let mut wave2 = Vec::new();
        for _ in 0..6 {
            wave2.push(
                tracker
                    .try_admit_at(2_000, Some(64), t0 + Duration::from_millis(50))
                    .expect("healthy wave2"),
            );
        }
        let mild2 = tracker
            .try_admit_at(2_000, Some(64), t0 + Duration::from_millis(60))
            .expect("breach #1 after healthy reset must still observe");
        assert_eq!(
            tracker
                .snapshot_at(t0 + Duration::from_millis(60))
                .enforcing_active,
            0
        );

        // Breach #2 within 5s window -> transitions Observing -> Enforcing and sheds 503!
        let err = tracker
            .try_admit_at(2_000, Some(64), t0 + Duration::from_millis(70))
            .err()
            .expect("sustained breach #2 must engage auto enforcement and shed");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        let s_eng = tracker.snapshot_at(t0 + Duration::from_millis(70));
        assert_eq!(s_eng.enforcing_active, 1);
        assert_eq!(s_eng.auto_transitions, 1);
        assert_eq!(s_eng.rejected_ingress, 1);

        // Drain all jobs: during < 2s minimum dwell, enforcement stays engaged (no flapping).
        drop((wave2, mild2));
        assert_eq!(
            tracker
                .snapshot_at(t0 + Duration::from_millis(1_000))
                .enforcing_active,
            1
        );

        // After >= 2s dwell and >= 2s quiet recovery, cleanly disengages back to Observing!
        let s_rec = tracker.snapshot_at(t0 + Duration::from_millis(2_200));
        assert_eq!(s_rec.enforcing_active, 0);
        assert_eq!(s_rec.auto_transitions, 2);
        assert_eq!(s_rec.in_flight_jobs, 0);
        assert_eq!(s_rec.pending_prefill_tokens, 0);
    }

    #[test]
    fn auto_mode_engages_immediately_on_severe_overload_and_resets_on_mode_change() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(1_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        });
        tracker.set_max_seqs(8);
        tracker.record_prefill_sample(2_000, Duration::from_millis(333)); // ~6,000 tok/s

        let t0 = Instant::now();
        let g0 = tracker
            .try_admit_at(6_000, Some(64), t0)
            .expect("idle admits first");
        // Second 6K prompt predicts 2,000 ms = 2.0x budget (>= 1.5x severe) -> sheds immediately!
        let err = tracker
            .try_admit_at(6_000, Some(64), t0 + Duration::from_millis(5))
            .err()
            .expect("severe overload must engage auto enforcement immediately");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        assert_eq!(
            tracker
                .snapshot_at(t0 + Duration::from_millis(5))
                .enforcing_active,
            1
        );

        // Switching mode away from Auto resets auto enforcing state cleanly.
        drop(g0);
        tracker.configure(SloConfig {
            mode: SloMode::Observe,
            ttft_slo_ms: Some(1_000.0),
            ..SloConfig::disabled()
        });
        let snap = tracker.snapshot();
        assert_eq!(snap.mode, 1);
        assert_eq!(snap.enforcing_active, 0);
    }

    #[test]
    fn auto_mode_queue_head_does_not_self_trip_single_mild_request() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        });
        tracker.set_max_seqs(1);
        // 6,000 tok/s -> 1,000 tokens = 166.7 ms; 1 decoding slot with 64 tokens @ 25 ms = 1,600 ms.
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));
        tracker.record_decode_window(1, Duration::from_millis(25));

        let t0 = Instant::now();
        let mut active = tracker.try_admit_at(1_000, Some(64), t0).expect("active");
        tracker.bind_dequeued_reserve(&mut active, 1_000, Some(64));
        active.mark_decoding();

        // Single mild breaching request (est ~1,767 ms wait + 500 ms own = ~2,267 ms, 1.13x < 1.50x):
        // admitted at ingress in Observing (`ingress_breached = true`, `shadow_would_reject = 1`).
        let mut mild = tracker
            .try_admit_at(3_000, Some(64), t0)
            .expect("mild breach absorbed at ingress");
        assert_eq!(tracker.snapshot_at(t0).enforcing_active, 0);
        assert_eq!(tracker.snapshot_at(t0).shadow_would_reject, 1);

        // Worker dequeues that same mild job at t0 + 1,700 ms (projected ~2,200 ms, 1.10x < 1.50x):
        // must NOT self-trip `breach_streak >= 2` or double-count `shadow_would_reject`!
        let t_deq = t0 + Duration::from_millis(1_700);
        tracker.bind_dequeued_reserve(&mut mild, 3_000, Some(64));
        let q = tracker.check_queue_deadline_at(t0, 3_000, mild.job_id(), true, t_deq);
        assert!(
            q.is_none(),
            "single mild job must not self-trip at queue head: {q:?}"
        );
        assert_eq!(tracker.snapshot_at(t_deq).enforcing_active, 0);
        assert_eq!(tracker.snapshot_at(t_deq).shadow_would_reject, 1);

        // If realized queue wait becomes severe (>= 1.50x = 3,000 ms), queue head DOES engage & shed!
        let t_severe = t0 + Duration::from_millis(2_600);
        let q_sev = tracker
            .check_queue_deadline_at(t0, 3_000, mild.job_id(), true, t_severe)
            .expect("severe queue starvation must engage auto and expire");
        assert_eq!(q_sev.kind, SloRejectKind::QueueDeadline);
        assert_eq!(tracker.snapshot_at(t_severe).enforcing_active, 1);
        drop((active, mild));
    }

    #[test]
    fn auto_mode_live_reconcile_and_tpot_only_contract_behave_cleanly() {
        let auto_tpot = SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: None,
            tpot_slo_ms: Some(20.0),
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(auto_tpot);
        tracker.set_max_seqs(4);
        // Observed 24 ms decode step at concurrency 2 (1.20x mild overshoot over 20 ms budget).
        tracker.record_decode_window(2, Duration::from_millis(24));

        let t0 = Instant::now();
        let mut g0 = tracker
            .try_admit_at(256, Some(64), t0)
            .expect("idle admits");
        tracker.bind_dequeued_reserve(&mut g0, 256, Some(64));
        g0.mark_decoding();

        // Mild TPOT breach #1 -> Observing absorbs.
        let g1 = tracker
            .try_admit_at(256, Some(64), t0 + Duration::from_millis(10))
            .expect("mild tpot #1 absorbed");
        assert_eq!(
            tracker
                .snapshot_at(t0 + Duration::from_millis(10))
                .enforcing_active,
            0
        );

        // Mild TPOT breach #2 -> engages Enforcing!
        let err = tracker
            .try_admit_at(256, Some(64), t0 + Duration::from_millis(20))
            .err()
            .expect("sustained tpot breach #2 must engage auto");
        assert_eq!(err.kind, SloRejectKind::IngressTpot);
        assert_eq!(
            tracker
                .snapshot_at(t0 + Duration::from_millis(20))
                .enforcing_active,
            1
        );

        // Live reconcile Auto -> Observe while g0 is active and g1 is queued:
        // resets `enforcing_active` to 0 and preserves both active + queued entries with 0 leaks!
        let fresh = tracker.reconcile_live_jobs(
            SloConfig {
                mode: SloMode::Observe,
                tpot_slo_ms: Some(20.0),
                ..SloConfig::disabled()
            },
            &[LiveJobSnapshot::from_job_state(0, Some(64), true)],
        );
        drop(g0);
        let snap = tracker.snapshot();
        assert_eq!(snap.mode, 1);
        assert_eq!(snap.enforcing_active, 0);
        assert_eq!(snap.in_flight_jobs, 2);
        assert_eq!(snap.pending_prefill_tokens, 256);
        drop((fresh, g1));
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
    }

    #[test]
    fn prefix_aware_ingress_admits_warm_burst_and_preserves_cold_protection() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(8);
        tracker.record_prefill_sample(2_000, Duration::from_millis(400)); // 5,000 tok/s
        tracker.record_decode_window(4, Duration::from_millis(19));
        tracker.record_prefix_restore_sample(3_200, Duration::from_millis(18));

        let root_key: Arc<[u32]> = Arc::from((0u32..3_200).collect::<Vec<_>>());
        tracker.sync_prefix_catalog(
            vec![PrefixCatalogEntry {
                key: Arc::clone(&root_key),
                pinned: true,
                restore_ms_hint: None,
                restore_bytes: 0,
            }],
            6,
        );

        let mut warm_prompt = root_key.to_vec();
        warm_prompt.extend(10_000u32..10_500); // 3,700 total, 500 fresh suffix
        let cold_prompt: Vec<u32> = (90_000u32..93_700).collect(); // 3,700 cold

        let t0 = Instant::now();
        let mut guards = Vec::new();
        for _ in 0..8 {
            let g = tracker
                .try_admit_for_prompt_at(Some(&warm_prompt), warm_prompt.len(), Some(96), t0)
                .expect("warm prefix burst within 8 slots must admit without false 503");
            guards.push(g);
        }
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 8 * 500);
        drop(guards);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 0);

        let mut cold_guards = Vec::new();
        let mut rejected = 0usize;
        for _ in 0..8 {
            match tracker.try_admit_for_prompt_at(
                Some(&cold_prompt),
                cold_prompt.len(),
                Some(96),
                t0,
            ) {
                Ok(g) => cold_guards.push(g),
                Err(err) => {
                    assert_eq!(err.kind, SloRejectKind::IngressTtft);
                    rejected += 1;
                }
            }
        }
        assert!(
            rejected > 0,
            "cold 3.7K burst past 5s budget must still be shed"
        );
        drop(cold_guards);
    }

    #[test]
    fn prefix_aware_accounts_for_tier_restore_latency_hint() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(1_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(4);
        tracker.record_prefill_sample(2_000, Duration::from_millis(200)); // 10,000 tok/s

        let key: Arc<[u32]> = Arc::from((1u32..=2_000).collect::<Vec<_>>());
        tracker.sync_prefix_catalog(
            vec![PrefixCatalogEntry {
                key: Arc::clone(&key),
                pinned: true,
                restore_ms_hint: Some(950.0),
                restore_bytes: 0,
            }],
            4,
        );
        let mut prompt = key.to_vec();
        prompt.extend(50_000u32..50_500); // 500 fresh tokens (~50 ms)

        let t0 = Instant::now();
        let g0 = tracker
            .try_admit_for_prompt_at(Some(&prompt), prompt.len(), Some(64), t0)
            .expect("idle admits");
        let err = tracker
            .try_admit_for_prompt_at(Some(&prompt), prompt.len(), Some(64), t0)
            .err()
            .expect("slow tier restore hint must count toward TTFT budget");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        assert!(
            err.est_ms > 1_900.0,
            "expected >=1900ms, got {}",
            err.est_ms
        );
        drop(g0);
    }

    #[test]
    fn prefix_eviction_contention_reconciliation_and_cancellation_stay_sound() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(1_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(4);
        tracker.record_prefill_sample(2_000, Duration::from_millis(400)); // 5,000 tok/s

        let root_key: Arc<[u32]> = Arc::from((10u32..1_010).collect::<Vec<_>>());
        let lru_key: Arc<[u32]> = Arc::from((10u32..2_010).collect::<Vec<_>>());
        tracker.sync_prefix_catalog(
            vec![
                PrefixCatalogEntry {
                    key: Arc::clone(&root_key),
                    pinned: true,
                    restore_ms_hint: Some(15.0),
                    restore_bytes: 0,
                },
                PrefixCatalogEntry {
                    key: Arc::clone(&lru_key),
                    pinned: false,
                    restore_ms_hint: Some(20.0),
                    restore_bytes: 0,
                },
            ],
            2,
        );
        let mut prompt = lru_key.to_vec();
        prompt.extend(70_000u32..70_500); // 2,500 tokens

        // Immediate slot open (`allow_lru = true`): longer LRU entry is eligible.
        let h_low = tracker.prefix_hint_for(&prompt, true);
        assert_eq!(h_low.reused_tokens, 2_000);
        assert!(!h_low.pinned);

        // Queue contention (`allow_lru = false`): unpinned LRU entry is conservatively
        // skipped; falls back cleanly to pinned Root entry (1,000 tokens).
        let h_high = tracker.prefix_hint_for(&prompt, false);
        assert_eq!(h_high.reused_tokens, 1_000);
        assert!(h_high.pinned);

        let t0 = Instant::now();
        let mut g = tracker
            .try_admit_for_prompt_at(Some(&prompt), prompt.len(), Some(64), t0)
            .expect("warm admit");
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 500);

        // Evict catalog completely (e.g., memory pressure / host refusal).
        tracker.sync_prefix_catalog(Vec::new(), 2);
        assert_eq!(tracker.prefix_hint_for(&prompt, true).reused_tokens, 0);

        // Queue-head check after 600ms elapsed now sees full cold 2,500 tok (+500ms = 1,100ms > 1,000ms).
        let q = tracker.check_queue_deadline_for_prompt_at(
            t0,
            Some(&prompt),
            prompt.len(),
            g.job_id(),
            true,
            t0 + Duration::from_millis(600),
        );
        assert!(
            matches!(&q, Some(r) if r.kind == SloRejectKind::QueueDeadline),
            "evicted prefix must revert queue-head check to cold cost: {q:?}"
        );

        // Partial-prefix match reconciliation: predicted 2,000, restored 1,000 ->
        // remaining prefill becomes exact 1,500 and predicted_hit -> actual_miss increments once.
        g.reconcile_after_restore(prompt.len(), 1_000);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 1_500);
        assert_eq!(
            tracker
                .prefix_calibration_report()
                .predicted_hit_actual_miss,
            1
        );

        // Repeated reconciliation (e.g. eviction restart after full miss) maintains exact
        // invariant remaining_prefill = prompt_len - actual_reused with no double-counting.
        g.reconcile_after_restore(prompt.len(), 0);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 2_500);
        g.reconcile_after_restore(prompt.len(), 0);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 2_500);
        assert_eq!(
            tracker
                .prefix_calibration_report()
                .predicted_hit_actual_miss,
            1
        );

        // Cancellation / restore failure (Drop) clears everything back to 0 cleanly.
        drop(g);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot_at(t0).in_flight_jobs, 0);
    }

    #[test]
    fn prefix_calibration_separates_pinned_lru_and_cold_and_enforces_conservative_lru_gate() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(2);
        tracker.record_prefill_sample(2_000, Duration::from_millis(200)); // 10,000 tok/s
        tracker.record_decode_window(2, Duration::from_millis(20));

        let root_key: Arc<[u32]> = Arc::from((1u32..=1_000).collect::<Vec<_>>());
        let lru_key: Arc<[u32]> = Arc::from((1u32..=2_000).collect::<Vec<_>>());
        tracker.sync_prefix_catalog(
            vec![
                PrefixCatalogEntry {
                    key: Arc::clone(&root_key),
                    pinned: true,
                    restore_ms_hint: Some(15.0),
                    restore_bytes: 0,
                },
                PrefixCatalogEntry {
                    key: Arc::clone(&lru_key),
                    pinned: false,
                    restore_ms_hint: Some(25.0),
                    restore_bytes: 0,
                },
            ],
            4,
        );

        let mut lru_prompt = lru_key.to_vec();
        lru_prompt.extend(50_000u32..50_500); // 2,500 tokens
        let cold_prompt: Vec<u32> = (90_000u32..90_500).collect(); // 500 tokens

        let t0 = Instant::now();
        // Slot 0 open (entries=0 < max_seqs=2): matches unpinned LRU (2,000 reused -> 500 fresh).
        let mut g_lru = tracker
            .try_admit_for_prompt_at(Some(&lru_prompt), lru_prompt.len(), Some(32), t0)
            .expect("slot 0 lru admit");
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 500);

        // Slot 1 open (entries=1 < max_seqs=2): cold prompt (no prefix match -> 500 fresh).
        let mut g_cold = tracker
            .try_admit_for_prompt_at(Some(&cold_prompt), cold_prompt.len(), Some(32), t0)
            .expect("slot 1 cold admit");
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 1_000);

        // Queue slot (entries=2 >= max_seqs=2): conservative LRU gate falls back to pinned Root
        // (1,000 reused -> 1,500 fresh) instead of gambling on unpinned LRU survival.
        let mut g_pinned = tracker
            .try_admit_for_prompt_at(Some(&lru_prompt), lru_prompt.len(), Some(32), t0)
            .expect("queued pinned fallback admit");
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 2_500);

        // Mark decoding once each (plus a duplicate call to verify idempotent calibration).
        g_lru.reconcile_after_restore(lru_prompt.len(), 2_000);
        g_lru.mark_decoding_at(t0 + Duration::from_millis(80));
        g_lru.mark_decoding_at(t0 + Duration::from_millis(900));

        g_cold.reconcile_after_restore(cold_prompt.len(), 0);
        g_cold.mark_decoding_at(t0 + Duration::from_millis(120));

        g_pinned.reconcile_after_restore(lru_prompt.len(), 1_000);
        g_pinned.mark_decoding_at(t0 + Duration::from_millis(260));

        let rep = tracker.prefix_calibration_report();
        assert_eq!(rep.predicted_hit_actual_miss, 0);
        assert_eq!(rep.lru_hit.count, 1);
        assert_eq!(rep.cold_miss.count, 1);
        assert_eq!(rep.pinned_hit.count, 1);
        assert!((rep.lru_hit.mean_actual_ms() - 80.0).abs() < 1e-6);
        assert!((rep.cold_miss.mean_actual_ms() - 120.0).abs() < 1e-6);
        assert!((rep.pinned_hit.mean_actual_ms() - 260.0).abs() < 1e-6);
        assert!(rep.lru_hit.mean_predicted_ms() > 0.0);
        assert!(rep.pinned_hit.mean_predicted_ms() > rep.lru_hit.mean_predicted_ms());

        let line = tracker
            .prefix_calibration_line()
            .expect("calibration summary line present");
        assert!(line.contains("predicted_hit_actual_miss=0"));
        assert!(line.contains("pinned_hit=(n=1"));
        assert!(line.contains("lru_hit=(n=1"));
        assert!(line.contains("cold_miss=(n=1"));

        drop(g_lru);
        drop(g_cold);
        drop(g_pinned);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot_at(t0).in_flight_jobs, 0);
    }

    #[test]
    fn slot_wait_accounts_for_shared_gpu_active_prefill_contention() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: Some(512),
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(2);
        tracker.record_prefill_sample(2_000, Duration::from_millis(400)); // 5,000 tok/s
        tracker.record_decode_window(2, Duration::from_millis(20)); // 20 ms/step

        let t0 = Instant::now();
        // Slot 0 finishes its short prefill and begins decoding 96 tokens (~1,920 ms decode).
        let mut s0 = tracker
            .try_admit_at(256, Some(96), t0)
            .expect("slot 0 admits");
        s0.mark_decoding_at(t0);
        // Slot 1 still holds 12,000 tokens of pending prefill (~2,400 ms across 24 chunks).
        // Slot 0 cannot finish decoding until Slot 1's interleaved prefill completes on the
        // same GPU worker, so predicted queue wait must be ~4,320 ms (not 1,920 ms).
        let s1 = tracker
            .try_admit_at(12_000, Some(96), t0)
            .expect("slot 1 admits");
        let wait_ms = tracker.snapshot_at(t0).predicted_queue_wait_ms;
        assert!(
            wait_ms >= 4_100,
            "slot wait must reflect shared-GPU active prefill contention (~4320ms), got {wait_ms}ms"
        );
        // A 3rd arrival with 4,000 fresh tokens (~800ms) sees 4,320 + 800 > 5,000 ms -> shed at ingress.
        let err = tracker
            .try_admit_at(4_000, Some(96), t0)
            .err()
            .expect("overflow past 5s budget under active prefill contention must shed at ingress");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        drop((s0, s1));
        assert_eq!(tracker.snapshot_at(t0).in_flight_jobs, 0);
    }

    #[test]
    fn mixed_tick_recovers_async_prefill_rate_without_poisoning_decode_tpot() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(8);
        // Pure decode baseline at rows=1: 12 ms/step.
        tracker.record_decode_window(1, Duration::from_millis(12));

        let t0 = Instant::now();
        let mut s0 = tracker
            .try_admit_at(256, Some(96), t0)
            .expect("slot 0 admits");
        s0.mark_decoding_at(t0);

        // Simulate async CUDA prefill (1024 tokens enqueued in 15ms host time, GPU finishes
        // 190ms later inside decode_window -> decode_elapsed = 211ms including ~21ms decode).
        for _ in 0..4 {
            tracker.record_mixed_tick(
                1_024,
                Duration::from_millis(15),
                3,
                Duration::from_millis(211),
            );
        }
        let snap = tracker.snapshot_at(t0);
        // Prefill rate must reflect true ~5,000 tok/s (not 68,000 tok/s host enqueue).
        assert!(
            (4_000..=6_500).contains(&snap.est_prefill_tok_per_s),
            "expected ~5000 tok/s from mixed tick, got {}",
            snap.est_prefill_tok_per_s
        );
        // Decode TPOT estimate must remain unpoisoned (well under 60ms budget).
        let mut extra = Vec::new();
        for _ in 0..5 {
            extra.push(
                tracker
                    .try_admit_at(256, Some(96), t0)
                    .expect("unpoisoned TPOT must admit up to 6 slots cleanly"),
            );
        }
        drop(extra);
        drop(s0);
    }

    #[test]
    fn mixed_tick_guards_uncalibrated_negative_implausible_and_cancelled_prefill() {
        let cfg = SloConfig {
            mode: SloMode::Enforce,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        let tracker = SloTracker::new(cfg);
        tracker.set_max_seqs(4);
        let t0 = Instant::now();

        // 1. No pure-decode baseline yet -> mixed tick must preserve conservative warmup rate.
        tracker.record_mixed_tick(
            1_024,
            Duration::from_millis(10),
            2,
            Duration::from_millis(50),
        );
        assert_eq!(
            tracker.snapshot_at(t0).est_prefill_tok_per_s,
            WARMUP_PREFILL_TOK_PER_S as u64
        );

        // Establish pure-decode baseline (20 ms at rows=2).
        tracker.record_decode_window(2, Duration::from_millis(20));

        // 2. Negative / sub-1ms inferred prefill duration (total_ms <= est_dec_ms) must be ignored.
        tracker.record_mixed_tick(
            1_024,
            Duration::from_millis(5),
            2,
            Duration::from_millis(15),
        );
        assert_eq!(
            tracker.snapshot_at(t0).est_prefill_tok_per_s,
            WARMUP_PREFILL_TOK_PER_S as u64
        );

        // 3. Implausibly fast inferred rate (e.g. 500K tok/s) is clamped to MAX_MIXED_PREFILL_TOK_PER_S.
        tracker.record_mixed_tick(
            2_000,
            Duration::from_millis(2),
            2,
            Duration::from_millis(20),
        );
        assert!(
            tracker.snapshot_at(t0).est_prefill_tok_per_s <= MAX_MIXED_PREFILL_TOK_PER_S as u64
        );

        // 4. Cancellation after partial async prefill leaves zero leaked reservations.
        let mut g = tracker
            .try_admit_at(2_000, Some(64), t0)
            .expect("admit partial prefill");
        g.consume_prefill(512);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 1_488);
        drop(g);
        assert_eq!(tracker.snapshot_at(t0).pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot_at(t0).in_flight_jobs, 0);
    }

    #[test]
    fn heavy_concurrency_adaptive_chunk_subtracts_decode_step_and_tightens_immediately() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        });
        tracker.set_max_seqs(8);
        // 8-stream decode with ~5,000 tok/s prefill -> floor(0.120 * 5000 / 64) * 64 = 576 tokens.
        tracker.record_prefill_sample(2_000, Duration::from_millis(400));
        tracker.record_decode_window(8, Duration::from_millis(36));

        let t0 = Instant::now();
        let cap_c8 = tracker
            .effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 8,
                    base_chunk: 2_048,
                    max_slot_remaining: 4_096,
                    earliest_cold: Some((t0, 4_096)),
                },
                t0,
            )
            .expect("c=8 must engage adaptive chunk");
        assert_eq!(cap_c8, 576);

        // Long-context prefill suddenly slows throughput (~2,200 tok/s) causing a mixed-tick ITL
        // overshoot -> chunk MUST tighten immediately (even 10 ms later, without waiting 250 ms!).
        tracker.record_mixed_tick(
            576,
            Duration::from_millis(260),
            8,
            Duration::from_millis(36),
        );
        tracker.record_mixed_tick(
            576,
            Duration::from_millis(260),
            8,
            Duration::from_millis(36),
        );
        let tightened = tracker
            .effective_prefill_chunk_cap_at(
                PrefillTickContext {
                    decode_rows: 8,
                    base_chunk: 2_048,
                    max_slot_remaining: 4_096,
                    earliest_cold: Some((t0, 4_096)),
                },
                t0 + Duration::from_millis(10),
            )
            .expect("tightened chunk");
        assert!(
            tightened < cap_c8 && tightened >= MIN_ADAPTIVE_CHUNK_TOKENS,
            "expected immediate tightening < {cap_c8}, got {tightened}"
        );
    }

    #[test]
    fn byte_proportional_prefix_restore_calibrates_solo_and_concurrent_h2d_pacing() {
        let tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(120.0),
        });
        tracker.set_max_seqs(8);
        tracker.record_decode_window(4, Duration::from_millis(16));

        let key_33k: Arc<[u32]> = Arc::from((0u32..3_000).collect::<Vec<_>>());
        let bytes_400m: u64 = 400 * 1024 * 1024;
        tracker.sync_prefix_catalog(
            vec![PrefixCatalogEntry {
                key: Arc::clone(&key_33k),
                pinned: false,
                restore_ms_hint: Some(300.0),
                restore_bytes: bytes_400m,
            }],
            4,
        );
        let mut prompt = key_33k.to_vec();
        prompt.extend([99_001, 99_002]);

        // Solo restore hint: 300 ms NVMe + 8 ms base + ~83.9 ms H2D (5.0 GB/s) + ~139.8 ms Tip D2H (3.0 GB/s).
        let solo_hint = tracker.prefix_hint_for(&prompt, true);
        assert!(
            (solo_hint.restore_ms - 531.7).abs() < 5.0,
            "unexpected solo hint: {}",
            solo_hint.restore_ms
        );

        // Calibrate H2D throughput from a solo H2D sample (~8 GiB/s -> 400 MiB in 58 ms incl. 8 ms base).
        tracker.record_prefix_restore_sample_bytes(
            3_000,
            bytes_400m,
            Duration::from_millis(58),
            false,
        );
        let cal_solo = tracker.prefix_hint_for(&prompt, true);
        assert!(
            cal_solo.restore_ms < solo_hint.restore_ms && cal_solo.restore_ms > 470.0,
            "calibrated solo restore must drop cleanly toward ~500 ms, got {}",
            cal_solo.restore_ms
        );

        // With 4 active decoding streams, concurrent H2D pacing (16 MiB/tick * 16 ms * 0.75 = 300 ms)
        // must raise the concurrent restore estimate well above solo burst H2D.
        let t0 = Instant::now();
        let mut active = Vec::new();
        for _ in 0..4 {
            let mut g = tracker.try_admit_at(100, Some(64), t0).expect("bg");
            g.mark_decoding();
            active.push(g);
        }
        let conc_hint = tracker.prefix_hint_for(&prompt, true);
        assert!(
            conc_hint.restore_ms > cal_solo.restore_ms + 150.0,
            "concurrent hint {} must reflect paced H2D over solo {}",
            conc_hint.restore_ms,
            cal_solo.restore_ms
        );
        drop(active);

        // Physical byte-bound fast-RAM burst check: small RAM root (<= 160 MiB & <= 35 ms H2D)
        // bursts promptly, while large RAM (> 160 MiB) and any disk entry stay decode-paced.
        let small_key: Arc<[u32]> = Arc::from((10_000u32..11_000).collect::<Vec<_>>());
        let large_key: Arc<[u32]> = Arc::from((20_000u32..21_000).collect::<Vec<_>>());
        tracker.sync_prefix_catalog(
            vec![
                PrefixCatalogEntry {
                    key: Arc::clone(&small_key),
                    pinned: true,
                    restore_ms_hint: None,
                    restore_bytes: 120 * 1024 * 1024,
                },
                PrefixCatalogEntry {
                    key: Arc::clone(&large_key),
                    pinned: true,
                    restore_ms_hint: None,
                    restore_bytes: 256 * 1024 * 1024,
                },
            ],
            4,
        );
        let mut small_prompt = small_key.to_vec();
        small_prompt.push(1);
        let mut large_prompt = large_key.to_vec();
        large_prompt.push(1);
        assert!(tracker.allows_fast_ram_burst(&small_prompt, small_key.len(), false));
        assert!(!tracker.allows_fast_ram_burst(&small_prompt, small_key.len(), true));
        assert!(!tracker.allows_fast_ram_burst(&large_prompt, large_key.len(), false));

        // Under a tight ITL target where remaining decode headroom < predicted copy time,
        // even a <= 160 MiB RAM root stays decode-paced.
        let tight_tracker = SloTracker::new(SloConfig {
            mode: SloMode::Auto,
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: Some(60.0),
            prefill_chunk_cap: None,
            adaptive_chunk: true,
            itl_target_ms: Some(30.0),
        });
        tight_tracker.set_max_seqs(8);
        tight_tracker.record_decode_window(4, Duration::from_millis(18));
        tight_tracker.sync_prefix_catalog(
            vec![PrefixCatalogEntry {
                key: Arc::clone(&small_key),
                pinned: true,
                restore_ms_hint: None,
                restore_bytes: 120 * 1024 * 1024,
            }],
            4,
        );
        let mut g = tight_tracker
            .try_admit_at(100, Some(64), Instant::now())
            .expect("active");
        g.mark_decoding();
        assert!(!tight_tracker.allows_fast_ram_burst(&small_prompt, small_key.len(), false));
        drop(g);
    }
}
