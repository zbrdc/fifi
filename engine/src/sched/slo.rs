//! Opt-in SLO-aware admission control, queue-head deadline expiration, and
//! prefill chunk bounding for multi-request serving.
//!
//! Disabled by default (`SloConfig::disabled()`): when neither `ttft_slo_ms` nor
//! `tpot_slo_ms` is configured, ingress admission is a zero-cost pass-through and
//! existing queueing/scheduling behavior is preserved verbatim.
//!
//! When enabled:
//! - Ingress admission predicts TTFT from exact pending-prefill backlog, EWMA
//!   prefill throughput (conservative during warmup), and estimated slot-free wait
//!   when `in_flight >= max_seqs`, without touching or synchronizing the GPU.
//! - Every accepted job carries an RAII [`PrefillReserve`] guard so cancellations,
//!   errors, slow-client drops, and panics always release reserved prefill tokens
//!   and in-flight counts cleanly.
//! - Before `admit()` allocates or prefills a dequeued job, the worker checks
//!   `arrived_at.elapsed() + est_own_prefill_ms > ttft_slo_ms` and expires already-
//!   doomed requests before they consume GPU compute.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Conservative prefill throughput estimate (tokens/s) used during predictor warmup
/// before real prefill pieces have been timed. Intentionally below typical 3090
/// throughput (~5-6K tok/s) so cold bursts do not wildly over-admit.
const WARMUP_PREFILL_TOK_PER_S: f64 = 3_500.0;

/// Conservative decode step latency estimate (ms/step) used during predictor warmup
/// at full concurrency before real decode windows have been timed.
const WARMUP_DECODE_STEP_MS: f64 = 25.0;

/// Conservative remaining output-token assumption when a request has no explicit
/// `max_tokens` cap.
const DEFAULT_EST_OUTPUT_TOKENS: usize = 128;

/// Upper cap on assumed remaining output tokens per active request so a single
/// huge `max_tokens` (e.g. 32K) does not poison `Retry-After` into minutes.
const MAX_EST_OUTPUT_TOKENS: usize = 512;

/// Positive floor on remaining output tokens for an active long/capped generation
/// so `est_slot_wait_ms` never collapses to zero while all slots remain occupied.
const MIN_CAPPED_REMAINING_DECODE: usize = 16;

/// Minimum prefill piece length used to update the throughput EWMA so tiny tail
/// or 1-token pieces do not distort the bulk prefill rate.
const MIN_EWMA_PREFILL_TOKENS: usize = 32;

/// EWMA smoothing factor for observed prefill throughput.
const PREFILL_EWMA_ALPHA: f64 = 0.30;

/// EWMA smoothing factor for observed decode window latency.
const DECODE_EWMA_ALPHA: f64 = 0.25;

/// Floor and ceiling on `retry_after_ms` returned on SLO overload.
const MIN_RETRY_AFTER_MS: u64 = 250;
const MAX_RETRY_AFTER_MS: u64 = 30_000;

/// Opt-in per-engine SLO admission and prefill-chunking configuration.
///
/// All fields default to `None` (disabled).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SloConfig {
    /// Target time-to-first-token deadline from request arrival (ms).
    pub ttft_slo_ms: Option<f64>,
    /// Target time-per-output-token deadline during active decode (ms).
    pub tpot_slo_ms: Option<f64>,
    /// Optional cap on prefill chunk width (tokens per tick while decodes are active)
    /// to bound inter-token latency spikes during concurrent prefill.
    pub prefill_chunk_cap: Option<usize>,
}

impl SloConfig {
    /// Explicit disabled configuration (default).
    pub const fn disabled() -> Self {
        Self {
            ttft_slo_ms: None,
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
        }
    }

    /// True when either TTFT or TPOT admission control is active.
    pub fn admission_enabled(&self) -> bool {
        self.ttft_slo_ms.is_some() || self.tpot_slo_ms.is_some()
    }

    /// Validates that any configured SLO thresholds are positive and finite.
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

/// Point-in-time snapshot of SLO admission counters and predictor gauges for `/metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SloSnapshot {
    pub rejected_ingress: u64,
    pub rejected_deadline: u64,
    pub pending_prefill_tokens: u64,
    pub in_flight_jobs: u64,
    pub est_prefill_tok_per_s: u64,
    /// Estimated decode step latency in tenths of a millisecond (e.g. `198` = `19.8 ms`).
    pub est_decode_step_ms_x10: u64,
}

#[derive(Clone, Debug)]
struct TrackedJob {
    id: u64,
    remaining_prefill: usize,
    remaining_decode: usize,
    /// Minimum remaining decode floor while this job is still live (`1` for short
    /// bounded requests, `MIN_CAPPED_REMAINING_DECODE` for open-ended or capped jobs).
    min_remaining_decode: usize,
    decoding: bool,
}

struct SloState {
    config: SloConfig,
    max_seqs: usize,
    next_id: u64,
    pending_prefill_tokens: usize,
    entries: Vec<TrackedJob>,
    ewma_prefill_tok_per_s: Option<f64>,
    ewma_decode_step_ms: Option<f64>,
    ewma_decode_rows: f64,
    rejected_ingress: u64,
    rejected_deadline: u64,
}

impl SloState {
    fn new(config: SloConfig) -> Self {
        Self {
            config,
            max_seqs: 1,
            next_id: 1,
            pending_prefill_tokens: 0,
            entries: Vec::new(),
            ewma_prefill_tok_per_s: None,
            ewma_decode_step_ms: None,
            ewma_decode_rows: 1.0,
            rejected_ingress: 0,
            rejected_deadline: 0,
        }
    }

    fn est_prefill_tok_per_s(&self) -> f64 {
        self.ewma_prefill_tok_per_s
            .unwrap_or(WARMUP_PREFILL_TOK_PER_S)
            .max(100.0)
    }

    fn est_decode_step_ms(&self, active_rows: usize) -> f64 {
        let rows = active_rows.max(1) as f64;
        match self.ewma_decode_step_ms {
            Some(ms) => {
                // Observed batched step latency scales gently (sub-linearly) with active rows
                // around the observed window width.
                let ref_rows = self.ewma_decode_rows.max(1.0);
                let scale = 0.55 + 0.45 * (rows / ref_rows);
                (ms * scale).max(1.0)
            }
            None => {
                let cap = self.max_seqs.max(1) as f64;
                let frac = (rows / cap).clamp(0.25, 1.0);
                (WARMUP_DECODE_STEP_MS * (0.4 + 0.6 * frac)).max(5.0)
            }
        }
    }

    /// Estimates how long a new request must wait for an execution slot when
    /// `entries.len() >= max_seqs`, accounting for shared serial prefill across
    /// wave-1 prefilling slots plus per-slot remaining decode work.
    fn est_slot_wait_ms(&self, prefill_rate: f64, exclude_id: Option<u64>) -> f64 {
        let cap = self.max_seqs.max(1);
        let live: Vec<&TrackedJob> = self
            .entries
            .iter()
            .filter(|e| exclude_id != Some(e.id))
            .collect();
        let in_flight = live.len();
        if in_flight < cap {
            return 0.0;
        }
        let step_ms = self.est_decode_step_ms(cap);
        let mut cum_prefill: usize = 0;
        let mut finish_times: Vec<f64> = live
            .iter()
            .take(cap)
            .map(|e| {
                cum_prefill = cum_prefill.saturating_add(e.remaining_prefill);
                let pf_ms = if e.remaining_prefill > 0 {
                    (cum_prefill as f64 / prefill_rate) * 1_000.0
                } else {
                    0.0
                };
                let dec_ms = (e.remaining_decode.max(e.min_remaining_decode) as f64) * step_ms;
                pf_ms + dec_ms
            })
            .collect();
        finish_times.sort_by(|a, b| a.total_cmp(b));
        let overflow_rank = in_flight - cap;
        let wave = overflow_rank / cap;
        let slot_idx = overflow_rank % finish_times.len().max(1);
        let first_wave_wait = finish_times.get(slot_idx).copied().unwrap_or(0.0);
        let extra_waves = if wave == 0 {
            0.0
        } else {
            let typical_wave = finish_times.last().copied().unwrap_or(first_wave_wait);
            (wave as f64) * typical_wave
        };
        first_wave_wait + extra_waves
    }

    fn est_decode_interference_ms(&self, prefill_tokens: usize, active_decoding: usize) -> f64 {
        if active_decoding == 0 || prefill_tokens == 0 {
            return 0.0;
        }
        let chunk = self.config.prefill_chunk_cap.unwrap_or(2_048).max(1);
        let chunks = prefill_tokens.div_ceil(chunk);
        let step_ms = self.est_decode_step_ms(active_decoding);
        (chunks.saturating_sub(1) as f64) * step_ms
    }
}

/// Shared, thread-safe SLO admission tracker owned by an engine's `Shared` state.
///
/// Uses atomic fast-paths when SLO admission/chunking are disabled (zero mutex
/// traffic on default-off paths) and short-lived O(N) (`N <= max_seqs + QUEUE_CAPACITY`)
/// CPU-only arithmetic when enabled, never touching or synchronizing the GPU.
pub(crate) struct SloTracker {
    admission_enabled: AtomicBool,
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
            admission_enabled: AtomicBool::new(config.admission_enabled()),
            prefill_chunk_cap: AtomicUsize::new(config.prefill_chunk_cap.unwrap_or(0)),
            inner: Arc::new(Mutex::new(SloState::new(config))),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SloState> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Configures SLO parameters before the engine begins serving requests.
    pub(crate) fn configure(&self, config: SloConfig) {
        self.lock().config = config;
        self.admission_enabled
            .store(config.admission_enabled(), Ordering::Release);
        self.prefill_chunk_cap
            .store(config.prefill_chunk_cap.unwrap_or(0), Ordering::Release);
    }

    /// Records the live session concurrency cap (`max_seqs`) once the worker starts.
    pub(crate) fn set_max_seqs(&self, max_seqs: usize) {
        self.lock().max_seqs = max_seqs.max(1);
    }

    /// Optional prefill chunk cap while decode streams are active (lock-free read).
    pub(crate) fn prefill_chunk_cap(&self) -> Option<usize> {
        let cap = self.prefill_chunk_cap.load(Ordering::Acquire);
        (cap > 0).then_some(cap)
    }

    /// Evaluates ingress admission for a newly arriving request and, if accepted,
    /// returns an RAII [`PrefillReserve`] that tracks its pending prefill tokens and
    /// releases all reservations on completion or cancellation.
    ///
    /// When SLO admission is disabled, returns an inert reservation without taking
    /// any lock.
    pub(crate) fn try_admit(
        &self,
        prompt_tokens: usize,
        max_output_tokens: Option<u32>,
    ) -> Result<PrefillReserve, SloReject> {
        if !self.admission_enabled.load(Ordering::Acquire) {
            return Ok(PrefillReserve::disabled());
        }
        let mut state = self.lock();
        if !state.config.admission_enabled() {
            return Ok(PrefillReserve::disabled());
        }
        let prefill_rate = state.est_prefill_tok_per_s();
        let own_prefill_ms = (prompt_tokens as f64 / prefill_rate) * 1_000.0;
        let total_prefill = state.pending_prefill_tokens.saturating_add(prompt_tokens);
        let backlog_prefill_ms = (total_prefill as f64 / prefill_rate) * 1_000.0;
        let slot_wait_ms = state.est_slot_wait_ms(prefill_rate, None);

        // Account for interleaved decode steps while queued + own prefill chunks run
        // when decode streams are already active.
        let active_decoding = state.entries.iter().filter(|e| e.decoding).count();
        let decode_interference_ms =
            state.est_decode_interference_ms(total_prefill, active_decoding);

        // Floor with `backlog_prefill_ms` so predicted TTFT is strictly monotonically
        // non-decreasing as `in_flight` crosses `max_seqs - 1 -> max_seqs` even when
        // wave-1 jobs have short output lengths.
        let est_ttft_ms = if slot_wait_ms > 0.0 {
            let cap = state.max_seqs.max(1);
            let queued_ahead_prefill: usize = state
                .entries
                .iter()
                .skip(cap)
                .map(|e| e.remaining_prefill)
                .sum();
            let queued_prefill_ms = ((queued_ahead_prefill.saturating_add(prompt_tokens)) as f64
                / prefill_rate)
                * 1_000.0;
            backlog_prefill_ms.max(slot_wait_ms + queued_prefill_ms) + decode_interference_ms
        } else {
            backlog_prefill_ms + decode_interference_ms
        };

        // An idle engine (`entries.is_empty()`) always admits the first request so
        // real prefill throughput can warm up the EWMA and we never emit `503 Retry-After`
        // when waiting cannot help.
        if let Some(budget) = state.config.ttft_slo_ms
            && !state.entries.is_empty()
            && est_ttft_ms > budget
        {
            let retry_raw = if slot_wait_ms > 0.0 {
                slot_wait_ms.max(own_prefill_ms)
            } else {
                (est_ttft_ms - budget + own_prefill_ms).max(own_prefill_ms)
            };
            let retry_after_ms = clamp_retry_ms(retry_raw);
            state.rejected_ingress = state.rejected_ingress.saturating_add(1);
            return Err(SloReject {
                kind: SloRejectKind::IngressTtft,
                est_ms: est_ttft_ms,
                budget_ms: budget,
                retry_after_ms,
            });
        }

        if let Some(tpot_budget) = state.config.tpot_slo_ms
            && !state.entries.is_empty()
            && state.ewma_decode_step_ms.is_some()
        {
            let next_active = (state.entries.len() + 1).min(state.max_seqs.max(1));
            let est_tpot_ms = state.est_decode_step_ms(next_active);
            if est_tpot_ms > tpot_budget {
                let retry_after_ms = clamp_retry_ms(
                    state
                        .est_slot_wait_ms(prefill_rate, None)
                        .max(est_tpot_ms * 16.0),
                );
                state.rejected_ingress = state.rejected_ingress.saturating_add(1);
                return Err(SloReject {
                    kind: SloRejectKind::IngressTpot,
                    est_ms: est_tpot_ms,
                    budget_ms: tpot_budget,
                    retry_after_ms,
                });
            }
        }

        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1);
        let (est_output, min_remaining_decode) = match max_output_tokens {
            Some(n) if (n as usize) <= MAX_EST_OUTPUT_TOKENS => ((n as usize).max(1), 1),
            Some(_) => (MAX_EST_OUTPUT_TOKENS, MIN_CAPPED_REMAINING_DECODE),
            None => (DEFAULT_EST_OUTPUT_TOKENS, MIN_CAPPED_REMAINING_DECODE),
        };
        state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_add(prompt_tokens);
        state.entries.push(TrackedJob {
            id,
            remaining_prefill: prompt_tokens,
            remaining_decode: est_output,
            min_remaining_decode,
            decoding: false,
        });
        Ok(PrefillReserve {
            inner: Some(Arc::clone(&self.inner)),
            id,
            remaining_prefill: prompt_tokens,
        })
    }

    /// Queue-head deadline check run immediately before GPU admission (`admit()`).
    ///
    /// Measures elapsed time since request arrival (`arrived_at`) plus estimated
    /// prefill duration (including active decode interference); returns `Some(SloReject)`
    /// if the request can no longer meet `ttft_slo_ms`.
    pub(crate) fn check_queue_deadline(
        &self,
        arrived_at: Instant,
        remaining_prefill_tokens: usize,
        exclude_id: Option<u64>,
    ) -> Option<SloReject> {
        if !self.admission_enabled.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.lock();
        let budget = state.config.ttft_slo_ms?;
        let prefill_rate = state.est_prefill_tok_per_s();
        let elapsed_ms = arrived_at.elapsed().as_secs_f64() * 1_000.0;
        let own_prefill_ms = (remaining_prefill_tokens as f64 / prefill_rate) * 1_000.0;
        let active_decoding = state
            .entries
            .iter()
            .filter(|e| e.decoding && exclude_id != Some(e.id))
            .count();
        let decode_interference_ms =
            state.est_decode_interference_ms(remaining_prefill_tokens, active_decoding);
        let projected_ttft_ms = elapsed_ms + own_prefill_ms + decode_interference_ms;
        if projected_ttft_ms > budget {
            let retry_after_ms = clamp_retry_ms(
                state
                    .est_slot_wait_ms(prefill_rate, exclude_id)
                    .max(own_prefill_ms)
                    .max(500.0),
            );
            state.rejected_deadline = state.rejected_deadline.saturating_add(1);
            return Some(SloReject {
                kind: SloRejectKind::QueueDeadline,
                est_ms: projected_ttft_ms,
                budget_ms: budget,
                retry_after_ms,
            });
        }
        None
    }

    /// Updates the prefill throughput EWMA from one completed prefill piece.
    pub(crate) fn record_prefill_sample(&self, tokens: usize, elapsed: Duration) {
        if !self.admission_enabled.load(Ordering::Acquire) || tokens < MIN_EWMA_PREFILL_TOKENS {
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

    /// Updates the decode step latency EWMA from one completed decode window and
    /// decrements active decoding slots' remaining output-token estimates.
    pub(crate) fn record_decode_window(&self, rows: usize, elapsed: Duration) {
        if !self.admission_enabled.load(Ordering::Acquire) || rows == 0 {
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
    }

    /// Point-in-time counters and predictor gauges for `/metrics`.
    pub(crate) fn snapshot(&self) -> SloSnapshot {
        let state = self.lock();
        let active_rows = state.entries.len().clamp(1, state.max_seqs.max(1));
        SloSnapshot {
            rejected_ingress: state.rejected_ingress,
            rejected_deadline: state.rejected_deadline,
            pending_prefill_tokens: state.pending_prefill_tokens as u64,
            in_flight_jobs: state.entries.len() as u64,
            est_prefill_tok_per_s: state.est_prefill_tok_per_s().round().max(0.0) as u64,
            est_decode_step_ms_x10: (state.est_decode_step_ms(active_rows) * 10.0)
                .round()
                .max(0.0) as u64,
        }
    }
}

/// RAII reservation held by every admitted job from ingress until exit.
///
/// Dropping this guard (on normal completion, client cancellation in queue or
/// mid-generation, error, slow-client drop, or shutdown) releases any remaining
/// pending prefill tokens and removes the job from the in-flight table.
pub(crate) struct PrefillReserve {
    inner: Option<Arc<Mutex<SloState>>>,
    id: u64,
    remaining_prefill: usize,
}

impl PrefillReserve {
    pub(crate) fn disabled() -> Self {
        Self {
            inner: None,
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
        let delta = fed.min(self.remaining_prefill);
        if delta == 0 {
            return;
        }
        self.remaining_prefill -= delta;
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_sub(delta);
        if let Some(entry) = state.entries.iter_mut().find(|e| e.id == self.id) {
            entry.remaining_prefill = self.remaining_prefill;
        }
    }

    /// Adjusts reserved pending prefill tokens after a slot eviction restart resets
    /// its prefill cursor back to `remaining`.
    pub(crate) fn set_remaining_prefill(&mut self, remaining: usize) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        if remaining >= self.remaining_prefill {
            let add = remaining - self.remaining_prefill;
            state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_add(add);
        } else {
            let sub = self.remaining_prefill - remaining;
            state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_sub(sub);
        }
        self.remaining_prefill = remaining;
        if let Some(entry) = state.entries.iter_mut().find(|e| e.id == self.id) {
            entry.remaining_prefill = remaining;
            entry.decoding = false;
        }
    }

    /// Marks this request as actively decoding (and zeros any residual prefill count).
    pub(crate) fn mark_decoding(&mut self) {
        let Some(inner) = &self.inner else {
            return;
        };
        let rem = self.remaining_prefill;
        self.remaining_prefill = 0;
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        state.pending_prefill_tokens = state.pending_prefill_tokens.saturating_sub(rem);
        if let Some(entry) = state.entries.iter_mut().find(|e| e.id == self.id) {
            entry.remaining_prefill = 0;
            entry.decoding = true;
        }
    }
}

impl Drop for PrefillReserve {
    fn drop(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        let mut state = inner.lock().unwrap_or_else(|p| p.into_inner());
        state.pending_prefill_tokens = state
            .pending_prefill_tokens
            .saturating_sub(self.remaining_prefill);
        self.remaining_prefill = 0;
        if let Some(pos) = state.entries.iter().position(|e| e.id == self.id) {
            state.entries.remove(pos);
        }
    }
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
        assert_eq!(snap.rejected_ingress, 0);
        assert_eq!(snap.pending_prefill_tokens, 0);
        assert_eq!(snap.in_flight_jobs, 0);
        assert!(
            tracker
                .check_queue_deadline(Instant::now(), 8_192, None)
                .is_none()
        );
    }

    #[test]
    fn idle_engine_admits_long_prompt_during_warmup_without_deadlock() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: Some(50.0),
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(8);
        // 8,192 tokens at warmup 3,500 tok/s would predict 2,341 ms > 2,000 ms,
        // but an idle engine must admit the first request so EWMA can warm up.
        let g0 = tracker
            .try_admit(8_192, Some(16))
            .expect("idle engine must admit first request even during warmup");
        // While that 8K prompt is pending, a second concurrent 8K prompt IS shed.
        let err = tracker
            .try_admit(8_192, Some(16))
            .err()
            .expect("second concurrent 8K prompt must be shed");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        drop(g0);
    }

    #[test]
    fn est_ttft_stays_monotonic_across_max_seqs_with_short_outputs_and_long_decode_floor() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(4);
        // 4 short-output prompts of 1,500 tokens each -> 6,000 pending tokens (1,714 ms at 3,500 tok/s).
        let mut guards = Vec::new();
        for _ in 0..4 {
            guards.push(tracker.try_admit(1_500, Some(1)).expect("fits wave 1"));
        }
        // 5th prompt crosses in_flight == max_seqs (4 -> 5) with total pending 7,500 tokens
        // (2,143 ms serial prefill > 2,000 ms) — must be rejected, not underestimated!
        let err = tracker
            .try_admit(1_500, Some(1))
            .err()
            .expect("5th prompt must not underestimate TTFT across max_seqs boundary");
        assert_eq!(err.kind, SloRejectKind::IngressTtft);
        assert!(err.est_ms >= 2_100.0, "est_ms={}", err.est_ms);
        drop(guards);

        // Long generation (> 512 decode windows) must not collapse slot wait to 0.0.
        tracker.record_decode_window(4, Duration::from_millis(20));
        let mut long_guards = Vec::new();
        for _ in 0..4 {
            let mut g = tracker.try_admit(100, None).expect("admit long stream");
            g.mark_decoding();
            long_guards.push(g);
        }
        for _ in 0..600 {
            tracker.record_decode_window(4, Duration::from_millis(20));
        }
        // With 4 live decoding slots, slot wait >= 16 * 20 ms = 320 ms (never 0.0).
        let tracker_tight = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(200.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
        });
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
        drop((long_guards, a, b));
    }

    #[test]
    fn first_decode_window_snaps_ewma_rows_without_overshoot() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: None,
            tpot_slo_ms: Some(25.0),
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(8);
        // First window at 8 rows took 20 ms -> est_decode_step_ms(8) must be ~20 ms, NOT ~37 ms!
        tracker.record_decode_window(8, Duration::from_millis(20));
        let g0 = tracker.try_admit(100, Some(64)).expect("first");
        let g1 = tracker
            .try_admit(100, Some(64))
            .expect("second must not trip false TPOT rejection from row-EWMA overshoot");
        drop((g0, g1));
    }

    #[test]
    fn conservative_warmup_caps_cold_burst_and_releases_on_drop() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: Some(50.0),
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(8);
        // At warmup rate 3,500 tok/s, each 2,000-token prompt costs ~571.4 ms:
        // 3 prompts = 1,714 ms <= 2,000 ms; 4th prompt = 2,286 ms > 2,000 ms -> rejected!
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

        // Dropping all accepted guards (simulating cancellations/completions) restores zero state.
        drop(accepted);
        let snap = tracker.snapshot();
        assert_eq!(snap.pending_prefill_tokens, 0);
        assert_eq!(snap.in_flight_jobs, 0);
    }

    #[test]
    fn ewma_prefill_and_slot_wait_shed_wave_two_under_16_stream_burst() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(2_000.0),
            tpot_slo_ms: Some(50.0),
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(8);
        // Teach EWMA Qwen3.6's measured ~6,000 tok/s prefill and 20 ms decode step.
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
        // At ~6,006 tok/s, 6 * 2,000 = 12,000 tokens -> 1,998 ms <= 2,000 ms; 7..16 rejected!
        assert_eq!(accepted.len(), 6, "expected 6 admitted in 2s TTFT budget");
        assert_eq!(rejected.len(), 10, "expected 10 shed under 16-stream burst");
        for r in &rejected {
            assert_eq!(r.kind, SloRejectKind::IngressTtft);
            assert!(r.retry_after_secs() >= 1);
        }

        // Consuming prefill on admitted jobs frees prefill backlog cleanly.
        for g in &mut accepted {
            g.consume_prefill(2_000);
            g.mark_decoding();
        }
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot().in_flight_jobs, 6);

        // Two more slots can now enter while 6 are decoding (in_flight=6 < max_seqs=8).
        let g7 = tracker
            .try_admit(2_000, Some(256))
            .expect("slot 7 fits once prefill backlog drained");
        let g8 = tracker
            .try_admit(2_000, Some(256))
            .expect("slot 8 fits once prefill backlog drained");
        // 9th job sees in_flight == max_seqs (8) -> slot wait (~256 * 20 ms = 5,120 ms) -> rejected!
        let r9 = tracker
            .try_admit(2_000, Some(256))
            .err()
            .expect("9th job must be rejected on full 8-slot pool");
        assert_eq!(r9.kind, SloRejectKind::IngressTtft);
        assert!(r9.est_ms > 4_000.0, "est_ms={}", r9.est_ms);
        assert!(
            r9.retry_after_secs() >= 4,
            "retry_after={}",
            r9.retry_after_secs()
        );
        drop((g7, g8, accepted));
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
    }

    #[test]
    fn queue_head_deadline_expires_stale_job_before_gpu_admit() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(500.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
        });
        tracker.record_prefill_sample(2_000, Duration::from_millis(333));
        // Arrived 300 ms ago; own 2K prefill takes ~333 ms -> projected 633 ms > 500 ms -> expire!
        let arrived = Instant::now() - Duration::from_millis(300);
        let expired = tracker
            .check_queue_deadline(arrived, 2_000, None)
            .expect("must expire at queue head");
        assert_eq!(expired.kind, SloRejectKind::QueueDeadline);
        assert!(expired.est_ms > 500.0);
        assert_eq!(tracker.snapshot().rejected_deadline, 1);

        // Fresh short prompt (500 tokens -> ~83 ms) easily fits inside 500 ms.
        assert!(
            tracker
                .check_queue_deadline(Instant::now(), 500, None)
                .is_none()
        );
    }

    #[test]
    fn eviction_restart_restores_pending_prefill_accounting_exactly() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: Some(5_000.0),
            tpot_slo_ms: None,
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(4);
        let mut g = tracker.try_admit(1_000, Some(64)).expect("admit");
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_000);
        g.consume_prefill(600);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 400);
        // Simulate eviction restart back to cursor 0 (remaining = 1_000).
        g.set_remaining_prefill(1_000);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 1_000);
        drop(g);
        assert_eq!(tracker.snapshot().pending_prefill_tokens, 0);
        assert_eq!(tracker.snapshot().in_flight_jobs, 0);
    }

    #[test]
    fn tpot_slo_rejects_when_observed_decode_step_exceeds_budget() {
        let tracker = SloTracker::new(SloConfig {
            ttft_slo_ms: None,
            tpot_slo_ms: Some(20.0),
            prefill_chunk_cap: None,
        });
        tracker.set_max_seqs(8);
        tracker.record_decode_window(4, Duration::from_millis(25));
        // An idle engine always admits the first request so solo latency can be observed.
        let g0 = tracker
            .try_admit(512, Some(64))
            .expect("idle engine admits first request");
        // A second concurrent request while observed decode step is 25 ms > 20 ms is rejected.
        tracker.record_decode_window(2, Duration::from_millis(25));
        let err = tracker
            .try_admit(512, Some(64))
            .err()
            .expect("must reject when observed decode step exceeds tpot_slo_ms");
        assert_eq!(err.kind, SloRejectKind::IngressTpot);
        assert_eq!(tracker.snapshot().rejected_ingress, 1);
        drop(g0);
    }
}
