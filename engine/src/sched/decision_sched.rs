//! Decision-job burst scheduling policy, payload inspection, and lock-free telemetry.
//!
//! Shared by `sched::job`, `sched::worker`, and `server::metrics`. Burst reordering stays
//! default-off behind [`DECISION_BURST_SCHED_VAR`] (`FIFI_DECISION_BURST_SCHED`).
//! [`DECISION_BURST_MAX_WAIT_MS_VAR`] (`FIFI_DECISION_BURST_MAX_WAIT_MS`) sets the aging cap.
//! Telemetry counters stay on for decision-capable engines. `GET /metrics` and `POST /v1/decision`
//! logs expose queue wait, execution duration, depth, and reorder counts. Non-decision routes stay
//! unchanged.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

/// Default-off tri-state switch enabling SJF-with-aging burst reordering for queued decision jobs.
pub(crate) const DECISION_BURST_SCHED_VAR: &str = "FIFI_DECISION_BURST_SCHED";

/// Aging cap in milliseconds before the oldest waiting decision job jumps ahead of shorter jobs.
pub(crate) const DECISION_BURST_MAX_WAIT_MS_VAR: &str = "FIFI_DECISION_BURST_MAX_WAIT_MS";

/// Default aging cap for unset or invalid [`DECISION_BURST_MAX_WAIT_MS_VAR`].
pub(crate) const DEFAULT_BURST_MAX_WAIT_MS: u64 = 30_000;

/// Lower bound for [`DECISION_BURST_MAX_WAIT_MS_VAR`].
pub(crate) const MIN_BURST_MAX_WAIT_MS: u64 = 1_000;

/// Upper bound for [`DECISION_BURST_MAX_WAIT_MS_VAR`].
pub(crate) const MAX_BURST_MAX_WAIT_MS: u64 = 300_000;

/// Runtime burst-scheduling policy for single-slot decision workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecisionBurstPolicy {
    pub(crate) enabled: bool,
    pub(crate) max_wait: Duration,
}

impl Default for DecisionBurstPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_wait: Duration::from_millis(DEFAULT_BURST_MAX_WAIT_MS),
        }
    }
}

impl DecisionBurstPolicy {
    /// Parses policy from raw optional environment strings, failing closed to disabled on error.
    pub(crate) fn from_raw(
        raw_enabled: Option<&str>,
        raw_max_wait_ms: Option<&str>,
    ) -> (Self, Option<String>) {
        let mut warnings = Vec::new();
        let enabled = match crate::env_switch::resolve_tri_state_override(
            DECISION_BURST_SCHED_VAR,
            None,
            raw_enabled,
            false,
        ) {
            Ok(flag) => flag,
            Err(err) => {
                warnings.push(err);
                false
            }
        };
        let max_wait_ms = match raw_max_wait_ms.map(str::trim).filter(|s| !s.is_empty()) {
            None => DEFAULT_BURST_MAX_WAIT_MS,
            Some(text) => match text.parse::<u64>() {
                Ok(ms) => ms.clamp(MIN_BURST_MAX_WAIT_MS, MAX_BURST_MAX_WAIT_MS),
                Err(_) => {
                    warnings.push(format!(
                        "{DECISION_BURST_MAX_WAIT_MS_VAR}={text:?} is not a valid u64 millisecond value; using {DEFAULT_BURST_MAX_WAIT_MS}"
                    ));
                    DEFAULT_BURST_MAX_WAIT_MS
                }
            },
        };
        let warn = (!warnings.is_empty()).then(|| warnings.join("; "));
        (
            Self {
                enabled,
                max_wait: Duration::from_millis(max_wait_ms),
            },
            warn,
        )
    }

    /// Reads policy from process environment variables with fail-closed diagnostics.
    pub(crate) fn from_env() -> Self {
        let raw_enabled = match crate::env_switch::read_env_opt(
            DECISION_BURST_SCHED_VAR,
            std::env::var(DECISION_BURST_SCHED_VAR),
        ) {
            Ok(val) => val,
            Err(err) => {
                eprintln!("sched: {err}; keeping {DECISION_BURST_SCHED_VAR}=0");
                None
            }
        };
        let raw_max_wait = match crate::env_switch::read_env_opt(
            DECISION_BURST_MAX_WAIT_MS_VAR,
            std::env::var(DECISION_BURST_MAX_WAIT_MS_VAR),
        ) {
            Ok(val) => val,
            Err(err) => {
                eprintln!("sched: {err}; using {DEFAULT_BURST_MAX_WAIT_MS} ms");
                None
            }
        };
        let (policy, warn) = Self::from_raw(raw_enabled.as_deref(), raw_max_wait.as_deref());
        if let Some(msg) = warn {
            eprintln!("sched: {msg}");
        }
        policy
    }
}

/// Estimates question count and coarse relative work units for burst ordering.
///
/// This estimate skips HTTP-thread tokenization. Work units add the estimated `state` length
/// times question count to the estimated `questions` length (minimum 1). With burst scheduling on,
/// small single-question calls run before large multi-question calls.
pub(crate) fn inspect_decision_payload(payload: &Value) -> (u32, u64) {
    let n_questions_usize = payload
        .get("questions")
        .and_then(Value::as_object)
        .map_or(0, serde_json::Map::len);
    let n_questions = u32::try_from(n_questions_usize).unwrap_or(u32::MAX);
    let state_bytes = payload.get("state").map_or(0, serialized_byte_len).max(1);
    let q_count = u64::from(n_questions.max(1));
    let questions_bytes = payload.get("questions").map_or(0, serialized_byte_len);
    let work_units = state_bytes
        .saturating_mul(q_count)
        .saturating_add(questions_bytes)
        .max(1);
    (n_questions, work_units)
}

const MAX_ESTIMATE_DEPTH: usize = 64;

fn serialized_byte_len(value: &Value) -> u64 {
    estimate_json_bytes(value, 0)
}

fn estimate_json_bytes(value: &Value, depth: usize) -> u64 {
    if depth >= MAX_ESTIMATE_DEPTH {
        return 1;
    }
    match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(_) => 8,
        Value::String(s) => (s.len() as u64).saturating_add(2),
        Value::Array(items) => {
            let mut total: u64 = 2;
            for item in items {
                total = total
                    .saturating_add(estimate_json_bytes(item, depth + 1))
                    .saturating_add(1);
            }
            total
        }
        Value::Object(map) => {
            let mut total: u64 = 2;
            for (k, v) in map {
                total = total
                    .saturating_add(k.len() as u64)
                    .saturating_add(4)
                    .saturating_add(estimate_json_bytes(v, depth + 1));
            }
            total
        }
    }
}

/// Outcome recorded into [`DecisionMetricsCounters`] after a decision job finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecisionOutcome {
    Succeeded,
    Failed,
    Cancelled,
}

/// Outcome of selecting the next queued decision job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BurstPick {
    pub(crate) index: usize,
    pub(crate) reordered: bool,
    pub(crate) starvation_promoted: bool,
}

/// Selects the next decision job index using starvation-capped shortest-job-first ordering.
///
/// Entries are `(arrived_at, estimated_work_units)` in queue order. After `max_wait`, the oldest
/// waiting entry runs next (`starvation_promoted` is true for aging overriding the
/// shortest-job-first pick). Below `max_wait`, the smallest `estimated_work_units` runs next.
/// Ties break by oldest `arrived_at` and lowest queue index.
pub(crate) fn select_next_index(
    entries: &[(Instant, u64)],
    now: Instant,
    max_wait: Duration,
) -> Option<BurstPick> {
    if entries.is_empty() {
        return None;
    }
    let (sjf_idx, _) = entries
        .iter()
        .enumerate()
        .min_by_key(|(idx, (at, work))| (*work, *at, *idx))?;
    let (oldest_idx, &(oldest_at, _)) = entries
        .iter()
        .enumerate()
        .min_by_key(|(idx, (at, _))| (*at, *idx))?;
    if now.saturating_duration_since(oldest_at) >= max_wait {
        return Some(BurstPick {
            index: oldest_idx,
            reordered: oldest_idx > 0,
            starvation_promoted: oldest_idx != sjf_idx,
        });
    }
    Some(BurstPick {
        index: sjf_idx,
        reordered: sjf_idx > 0,
        starvation_promoted: false,
    })
}

/// Lock-free per-engine decision telemetry counters exposed on `GET /metrics`.
#[derive(Default)]
pub(crate) struct DecisionMetricsCounters {
    requests_total: AtomicU64,
    succeeded_total: AtomicU64,
    failed_total: AtomicU64,
    cancelled_total: AtomicU64,
    questions_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    exec_ns_total: AtomicU64,
    queue_wait_ns_total: AtomicU64,
    max_exec_ns: AtomicU64,
    max_queue_wait_ns: AtomicU64,
    queue_depth_max: AtomicU64,
    burst_reorders_total: AtomicU64,
    burst_starvation_promotions_total: AtomicU64,
}

/// Point-in-time snapshot of [`DecisionMetricsCounters`] plus active burst-policy flag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecisionMetricsSnapshot {
    pub(crate) requests_total: u64,
    pub(crate) succeeded_total: u64,
    pub(crate) failed_total: u64,
    pub(crate) cancelled_total: u64,
    pub(crate) questions_total: u64,
    pub(crate) prompt_tokens_total: u64,
    pub(crate) exec_ns_total: u64,
    pub(crate) queue_wait_ns_total: u64,
    pub(crate) max_exec_ns: u64,
    pub(crate) max_queue_wait_ns: u64,
    pub(crate) queue_depth_max: u64,
    pub(crate) burst_reorders_total: u64,
    pub(crate) burst_starvation_promotions_total: u64,
    pub(crate) burst_sched_enabled: bool,
}

impl DecisionMetricsCounters {
    /// Updates the high-water mark of queued decision jobs.
    pub(crate) fn record_queue_depth(&self, depth: usize) {
        let value = u64::try_from(depth).unwrap_or(u64::MAX);
        self.queue_depth_max.fetch_max(value, Ordering::Relaxed);
    }

    /// Records a burst-scheduling reorder (and optional starvation promotion).
    pub(crate) fn record_burst_pick(&self, pick: BurstPick) {
        if pick.reordered {
            self.burst_reorders_total.fetch_add(1, Ordering::Relaxed);
        }
        if pick.starvation_promoted {
            self.burst_starvation_promotions_total
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records completion metrics for one decision job.
    pub(crate) fn record_completion(
        &self,
        outcome: DecisionOutcome,
        n_questions: u32,
        prompt_tokens: u32,
        queue_wait: Duration,
        exec_time: Duration,
    ) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        match outcome {
            DecisionOutcome::Succeeded => {
                self.succeeded_total.fetch_add(1, Ordering::Relaxed);
            }
            DecisionOutcome::Failed => {
                self.failed_total.fetch_add(1, Ordering::Relaxed);
            }
            DecisionOutcome::Cancelled => {
                self.cancelled_total.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.questions_total
            .fetch_add(u64::from(n_questions), Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(u64::from(prompt_tokens), Ordering::Relaxed);
        let wait_ns = u64::try_from(queue_wait.as_nanos()).unwrap_or(u64::MAX);
        let exec_ns = u64::try_from(exec_time.as_nanos()).unwrap_or(u64::MAX);
        self.queue_wait_ns_total
            .fetch_add(wait_ns, Ordering::Relaxed);
        self.exec_ns_total.fetch_add(exec_ns, Ordering::Relaxed);
        self.max_queue_wait_ns.fetch_max(wait_ns, Ordering::Relaxed);
        self.max_exec_ns.fetch_max(exec_ns, Ordering::Relaxed);
    }

    /// Captures a point-in-time snapshot annotated with `burst_sched_enabled`.
    pub(crate) fn snapshot(&self, burst_sched_enabled: bool) -> DecisionMetricsSnapshot {
        DecisionMetricsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            succeeded_total: self.succeeded_total.load(Ordering::Relaxed),
            failed_total: self.failed_total.load(Ordering::Relaxed),
            cancelled_total: self.cancelled_total.load(Ordering::Relaxed),
            questions_total: self.questions_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            exec_ns_total: self.exec_ns_total.load(Ordering::Relaxed),
            queue_wait_ns_total: self.queue_wait_ns_total.load(Ordering::Relaxed),
            max_exec_ns: self.max_exec_ns.load(Ordering::Relaxed),
            max_queue_wait_ns: self.max_queue_wait_ns.load(Ordering::Relaxed),
            queue_depth_max: self.queue_depth_max.load(Ordering::Relaxed),
            burst_reorders_total: self.burst_reorders_total.load(Ordering::Relaxed),
            burst_starvation_promotions_total: self
                .burst_starvation_promotions_total
                .load(Ordering::Relaxed),
            burst_sched_enabled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn policy_defaults_off_clamps_wait_and_fails_closed() {
        let (p, warn) = DecisionBurstPolicy::from_raw(None, None);
        assert!(!p.enabled);
        assert_eq!(p.max_wait, Duration::from_millis(DEFAULT_BURST_MAX_WAIT_MS));
        assert!(warn.is_none());

        let (p_on, warn_on) = DecisionBurstPolicy::from_raw(Some("1"), Some("250"));
        assert!(p_on.enabled);
        assert_eq!(p_on.max_wait, Duration::from_millis(MIN_BURST_MAX_WAIT_MS));
        assert!(warn_on.is_none());

        let (p_hi, warn_hi) = DecisionBurstPolicy::from_raw(Some("true"), Some("9999999"));
        assert!(p_hi.enabled);
        assert_eq!(p_hi.max_wait, Duration::from_millis(MAX_BURST_MAX_WAIT_MS));
        assert!(warn_hi.is_none());

        let (p_bad, warn_bad) = DecisionBurstPolicy::from_raw(Some("maybe"), Some("abc"));
        assert!(!p_bad.enabled);
        assert_eq!(
            p_bad.max_wait,
            Duration::from_millis(DEFAULT_BURST_MAX_WAIT_MS)
        );
        assert!(warn_bad.is_some());
    }

    #[test]
    fn inspect_decision_payload_counts_questions_and_scales_work_units() {
        let small = json!({
            "state": "ok",
            "questions": {"a": {"type": "noul"}}
        });
        let large = json!({
            "state": "x".repeat(500),
            "questions": {
                "a": {"type": "noul"},
                "b": {"type": "noul"},
                "c": {"type": "noul"}
            }
        });
        let (nq_s, work_s) = inspect_decision_payload(&small);
        let (nq_l, work_l) = inspect_decision_payload(&large);
        assert_eq!(nq_s, 1);
        assert_eq!(nq_l, 3);
        assert!(work_l > work_s);
        assert_eq!(inspect_decision_payload(&json!({})), (0, 1));
    }

    #[test]
    fn select_next_index_handles_empty_single_sjf_tiebreak_and_starvation() {
        let t0 = Instant::now();
        let max_wait = Duration::from_secs(30);
        assert_eq!(select_next_index(&[], t0, max_wait), None);
        assert_eq!(
            select_next_index(&[(t0, 100)], t0, max_wait),
            Some(BurstPick {
                index: 0,
                reordered: false,
                starvation_promoted: false,
            })
        );

        let entries = [
            (t0, 500),
            (t0 + Duration::from_secs(1), 100),
            (t0 + Duration::from_secs(2), 100),
        ];
        assert_eq!(
            select_next_index(&entries, t0 + Duration::from_secs(5), max_wait),
            Some(BurstPick {
                index: 1,
                reordered: true,
                starvation_promoted: false,
            })
        );

        // Once the oldest queued job crosses max_wait, starvation promotion overrides SJF.
        assert_eq!(
            select_next_index(&entries, t0 + Duration::from_secs(30), max_wait),
            Some(BurstPick {
                index: 0,
                reordered: false,
                starvation_promoted: true,
            })
        );

        let aged_second = [(t0 + Duration::from_secs(5), 50), (t0, 500)];
        assert_eq!(
            select_next_index(&aged_second, t0 + Duration::from_secs(31), max_wait),
            Some(BurstPick {
                index: 1,
                reordered: true,
                starvation_promoted: true,
            })
        );
    }

    #[test]
    fn counters_accumulate_and_track_high_water_marks() {
        let c = DecisionMetricsCounters::default();
        c.record_queue_depth(2);
        c.record_queue_depth(5);
        c.record_queue_depth(3);
        c.record_burst_pick(BurstPick {
            index: 1,
            reordered: true,
            starvation_promoted: false,
        });
        c.record_burst_pick(BurstPick {
            index: 2,
            reordered: true,
            starvation_promoted: true,
        });
        c.record_completion(
            DecisionOutcome::Succeeded,
            3,
            120,
            Duration::from_millis(40),
            Duration::from_millis(90),
        );
        c.record_completion(
            DecisionOutcome::Failed,
            1,
            0,
            Duration::from_millis(120),
            Duration::from_millis(20),
        );
        c.record_completion(
            DecisionOutcome::Cancelled,
            2,
            0,
            Duration::from_millis(5),
            Duration::from_millis(0),
        );
        let snap = c.snapshot(true);
        assert!(snap.burst_sched_enabled);
        assert_eq!(snap.requests_total, 3);
        assert_eq!(snap.succeeded_total, 1);
        assert_eq!(snap.failed_total, 1);
        assert_eq!(snap.cancelled_total, 1);
        assert_eq!(snap.questions_total, 6);
        assert_eq!(snap.prompt_tokens_total, 120);
        assert_eq!(snap.queue_depth_max, 5);
        assert_eq!(snap.burst_reorders_total, 2);
        assert_eq!(snap.burst_starvation_promotions_total, 1);
        assert_eq!(snap.max_queue_wait_ns, 120_000_000);
        assert_eq!(snap.max_exec_ns, 90_000_000);
        assert_eq!(snap.queue_wait_ns_total, 165_000_000);
        assert_eq!(snap.exec_ns_total, 110_000_000);
    }
}
