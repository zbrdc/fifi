//! Admission counters and runtime scheduling policies for the live scheduler.
//!
//! [`AdmissionCounters`], [`StepMixPolicy`], [`PreemptCandidate`],
//! [`PreemptAction`], [`PreemptDecision`], and [`select_preemption_victim`] are
//! production-wired: `sched::worker` and `sched::batch_worker` consume them
//! behind the default-off `FIFI_STEP_MIX` and `FIFI_SCHED_PREEMPTION` switches,
//! and counter snapshots feed the metrics and status routes. The staged
//! test-only `AdmissionPolicy`, `ChunkBudget`, and `family::step_sessions`
//! types were retired under `#334` Slice 2 per blueprint Option B.

use std::sync::atomic::{AtomicU64, Ordering};

/// Default-off tri-state switch enabling live scheduler preemption in `batch_worker`.
pub(crate) const SCHED_PREEMPTION_VAR: &str = "FIFI_SCHED_PREEMPTION";

/// Default-off tri-state switch enabling `StepMixPolicy` prefill row bounding under active decode.
pub(crate) const STEP_MIX_VAR: &str = "FIFI_STEP_MIX";

/// Controls the prefill row budget per scheduler tick given active decode concurrency. The policy
/// bounds the inter-token decode latency for cold prompts that arrive alongside live streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepMixPolicy {
    /// Total row budget per tick with active decoding.
    pub max_tick_rows: usize,
    /// Minimum prefill rows granted per tick for waiting cold prompts.
    pub min_prefill_rows: usize,
    /// Upper bound on prefill rows with at least one sequence actively decoding.
    pub max_prefill_rows_with_decode: usize,
    /// Row-equivalent budget consumed by each active decode sequence.
    pub decode_row_weight: usize,
}

impl Default for StepMixPolicy {
    fn default() -> Self {
        Self {
            max_tick_rows: 512,
            min_prefill_rows: 1,
            max_prefill_rows_with_decode: 256,
            decode_row_weight: 8,
        }
    }
}

impl StepMixPolicy {
    /// Computes the prefill row budget for one tick given `active_decode` ready sequences.
    pub fn prefill_row_budget(&self, active_decode: usize) -> usize {
        if active_decode == 0 {
            return self.max_tick_rows.max(self.min_prefill_rows);
        }
        let weight = self.decode_row_weight.max(1);
        let decode_charge = active_decode.saturating_mul(weight);
        let remaining = self.max_tick_rows.saturating_sub(decode_charge);
        let cap = self.max_prefill_rows_with_decode.max(self.min_prefill_rows);
        remaining.min(cap).max(self.min_prefill_rows)
    }
}

/// Parses [`SCHED_PREEMPTION_VAR`] with default-off polarity and fail-closed diagnostics.
pub(crate) fn preemption_enabled_from_raw(raw: Option<&str>) -> (bool, Option<String>) {
    match crate::env_switch::resolve_tri_state_override(SCHED_PREEMPTION_VAR, None, raw, false) {
        Ok(enabled) => (enabled, None),
        Err(err) => (false, Some(err)),
    }
}

/// Reads [`SCHED_PREEMPTION_VAR`] through the shared env resolver (default off, fails closed).
pub(crate) fn preemption_enabled_from_env() -> bool {
    let raw = match crate::env_switch::read_env_opt(
        SCHED_PREEMPTION_VAR,
        std::env::var(SCHED_PREEMPTION_VAR),
    ) {
        Ok(val) => val,
        Err(err) => {
            eprintln!("sched: {err}; keeping {SCHED_PREEMPTION_VAR}=0");
            return false;
        }
    };
    let (enabled, warn) = preemption_enabled_from_raw(raw.as_deref());
    if let Some(msg) = warn {
        eprintln!("sched: {msg}; keeping {SCHED_PREEMPTION_VAR}=0");
    }
    enabled
}

/// Parses [`STEP_MIX_VAR`] with default-off polarity and fail-closed diagnostics.
pub(crate) fn step_mix_from_raw(raw: Option<&str>) -> (Option<StepMixPolicy>, Option<String>) {
    match crate::env_switch::resolve_tri_state_override(STEP_MIX_VAR, None, raw, false) {
        Ok(true) => (Some(StepMixPolicy::default()), None),
        Ok(false) => (None, None),
        Err(err) => (None, Some(err)),
    }
}

/// Reads [`STEP_MIX_VAR`] through the shared env resolver (default off, fails closed).
pub(crate) fn step_mix_from_env() -> Option<StepMixPolicy> {
    let raw = match crate::env_switch::read_env_opt(STEP_MIX_VAR, std::env::var(STEP_MIX_VAR)) {
        Ok(val) => val,
        Err(err) => {
            eprintln!("sched: {err}; keeping {STEP_MIX_VAR}=0");
            return None;
        }
    };
    let (policy, warn) = step_mix_from_raw(raw.as_deref());
    if let Some(msg) = warn {
        eprintln!("sched: {msg}; keeping {STEP_MIX_VAR}=0");
    }
    policy
}

/// Recovery strategy chosen for a preempted sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptAction {
    /// Discard the sequence's KV blocks and recompute its prefix on resumption.
    Recompute,
    /// Offload the sequence's KV blocks to host memory and restore them on resumption.
    Swap,
}

/// Live sequence eligible for preemption consideration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptCandidate {
    /// Stable sequence identifier.
    pub seq_id: u64,
    /// Number of tokens generated so far by this sequence.
    pub generated_tokens: usize,
    /// Number of KV blocks currently held by this sequence.
    pub held_blocks: usize,
    /// Whether this sequence has an active grammar or constrained-output state.
    /// Grammar-active sessions are strictly excluded from preemption.
    pub constrained_output: bool,
    /// Whether this sequence's state can be swapped out instead of recomputed.
    pub swappable: bool,
}

/// Outcome of victim selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptDecision {
    pub seq_id: u64,
    pub action: PreemptAction,
    pub reclaimed_blocks: usize,
}

/// Selects the longest-output live sequence as the preemption victim.
///
/// Constrained-output / grammar-active sessions are strictly excluded so grammar
/// parser state is never torn down mid-generation. Sequences holding zero blocks
/// are also skipped because preempting them reclaims no KV capacity. Ties break
/// deterministically by largest `held_blocks`, then highest `seq_id`.
pub fn select_preemption_victim(
    candidates: &[PreemptCandidate],
    allow_swap: bool,
) -> Option<PreemptDecision> {
    let victim = candidates
        .iter()
        .filter(|candidate| !candidate.constrained_output && candidate.held_blocks > 0)
        .max_by_key(|candidate| {
            (
                candidate.generated_tokens,
                candidate.held_blocks,
                candidate.seq_id,
            )
        })?;
    let action = if allow_swap && victim.swappable {
        PreemptAction::Swap
    } else {
        PreemptAction::Recompute
    };
    Some(PreemptDecision {
        seq_id: victim.seq_id,
        action,
        reclaimed_blocks: victim.held_blocks,
    })
}

/// Monotonic atomic admission and preemption counters per engine worker.
#[derive(Default)]
pub struct AdmissionCounters {
    admitted: AtomicU64,
    deferred: AtomicU64,
    rejected: AtomicU64,
    preempted_recompute: AtomicU64,
    preempted_swap: AtomicU64,
}

/// Point-in-time copy of [`AdmissionCounters`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionSnapshot {
    pub admitted: u64,
    pub deferred: u64,
    pub rejected: u64,
    pub preempted_recompute: u64,
    pub preempted_swap: u64,
}

impl AdmissionCounters {
    pub fn record_admitted(&self) {
        self.admitted.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_deferred(&self) {
        self.deferred.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_rejected(&self) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_preempted(&self, action: PreemptAction) {
        match action {
            PreemptAction::Recompute => {
                self.preempted_recompute.fetch_add(1, Ordering::Relaxed);
            }
            PreemptAction::Swap => {
                self.preempted_swap.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn snapshot(&self) -> AdmissionSnapshot {
        AdmissionSnapshot {
            admitted: self.admitted.load(Ordering::Relaxed),
            deferred: self.deferred.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            preempted_recompute: self.preempted_recompute.load(Ordering::Relaxed),
            preempted_swap: self.preempted_swap.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_mix_policy_bounds_prefill_rows_as_decode_concurrency_rises() {
        let policy = StepMixPolicy {
            max_tick_rows: 512,
            min_prefill_rows: 16,
            max_prefill_rows_with_decode: 256,
            decode_row_weight: 32,
        };
        // No active decode: full tick budget goes to prefill.
        assert_eq!(policy.prefill_row_budget(0), 512);
        // 1 active decode: capped at max_prefill_rows_with_decode (256).
        assert_eq!(policy.prefill_row_budget(1), 256);
        // 10 active decode: 512 - 320 = 192.
        assert_eq!(policy.prefill_row_budget(10), 192);
        // 20 active decode: floored at min_prefill_rows (16).
        assert_eq!(policy.prefill_row_budget(20), 16);
    }

    #[test]
    fn preemption_picks_longest_output_and_strictly_excludes_constrained_sessions() {
        let candidates = [
            PreemptCandidate {
                seq_id: 1,
                generated_tokens: 500,
                held_blocks: 40,
                constrained_output: true,
                swappable: true,
            },
            PreemptCandidate {
                seq_id: 2,
                generated_tokens: 120,
                held_blocks: 12,
                constrained_output: false,
                swappable: true,
            },
            PreemptCandidate {
                seq_id: 3,
                generated_tokens: 300,
                held_blocks: 25,
                constrained_output: false,
                swappable: false,
            },
        ];

        // Sequence 1 has the longest output (500) but is grammar-constrained, so seq 3 wins.
        let decision = select_preemption_victim(&candidates, true).expect("victim");
        assert_eq!(
            decision,
            PreemptDecision {
                seq_id: 3,
                action: PreemptAction::Recompute,
                reclaimed_blocks: 25,
            }
        );

        // When only swappable seq 2 is unconstrained and swap is enabled, returns Swap.
        let swappable_only = [candidates[0], candidates[1]];
        let decision = select_preemption_victim(&swappable_only, true).expect("victim");
        assert_eq!(
            decision,
            PreemptDecision {
                seq_id: 2,
                action: PreemptAction::Swap,
                reclaimed_blocks: 12,
            }
        );
        // With allow_swap=false, falls back to Recompute.
        let decision = select_preemption_victim(&swappable_only, false).expect("victim");
        assert_eq!(decision.action, PreemptAction::Recompute);

        // If every live sequence is grammar-constrained, no victim may be selected.
        assert_eq!(select_preemption_victim(&[candidates[0]], true), None);
    }

    /// Every admission policy type in this module is live in the scheduler,
    /// and the retired `family::step_sessions` pool stays absent.
    #[test]
    fn live_scheduler_consumes_all_admission_contracts() {
        let this_file = include_str!("admission.rs");
        let production = this_file
            .split("\n#[cfg(test)]\nmod tests {")
            .next()
            .unwrap_or_default();
        assert!(
            !production.contains("#[cfg(test)]"),
            "sched/admission.rs must keep zero #[cfg(test)] staged items above mod tests"
        );
        let family_modules = include_str!("../family/mod.rs");
        assert!(
            !family_modules.contains("mod step_sessions;"),
            "retired family::step_sessions must not return"
        );
        let batch_worker = include_str!("batch_worker.rs");
        for needle in [
            "select_preemption_victim(",
            "prefill_row_budget(",
            "record_preempted(",
        ] {
            assert!(
                batch_worker.contains(needle),
                "batch_worker.rs must consume live contract {needle}"
            );
        }
        for scheduler in [batch_worker, include_str!("worker.rs")] {
            assert!(
                scheduler.contains("record_admitted()"),
                "admissions stay counted"
            );
            assert!(
                scheduler.contains("record_rejected()"),
                "rejections stay counted"
            );
        }
    }

    #[test]
    fn preemption_and_step_mix_env_switches_default_off_and_fail_closed() {
        assert_eq!(preemption_enabled_from_raw(None), (false, None));
        assert_eq!(preemption_enabled_from_raw(Some("")), (false, None));
        for on in ["1", "true", "TRUE", "on", " On "] {
            assert_eq!(preemption_enabled_from_raw(Some(on)), (true, None));
            assert_eq!(
                step_mix_from_raw(Some(on)),
                (Some(StepMixPolicy::default()), None)
            );
        }
        for off in ["0", "false", "FALSE", "off", "no", " NO "] {
            assert_eq!(preemption_enabled_from_raw(Some(off)), (false, None));
            assert_eq!(step_mix_from_raw(Some(off)), (None, None));
        }
        let (p_enabled, p_warn) = preemption_enabled_from_raw(Some("maybe"));
        assert!(!p_enabled);
        assert!(p_warn.unwrap().contains(SCHED_PREEMPTION_VAR));
        let (m_policy, m_warn) = step_mix_from_raw(Some("auto"));
        assert!(m_policy.is_none());
        assert!(m_warn.unwrap().contains(STEP_MIX_VAR));
    }

    #[test]
    fn admission_counters_snapshot_tracks_all_outcomes() {
        let counters = AdmissionCounters::default();
        counters.record_admitted();
        counters.record_admitted();
        counters.record_deferred();
        counters.record_rejected();
        counters.record_preempted(PreemptAction::Recompute);
        counters.record_preempted(PreemptAction::Swap);
        assert_eq!(
            counters.snapshot(),
            AdmissionSnapshot {
                admitted: 2,
                deferred: 1,
                rejected: 1,
                preempted_recompute: 1,
                preempted_swap: 1,
            }
        );
    }
}
