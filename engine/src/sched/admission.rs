//! Admission counters and runtime scheduling policies for the live scheduler,
//! plus the staged whole-context admission and latency-budgeted chunking model.
//!
//! [`AdmissionCounters`], [`StepMixPolicy`], [`PreemptCandidate`],
//! [`PreemptDecision`], and [`select_preemption_victim`] are production-wired:
//! `sched::worker` and `sched::batch_worker` consume them behind the default-off
//! `FIFI_STEP_MIX` and `FIFI_SCHED_PREEMPTION` switches, and counter snapshots
//! feed the metrics and status routes. [`AdmissionPolicy`] and [`ChunkBudget`]
//! remain test-only alongside the staged `family::step_sessions` contract.

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
use crate::EngError;

/// Default-off tri-state switch enabling live scheduler preemption in `batch_worker`.
pub(crate) const SCHED_PREEMPTION_VAR: &str = "FIFI_SCHED_PREEMPTION";

/// Default-off tri-state switch enabling `StepMixPolicy` prefill row bounding under active decode.
pub(crate) const STEP_MIX_VAR: &str = "FIFI_STEP_MIX";

/// Default maximum share of usable KV block capacity that a single maximum-context
/// sequence is permitted to occupy at startup.
#[cfg(test)]
pub const DEFAULT_MAX_CONTEXT_FRACTION: f64 = 0.80;

/// Startup sizing parameters for whole-context KV admission.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(test)]
pub struct AdmissionConfig {
    /// Tokens stored per KV block.
    pub block_size: usize,
    /// Total KV memory budget in bytes before graph-capture headroom is reserved.
    pub kv_budget_bytes: u64,
    /// VRAM headroom reserved for captured execution graphs, subtracted from
    /// `kv_budget_bytes` before computing usable KV blocks.
    pub graph_pool_bytes: u64,
    /// Storage cost in bytes of one KV block across all layers.
    pub bytes_per_block: u64,
    /// Maximum sequence context (prompt plus generated tokens) the engine advertises.
    pub max_context_tokens: usize,
    /// Maximum fraction of usable KV blocks one maximum-context sequence may require.
    /// Defaults to [`DEFAULT_MAX_CONTEXT_FRACTION`] (`0.80`).
    pub max_context_fraction: f64,
}

#[cfg(test)]
impl AdmissionConfig {
    /// Builds a configuration using [`DEFAULT_MAX_CONTEXT_FRACTION`].
    pub fn with_default_fraction(
        block_size: usize,
        kv_budget_bytes: u64,
        graph_pool_bytes: u64,
        bytes_per_block: u64,
        max_context_tokens: usize,
    ) -> Self {
        Self {
            block_size,
            kv_budget_bytes,
            graph_pool_bytes,
            bytes_per_block,
            max_context_tokens,
            max_context_fraction: DEFAULT_MAX_CONTEXT_FRACTION,
        }
    }
}

/// Typed verdict returned by whole-context admission checks.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(test)]
pub enum AdmitVerdict {
    /// Sufficient blocks are free now to reserve the sequence's full context window.
    Ok,
    /// The request fits the engine limits, but not enough blocks are currently free.
    Later {
        needed_blocks: usize,
        free_blocks: usize,
    },
    /// The request can never fit on this engine regardless of free capacity.
    Never { reason: String },
}

/// Checked whole-context admission policy with explicit graph-pool headroom accounting.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(test)]
pub struct AdmissionPolicy {
    block_size: usize,
    effective_kv_bytes: u64,
    graph_pool_bytes: u64,
    usable_blocks: usize,
    max_context_tokens: usize,
    max_single_request_blocks: usize,
    max_context_fraction: f64,
}

#[cfg(test)]
impl AdmissionPolicy {
    /// Validates startup capacity rules and constructs an [`AdmissionPolicy`].
    ///
    /// Subtracts `graph_pool_bytes` from `kv_budget_bytes` to compute usable KV blocks,
    /// then refuses startup if `max_context_tokens` requires more than
    /// `max_context_fraction` of usable block capacity.
    pub fn from_config(config: AdmissionConfig) -> Result<Self, EngError> {
        if config.block_size == 0 {
            return Err(EngError::BadRequest(
                "admission block_size must be at least 1".to_string(),
            ));
        }
        if config.bytes_per_block == 0 {
            return Err(EngError::BadRequest(
                "admission bytes_per_block must be at least 1".to_string(),
            ));
        }
        if config.max_context_tokens == 0 {
            return Err(EngError::BadRequest(
                "admission max_context_tokens must be at least 1".to_string(),
            ));
        }
        if !config.max_context_fraction.is_finite()
            || config.max_context_fraction <= 0.0
            || config.max_context_fraction > 1.0
        {
            return Err(EngError::BadRequest(format!(
                "admission max_context_fraction {} must be in (0.0, 1.0]",
                config.max_context_fraction
            )));
        }
        let Some(effective_kv_bytes) = config.kv_budget_bytes.checked_sub(config.graph_pool_bytes)
        else {
            return Err(EngError::MemoryPlan(format!(
                "graph pool headroom ({} bytes) exceeds KV budget ({} bytes)",
                config.graph_pool_bytes, config.kv_budget_bytes
            )));
        };
        let usable_u64 = effective_kv_bytes / config.bytes_per_block;
        let usable_blocks = usize::try_from(usable_u64).map_err(|_| {
            EngError::MemoryPlan("usable KV block count overflows usize".to_string())
        })?;
        if usable_blocks == 0 {
            return Err(EngError::MemoryPlan(format!(
                "effective KV budget ({effective_kv_bytes} bytes after {} bytes graph pool headroom) \
                 holds 0 blocks of {} bytes",
                config.graph_pool_bytes, config.bytes_per_block
            )));
        }
        let max_context_blocks = config.max_context_tokens.div_ceil(config.block_size);
        let max_single_request_blocks =
            ((usable_blocks as f64) * config.max_context_fraction).floor() as usize;
        if max_context_blocks > max_single_request_blocks {
            return Err(EngError::MemoryPlan(format!(
                "max context ({} tokens = {} blocks) exceeds {:.0}% of usable KV capacity \
                 ({} allowed of {} usable blocks after {} bytes graph pool headroom)",
                config.max_context_tokens,
                max_context_blocks,
                config.max_context_fraction * 100.0,
                max_single_request_blocks,
                usable_blocks,
                config.graph_pool_bytes
            )));
        }
        Ok(Self {
            block_size: config.block_size,
            effective_kv_bytes,
            graph_pool_bytes: config.graph_pool_bytes,
            usable_blocks,
            max_context_tokens: config.max_context_tokens,
            max_single_request_blocks,
            max_context_fraction: config.max_context_fraction,
        })
    }

    /// Number of KV blocks required to cover `tokens` positions.
    pub fn blocks_for_tokens(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size)
    }

    /// Effective KV budget remaining after subtracting `graph_pool_bytes`.
    pub fn effective_kv_bytes(&self) -> u64 {
        self.effective_kv_bytes
    }

    /// Reserved graph capture pool headroom in bytes.
    pub fn graph_pool_bytes(&self) -> u64 {
        self.graph_pool_bytes
    }

    /// Total usable KV blocks funded by `effective_kv_bytes`.
    pub fn usable_blocks(&self) -> usize {
        self.usable_blocks
    }

    /// Maximum blocks a single sequence may reserve under the startup capacity fraction.
    pub fn max_single_request_blocks(&self) -> usize {
        self.max_single_request_blocks
    }

    /// Configured maximum context fraction.
    pub fn max_context_fraction(&self) -> f64 {
        self.max_context_fraction
    }

    /// Evaluates whole-context reservation for a request needing
    /// `prompt_tokens + max_output_tokens` positions against `free_blocks`.
    pub fn evaluate(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
        free_blocks: usize,
    ) -> AdmitVerdict {
        if prompt_tokens == 0 {
            return AdmitVerdict::Never {
                reason: "prompt must contain at least 1 token".to_string(),
            };
        }
        let Some(total_tokens) = prompt_tokens.checked_add(max_output_tokens) else {
            return AdmitVerdict::Never {
                reason: "requested context length overflows usize".to_string(),
            };
        };
        if total_tokens > self.max_context_tokens {
            return AdmitVerdict::Never {
                reason: format!(
                    "whole-context reservation ({total_tokens} tokens) exceeds max context ({})",
                    self.max_context_tokens
                ),
            };
        }
        let needed_blocks = self.blocks_for_tokens(total_tokens);
        if needed_blocks > self.max_single_request_blocks {
            return AdmitVerdict::Never {
                reason: format!(
                    "whole-context reservation ({needed_blocks} blocks) exceeds single-request cap ({})",
                    self.max_single_request_blocks
                ),
            };
        }
        if needed_blocks > free_blocks {
            return AdmitVerdict::Later {
                needed_blocks,
                free_blocks,
            };
        }
        AdmitVerdict::Ok
    }
}

/// Quadratic prefill latency model for bounded-latency chunk selection:
/// `cost_ms(q, depth) = a * q + b * q * depth + c`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(test)]
pub struct ChunkBudget {
    /// Linear per-token prefill cost coefficient (milliseconds per query token).
    pub a: f64,
    /// Attention depth scaling coefficient (milliseconds per query token per cached depth token).
    pub b: f64,
    /// Fixed per-chunk dispatch overhead (milliseconds).
    pub c: f64,
}

#[cfg(test)]
impl ChunkBudget {
    /// Creates a new prefill latency model.
    pub const fn new(a: f64, b: f64, c: f64) -> Self {
        Self { a, b, c }
    }

    /// Estimated prefill latency in milliseconds for `q` new tokens at existing context `depth`.
    pub fn cost_ms(&self, q: usize, depth: usize) -> f64 {
        let qf = q as f64;
        let df = depth as f64;
        self.a * qf + self.b * qf * df + self.c
    }

    /// Returns the largest chunk size in `[min_chunk, max_chunk]` whose estimated latency
    /// at `depth` stays within `target_ms`. Always guarantees at least `min_chunk.max(1)`
    /// so prefill always makes forward progress.
    pub fn max_chunk_for_latency(
        &self,
        depth: usize,
        target_ms: f64,
        min_chunk: usize,
        max_chunk: usize,
    ) -> usize {
        let floor = min_chunk.max(1);
        let ceil = max_chunk.max(floor);
        if !target_ms.is_finite() || target_ms <= self.c {
            return floor;
        }
        let slope = self.a + self.b * (depth as f64);
        if !slope.is_finite() || slope <= 0.0 {
            return ceil;
        }
        let budget = target_ms - self.c;
        let raw = (budget / slope).floor();
        if !raw.is_finite() || raw <= floor as f64 {
            return floor;
        }
        let mut candidate = if raw >= ceil as f64 {
            ceil
        } else {
            raw as usize
        };
        while candidate > floor && self.cost_ms(candidate, depth) > target_ms {
            candidate -= 1;
        }
        candidate
    }
}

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

    fn sample_config() -> AdmissionConfig {
        // 120 MiB KV budget minus 20 MiB graph pool = 100 MiB = 100 blocks of 1 MiB.
        // block_size = 16 tokens -> 100 usable blocks; 80% cap = 80 blocks = 1280 tokens.
        AdmissionConfig::with_default_fraction(
            16,
            120 * 1024 * 1024,
            20 * 1024 * 1024,
            1024 * 1024,
            1024, // 64 blocks <= 80 blocks
        )
    }

    #[test]
    fn startup_subtracts_graph_pool_headroom_and_enforces_context_fraction() {
        let policy = AdmissionPolicy::from_config(sample_config()).expect("valid policy");
        assert_eq!(policy.graph_pool_bytes(), 20 * 1024 * 1024);
        assert_eq!(policy.effective_kv_bytes(), 100 * 1024 * 1024);
        assert_eq!(policy.usable_blocks(), 100);
        assert_eq!(policy.max_single_request_blocks(), 80);
        assert_eq!(policy.max_context_fraction(), DEFAULT_MAX_CONTEXT_FRACTION);

        // Max context requiring 81 blocks (> 80% of 100 usable blocks) is refused at startup.
        let mut too_large = sample_config();
        too_large.max_context_tokens = 80 * 16 + 1;
        let err = AdmissionPolicy::from_config(too_large).expect_err("must refuse");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        assert!(err.describe().contains("80%"), "{}", err.describe());

        // Increasing graph_pool_bytes shrinks usable blocks and triggers refusal even for 1024 tokens.
        let mut tight_graph = sample_config();
        tight_graph.graph_pool_bytes = 50 * 1024 * 1024; // 70 usable blocks -> 80% = 56 < 64
        let err = AdmissionPolicy::from_config(tight_graph).expect_err("graph pool headroom");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
    }

    #[test]
    fn startup_rejects_invalid_config_and_graph_pool_exceeding_budget() {
        let mut bad_graph = sample_config();
        bad_graph.graph_pool_bytes = bad_graph.kv_budget_bytes + 1;
        assert!(matches!(
            AdmissionPolicy::from_config(bad_graph),
            Err(EngError::MemoryPlan(_))
        ));

        let mut bad_fraction = sample_config();
        bad_fraction.max_context_fraction = 1.1;
        assert!(matches!(
            AdmissionPolicy::from_config(bad_fraction),
            Err(EngError::BadRequest(_))
        ));

        let mut zero_block = sample_config();
        zero_block.block_size = 0;
        assert!(matches!(
            AdmissionPolicy::from_config(zero_block),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn evaluate_returns_ok_later_and_never_for_whole_context_reservation() {
        let policy = AdmissionPolicy::from_config(sample_config()).expect("policy");
        // 300 prompt + 200 output = 500 tokens -> ceil(500 / 16) = 32 blocks.
        assert_eq!(policy.evaluate(300, 200, 32), AdmitVerdict::Ok);
        assert_eq!(
            policy.evaluate(300, 200, 31),
            AdmitVerdict::Later {
                needed_blocks: 32,
                free_blocks: 31,
            }
        );
        // Exceeds max_context_tokens (1024) -> Never even when all 100 blocks are free.
        assert!(matches!(
            policy.evaluate(900, 200, 100),
            AdmitVerdict::Never { .. }
        ));
        // Empty prompt -> Never.
        assert!(matches!(
            policy.evaluate(0, 10, 100),
            AdmitVerdict::Never { .. }
        ));
        // Overflow -> Never.
        assert!(matches!(
            policy.evaluate(usize::MAX, 1, 100),
            AdmitVerdict::Never { .. }
        ));
    }

    #[test]
    fn chunk_budget_shrinks_monotonically_with_depth_and_honors_latency_target() {
        let model = ChunkBudget::new(0.05, 0.0001, 1.0);
        // At depth 0: 0.05*q + 1.0 <= 11.0 -> q <= 200.
        assert!((model.cost_ms(200, 0) - 11.0).abs() < 1e-9);
        assert_eq!(model.max_chunk_for_latency(0, 11.0, 16, 1024), 200);
        // At depth 500: slope = 0.05 + 0.05 = 0.10 -> q <= 100.
        assert_eq!(model.max_chunk_for_latency(500, 11.0, 16, 1024), 100);
        // At depth 4500: slope = 0.05 + 0.45 = 0.50 -> q <= 20.
        let deep = model.max_chunk_for_latency(4500, 11.0, 16, 1024);
        assert_eq!(deep, 20);
        assert!(model.cost_ms(deep, 4500) <= 11.0);
        // Never drops below min_chunk even when target_ms is tighter than overhead c.
        assert_eq!(model.max_chunk_for_latency(100_000, 0.5, 16, 1024), 16);
        // Respects max_chunk ceiling.
        assert_eq!(model.max_chunk_for_latency(0, 500.0, 16, 256), 256);
    }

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

    /// The attribute lines directly above the first line of `source` containing `needle`.
    fn attributes_above(source: &str, needle: &str) -> String {
        let lines: Vec<&str> = source.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("{needle} is gone; move this pin to its replacement"));
        // Attributes that span lines open with `#[` and close with `]`; walking upward,
        // a closing line is met before its opening line.
        let mut depth: isize = 0;
        let mut start = at;
        for (index, line) in lines[..at].iter().enumerate().rev() {
            let trimmed = line.trim();
            if depth == 0 && !trimmed.starts_with("#[") && !trimmed.ends_with(']') {
                break;
            }
            depth += trimmed.matches(']').count() as isize - trimmed.matches('[').count() as isize;
            start = index;
        }
        lines[start..at].join("\n")
    }

    /// Unwired policy contracts stay compiled for tests only, while the batch
    /// worker consumes the live step-mix, preemption, and counter contracts.
    #[test]
    fn policy_contracts_stay_test_only_while_the_scheduler_consumes_the_counters() {
        let this_file = include_str!("admission.rs");
        let production = this_file.split("\nmod tests {").next().unwrap_or_default();
        for item in [
            "use crate::EngError;",
            "pub const DEFAULT_MAX_CONTEXT_FRACTION",
            "pub struct AdmissionConfig {",
            "impl AdmissionConfig {",
            "pub enum AdmitVerdict {",
            "pub struct AdmissionPolicy {",
            "impl AdmissionPolicy {",
            "pub struct ChunkBudget {",
            "impl ChunkBudget {",
        ] {
            assert!(
                attributes_above(production, item).contains("#[cfg(test)]"),
                "{item} stays behind #[cfg(test)] until the scheduler consumes it"
            );
        }
        let family_modules = include_str!("../family/mod.rs");
        assert!(
            attributes_above(family_modules, "mod step_sessions;").contains("#[cfg(test)]"),
            "family::step_sessions is the staged pool and stays test-only"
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
