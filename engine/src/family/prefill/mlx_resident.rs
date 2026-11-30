//! Portable chunk and expert-pair planning for resident MLX prefill.
//!
//! Sorts `(token, choice)` pairs by expert for `gather_qmm_sorted`, computes the inverse
//! permutation back to token-major order, bounds DeltaNet sub-chunk retirement, and prices the
//! score-capped chunk workspace. Pure functions with no native MLX calls.

use crate::{
    EngError,
    family::{
        mem::mlx_kv_plan::SCORE_BUDGET_BYTES,
        prefill::mlx::{self, PREFILL_RETIRE_CAP},
        route::Routed,
    },
};
#[cfg(test)]
use mlx::RETIRE_CAP_BASE;

/// Pairs of one chunk in expert order (`p = t * top_k + j`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PairPlan {
    /// Expert of each sorted pair, ascending.
    pub(crate) experts: Vec<u32>,
    pub(crate) tokens: Vec<u32>,
    pub(crate) gates: Vec<f32>,
    /// Position in the sorted lists for each token-major pair `p`.
    pub(crate) inverse: Vec<u32>,
}

fn bad(message: &str) -> EngError {
    EngError::BadRequest(format!("q36 prefill plan: {message}"))
}

/// Sorts the pairs of `rows` by expert while preserving token-major tie order.
pub(crate) fn pair_plan(
    rows: &[Routed],
    top_k: usize,
    experts: usize,
) -> Result<PairPlan, EngError> {
    if rows.is_empty() || top_k == 0 {
        return Err(bad("a chunk needs a row and a choice"));
    }
    let mut pairs: Vec<(usize, u32, usize, f32)> =
        Vec::with_capacity(rows.len().saturating_mul(top_k));
    for (token, row) in rows.iter().enumerate() {
        if row.indices.len() != top_k || row.weights.len() != top_k {
            return Err(bad("a row does not hold top-k choices"));
        }
        for (&expert, &gate) in row.indices.iter().zip(&row.weights) {
            if !usize::try_from(expert).is_ok_and(|e| e < experts) {
                return Err(bad("an expert is outside the stack"));
            }
            pairs.push((pairs.len(), expert, token, gate));
        }
    }
    pairs.sort_by_key(|pair| pair.1);
    let mut plan = PairPlan {
        experts: Vec::with_capacity(pairs.len()),
        tokens: Vec::with_capacity(pairs.len()),
        gates: Vec::with_capacity(pairs.len()),
        inverse: vec![0; pairs.len()],
    };
    for (position, &(pair, expert, token, gate)) in pairs.iter().enumerate() {
        plan.experts.push(expert);
        plan.tokens
            .push(u32::try_from(token).map_err(|_| bad("token row exceeds u32"))?);
        plan.gates.push(gate);
        let slot = plan
            .inverse
            .get_mut(pair)
            .ok_or_else(|| bad("pair is missing"))?;
        *slot = u32::try_from(position).map_err(|_| bad("pair position exceeds u32"))?;
    }
    Ok(plan)
}

/// Verifies that `experts` is non-decreasing as required by `gather_qmm_sorted`.
pub(crate) fn require_sorted_experts(experts: &[u32]) -> Result<(), EngError> {
    if experts.is_sorted() {
        Ok(())
    } else {
        Err(EngError::BadRequest(
            "moe prefill: the expert pairs are not sorted".into(),
        ))
    }
}

/// Retired bytes of one chunk token in one DeltaNet layer (`3 * VH * KD * VD * 4`).
pub(crate) fn delta_retire_per_token(
    value_heads: u32,
    key_dim: u32,
    value_dim: u32,
) -> Result<u64, EngError> {
    mlx::delta_retire_per_token(value_heads, key_dim, value_dim)
        .ok_or_else(|| bad("delta retire bytes are zero or overflow"))
}

/// Tokens per DeltaNet sub-chunk: `floor((cap - 64 MiB) / per_token)` clamped to `1..=rows`.
pub(crate) fn delta_subchunk(rows: u32, cap: u64, per_token: u64) -> Result<u32, EngError> {
    mlx::delta_subchunk(rows, cap, per_token)
        .ok_or_else(|| bad("a sub-chunk needs positive rows and bytes per token"))
}

const PLAN_PER_TOKEN: u64 = 1 << 20;
const SCORE_COPIES: u64 = 2;
const PLAN_FIXED: u64 = 100_000_000;

/// Admission cost of a resident-expert MLX prefill chunk with depth-capped attention scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkCost {
    pub(crate) per_token: u64,
    pub(crate) activation_per_token: u64,
    pub(crate) score_per_token: u64,
    pub(crate) score_cap: u64,
    pub(crate) fixed: u64,
}

impl ChunkCost {
    pub(crate) fn new(heads_q: u64, positions: u32) -> Result<Self, EngError> {
        let overflow = || EngError::MemoryPlan("q36 prefill cost overflows u64".into());
        let scores = SCORE_COPIES
            .checked_mul(heads_q)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(u64::from(positions)))
            .ok_or_else(overflow)?;
        Ok(Self {
            per_token: PLAN_PER_TOKEN.checked_add(scores).ok_or_else(overflow)?,
            activation_per_token: PLAN_PER_TOKEN,
            score_per_token: scores,
            score_cap: SCORE_COPIES
                .checked_mul(SCORE_BUDGET_BYTES)
                .ok_or_else(overflow)?,
            fixed: PLAN_FIXED
                .checked_add(PREFILL_RETIRE_CAP)
                .ok_or_else(overflow)?,
        })
    }

    pub(crate) fn workspace(&self, rows: u32) -> Result<u64, EngError> {
        let overflow = || EngError::MemoryPlan("q36 prefill workspace overflows u64".into());
        let rows = u64::from(rows);
        let activations = rows
            .checked_mul(self.activation_per_token)
            .ok_or_else(overflow)?;
        let scores = rows
            .checked_mul(self.score_per_token)
            .ok_or_else(overflow)?
            .min(self.score_cap);
        activations
            .checked_add(scores)
            .and_then(|n| n.checked_add(self.fixed))
            .ok_or_else(overflow)
    }
}

/// Terms charged by one resident MLX prefill admission, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillTerms {
    pub(crate) budget: u64,
    pub(crate) weights: u64,
    pub(crate) session_reserve: u64,
}

impl PrefillTerms {
    pub(crate) fn remaining(&self) -> u64 {
        self.budget
            .saturating_sub(self.weights)
            .saturating_sub(self.session_reserve)
    }
}

impl std::fmt::Display for PrefillTerms {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(out, "budget_bytes={}", self.budget)?;
        writeln!(out, "weights_bytes={}", self.weights)?;
        writeln!(out, "session_reserve_bytes={}", self.session_reserve)?;
        writeln!(out, "remaining_bytes={}", self.remaining())
    }
}

/// Result of one resident MLX prefill admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillPlan {
    pub(crate) chunk: Option<u32>,
    pub(crate) terms: PrefillTerms,
}

/// Largest candidate chunk of at most `max_rows` rows whose workspace fits `remaining`.
pub(crate) fn admitted_chunk(
    cost: &ChunkCost,
    remaining: u64,
    max_rows: u32,
) -> Result<Option<u32>, EngError> {
    if max_rows == 0 {
        return Err(bad("the largest chunk must exceed zero rows"));
    }
    mlx::admitted_chunk(max_rows, remaining, |rows| cost.workspace(rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn routed(choices: &[(u32, f32)]) -> Routed {
        Routed {
            indices: choices.iter().map(|c| c.0).collect(),
            weights: choices.iter().map(|c| c.1).collect(),
        }
    }

    #[test]
    fn pairs_sort_by_expert_and_ties_keep_token_order() {
        let rows = [
            routed(&[(2, 0.6), (0, 0.4)]),
            routed(&[(1, 0.5), (2, 0.5)]),
            routed(&[(0, 0.7), (1, 0.3)]),
        ];
        let plan = pair_plan(&rows, 2, 4).unwrap();
        assert_eq!(plan.experts, [0, 0, 1, 1, 2, 2]);
        assert_eq!(plan.tokens, [0, 2, 1, 2, 0, 1]);
        assert_eq!(plan.gates, [0.4, 0.7, 0.5, 0.3, 0.6, 0.5]);
        assert_eq!(plan.inverse, [4, 0, 2, 5, 1, 3]);
    }

    #[test]
    fn the_inverse_restores_token_major_order_at_real_sizes() {
        let mut seed = 12_345u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) % 256
        };
        let (top_k, count) = (8usize, 64usize);
        let rows: Vec<Routed> = (0..count)
            .map(|t| {
                let mut chosen: Vec<u32> = Vec::new();
                while chosen.len() < top_k {
                    let e = next();
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                Routed {
                    weights: (0..top_k).map(|j| (t * 8 + j) as f32).collect(),
                    indices: chosen,
                }
            })
            .collect();
        let plan = pair_plan(&rows, top_k, 256).unwrap();
        assert_eq!(plan.experts.len(), count * top_k);
        for at in 1..plan.experts.len() {
            let (e0, e1) = (plan.experts[at - 1], plan.experts[at]);
            let (t0, t1) = (plan.tokens[at - 1], plan.tokens[at]);
            assert!(e0 <= e1, "experts ascend at {at}");
            assert!(e0 < e1 || t0 < t1, "tokens ascend inside expert at {at}");
        }
        for (t, row) in rows.iter().enumerate() {
            for j in 0..top_k {
                let sorted = plan.inverse[t * top_k + j] as usize;
                assert_eq!(plan.experts[sorted], row.indices[j], "expert of ({t}, {j})");
                assert_eq!(plan.tokens[sorted] as usize, t, "token of ({t}, {j})");
                assert_eq!(plan.gates[sorted], row.weights[j], "gate of ({t}, {j})");
            }
        }
    }

    #[test]
    fn the_order_check_passes_sorted_and_empty_and_fails_one_inversion() {
        assert!(
            require_sorted_experts(&[0, 1, 1, 3, 5]).is_ok(),
            "a sorted slice passes"
        );
        assert!(
            require_sorted_experts(&[]).is_ok(),
            "the empty slice passes"
        );
        let failed = require_sorted_experts(&[0, 2, 1]);
        assert!(
            matches!(&failed, Err(EngError::BadRequest(m)) if m.starts_with("moe prefill:")),
            "one inversion is a bad request that names the moe prefill, got {:?}",
            failed
        );
    }

    #[test]
    fn the_imported_pair_plan_satisfies_the_order_check() {
        let rows = [routed(&[(2, 0.6), (1, 0.4)]), routed(&[(0, 0.7), (3, 0.3)])];
        let plan = pair_plan(&rows, 2, 4).unwrap();
        assert_eq!(plan.experts, [0, 1, 2, 3]);
        assert!(require_sorted_experts(&plan.experts).is_ok());
    }

    #[test]
    fn a_bad_route_is_rejected() {
        let good = routed(&[(1, 0.5), (2, 0.5)]);
        let cases = [
            ("empty chunk", pair_plan(&[], 2, 4)),
            ("zero top-k", pair_plan(std::slice::from_ref(&good), 0, 4)),
            (
                "one choice too many",
                pair_plan(&[routed(&[(1, 0.4), (2, 0.3), (3, 0.3)])], 2, 4),
            ),
            (
                "one weight too few",
                pair_plan(
                    &[Routed {
                        indices: vec![1, 2],
                        weights: vec![1.0],
                    }],
                    2,
                    4,
                ),
            ),
            (
                "expert at the stack size",
                pair_plan(&[routed(&[(1, 0.5), (4, 0.5)])], 2, 4),
            ),
        ];
        for (what, result) in cases {
            assert!(
                matches!(&result, Err(EngError::BadRequest(m)) if m.contains("q36 prefill plan")),
                "{what}: {result:?}"
            );
        }
    }

    #[test]
    fn the_delta_sub_chunk_follows_the_retire_room() {
        assert_eq!(delta_retire_per_token(32, 128, 128).unwrap(), 6_291_456);
        assert_eq!(
            PREFILL_RETIRE_CAP - RETIRE_CAP_BASE,
            469_762_048,
            "room above the base"
        );
        assert_eq!(
            delta_subchunk(512, PREFILL_RETIRE_CAP, 6_291_456).unwrap(),
            74
        );
        assert_eq!(
            delta_subchunk(50, PREFILL_RETIRE_CAP, 6_291_456).unwrap(),
            50
        );
        assert_eq!(delta_subchunk(512, RETIRE_CAP_BASE, 6_291_456).unwrap(), 1);
        assert_eq!(delta_subchunk(512, 0, 6_291_456).unwrap(), 1);
        assert!(delta_subchunk(0, PREFILL_RETIRE_CAP, 1).is_err());
        assert!(delta_subchunk(1, PREFILL_RETIRE_CAP, 0).is_err());
        assert!(delta_retire_per_token(0, 128, 128).is_err());
        assert!(delta_retire_per_token(u32::MAX, u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn the_score_term_of_a_chunk_is_capped_at_the_depth_budget() {
        let shipped = ChunkCost::new(16, 32_768).unwrap();
        let deep = ChunkCost::new(16, 262_144).unwrap();
        assert_eq!(shipped.score_per_token, 4_194_304);
        assert_eq!(deep.score_per_token, 33_554_432);
        assert_eq!(deep.score_cap, 1_073_741_824);
        assert_eq!(deep.fixed, 636_870_912);
        assert_eq!(shipped.workspace(256).unwrap(), 1_979_048_192);
        assert_eq!(deep.workspace(256).unwrap(), 1_979_048_192);
        assert_eq!(deep.workspace(64).unwrap(), 1_777_721_600);
        assert_eq!(deep.workspace(16).unwrap(), 1_190_519_040);
        assert_eq!(
            shipped.workspace(256).unwrap(),
            256 * shipped.per_token + shipped.fixed
        );
    }

    #[test]
    fn a_deep_context_limit_still_admits_a_full_chunk() {
        let deep = ChunkCost::new(16, 262_144).unwrap();
        assert_eq!(
            admitted_chunk(&deep, 1_979_048_192, 256).unwrap(),
            Some(256)
        );
        assert_eq!(
            admitted_chunk(&deep, 1_979_048_191, 256).unwrap(),
            Some(128)
        );
        assert_eq!(deep.workspace(128).unwrap(), 1_844_830_464);
        assert_eq!(admitted_chunk(&deep, 1_190_519_040, 256).unwrap(), Some(16));
    }
}
