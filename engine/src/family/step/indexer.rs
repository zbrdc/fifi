//! The indexer-scored selection of a sparse attention visit.
//!
//! An indexer projects the hidden row into `heads` normed and roped queries and one raw key
//! stream a fraction of the attention's width. Every `ratio` raw keys pool into one block key
//! (their mean, then the norm, then rope at the block's first position); a block's score is the
//! f64 sum over the heads of `max(query . key, 0)`, over `sqrt(head_dim)`. The token attends to
//! the positions of the best `budget / ratio` blocks in ranked order, then to the open tail after
//! the last complete block, which is always attended. Qwen4's reference indexer
//! (`Qwen4MoeTextQSAIndexer` and `select_compression_indices` with its tail) is the source of
//! every rule; Flash-Next's QSA step runs it.

// The scoring that names an indexer is a seam of the gated step layer (see `recipe`); a host
// build reaches only the math and its tests.
#![cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "the sparse scoring of the step layer is staged; its tests call the rest"
    )
)]

use crate::EngError;
use crate::family::math::{dot, expect_len, rms0, rope_half};
use crate::family::spec::IndexerGeometry;

/// The shape an indexer selection runs under: the model's geometry, the norm epsilon and the
/// rotary rule the attention of the visit shares.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexerDims {
    pub(in crate::family) heads: u32,
    pub(in crate::family) head_dim: u32,
    /// Positions per pooled block.
    pub(in crate::family) ratio: u32,
    /// Positions the selection keeps, at least `ratio`.
    pub(in crate::family) budget: u32,
    /// Rotary width of an indexer head: even, at most `head_dim`.
    pub(in crate::family) rotary_dim: u32,
    pub(in crate::family) theta: f32,
    pub(in crate::family) eps: f32,
}

impl IndexerDims {
    #[allow(
        dead_code,
        reason = "the step's sparse visit validates its indexer dims through this once it runs"
    )]
    pub(crate) fn new(
        heads: u32,
        head_dim: u32,
        ratio: u32,
        budget: u32,
        rotary_dim: u32,
        theta: f32,
        eps: f32,
    ) -> Result<Self, EngError> {
        if [heads, head_dim, ratio, budget, rotary_dim].contains(&0) {
            return Err(EngError::Checkpoint("indexer dimension is zero".to_owned()));
        }
        if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(EngError::Checkpoint(format!(
                "indexer rotary dimension {rotary_dim} is invalid"
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(EngError::Checkpoint(
                "indexer rope base is invalid".to_owned(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(EngError::Checkpoint(
                "indexer norm epsilon is invalid".to_owned(),
            ));
        }
        if budget < ratio {
            return Err(EngError::Checkpoint(
                "indexer budget must be at least the pool ratio".to_owned(),
            ));
        }
        Ok(Self {
            heads,
            head_dim,
            ratio,
            budget,
            rotary_dim,
            theta,
            eps,
        })
    }
}

/// The tensors of one layer's indexer, by name: the query projection
/// (`[heads * head_dim, hidden]`), the raw key projection (`[head_dim, hidden]`), and the two
/// head norms. A checkpoint that stores one fused projection takes the shared logical tensor
/// view of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexerNames {
    pub(crate) query: String,
    pub(crate) key: String,
    pub(crate) q_norm: String,
    pub(crate) k_norm: String,
}

impl IndexerNames {
    pub(crate) fn tensors(&self) -> Vec<String> {
        [&self.query, &self.key, &self.q_norm, &self.k_norm]
            .map(Clone::clone)
            .to_vec()
    }
}

/// An indexer under a scoring: what it reads and the geometry it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Indexer {
    pub(crate) names: IndexerNames,
    pub(crate) geometry: IndexerGeometry,
}

impl Indexer {
    pub(crate) fn tensors(&self) -> Vec<String> {
        self.names.tensors()
    }

    /// Its two 2D projections (the norms are 1D).
    pub(crate) fn dense_tensors(&self) -> Vec<String> {
        [&self.names.query, &self.names.key]
            .map(Clone::clone)
            .to_vec()
    }
}

/// The indexer queries of the token at `pos`, one per indexer head: rms0 of the head's slice of
/// the indexer projection row `ip` with the indexer query norm, then rope at `pos`.
pub(crate) fn queries(
    dims: IndexerDims,
    ip: &[f32],
    q_norm: &[f32],
    pos: u32,
) -> Result<Vec<Vec<f32>>, EngError> {
    let idx_dim = dims.head_dim as usize;
    let mut queries = Vec::with_capacity(dims.heads as usize);
    for h in 0..dims.heads as usize {
        let raw = ip
            .get(h * idx_dim..(h + 1) * idx_dim)
            .ok_or_else(|| EngError::BadRequest("indexer projection row is short".to_owned()))?;
        let mut qi = rms0(raw, q_norm, dims.eps)?;
        rope_half(&mut qi, dims.rotary_dim as usize, pos, dims.theta)?;
        queries.push(qi);
    }
    Ok(queries)
}

/// The indexer key of block `b` from its `ratio` raw indexer keys `raw` (`[r][head_dim]`, the
/// block's positions in order): each divided by `ratio` and summed in position order, then rms0
/// with the indexer key norm and rope at the block's first position.
pub(crate) fn block_key(
    dims: IndexerDims,
    raw: &[f32],
    b: usize,
    k_norm: &[f32],
) -> Result<Vec<f32>, EngError> {
    let ratio = dims.ratio as usize;
    let idx_dim = dims.head_dim as usize;
    expect_len(raw, ratio * idx_dim, "indexer block raw keys")?;
    let mut pool = vec![0.0f32; idx_dim];
    for r in 0..ratio {
        for (i, p) in pool.iter_mut().enumerate() {
            *p += raw[r * idx_dim + i] / ratio as f32;
        }
    }
    let mut pk = rms0(&pool, k_norm, dims.eps)?;
    let first = b * ratio;
    let block_pos = u32::try_from(first)
        .map_err(|_| EngError::BadRequest(format!("indexer block position {first} exceeds u32")))?;
    rope_half(&mut pk, dims.rotary_dim as usize, block_pos, dims.theta)?;
    Ok(pk)
}

/// The score of every block completed at `pos` (`b < (pos + 1) / ratio`): the f64 sum over the
/// indexer heads of `max(query . key, 0)`, divided by `sqrt(head_dim)`.
pub(crate) fn block_scores(
    dims: IndexerDims,
    queries: &[Vec<f32>],
    ik: &[f32],
    k_norm: &[f32],
    pos: u32,
) -> Result<Vec<f64>, EngError> {
    let blocks = (pos as usize + 1) / dims.ratio as usize;
    let mut score = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let width = dims.ratio as usize * dims.head_dim as usize;
        let raw = ik
            .get(b * width..(b + 1) * width)
            .ok_or_else(|| EngError::BadRequest(format!("indexer block {b} is not complete")))?;
        let pk = block_key(dims, raw, b, k_norm)?;
        let mut total = 0.0f64;
        for qi in queries {
            total += f64::from(dot(qi, &pk)?).max(0.0);
        }
        score.push(total / (dims.head_dim as f64).sqrt());
    }
    Ok(score)
}

/// The positions the token at `pos` attends to: the `budget / ratio` best blocks by `score`
/// (descending, the lower block first on ties), each as its `ratio` positions in the ranked
/// order, then the open tail of positions after the last completed block.
pub(crate) fn select_positions(
    dims: IndexerDims,
    score: &[f64],
    pos: u32,
) -> Result<Vec<usize>, EngError> {
    let ratio = dims.ratio as usize;
    let visible = pos as usize + 1;
    let blocks = visible / ratio;
    if score.len() != blocks {
        return Err(EngError::BadRequest(format!(
            "indexer selection takes {blocks} block scores, got {}",
            score.len()
        )));
    }
    let tail = blocks * ratio;
    let take = blocks.min(dims.budget as usize / ratio);
    let mut order: Vec<usize> = (0..blocks).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    #[cfg(test)]
    if take > 0 && take < blocks {
        let last = score[order[take - 1]];
        let next = score[order[take]];
        margins::push(pos, (last - next) / last.abs().max(f64::MIN_POSITIVE));
    }
    let mut selected = Vec::new();
    for &block in order.iter().take(take) {
        for r in 0..ratio {
            selected.push(block * ratio + r);
        }
    }
    selected.extend(tail..visible);
    Ok(selected)
}

/// The relative gap between the last block kept and the first dropped, at each selection that
/// drops blocks, so a test can tell a selection that the activation rounding of another
/// implementation may flip from one it cannot.
#[cfg(test)]
pub(crate) mod margins {
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<(u32, f64)>> = const { RefCell::new(Vec::new()) };
    }

    pub(in crate::family) fn push(pos: u32, gap: f64) {
        LOG.with(|log| log.borrow_mut().push((pos, gap)));
    }

    /// The `(position, gap)` pairs recorded since the last take.
    pub(in crate::family) fn take() -> Vec<(u32, f64)> {
        LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(ratio: u32, budget: u32) -> IndexerDims {
        IndexerDims::new(1, 2, ratio, budget, 2, 10_000.0, 1e-6).expect("valid indexer dims")
    }

    #[test]
    fn a_block_scores_against_hand_values_at_the_origin() {
        // Rope at position zero is the identity. The norm is zero-centered (`rms0`: weight
        // one is stored zero), so weights of zero are unit weights. The block's raw keys [2, 0]
        // and [0, 2] pool to [1, 1]; under unit norms that is the block key. The raw query [3, 0]
        // norms to [3 / sqrt(9 / 2), 0], so the dot is 3 / sqrt(9 / 2) and the score, over
        // sqrt(2), is 1.
        let dims = dims(2, 2);
        let norm = [0.0f32, 0.0];
        let queries = queries(dims, &[3.0, 0.0], &norm, 0).expect("queries");
        let ik = [2.0f32, 0.0, 0.0, 2.0];
        let score = block_scores(dims, &queries, &ik, &norm, 1).expect("scores");
        assert_eq!(score.len(), 1);
        assert!((score[0] - 1.0).abs() < 1e-5, "{}", score[0]);
        assert_eq!(
            select_positions(dims, &score, 1).expect("selection"),
            [0, 1]
        );
    }

    #[test]
    fn selection_ranks_by_score_lower_block_first_and_keeps_the_tail() {
        let dims = dims(2, 4);
        assert_eq!(
            select_positions(dims, &[1.0, 3.0, 2.0], 5).expect("selection"),
            [2, 3, 4, 5]
        );
        assert_eq!(
            select_positions(dims, &[3.0, 3.0, 1.0], 5).expect("selection"),
            [0, 1, 2, 3]
        );
        assert_eq!(
            select_positions(dims, &[1.0, 3.0, 2.0], 6).expect("selection"),
            [2, 3, 4, 5, 6]
        );
        assert!(
            select_positions(dims, &[1.0, 3.0], 6).is_err(),
            "the selection takes one score per complete block"
        );
    }

    #[test]
    fn dims_and_geometry_are_validated() {
        assert!(
            IndexerDims::new(1, 2, 2, 2, 3, 10_000.0, 1e-6).is_err(),
            "odd rope"
        );
        assert!(
            IndexerDims::new(1, 2, 2, 2, 4, 10_000.0, 1e-6).is_err(),
            "wide rope"
        );
        assert!(
            IndexerDims::new(1, 2, 2, 1, 2, 10_000.0, 1e-6).is_err(),
            "budget"
        );
        assert!(
            IndexerDims::new(0, 2, 2, 2, 2, 10_000.0, 1e-6).is_err(),
            "zero"
        );
        IndexerGeometry {
            heads: 4,
            key_heads: 1,
            head_dim: 128,
            ratio: 4,
            budget: 2048,
        }
        .validate()
        .expect("Qwen4's geometry");
        assert!(
            IndexerGeometry {
                heads: 4,
                key_heads: 2,
                head_dim: 128,
                ratio: 4,
                budget: 2048,
            }
            .validate()
            .is_err(),
            "the reference pools one key head"
        );
    }
}
