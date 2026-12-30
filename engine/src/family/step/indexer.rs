//! The indexer-scored selection of a sparse attention visit.
//!
//! An indexer projects the hidden row into `heads` normed and roped queries and one raw key stream.
//! That stream is a fraction of the attention's width. Every `ratio` raw keys pool into one block
//! key: their mean, then the norm, then rope at the block's first position. A block's score is the
//! f64 sum over the heads of `max(query . key, 0)`, over `sqrt(head_dim)`. The token attends to the
//! positions of the best `budget / ratio` blocks in ranked order. It then attends to the open tail
//! after the last complete block, which is always attended. [`read_selected`] is the attention over
//! those positions. Qwen4's reference indexer (`Qwen4MoeTextQSAIndexer`
//! and `select_compression_indices` with its tail) is the source of every rule. Flash-Next's QSA
//! step runs it.

// The scoring that names an indexer is a seam of the gated step layer (see `recipe`); a host
// build reaches only the math and its tests.
#![cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the plain build reaches the indexer's math through its tests; a device build \
                  runs it through the step's sparse visit"
    )
)]

use crate::EngError;
use crate::family::math::{dot, expect_len, rms0, rope_half, sigmoid};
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

    /// The dims of a checkpoint's `geometry` under the attention of `dims`: the indexer takes the
    /// attention's rotary rule (its width, theta and epsilon) over its own heads.
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn of(
        geometry: &IndexerGeometry,
        dims: super::attend::Dims,
    ) -> Result<Self, EngError> {
        Self::new(
            geometry.heads,
            geometry.head_dim,
            geometry.ratio,
            geometry.budget,
            u32::try_from(dims.rot_dims).map_err(|_| {
                EngError::BadRequest("attention rotary width exceeds u32".to_owned())
            })?,
            dims.freq_base,
            dims.eps,
        )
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

/// The indexer queries of the token at `pos`, one per indexer head. Each query is rms0 of the
/// head's slice of the indexer projection row `ip` with the indexer query norm, then rope at `pos`.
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
/// block's positions in order). Each key is divided by `ratio` and summed in position order, then
/// rms0 with the indexer key norm and rope at the block's first position.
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

/// The positions the token at `pos` attends to. First come the `budget / ratio` best blocks by
/// `score` (descending, the lower block first on ties), each as its `ratio` positions in the ranked
/// order. Then comes the open tail of positions after the last completed block.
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

/// The receipt of one selection: what the geometry asked for, what the position offered
/// and what the token attends to. The budget is the geometry's, in positions. The capacity is the
/// blocks it holds (`budget / ratio`), which no selection exceeds. The visible blocks are the
/// complete ones at the position, the groups the selection chose among.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the device visit's observer reports the three figures (S5.3c's device arm)"
    )
)]
pub(crate) struct Receipt {
    pub(crate) budget: usize,
    pub(crate) capacity: usize,
    pub(crate) visible: usize,
    /// The positions kept: each kept block's `ratio` positions in ranked order, then the open
    /// tail after the last complete block.
    pub(crate) positions: Vec<usize>,
}

/// The selection of the token at `pos` with its receipt. The function computes the indexer
/// queries of its projection row `ip` ([`queries`]). It scores every complete block of the
/// indexer keys `ik` (`[position][head_dim]`, one raw key per cached position, [`block_scores`]).
/// It then returns the receipt with the positions kept ([`select_positions`]).
pub(crate) fn select(
    dims: IndexerDims,
    ip: &[f32],
    q_norm: &[f32],
    ik: &[f32],
    k_norm: &[f32],
    pos: u32,
) -> Result<Receipt, EngError> {
    let queries = queries(dims, ip, q_norm, pos)?;
    let score = block_scores(dims, &queries, ik, k_norm, pos)?;
    let positions = select_positions(dims, &score, pos)?;
    let ratio = dims.ratio as usize;
    Ok(Receipt {
        budget: dims.budget as usize,
        capacity: dims.budget as usize / ratio,
        visible: (pos as usize + 1) / ratio,
        positions,
    })
}

/// The widths of the attention that reads the selected positions, with its rotary rule. The query
/// and gate projection is `[heads][head_dim | head_dim]`. The keys and values have `kv_heads`
/// heads. `scale` multiplies every score, and `eps` is the norm's. The rope (`rotary_dim`, `theta`)
/// is the rule the indexer's own shares.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionDims {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub eps: f32,
    pub rotary_dim: usize,
    pub theta: f32,
}

/// The attention of the token at `pos` over the cache positions `selected`, in their order. It uses
/// the query and gate projection `qp` (`[heads][head_dim | head_dim]`) with the query norm
/// `q_norm`. It attends against `kv`, the key and value planes `[position][kv_heads][head_dim]`.
/// Returns `[heads][head_dim]`, the input of the output projection.
pub(crate) fn read_selected(
    dims: AttentionDims,
    qp: &[f32],
    q_norm: &[f32],
    kv: (&[f32], &[f32]),
    selected: &[usize],
    pos: u32,
) -> Result<Vec<f32>, EngError> {
    let (keys, values) = kv;
    let (heads, kv_heads, head_dim) = (dims.heads, dims.kv_heads, dims.head_dim);
    expect_len(q_norm, head_dim, "sparse attention query norm")?;
    if kv_heads == 0 || heads % kv_heads != 0 {
        return Err(EngError::BadRequest(format!(
            "sparse attention has {heads} query heads over {kv_heads} kv heads"
        )));
    }
    if selected.is_empty() {
        return Err(EngError::BadRequest(format!(
            "sparse attention at position {pos} selects no position"
        )));
    }
    let rep = heads / kv_heads;
    let mut out = Vec::with_capacity(heads * head_dim);
    for h in 0..heads {
        let qraw = qp
            .get(h * 2 * head_dim..(h + 1) * 2 * head_dim)
            .ok_or_else(|| {
                EngError::BadRequest("sparse attention query projection is short".to_owned())
            })?;
        let mut qh = rms0(&qraw[..head_dim], q_norm, dims.eps)?;
        rope_half(&mut qh, dims.rotary_dim, pos, dims.theta)?;
        let g = h / rep;
        let mut scores = Vec::with_capacity(selected.len());
        for &j in selected {
            scores.push(
                dot(&qh, kv_row(keys, (j * kv_heads + g) * head_dim, head_dim)?)? * dims.scale,
            );
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut o = vec![0.0f32; head_dim];
        for (&e, &j) in exps.iter().zip(selected) {
            let w = e / sum;
            let value = kv_row(values, (j * kv_heads + g) * head_dim, head_dim)?;
            for (o, v) in o.iter_mut().zip(value) {
                *o += w * v;
            }
        }
        for (o, gate) in o.iter_mut().zip(&qraw[head_dim..]) {
            *o *= sigmoid(*gate);
        }
        out.extend_from_slice(&o);
    }
    Ok(out)
}

/// The `len` cached values from `at` on, refused for a shorter plane.
fn kv_row(plane: &[f32], at: usize, len: usize) -> Result<&[f32], EngError> {
    plane
        .get(at..at + len)
        .ok_or_else(|| EngError::BadRequest(format!("sparse attention plane holds no row at {at}")))
}

/// The relative gap between the last block kept and the first dropped, at each selection that drops
/// blocks. A test uses it to tell a selection that another implementation's activation rounding may
/// flip from one it cannot.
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

    /// The reference's record (`engine/testdata/qwen4/indexer-parity.bin`, written by
    /// `qualification/qwen4-indexer-fixture/make_fixture.py` from the reference's own
    /// forward): `QWEN4IDX`, the header's length, the JSON header, then the arrays the
    /// header lists as little-endian f32 or i32.
    struct Record<'a> {
        header: serde_json::Value,
        bytes: &'a [u8],
    }

    impl<'a> Record<'a> {
        fn parse(bytes: &'a [u8]) -> Self {
            assert_eq!(&bytes[..8], b"QWEN4IDX", "the record's magic");
            let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let header = serde_json::from_slice(&bytes[12..12 + header_len]).expect("the header");
            let record = Self { header, bytes };
            let width: usize = record.header["arrays"]
                .as_array()
                .expect("the arrays")
                .iter()
                .map(|array| record.width(array))
                .sum();
            assert_eq!(
                12 + header_len + width,
                bytes.len(),
                "no bytes past the arrays"
            );
            record
        }

        /// The bytes of one array of the header.
        fn width(&self, array: &serde_json::Value) -> usize {
            4 * array["shape"]
                .as_array()
                .expect("the shape")
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .product::<usize>()
        }

        /// The array `name` as raw little-endian words.
        fn raw(&self, name: &str) -> &'a [u8] {
            let header_len = u32::from_le_bytes(self.bytes[8..12].try_into().unwrap()) as usize;
            let mut at = 12 + header_len;
            for array in self.header["arrays"].as_array().expect("the arrays") {
                let width = self.width(array);
                if array["name"] == name {
                    return &self.bytes[at..at + width];
                }
                at += width;
            }
            panic!("the record has no array {name}")
        }

        fn f32(&self, name: &str) -> Vec<f32> {
            self.raw(name)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        }

        fn i32(&self, name: &str) -> Vec<i32> {
            self.raw(name)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| i32::from_le_bytes(*word))
                .collect()
        }

        fn number(&self, path: &str) -> f64 {
            self.header
                .pointer(path)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or_else(|| panic!("the record has no number at {path}"))
        }

        fn case(&self, case: &str, key: &str) -> usize {
            self.header["cases"][case][key].as_u64().unwrap() as usize
        }
    }

    const RECORD: &[u8] = include_bytes!("../../../testdata/qwen4/indexer-parity.bin");

    /// The record's case under the shared dims: the model's geometry, the model's rotary
    /// width and theta, the case's budget.
    fn record_dims(record: &Record<'_>, case: &str) -> IndexerDims {
        IndexerDims::new(
            record.number("/config/indexer_n_heads") as u32,
            record.number("/config/indexer_head_dim") as u32,
            record.number("/config/indexer_compress_ratio") as u32,
            record.case(case, "budget") as u32,
            record.number("/rotary_width") as u32,
            record.number("/rope/rope_theta") as f32,
            record.number("/config/rms_norm_eps") as f32,
        )
        .expect("the reference's geometry")
    }

    /// Whether two roped rows agree: over the rotary width the two implementations form
    /// the angle by different f32 operations (a division against a reciprocal and a
    /// product), so the angle differs by a few ulps of a `pos`-sized value and the element
    /// `a cos - b sin`, beside the norm's own 1e-5, by up to `(|a| + |b|) pos 4e-7`; the
    /// rest of the row is the norm's 1e-5. `pre` is the row before the rope.
    fn close_rope(
        got: &[f32],
        expected: &[f32],
        pre: &[f32],
        pos: usize,
        dims: IndexerDims,
    ) -> bool {
        let half = dims.rotary_dim as usize / 2;
        got.len() == expected.len()
            && got.len() == pre.len()
            && got
                .iter()
                .zip(expected)
                .zip(pre)
                .enumerate()
                .all(|(i, ((x, y), a))| {
                    let bound = if i < dims.rotary_dim as usize {
                        let partner = if i < half { i + half } else { i - half };
                        1e-5 + (a.abs() + pre[partner].abs()) * pos as f32 * 4e-7
                    } else {
                        1e-5
                    };
                    (x - y).abs() <= bound
                })
    }

    /// The positions of a selection row of the record: its entries that are not padding.
    fn positions(row: &[i32]) -> Vec<usize> {
        row.iter()
            .filter_map(|&p| usize::try_from(p).ok())
            .collect()
    }

    #[test]
    fn the_shared_math_matches_the_reference_indexer_at_every_token() {
        let record = Record::parse(RECORD);
        let dims = record_dims(&record, "a");
        let (heads, head_dim, ratio) = (
            dims.heads as usize,
            dims.head_dim as usize,
            dims.ratio as usize,
        );
        let (tokens, blocks) = (record.case("a", "tokens"), record.case("a", "blocks"));
        let q_norm = record.f32("a.q_norm");
        let k_norm = record.f32("a.k_norm");
        let qk = record.f32("a.qk");
        let row = qk.len() / tokens;
        assert_eq!(
            row,
            (heads + 1) * head_dim,
            "four query heads, one key head"
        );
        // The raw key stream is the key head's slice of every projected row.
        let ik: Vec<f32> = (0..tokens)
            .flat_map(|t| {
                qk[t * row + heads * head_dim..(t + 1) * row]
                    .iter()
                    .copied()
            })
            .collect();
        let reference_q = record.f32("a.q");
        let reference_k = record.f32("a.k");
        let reference_scores = record.f32("a.scores");
        assert_eq!(reference_scores.len(), tokens * blocks);
        // The reference pools the incomplete last group too (zero-padded), and scores it;
        // only complete groups are visible to a selection.
        assert_eq!(blocks, tokens.div_ceil(ratio));
        let complete = tokens / ratio;
        let selected = record.i32("a.selected");
        let selected_row = selected.len() / tokens;

        for b in 0..complete {
            let raw = &ik[b * ratio * head_dim..(b + 1) * ratio * head_dim];
            let key = block_key(dims, raw, b, &k_norm).expect("block key");
            let expected = &reference_k[b * head_dim..(b + 1) * head_dim];
            let mut pool = vec![0.0f32; head_dim];
            for r in 0..ratio {
                for (i, p) in pool.iter_mut().enumerate() {
                    *p += raw[r * head_dim + i] / ratio as f32;
                }
            }
            let pre = rms0(&pool, &k_norm, dims.eps).expect("the pooled key before rope");
            assert!(
                close_rope(&key, expected, &pre, b * ratio, dims),
                "block {b}: {key:?} against {expected:?}"
            );
        }
        let mut worst = 0.0f32;
        for pos in 0..tokens {
            let ip = &qk[pos * row..(pos + 1) * row];
            let token_queries = queries(dims, ip, &q_norm, pos as u32).expect("queries");
            for h in 0..heads {
                let expected =
                    &reference_q[(pos * heads + h) * head_dim..(pos * heads + h + 1) * head_dim];
                let pre = rms0(&ip[h * head_dim..(h + 1) * head_dim], &q_norm, dims.eps)
                    .expect("the query before rope");
                assert!(
                    close_rope(&token_queries[h], expected, &pre, pos, dims),
                    "token {pos} head {h}: {:?} against {expected:?}",
                    token_queries[h]
                );
            }
            let score =
                block_scores(dims, &token_queries, &ik, &k_norm, pos as u32).expect("scores");
            assert_eq!(score.len(), (pos + 1) / ratio);
            for b in 0..score.len() {
                let expected = f64::from(reference_scores[pos * blocks + b]);
                let error = ((score[b] - expected) / expected.abs().max(1e-30)).abs();
                worst = worst.max(error as f32);
            }
            let selection = select_positions(dims, &score, pos as u32).expect("selection");
            let expected = positions(&selected[pos * selected_row..(pos + 1) * selected_row]);
            assert_eq!(selection, expected, "token {pos}");
        }
        assert!(worst < 1e-4, "the worst relative score error is {worst}");
        // A boundary that is not a tie of zero-scored blocks keeps a gap no rounding of the
        // shared math closes; a tie is resolved by the shared rule, the lower block first,
        // as the reference's deterministic mode resolves it.
        let boundaries = margins::take();
        for (_, gap) in &boundaries {
            assert!(
                *gap == 0.0 || *gap > 10.0 * f64::from(worst),
                "boundary gap {gap} against the score error {worst}"
            );
        }
        report(|| {
            let min_gap = boundaries
                .iter()
                .map(|(_, gap)| *gap)
                .filter(|gap| *gap > 0.0)
                .fold(f64::INFINITY, f64::min);
            let ties = boundaries.iter().filter(|(_, gap)| *gap == 0.0).count();
            format!(
                "indexer case a over {tokens} tokens: score error {worst:e} relative; {} boundaries, min non-tie gap {min_gap:e}, {ties} zero ties",
                boundaries.len()
            )
        });
    }

    /// The record's attention pass under the shared attention dims: the model's heads and
    /// width, the scale as the production code forms it, the norm epsilon and the indexer's
    /// rotary rule.
    fn record_attention_dims(record: &Record<'_>) -> AttentionDims {
        let indexer = record_dims(record, "a");
        AttentionDims {
            heads: record.number("/attention/heads") as usize,
            kv_heads: record.number("/attention/kv_heads") as usize,
            head_dim: record.number("/attention/head_dim") as usize,
            scale: 1.0 / (record.number("/attention/head_dim") as f32).sqrt(),
            eps: indexer.eps,
            rotary_dim: indexer.rotary_dim as usize,
            theta: indexer.theta,
        }
    }

    /// Flash-Next's read before S5.3a: the score is the dot over the square root of the width;
    /// everything else is the shared read's.
    fn previous_read(
        dims: AttentionDims,
        qp: &[f32],
        q_norm: &[f32],
        kv: (&[f32], &[f32]),
        selected: &[usize],
        pos: u32,
    ) -> Result<Vec<f32>, EngError> {
        let (keys, values) = kv;
        let (heads, kv_heads, head_dim) = (dims.heads, dims.kv_heads, dims.head_dim);
        let rep = heads / kv_heads;
        let scale = (head_dim as f32).sqrt();
        let mut out = Vec::with_capacity(heads * head_dim);
        for h in 0..heads {
            let qraw = &qp[h * 2 * head_dim..(h + 1) * 2 * head_dim];
            let mut qh = rms0(&qraw[..head_dim], q_norm, dims.eps)?;
            rope_half(&mut qh, dims.rotary_dim, pos, dims.theta)?;
            let g = h / rep;
            let mut scores = Vec::with_capacity(selected.len());
            for &j in selected {
                scores.push(
                    dot(&qh, kv_row(keys, (j * kv_heads + g) * head_dim, head_dim)?)? / scale,
                );
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut oh = vec![0.0f32; head_dim];
            for (&e, &j) in exps.iter().zip(selected) {
                let w = e / sum;
                let value = kv_row(values, (j * kv_heads + g) * head_dim, head_dim)?;
                for (o, v) in oh.iter_mut().zip(value) {
                    *o += w * v;
                }
            }
            for (o, gate) in oh.iter_mut().zip(&qraw[head_dim..]) {
                *o *= sigmoid(*gate);
            }
            out.extend_from_slice(&oh);
        }
        Ok(out)
    }

    /// A figure of the arithmetic qualification, printed when `QWEN4_ARITHMETIC_REPORT` is
    /// set, for the plan's record.
    fn report(line: impl FnOnce() -> String) {
        if std::env::var_os("QWEN4_ARITHMETIC_REPORT").is_some() {
            eprintln!("qwen4 arithmetic: {}", line());
        }
    }

    /// The record's attention pass (version 2): the reference's own attention class over the
    /// case's tokens with its indexer. The shared read is Flash-Next's previous read bitwise
    /// and the device's scale bitwise, because the model's width makes the scale a power of two;
    /// against the reference, the softmax weights, the gated output, the indexer scores and
    /// every selection agree within the dot's order of accumulation.
    #[test]
    fn the_attention_pass_agrees_with_the_reference_and_is_bitwise_its_previous_arithmetic() {
        let record = Record::parse(RECORD);
        let dims = record_attention_dims(&record);
        let indexer = record_dims(&record, "a");
        let tokens = record.case("a", "tokens");
        let (heads, kv_heads, head_dim) = (dims.heads, dims.kv_heads, dims.head_dim);
        let (idx_heads, idx_dim) = (indexer.heads as usize, indexer.head_dim as usize);
        let qp = record.f32("a.attn.qp");
        let q_norm = record.f32("a.attn.q_norm");
        let iq_norm = record.f32("a.attn.iq_norm");
        let ik_norm = record.f32("a.attn.ik_norm");
        let keys = record.f32("a.attn.k");
        let values = record.f32("a.attn.v");
        let reference_q = record.f32("a.attn.iq");
        let reference_attention_q = record.f32("a.attn.q");
        let reference_scores = record.f32("a.attn.scores");
        let selected = record.i32("a.attn.selected");
        let selected_row = selected.len() / tokens;
        let reference_weights = record.f32("a.attn.weights");
        let reference_out = record.f32("a.attn.out");
        let blocks = reference_scores.len() / tokens;
        assert_eq!(qp.len(), tokens * heads * 2 * head_dim);
        assert_eq!(keys.len(), tokens * kv_heads * head_dim);
        assert_eq!(reference_out.len(), tokens * heads * head_dim);
        let qk = record.f32("a.attn.ik");
        let row = qk.len() / tokens;
        assert_eq!(row, (idx_heads + 1) * idx_dim);
        // The raw key stream is the key head's slice of every projected row.
        let ik: Vec<f32> = (0..tokens)
            .flat_map(|t| {
                qk[t * row + idx_heads * idx_dim..(t + 1) * row]
                    .iter()
                    .copied()
            })
            .collect();
        // The device's constant is the f16 nearest the scale. For the model's width the square
        // root is 16 and the reciprocal 2^-4, exact in f16 and f32, so the previous read's
        // division, the shared read's product and the device's constant are one arithmetic.
        let device_scale = half::f16::from_f32(dims.scale).to_f32();
        assert_eq!(dims.scale, device_scale);
        assert_eq!(dims.scale * (head_dim as f32).sqrt(), 1.0);
        let device = AttentionDims {
            scale: device_scale,
            ..dims
        };
        let rep = heads / kv_heads;
        let (mut worst_out, mut worst_weights, mut worst_scores) = (0.0f32, 0.0f32, 0.0f32);
        let mut differing = 0;
        for pos in 0..tokens {
            let attention_row = &qp[pos * heads * 2 * head_dim..(pos + 1) * heads * 2 * head_dim];
            let positions = positions(&selected[pos * selected_row..(pos + 1) * selected_row]);
            let kv = (&keys[..], &values[..]);
            let shared = read_selected(dims, attention_row, &q_norm, kv, &positions, pos as u32)
                .expect("the shared read");
            assert_eq!(
                shared,
                previous_read(dims, attention_row, &q_norm, kv, &positions, pos as u32)
                    .expect("the previous read"),
                "token {pos}: under a scale that is a power of two the shared read is the previous one, bitwise"
            );
            assert_eq!(
                shared,
                read_selected(device, attention_row, &q_norm, kv, &positions, pos as u32)
                    .expect("the read under the device's scale"),
                "token {pos}: the device's constant"
            );
            // The indexer of the same pass, its own weights and its own 128-wide norms.
            let ip = &qk[pos * row..(pos + 1) * row];
            let token_queries = queries(indexer, ip, &iq_norm, pos as u32).expect("queries");
            for h in 0..idx_heads {
                let pre = rms0(&ip[h * idx_dim..(h + 1) * idx_dim], &iq_norm, indexer.eps)
                    .expect("the query before rope");
                let expected = &reference_q
                    [(pos * idx_heads + h) * idx_dim..(pos * idx_heads + h + 1) * idx_dim];
                assert!(
                    close_rope(&token_queries[h], expected, &pre, pos, indexer),
                    "token {pos} indexer head {h}"
                );
            }
            let score =
                block_scores(indexer, &token_queries, &ik, &ik_norm, pos as u32).expect("scores");
            for b in 0..score.len() {
                let expected = f64::from(reference_scores[pos * blocks + b]);
                worst_scores = worst_scores
                    .max(((score[b] - expected) / expected.abs().max(1e-30)).abs() as f32);
            }
            let selection = select_positions(indexer, &score, pos as u32).expect("selection");
            differing += usize::from(selection != positions);
            // The softmax weights of the shared arithmetic against the reference's eager attention.
            for h in 0..heads {
                let qraw = &attention_row[h * 2 * head_dim..(h + 1) * 2 * head_dim];
                let mut qh = rms0(&qraw[..head_dim], &q_norm, dims.eps).expect("the query");
                rope_half(&mut qh, dims.rotary_dim, pos as u32, dims.theta).expect("the rope");
                assert!(
                    close_rope(
                        &qh,
                        &reference_attention_q
                            [(pos * heads + h) * head_dim..(pos * heads + h + 1) * head_dim],
                        &qraw[..head_dim],
                        pos,
                        indexer
                    ),
                    "token {pos} attention head {h}"
                );
                let g = h / rep;
                let scores: Vec<f32> = positions
                    .iter()
                    .map(|&j| {
                        dot(
                            &qh,
                            &keys[(j * kv_heads + g) * head_dim..(j * kv_heads + g + 1) * head_dim],
                        )
                        .expect("the dot")
                            * dims.scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let expected =
                    &reference_weights[(pos * heads + h) * tokens..(pos * heads + h + 1) * tokens];
                for (e, &j) in exps.iter().zip(&positions) {
                    worst_weights = worst_weights.max((e / sum - expected[j]).abs());
                }
                for (j, &e) in expected.iter().enumerate() {
                    if !positions.contains(&j) {
                        assert_eq!(e, 0.0, "token {pos} head {h}: position {j} is masked");
                    }
                }
            }
            let expected = &reference_out[pos * heads * head_dim..(pos + 1) * heads * head_dim];
            for (x, y) in shared.iter().zip(expected) {
                worst_out = worst_out.max((x - y).abs());
            }
        }
        let boundaries = margins::take();
        let min_gap = boundaries
            .iter()
            .map(|(_, gap)| *gap)
            .filter(|gap| *gap > 0.0)
            .fold(f64::INFINITY, f64::min);
        let ties = boundaries.iter().filter(|(_, gap)| *gap == 0.0).count();
        report(|| {
            format!(
                "attention pass over {tokens} tokens: indexer score error {worst_scores:e} relative, {differing} selections differing from the reference, {} boundaries, min non-tie gap {min_gap:e}, {ties} zero ties; softmax weight error {worst_weights:e}; gated output error {worst_out:e} absolute; the shared, the previous and the device-scaled reads bitwise equal",
                boundaries.len()
            )
        });
        assert!(
            worst_scores < 1e-4,
            "the indexer score error is {worst_scores}"
        );
        assert_eq!(differing, 0, "every selection is the reference's");
        assert!(
            worst_weights < 1e-5,
            "the softmax weight error is {worst_weights}"
        );
        assert!(
            worst_out < 1e-4,
            "the attention output error is {worst_out}"
        );
        for (_, gap) in boundaries {
            assert!(
                gap == 0.0 || gap > 10.0 * f64::from(worst_scores),
                "boundary gap {gap} against the score error {worst_scores}"
            );
        }
    }

    #[test]
    fn a_selection_names_its_budget_its_visible_blocks_and_its_positions() {
        let record = Record::parse(RECORD);
        let dims = record_dims(&record, "a");
        let (heads, head_dim, ratio) = (
            dims.heads as usize,
            dims.head_dim as usize,
            dims.ratio as usize,
        );
        let tokens = record.case("a", "tokens");
        let budget = record.case("a", "budget");
        let q_norm = record.f32("a.q_norm");
        let k_norm = record.f32("a.k_norm");
        let qk = record.f32("a.qk");
        let row = qk.len() / tokens;
        let ik: Vec<f32> = (0..tokens)
            .flat_map(|t| {
                qk[t * row + heads * head_dim..(t + 1) * row]
                    .iter()
                    .copied()
            })
            .collect();
        let selected = record.i32("a.selected");
        let selected_row = selected.len() / tokens;
        for pos in 0..tokens {
            let receipt = select(
                dims,
                &qk[pos * row..(pos + 1) * row],
                &q_norm,
                &ik,
                &k_norm,
                pos as u32,
            )
            .expect("selection");
            assert_eq!(receipt.budget, budget, "the case's budget");
            assert_eq!(receipt.capacity, 64 / ratio);
            assert_eq!(receipt.visible, (pos + 1) / ratio);
            assert_eq!(
                receipt.positions,
                positions(&selected[pos * selected_row..(pos + 1) * selected_row]),
                "token {pos}"
            );
            // The open tail aside, a selection keeps no more blocks than the budget holds.
            assert!(receipt.positions.len() < receipt.capacity * ratio + ratio);
        }
    }

    #[test]
    fn the_selection_holds_the_models_budget_on_the_reference_scores() {
        let record = Record::parse(RECORD);
        let dims = record_dims(&record, "b");
        let ratio = dims.ratio as usize;
        let blocks = record.case("b", "blocks");
        let checked = record.i32("b.checked");
        let scores = record.f32("b.scores");
        let selected = record.i32("b.selected");
        let score_row = scores.len() / checked.len();
        let selected_row = selected.len() / checked.len();
        assert_eq!(score_row, blocks);
        assert_eq!(selected_row, dims.budget as usize + ratio - 1);
        for (i, &pos) in checked.iter().enumerate() {
            let pos = pos as usize;
            let visible = (pos + 1) / ratio;
            let score: Vec<f64> = scores[i * blocks..i * blocks + visible]
                .iter()
                .map(|&s| f64::from(s))
                .collect();
            let selection = select_positions(dims, &score, pos as u32).expect("selection");
            let expected = positions(&selected[i * selected_row..(i + 1) * selected_row]);
            assert_eq!(selection, expected, "token {pos}");
        }
        assert!(
            !margins::take().is_empty(),
            "the checked tokens include ones that drop blocks"
        );
    }
}

/// Quantizes one pooled indexer key (`f32 [dim]`, `dim` multiple of 32) into a packed `Int8G32`
/// record (`i8 [dim]` codes followed by `u16 [dim / 32]` fp16 scales, stored-half `amax / 127`
/// rule matching `resident/qsa_index.cu::qsa_key_int8g32_k` and `resident/kv8_append.cu`).
#[cfg(test)]
pub(crate) fn quantize_block_key_int8g32(key: &[f32]) -> Result<Vec<u8>, EngError> {
    const GROUP: usize = 32;
    if key.is_empty() || !key.len().is_multiple_of(GROUP) {
        return Err(EngError::BadRequest(format!(
            "int8g32 indexer key length {} must be a positive multiple of {GROUP}",
            key.len()
        )));
    }
    let groups = key.len() / GROUP;
    let mut out = vec![0u8; key.len() + groups * 2];
    for g in 0..groups {
        let slice = &key[g * GROUP..(g + 1) * GROUP];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a.is_nan() || amax.is_nan() {
                amax = f32::NAN;
            } else if a > amax {
                amax = a;
            }
        }
        let s_half = half::f16::from_f32(amax / 127.0);
        let s_bits = s_half.to_bits();
        let s_stored = s_half.to_f32();
        let scale_off = key.len() + g * 2;
        out[scale_off..scale_off + 2].copy_from_slice(&s_bits.to_le_bytes());
        for (i, &v) in slice.iter().enumerate() {
            let code: i8 = if s_stored == 0.0 {
                0
            } else {
                let q = (v / s_stored).round_ties_even();
                q.clamp(-127.0, 127.0) as i8
            };
            out[g * GROUP + i] = code as u8;
        }
    }
    Ok(out)
}

/// Scores every completed block `b < (pos + 1) / ratio` directly against packed `Int8G32` block
/// records (`[cap_blocks][dim + (dim / 32) * 2]`) without materializing an f32 key workspace.
/// Matches `qsa_score_int8g32_k` (omits the `1 / sqrt(dim)` constant for `scaled == false`).
#[cfg(test)]
pub(crate) fn block_scores_int8g32(
    dims: IndexerDims,
    queries: &[Vec<f32>],
    packed_keys: &[u8],
    pos: u32,
    scaled: bool,
) -> Result<Vec<f64>, EngError> {
    const GROUP: usize = 32;
    let dim = dims.head_dim as usize;
    if !dim.is_multiple_of(GROUP) {
        return Err(EngError::BadRequest(format!(
            "int8g32 indexer dim {dim} must be a multiple of {GROUP}"
        )));
    }
    let groups = dim / GROUP;
    let rec_bytes = dim + groups * 2;
    let blocks = (pos as usize + 1) / dims.ratio as usize;
    if packed_keys.len() < blocks * rec_bytes {
        return Err(EngError::BadRequest(format!(
            "int8g32 packed key buffer of {} B holds fewer than {blocks} blocks ({} B each)",
            packed_keys.len(),
            rec_bytes
        )));
    }
    let inv_sqrt = if scaled {
        (dim as f64).sqrt().recip()
    } else {
        1.0
    };
    let mut scores = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let rec = &packed_keys[b * rec_bytes..(b + 1) * rec_bytes];
        let mut total = 0.0f64;
        for q in queries {
            if q.len() != dim {
                return Err(EngError::BadRequest(format!(
                    "indexer query width {} != dim {dim}",
                    q.len()
                )));
            }
            let mut dot = 0.0f32;
            for g in 0..groups {
                let off = dim + g * 2;
                let s = half::f16::from_bits(u16::from_le_bytes([rec[off], rec[off + 1]])).to_f32();
                for i in 0..GROUP {
                    let idx = g * GROUP + i;
                    let kv = f32::from(rec[idx] as i8) * s;
                    dot += q[idx] * kv;
                }
            }
            let clamped = if dot.is_nan() || dot < 0.0 { 0.0 } else { dot };
            total += f64::from(clamped);
        }
        scores.push(total * inv_sqrt);
    }
    Ok(scores)
}

#[cfg(test)]
mod int8g32_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn int8g32_quantize_layout_and_nan_poison_match_contract() {
        let key: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.05).collect();
        let packed = quantize_block_key_int8g32(&key).expect("pack 128-dim key");
        assert_eq!(packed.len(), 136);
        assert!(quantize_block_key_int8g32(&[1.0; 30]).is_err());

        // All-zero key produces zero scales and zero codes.
        let zeros = quantize_block_key_int8g32(&vec![0.0f32; 64]).expect("pack zeros");
        assert_eq!(zeros.len(), 68);
        assert!(zeros.iter().all(|&b| b == 0));

        // NaN in group 1 propagates into group 1's fp16 scale.
        let mut poisoned = vec![0.25f32; 64];
        poisoned[40] = f32::NAN;
        let rec = quantize_block_key_int8g32(&poisoned).expect("pack NaN");
        let s0 = half::f16::from_bits(u16::from_le_bytes([rec[64], rec[65]])).to_f32();
        let s1 = half::f16::from_bits(u16::from_le_bytes([rec[66], rec[67]])).to_f32();
        assert!(s0.is_finite() && s0 > 0.0);
        assert!(s1.is_nan(), "NaN must survive into stored fp16 scale");
    }

    #[test]
    fn int8g32_fused_scoring_preserves_topk_overlap_against_f32() {
        // Flash-Next QSA geometry: 4 heads, dim 128, ratio 4, budget 256 (64 blocks out of 512).
        let dims = IndexerDims::new(4, 128, 4, 256, 64, 10_000.0, 1e-6).unwrap();
        let blocks = 512usize;
        let positions = blocks * dims.ratio as usize;
        let mut state: u64 = 0x51a7_c0de_1234_5678;
        let mut next_f32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };
        let q_norm: Vec<f32> = (0..128).map(|_| next_f32() * 0.1).collect();
        let k_norm: Vec<f32> = (0..128).map(|_| next_f32() * 0.1).collect();
        let ik: Vec<f32> = (0..positions * 128).map(|_| next_f32()).collect();
        let ip: Vec<f32> = (0..(dims.heads as usize + 1) * 128)
            .map(|_| next_f32())
            .collect();
        let pos = (positions - 1) as u32;
        let q = queries(dims, &ip, &q_norm, pos).unwrap();
        let f32_scores = block_scores(dims, &q, &ik, &k_norm, pos).unwrap();

        let mut packed = Vec::with_capacity(blocks * 136);
        for b in 0..blocks {
            let pk = block_key(dims, &ik[b * 4 * 128..(b + 1) * 4 * 128], b, &k_norm).unwrap();
            packed.extend_from_slice(&quantize_block_key_int8g32(&pk).unwrap());
        }
        let q8_scores = block_scores_int8g32(dims, &q, &packed, pos, true).unwrap();
        assert_eq!(f32_scores.len(), q8_scores.len());

        let sel_f32: HashSet<usize> = select_positions(dims, &f32_scores, pos)
            .unwrap()
            .into_iter()
            .collect();
        let sel_q8: HashSet<usize> = select_positions(dims, &q8_scores, pos)
            .unwrap()
            .into_iter()
            .collect();
        let overlap = sel_f32.intersection(&sel_q8).count() as f64 / sel_f32.len() as f64;
        assert!(
            overlap >= 0.95,
            "Int8G32 Top-k position overlap {overlap:.4} fell below 0.95"
        );
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;

    /// One query head over one kv head, `head_dim` 2, no gain on the norm, rope at the origin.
    fn dims() -> AttentionDims {
        AttentionDims {
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            scale: 2.0_f32.sqrt().recip(),
            eps: 1e-6,
            rotary_dim: 2,
            theta: 10_000.0,
        }
    }

    #[test]
    fn the_read_attends_to_the_selected_positions_only() {
        // Rope at position zero is the identity and the norm's weight of zero is a unit gain.
        // The raw query [1, 0] norms to [sqrt(2), 0] up to the epsilon, so the key [1, 0] scores
        // 1 and the key [0, 1] scores 0. Over both positions the weights are 1 and e^-1; over
        // the second alone the output is its value. The gate of zero halves every output.
        let (k, v) = ([1.0f32, 0.0, 0.0, 1.0], [1.0f32, 2.0, 3.0, 4.0]);
        let (qp, norm) = ([1.0f32, 0.0, 0.0, 0.0], [0.0f32, 0.0]);
        let one = read_selected(dims(), &qp, &norm, (&k, &v), &[1], 0).expect("one position");
        let e = (-1.0f32).exp();
        let both = read_selected(dims(), &qp, &norm, (&k, &v), &[0, 1], 0).expect("two positions");
        let expected = [(1.0 + e).recip(), e / (1.0 + e)];
        for (i, got) in one.iter().enumerate() {
            assert!((got - 0.5 * v[2 + i]).abs() < 1e-6, "{got}");
        }
        for (i, got) in both.iter().enumerate() {
            let want = 0.5 * (expected[0] * v[i] + expected[1] * v[2 + i]);
            assert!((got - want).abs() < 1e-5, "{got} against {want}");
        }
    }

    #[test]
    fn the_read_refuses_an_empty_selection_and_a_short_plane() {
        let (k, v) = ([1.0f32, 0.0], [1.0f32, 2.0]);
        let (qp, norm) = ([1.0f32, 0.0, 0.0, 0.0], [0.0f32, 0.0]);
        assert!(matches!(
            read_selected(dims(), &qp, &norm, (&k, &v), &[], 0),
            Err(EngError::BadRequest(message)) if message.contains("selects no position")
        ));
        assert!(matches!(
            read_selected(dims(), &qp, &norm, (&k, &v), &[1], 0),
            Err(EngError::BadRequest(message)) if message.contains("holds no row at 2")
        ));
        assert!(matches!(
            read_selected(dims(), &qp[..3], &norm, (&k, &v), &[0], 0),
            Err(EngError::BadRequest(message)) if message.contains("projection is short")
        ));
    }
}
