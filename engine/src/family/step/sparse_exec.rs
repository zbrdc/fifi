//! Shared sparse-attention device resources, geometry admission, and projection basis.
//!
//! The sketch plane tracks the committed K state on the same append boundary as KV writes.
//! Selection validity against the cache basis (prefix-restore rewind, plane allocation) is
//! enforced by [`sketch_binding::SketchPrefix`]: the launch gate refuses any row whose visible
//! keys exceed the session's contiguous sketch prefix.
//!
//! Admission is explicit and fail-closed: [`SparseExec::new`] computes the exact device bytes
//! of every plane, requires `memory_info` headroom on top, and returns `BadRequest` rather than
//! shrinking rank, capacity, or context length silently.

use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange};

/// Kernel bounds mirrored here so admission fails before allocation rather than on the first launch.
mod bound {
    pub(crate) const MAX_N_KV_HEAD: usize = 64;
    pub(crate) const MAX_GROUP: usize = 16;
    pub(crate) const MAX_PROJECTION: usize = 4096;
    pub(crate) const MIN_HEAD_DIM: usize = 32;
    pub(crate) const MAX_HEAD_DIM: usize = 1024;
    /// Strictest member of the sparse chain: the decode wrapper only accepts `[128, 256]`.
    pub(crate) const DECODE_HEAD_DIMS: [usize; 2] = [128, 256];
    pub(crate) const MIN_RANK: usize = 2;
}

/// The attention geometry one sparse executor instance is sized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseGeometry {
    pub(crate) n_q_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Sparse-eligible (full-attention) layers; sliding layers stay dense.
    pub(crate) layers: usize,
    /// KV plane cells per head (linear-cache capacity).
    pub(crate) capacity: usize,
}

/// Sparse selection policy parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseConfig {
    pub(crate) rank: usize,
    pub(crate) top_k: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

impl Default for SparseConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            top_k: 256,
            sink: 4,
            recent: 64,
        }
    }
}

fn rule(detail: String) -> EngError {
    EngError::BadRequest(format!("sparse exec: {detail}"))
}

impl SparseGeometry {
    /// Query lanes per KV head required to divide `n_q_head` evenly.
    pub(crate) fn group(&self) -> usize {
        self.n_q_head / self.n_kv_head
    }

    /// Sparse plane index for `full_ordinal` within `0..layers`.
    pub(crate) fn plane_of(&self, full_ordinal: usize) -> Option<usize> {
        (full_ordinal < self.layers).then_some(full_ordinal)
    }

    pub(crate) fn check(&self, cfg: &SparseConfig) -> Result<(), EngError> {
        let g = self.group();
        if g == 0 || g > bound::MAX_GROUP || g * self.n_kv_head != self.n_q_head {
            return Err(rule(format!(
                "n_q_head {} over n_kv_head {} is not a group of 1 to {}",
                self.n_q_head,
                self.n_kv_head,
                bound::MAX_GROUP
            )));
        }
        if self.n_kv_head < 1 || self.n_kv_head > bound::MAX_N_KV_HEAD {
            return Err(rule(format!("n_kv_head {} out of 1..=64", self.n_kv_head)));
        }
        if !self.head_dim.is_multiple_of(bound::MIN_HEAD_DIM)
            || !(bound::MIN_HEAD_DIM..=bound::MAX_HEAD_DIM).contains(&self.head_dim)
            || !bound::DECODE_HEAD_DIMS.contains(&self.head_dim)
        {
            return Err(rule(format!(
                "head_dim {} invalid (chain supports {:?})",
                self.head_dim,
                bound::DECODE_HEAD_DIMS
            )));
        }
        if self.layers < 1 || self.capacity < 1 {
            return Err(rule("layers and capacity must be nonzero".into()));
        }
        if cfg.rank < bound::MIN_RANK || cfg.rank > self.head_dim {
            return Err(rule(format!("rank {} out of 2..=head_dim", cfg.rank)));
        }
        if g * cfg.rank > bound::MAX_PROJECTION {
            return Err(rule(format!(
                "group {g} * rank {} exceeds the projection budget {}",
                cfg.rank,
                bound::MAX_PROJECTION
            )));
        }
        if cfg.top_k < 1 || cfg.sink + cfg.recent >= self.capacity {
            return Err(rule(format!(
                "top_k {} / sink {} / recent {} leave no candidate of capacity {}",
                cfg.top_k, cfg.sink, cfg.recent, self.capacity
            )));
        }
        Ok(())
    }
}

/// Exact device bytes of the persistent sparse planes plus the readback word.
pub(crate) fn plane_bytes(geom: &SparseGeometry, cfg: &SparseConfig) -> u64 {
    plane_bytes_with_block_tokens(geom, cfg, None)
}

/// Exact device bytes of persistent sparse planes, optionally including `[n_kv_head][blocks]`
/// per-block score-mass reductions when `block_tokens` is `Some(bt)`.
pub(crate) fn plane_bytes_with_block_tokens(
    geom: &SparseGeometry,
    cfg: &SparseConfig,
    block_tokens: Option<usize>,
) -> u64 {
    plane_bytes_with_options(geom, cfg, block_tokens, false)
}

/// Exact device bytes of persistent sparse planes, optionally including per-block score-mass
/// reductions and Quest-style `[layers][n_kv_head][blocks][2][rank]` fp16 min/max block bounds
/// plus `[n_kv_head][blocks]` f32 block scores.
pub(crate) fn plane_bytes_with_options(
    geom: &SparseGeometry,
    cfg: &SparseConfig,
    block_tokens: Option<usize>,
    block_sketch: bool,
) -> u64 {
    plane_bytes_with_full_options(geom, cfg, block_tokens, block_sketch, false)
}

/// Maximum query samples served by the preallocated split-reduce partials buffer.
pub(crate) const MAX_SCORE_PARTIALS_SAMPLES: usize = 8;
/// Maximum split factor backed by `SparseExec::score_partials` (matches `sketch_score_split_count`).
pub(crate) const AUTO_SCORE_PARTIALS_SPLITS: usize = 32;

/// Device bytes allocated for `SparseExec::score_partials` when `block_sketch` is enabled.
pub(crate) fn score_partials_bytes(n_q_head: usize, rank: usize) -> u64 {
    n_q_head as u64
        * MAX_SCORE_PARTIALS_SAMPLES as u64
        * (2 * AUTO_SCORE_PARTIALS_SPLITS as u64 + rank as u64)
        * 4
}

/// Exact device bytes of persistent sparse planes, optionally enabling block-summary-only mode
/// (omitting per-token `sketch` and `scores` planes when `block_sketch && block_only`).
pub(crate) fn plane_bytes_with_full_options(
    geom: &SparseGeometry,
    cfg: &SparseConfig,
    block_tokens: Option<usize>,
    block_sketch: bool,
    block_only: bool,
) -> u64 {
    plane_bytes_with_sketch_options(geom, cfg, block_tokens, block_sketch, block_only, None)
}

/// Like [`plane_bytes_with_full_options`], sizing Level-2 Quest `bounds` and `block_scores`
/// for `sketch_block_tokens` (defaults to `block_tokens` when `None`).
pub(crate) fn plane_bytes_with_sketch_options(
    geom: &SparseGeometry,
    cfg: &SparseConfig,
    block_tokens: Option<usize>,
    block_sketch: bool,
    block_only: bool,
    sketch_block_tokens: Option<usize>,
) -> u64 {
    let (n_kv_head, layers, capacity) = (geom.n_kv_head, geom.layers, geom.capacity);
    let blocks = block_tokens
        .filter(|&bt| bt > 0)
        .map_or(0, |bt| capacity.div_ceil(bt) as u64);
    let sketch_blocks = sketch_block_tokens
        .or(block_tokens)
        .filter(|&sbt| sbt > 0)
        .map_or(0, |sbt| capacity.div_ceil(sbt) as u64);
    let omit_token_planes = block_only && block_sketch && sketch_blocks > 0;
    let sketch = if omit_token_planes {
        0
    } else {
        layers as u64 * n_kv_head as u64 * capacity as u64 * cfg.rank as u64 * 2
    };
    let basis = n_kv_head as u64 * cfg.rank as u64 * geom.head_dim as u64 * 4;
    let scores = if omit_token_planes {
        0
    } else {
        n_kv_head as u64 * capacity as u64 * 4
    };
    let row = cfg.row();
    let indices = n_kv_head as u64 * row as u64 * 4;
    let counts = n_kv_head as u64 * 4;
    let block_sums = n_kv_head as u64 * blocks * 4;
    let (bounds, block_scores, score_partials) = if block_sketch && sketch_blocks > 0 {
        (
            layers as u64 * n_kv_head as u64 * sketch_blocks * 2 * cfg.rank as u64 * 2,
            n_kv_head as u64 * sketch_blocks * 4,
            score_partials_bytes(geom.n_q_head, cfg.rank),
        )
    } else {
        (0, 0, 0)
    };
    sketch
        + basis
        + scores
        + block_sums
        + bounds
        + block_scores
        + score_partials
        + indices
        + counts
        + 4
}

impl SparseConfig {
    /// Selection row length written by top-K: picks plus forced sinks and recent cells.
    pub(crate) fn row(&self) -> usize {
        self.top_k + self.sink + self.recent
    }

    /// True when `visible_keys` exceeds the forced sink+recent bands, leaving at least one candidate.
    pub(crate) fn basis_valid_for(&self, visible_keys: usize) -> bool {
        visible_keys > self.sink + self.recent
    }
}

/// Deterministic per-KV-head orthonormal projection basis (`rank` rows of `head_dim` f32s).
pub(crate) fn projection_basis(n_kv_head: usize, head_dim: usize, rank: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_kv_head * rank * head_dim];
    for head in 0..n_kv_head {
        let mut state = splitmix64(head as u64 ^ 0x5eed_c0de);
        let base = head * rank * head_dim;
        for r in 0..rank {
            let mut row = vec![0.0f32; head_dim];
            for v in row.iter_mut() {
                *v = normal(&mut state);
            }
            for p in 0..r {
                let prev = &out[base + p * head_dim..base + (p + 1) * head_dim];
                let dot: f32 = row.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (v, b) in row.iter_mut().zip(prev) {
                    *v -= dot * b;
                }
            }
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
            out[base + r * head_dim..base + (r + 1) * head_dim].copy_from_slice(&row);
        }
    }
    out
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Box-Muller sample from two uniform draws of the SplitMix stream.
fn normal(state: &mut u64) -> f32 {
    loop {
        let a = splitmix64_next(state) as f64 / u64::MAX as f64;
        let b = splitmix64_next(state) as f64 / u64::MAX as f64;
        if a > f64::EPSILON {
            return ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32;
        }
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Contiguous sketch-validity prefix of one session: selection may only consume cells
/// appended by this session. Gapped appends or fresh checkpoint imports leave the prefix
/// behind, keeping the sparse chain fail-closed.
mod sketch_binding {
    use std::cell::Cell;

    pub(super) struct SketchPrefix(Cell<usize>);

    impl SketchPrefix {
        pub(super) const fn new() -> Self {
            Self(Cell::new(0))
        }

        pub(super) fn get(&self) -> usize {
            self.0.get()
        }

        pub(super) fn note_appended(&self, pos: usize) {
            if pos == self.0.get() {
                self.0.set(pos + 1);
            }
        }

        pub(super) fn note_prefill(&self, p0: usize, rows: usize) {
            if p0 == self.0.get() {
                self.0.set(p0 + rows);
            }
        }

        pub(super) fn note_restore(&self, pos: usize) {
            self.0.set(self.0.get().min(pos));
        }
    }
}

/// Persistent sparse-attention device resources for one session executor instance.
#[cfg(feature = "native-cuda")]
pub(crate) struct SparseExec {
    basis: DeviceBuffer,
    sketch: Option<DeviceBuffer>,
    scores: Option<DeviceBuffer>,
    block_sums: Option<DeviceBuffer>,
    block_bounds: Option<DeviceBuffer>,
    block_scores: Option<DeviceBuffer>,
    score_partials: Option<DeviceBuffer>,
    scores_pinned: Option<std::cell::RefCell<crate::kernels::cuda::PinnedBuf>>,
    bounds_reset_from: Vec<std::cell::Cell<usize>>,
    block_tokens: Option<usize>,
    sketch_block_tokens: Option<usize>,
    block_only: bool,
    indices: DeviceBuffer,
    counts: DeviceBuffer,
    status: DeviceBuffer,
    fallbacks: std::cell::Cell<u64>,
    launches: Vec<std::cell::Cell<u64>>,
    sketch_prefix: sketch_binding::SketchPrefix,
    packed_topk: bool,
    score_ordered: bool,
    geom: SparseGeometry,
    cfg: SparseConfig,
    /// Admitted device bytes for receipts and teardown logs.
    pub(crate) admitted_bytes: u64,
}

#[cfg(feature = "native-cuda")]
impl SparseExec {
    /// Allocates every plane after an explicit fail-closed VRAM admission check requiring
    /// `headroom` free bytes after the planes land.
    pub(crate) fn new(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
    ) -> Result<Self, EngError> {
        Self::new_inner(context, geom, cfg, headroom, None, None, false, false)
    }

    /// Allocates sparse planes plus per-block score-mass reduction buffer for `block_tokens`
    /// (`>= 1`), enabling `sparse_block_mass` D2H readback (`1` float per block per KV head).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "retained for callers without block-summary sketch options"
        )
    )]
    pub(crate) fn new_with_block_tokens(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        Self::new_with_options(context, geom, cfg, headroom, block_tokens, false)
    }

    /// Allocates sparse planes with per-block score-mass reductions and optional Level-2
    /// Quest-style `[layers][n_kv_head][blocks][2][rank]` fp16 min/max block-summary bounds.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "retained for callers without block-only sparse options"
        )
    )]
    pub(crate) fn new_with_options(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
        block_tokens: usize,
        block_sketch: bool,
    ) -> Result<Self, EngError> {
        Self::new_with_full_options(
            context,
            geom,
            cfg,
            headroom,
            block_tokens,
            block_sketch,
            false,
        )
    }

    /// Allocates sparse planes with optional Level-2 block-summary bounds and optional
    /// `block_only` mode (omitting per-token `sketch` and `scores` device planes).
    pub(crate) fn new_with_full_options(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
        block_tokens: usize,
        block_sketch: bool,
        block_only: bool,
    ) -> Result<Self, EngError> {
        Self::new_with_sketch_options(
            context,
            geom,
            cfg,
            headroom,
            block_tokens,
            block_sketch,
            block_only,
            block_tokens,
        )
    }

    /// Like [`Self::new_with_full_options`], sizing Level-2 Quest bounds for sub-blocks of
    /// `sketch_block_tokens` tokens evenly dividing `block_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_sketch_options(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
        block_tokens: usize,
        block_sketch: bool,
        block_only: bool,
        sketch_block_tokens: usize,
    ) -> Result<Self, EngError> {
        if block_tokens == 0 || block_tokens > geom.capacity {
            return Err(rule(format!(
                "block_tokens {block_tokens} must lie in 1..={}",
                geom.capacity
            )));
        }
        if block_only && !block_sketch {
            return Err(rule("block_only requires block_sketch".into()));
        }
        let eff_sketch_bt = if block_sketch {
            if sketch_block_tokens == 0
                || sketch_block_tokens > block_tokens
                || !block_tokens.is_multiple_of(sketch_block_tokens)
            {
                return Err(rule(format!(
                    "sketch_block_tokens {sketch_block_tokens} must divide block_tokens {block_tokens}"
                )));
            }
            super::block_sketch::BlockSketchGeometry {
                n_q_head: geom.n_q_head,
                n_kv_head: geom.n_kv_head,
                head_dim: geom.head_dim,
                layers: geom.layers,
                capacity: geom.capacity,
                rank: cfg.rank,
                block_tokens: sketch_block_tokens,
            }
            .check()?;
            sketch_block_tokens
        } else {
            block_tokens
        };
        Self::new_inner(
            context,
            geom,
            cfg,
            headroom,
            Some(block_tokens),
            Some(eff_sketch_bt),
            block_sketch,
            block_only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        context: &CudaContext,
        geom: SparseGeometry,
        cfg: SparseConfig,
        headroom: u64,
        block_tokens: Option<usize>,
        sketch_block_tokens: Option<usize>,
        block_sketch: bool,
        block_only: bool,
    ) -> Result<Self, EngError> {
        geom.check(&cfg)?;
        let packed_topk = super::packed_topk::parse_packed_topk_env()?;
        let score_ordered = super::packed_topk::parse_score_ordered_env()?;
        let bytes = plane_bytes_with_sketch_options(
            &geom,
            &cfg,
            block_tokens,
            block_sketch,
            block_only,
            sketch_block_tokens,
        );
        let info = context.memory_info()?;
        if (info.free as u64) < bytes.saturating_add(headroom) {
            return Err(rule(format!(
                "not admitted: needs {bytes} B with {headroom} B headroom, {} B free",
                info.free
            )));
        }
        let host_basis = projection_basis(geom.n_kv_head, geom.head_dim, cfg.rank);
        let mut basis_bytes = Vec::with_capacity(host_basis.len() * 4);
        for v in &host_basis {
            basis_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let basis = context.upload(&basis_bytes)?;
        let plane = geom.n_kv_head as u64 * geom.capacity as u64;
        let omit_token_planes = block_only && block_sketch && block_tokens.is_some();
        let (sketch, scores) = if omit_token_planes {
            (None, None)
        } else {
            let sketch = context.allocate(
                usize::try_from(plane * geom.layers as u64 * cfg.rank as u64 * 2)
                    .map_err(|_| rule("sketch plane above usize".into()))?,
            )?;
            let scores = context.allocate(
                usize::try_from(plane * 4).map_err(|_| rule("scores above usize".into()))?,
            )?;
            (Some(sketch), Some(scores))
        };
        let block_sums = if let Some(bt) = block_tokens {
            let block_bytes = (geom.n_kv_head as u64)
                .checked_mul(geom.capacity.div_ceil(bt) as u64)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| rule("block_sums above usize".into()))?;
            Some(context.allocate(block_bytes)?)
        } else {
            None
        };
        let (block_bounds, block_scores, score_partials, scores_pinned, bounds_reset_from) =
            if block_sketch {
                let bt = sketch_block_tokens
                    .or(block_tokens)
                    .expect("validated sketch_block_tokens for block_sketch");
                let blocks = geom.capacity.div_ceil(bt) as u64;
                let bounds_bytes = (geom.layers as u64)
                    .checked_mul(geom.n_kv_head as u64)
                    .and_then(|v| v.checked_mul(blocks))
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| v.checked_mul(cfg.rank as u64))
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| rule("block_bounds above usize".into()))?;
                let score_bytes = (geom.n_kv_head as u64)
                    .checked_mul(blocks)
                    .and_then(|v| v.checked_mul(4))
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| rule("block_scores above usize".into()))?;
                let blocks_usize = usize::try_from(blocks)
                    .map_err(|_| rule("block_bounds blocks above usize".into()))?;
                let bounds_buf = context.allocate(bounds_bytes)?;
                let scores_buf = context.allocate(score_bytes)?;
                let part_bytes = usize::try_from(score_partials_bytes(geom.n_q_head, cfg.rank))
                    .map_err(|_| rule("score_partials above usize".into()))?;
                let partials_buf = context.allocate(part_bytes)?;
                let pinned_bytes = score_bytes
                    .checked_add(4)
                    .ok_or_else(|| rule("scores_pinned above usize".into()))?;
                let pinned_buf = context.pinned_buf(pinned_bytes)?;
                // Eagerly initialize all layers to (+inf, -inf) at construction so graph-capturable
                // decode steps never enqueue conditional reset nodes.
                let init_stream = context.stream()?;
                let plane_stride = geom.n_kv_head * blocks_usize * 2 * cfg.rank * 2;
                let pairs = cfg.rank / 2;
                let max_blk_chunk = ((65_535usize * 256) / pairs.max(1)).max(1);
                for layer in 0..geom.layers {
                    let mut cur = 0usize;
                    while cur < blocks_usize {
                        let end = (cur + max_blk_chunk).min(blocks_usize);
                        context.sparse_block_sketch_reset(
                        &init_stream,
                        bounds_buf.range(layer * plane_stride, plane_stride)?,
                        crate::kernels::cuda::resident::sparse_block_sketch::BlockSketchResetShape {
                            n_kv_head: geom.n_kv_head,
                            blocks: blocks_usize,
                            rank: cfg.rank,
                            blk_begin: cur,
                            blk_end: end,
                        },
                    )?;
                        cur = end;
                    }
                }
                init_stream.synchronize()?;
                let reset = (0..geom.layers)
                    .map(|_| std::cell::Cell::new(blocks_usize))
                    .collect();
                (
                    Some(bounds_buf),
                    Some(scores_buf),
                    Some(partials_buf),
                    Some(std::cell::RefCell::new(pinned_buf)),
                    reset,
                )
            } else {
                (None, None, None, None, Vec::new())
            };
        let row = cfg.row() as u64;
        let indices = context.allocate(
            usize::try_from(geom.n_kv_head as u64 * row * 4)
                .map_err(|_| rule("indices above usize".into()))?,
        )?;
        let counts = context.allocate(geom.n_kv_head * 4)?;
        let status = context.allocate(4)?;
        Ok(Self {
            basis,
            sketch,
            scores,
            block_sums,
            block_bounds,
            block_scores,
            score_partials,
            scores_pinned,
            bounds_reset_from,
            block_tokens,
            sketch_block_tokens,
            block_only: omit_token_planes,
            indices,
            counts,
            status,
            fallbacks: std::cell::Cell::new(0),
            launches: vec![std::cell::Cell::new(0); geom.layers],
            sketch_prefix: sketch_binding::SketchPrefix::new(),
            packed_topk,
            score_ordered,
            geom,
            cfg,
            admitted_bytes: bytes,
        })
    }

    /// Projection basis range for a scoring launch.
    pub(crate) fn basis_range(&self) -> Result<DeviceRange<'_>, EngError> {
        let bytes = self.geom.n_kv_head * self.cfg.rank * self.geom.head_dim * 4;
        self.basis.range(0, bytes)
    }

    /// Sketch plane of `layer`, disjoint per layer so planes never alias.
    pub(crate) fn sketch_plane(&self, layer: usize) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .sketch
            .as_ref()
            .ok_or_else(|| rule("per-token sketch plane omitted in block_only mode".into()))?;
        if layer >= self.geom.layers {
            return Err(rule(format!(
                "layer {layer} is not one of 0..{}",
                self.geom.layers
            )));
        }
        let stride = self.geom.n_kv_head * self.geom.capacity * self.cfg.rank * 2;
        buf.range(layer * stride, stride)
    }

    /// Score plane for a scoring launch: `f32 [n_kv_head][capacity]`.
    pub(crate) fn scores_range(&self) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .scores
            .as_ref()
            .ok_or_else(|| rule("per-token scores plane omitted in block_only mode".into()))?;
        let bytes = self.geom.n_kv_head * self.geom.capacity * 4;
        buf.range(0, bytes)
    }

    /// Logical block count (`capacity.div_ceil(block_tokens)`) for per-block score-mass readbacks.
    pub(crate) fn blocks(&self) -> usize {
        self.block_tokens
            .map_or(0, |bt| self.geom.capacity.div_ceil(bt))
    }

    /// Per-block candidate score-mass output: `f32 [n_kv_head][blocks()]`.
    pub(crate) fn block_sums_range(&self) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .block_sums
            .as_ref()
            .ok_or_else(|| rule("block_sums buffer not allocated".into()))?;
        let bytes = self.geom.n_kv_head * self.blocks() * 4;
        buf.range(0, bytes)
    }

    /// Underlying per-block score-mass buffer for direct D2H readback.
    pub(crate) fn block_sums_buffer(&self) -> Result<&DeviceBuffer, EngError> {
        self.block_sums
            .as_ref()
            .ok_or_else(|| rule("block_sums buffer not allocated".into()))
    }

    pub(crate) fn block_sketch_enabled(&self) -> bool {
        self.block_bounds.is_some()
    }

    pub(crate) fn block_only_enabled(&self) -> bool {
        self.block_only
    }

    pub(crate) fn sketch_bytes(&self) -> u64 {
        self.sketch.as_ref().map_or(0, |b| b.bytes() as u64)
    }

    pub(crate) fn scores_bytes(&self) -> u64 {
        self.scores.as_ref().map_or(0, |b| b.bytes() as u64)
    }

    pub(crate) fn block_bounds_bytes(&self) -> u64 {
        self.block_bounds.as_ref().map_or(0, |b| b.bytes() as u64)
    }

    pub(crate) fn block_scores_bytes(&self) -> u64 {
        self.block_scores.as_ref().map_or(0, |b| b.bytes() as u64)
    }

    /// Quest sub-block width in tokens (`== block_tokens` unless sub-block Quest is configured).
    pub(crate) fn sketch_block_tokens(&self) -> usize {
        self.sketch_block_tokens.or(self.block_tokens).unwrap_or(0)
    }

    /// Number of Quest sub-blocks covering `capacity` (`== blocks()` unless sub-block Quest is active).
    pub(crate) fn sketch_blocks(&self) -> usize {
        self.sketch_block_tokens
            .or(self.block_tokens)
            .map_or(0, |sbt| self.geom.capacity.div_ceil(sbt))
    }

    /// Number of Quest sub-blocks per logical KV block (`block_tokens / sketch_block_tokens`).
    pub(crate) fn sketch_sub_blocks_per_block(&self) -> usize {
        match (self.block_tokens, self.sketch_block_tokens) {
            (Some(bt), Some(sbt)) if sbt > 0 => (bt / sbt).max(1),
            _ => 1,
        }
    }

    pub(crate) fn block_bounds_plane(&self, layer: usize) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .block_bounds
            .as_ref()
            .ok_or_else(|| rule("block_bounds buffer not allocated".into()))?;
        if layer >= self.geom.layers {
            return Err(rule(format!(
                "layer {layer} is not one of 0..{}",
                self.geom.layers
            )));
        }
        let stride = self.geom.n_kv_head * self.sketch_blocks() * 2 * self.cfg.rank * 2;
        buf.range(layer * stride, stride)
    }

    pub(crate) fn block_scores_range(&self) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .block_scores
            .as_ref()
            .ok_or_else(|| rule("block_scores buffer not allocated".into()))?;
        let bytes = self.geom.n_kv_head * self.sketch_blocks() * 4;
        buf.range(0, bytes)
    }

    pub(crate) fn block_scores_buffer(&self) -> Result<&DeviceBuffer, EngError> {
        self.block_scores
            .as_ref()
            .ok_or_else(|| rule("block_scores buffer not allocated".into()))
    }

    /// Runs Quest block-sketch scoring (using the multi-CTA split-reduce kernel whenever
    /// `sketch_score_split_count > 1` fits the preallocated partials buffer) and copies both
    /// `block_scores[0..need_span_bytes]` and the 4-byte `status` word back into a reused pinned
    /// host buffer with a single stream synchronization.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards preallocated device ranges, score shape, and pinned host readback buffer without extra wrapper allocation"
    )]
    pub(crate) fn score_blocks_and_read(
        &self,
        ctx: &CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        shape: crate::kernels::cuda::resident::sparse_block_sketch::BlockSketchScoreShape,
        q: DeviceRange<'_>,
        bounds: DeviceRange<'_>,
        need_span_bytes: usize,
        raw_out: &mut [u8],
    ) -> Result<u32, EngError> {
        use crate::kernels::cuda::resident::sparse_block_sketch::{
            BlockSketchScoreData, sketch_score_split_count,
        };
        let scores_buf = self.block_scores_buffer()?;
        let score_bytes = scores_buf.bytes();
        if need_span_bytes == 0 || need_span_bytes > score_bytes || raw_out.len() < need_span_bytes
        {
            return Err(rule(format!(
                "invalid block score read span {need_span_bytes} (buf={score_bytes}, dst={})",
                raw_out.len()
            )));
        }
        let status_word = self.status_range()?;
        let data = BlockSketchScoreData {
            q,
            basis: self.basis_range()?,
            bounds,
            block_scores: self.block_scores_range()?,
            status: status_word,
        };
        let n_splits =
            sketch_score_split_count(shape.n_kv_head, shape.n_samples, shape.past_blocks);
        if n_splits > 1
            && shape.n_samples <= MAX_SCORE_PARTIALS_SAMPLES
            && n_splits <= AUTO_SCORE_PARTIALS_SPLITS
            && let Some(part_buf) = self.score_partials.as_ref()
        {
            let part_bytes =
                crate::kernels::cuda::resident::sparse_block_sketch::score_split_partials_bytes(
                    shape.n_q_head,
                    shape.n_samples,
                    n_splits,
                    shape.rank,
                )
                .ok_or_else(|| rule("split score partials byte size overflow".into()))?;
            ctx.sparse_block_sketch_score_split(
                stream,
                shape,
                n_splits,
                data,
                part_buf.range(0, part_bytes)?,
            )?;
        } else {
            ctx.sparse_block_sketch_score(stream, shape, data)?;
        }
        let pinned_cell = self
            .scores_pinned
            .as_ref()
            .ok_or_else(|| rule("scores_pinned buffer not allocated".into()))?;
        let mut pinned = pinned_cell.borrow_mut();
        let scores_range = scores_buf.range(0, need_span_bytes)?;
        let queued = ctx
            .copy_to_pinned(stream, scores_range, &mut pinned, 0)
            .and_then(|()| ctx.copy_to_pinned(stream, status_word, &mut pinned, score_bytes));
        pinned.synchronize_after_enqueue(stream, queued)?;
        pinned.read(0, &mut raw_out[..need_span_bytes])?;
        let mut status_bytes = [0u8; 4];
        pinned.read(score_bytes, &mut status_bytes)?;
        Ok(u32::from_le_bytes(status_bytes))
    }

    /// Eagerly resets sub-blocks `[ceil(tokens / sketch_block_tokens) .. sketch_blocks())` across
    /// every layer on `stream` so graph-capturable decode steps never issue conditional resets.
    pub(crate) fn reset_bounds_from(
        &self,
        ctx: &CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        tokens: usize,
    ) -> Result<(), EngError> {
        let Some(bt) = self.sketch_block_tokens.or(self.block_tokens) else {
            return Ok(());
        };
        if self.block_bounds.is_none() {
            return Ok(());
        }
        let blocks = self.sketch_blocks();
        let keep = tokens.div_ceil(bt).min(blocks);
        if keep < blocks {
            let pairs = self.cfg.rank / 2;
            let max_blk_chunk = ((65_535usize * 256) / pairs.max(1)).max(1);
            for layer in 0..self.geom.layers {
                let mut cur = keep;
                while cur < blocks {
                    let end = (cur + max_blk_chunk).min(blocks);
                    ctx.sparse_block_sketch_reset(
                        stream,
                        self.block_bounds_plane(layer)?,
                        crate::kernels::cuda::resident::sparse_block_sketch::BlockSketchResetShape {
                            n_kv_head: self.geom.n_kv_head,
                            blocks,
                            rank: self.cfg.rank,
                            blk_begin: cur,
                            blk_end: end,
                        },
                    )?;
                    cur = end;
                }
            }
        }
        for cell in &self.bounds_reset_from {
            cell.set(blocks);
        }
        Ok(())
    }

    pub(crate) fn bounds_all_ready(&self) -> bool {
        self.block_bounds.is_none()
            || self
                .bounds_reset_from
                .iter()
                .all(|c| c.get() >= self.sketch_blocks())
    }

    pub(crate) fn bounds_covers(&self, layer: usize, past_blocks: usize) -> bool {
        let sub_per_blk = self.sketch_sub_blocks_per_block();
        let need_sub = past_blocks
            .saturating_mul(sub_per_blk)
            .min(self.sketch_blocks());
        self.block_bounds.is_some()
            && self
                .bounds_reset_from
                .get(layer)
                .is_some_and(|c| c.get() >= need_sub)
    }

    /// Selection row output: `u32 [n_kv_head][top_k + sink + recent]`.
    pub(crate) fn indices_range(&self) -> Result<DeviceRange<'_>, EngError> {
        let bytes = self.geom.n_kv_head * self.cfg.row() * 4;
        self.indices.range(0, bytes)
    }

    /// Per-KV-head pick counts: `u32 [n_kv_head]`.
    pub(crate) fn counts_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.counts.range(0, self.geom.n_kv_head * 4)
    }

    pub(crate) fn scores_buffer(&self) -> Result<&DeviceBuffer, EngError> {
        self.scores
            .as_ref()
            .ok_or_else(|| rule("per-token scores plane omitted in block_only mode".into()))
    }

    pub(crate) fn indices_buffer(&self) -> &DeviceBuffer {
        &self.indices
    }

    pub(crate) fn counts_buffer(&self) -> &DeviceBuffer {
        &self.counts
    }

    /// Private decode status word (`u32` mask; read via `sparse_decode::status_refused`).
    pub(crate) fn status_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.status.range(0, 4)
    }

    /// Underlying status word buffer for host readback checks.
    pub(crate) fn status_buffer(&self) -> &DeviceBuffer {
        &self.status
    }

    pub(crate) fn cfg(&self) -> &SparseConfig {
        &self.cfg
    }

    /// Sparse plane index for `full_ordinal` within the admitted plane count.
    pub(crate) fn plane_of(&self, full_ordinal: usize) -> Option<usize> {
        self.geom.plane_of(full_ordinal)
    }

    pub(crate) fn rank(&self) -> usize {
        self.cfg.rank
    }

    pub(crate) fn cells(&self) -> usize {
        self.geom.capacity
    }

    pub(crate) fn n_kv_head(&self) -> usize {
        self.geom.n_kv_head
    }

    pub(crate) fn n_head(&self) -> usize {
        self.geom.n_q_head
    }

    pub(crate) fn head_dim(&self) -> usize {
        self.geom.head_dim
    }

    pub(crate) fn sink(&self) -> usize {
        self.cfg.sink
    }

    pub(crate) fn recent(&self) -> usize {
        self.cfg.recent
    }

    pub(crate) fn top_k(&self) -> usize {
        self.cfg.top_k
    }

    pub(crate) fn row(&self) -> usize {
        self.cfg.row()
    }

    /// Reports the resolved `FIFI_SPARSE_TOPK_PACKED` switch value.
    #[allow(
        dead_code,
        reason = "accessor mirroring score_ordered for callers inspecting resolved packed top-k policy"
    )]
    pub(crate) fn packed_topk(&self) -> bool {
        self.packed_topk
    }

    /// Reports the resolved `FIFI_SPARSE_DECODE_SCORE_ORDERED` switch value.
    ///
    /// Pair this switch with `FIFI_SPARSE_TOPK_PACKED=1` through [`Self::launch_topk`] for
    /// descending-score order at `capacity <= 65_536` and `top_k <= 4_096`. Larger shapes fall
    /// back to exact 32-bit `sparse_topk`.
    pub(crate) fn score_ordered(&self) -> bool {
        self.score_ordered
    }

    /// Launches packed 32-bit top-k for eligible shapes under `FIFI_SPARSE_TOPK_PACKED=1`.
    /// Falls back to exact 32-bit `sparse_topk` otherwise.
    ///
    /// `sparse_topk_packed` reads `kv_len_word` (`StepParams.kv_len == pos + 1`).
    /// `sparse_topk` reads `pos_word` (`StepParams.pos`).
    pub(crate) fn launch_topk(
        &self,
        ctx: &CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        top_k: usize,
        pos_word: DeviceRange<'_>,
        kv_len_word: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::sparse_topk::{
            SparseTopkData, SparseTopkPackedData, SparseTopkPackedShape, SparseTopkShape,
        };
        if super::packed_topk::packed_topk_eligible(self.packed_topk, self.geom.capacity, top_k) {
            let shape = SparseTopkPackedShape {
                n_kv_head: self.geom.n_kv_head,
                blocks: self.geom.capacity,
                top_k,
                sink: self.cfg.sink,
                recent: self.cfg.recent,
            };
            let indices = self.indices_range()?.slice(0, shape.index_bytes())?;
            ctx.sparse_topk_packed(
                stream,
                shape,
                SparseTopkPackedData {
                    scores: self.scores_range()?,
                    indices,
                    packed_keys: None,
                    counts: self.counts_range()?,
                },
                kv_len_word,
                status,
            )
        } else {
            let shape = SparseTopkShape {
                n_kv_head: self.geom.n_kv_head,
                cells: self.geom.capacity,
                top_k,
                sink: self.cfg.sink,
                recent: self.cfg.recent,
            };
            let indices = self.indices_range()?.slice(0, shape.index_bytes())?;
            ctx.sparse_topk(
                stream,
                shape,
                SparseTopkData {
                    scores: self.scores_range()?,
                    indices,
                    counts: self.counts_range()?,
                },
                pos_word,
                status,
            )
        }
    }

    /// Builds the `SparseDecodeShape` matching this executor geometry and attention `scale`.
    pub(crate) fn decode_shape(
        &self,
        scale: f32,
    ) -> crate::kernels::cuda::resident::sparse_decode::SparseDecodeShape {
        crate::kernels::cuda::resident::sparse_decode::SparseDecodeShape {
            n_kv_head: self.geom.n_kv_head,
            n_head: self.geom.n_q_head,
            head_dim: self.geom.head_dim,
            cells: self.geom.capacity,
            row: self.cfg.row(),
            scale,
        }
    }

    /// Clears the chain status word ahead of a queued `score -> topk -> decode` chain on `stream`.
    pub(crate) fn clear_status(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        self.status.zero_at(stream, 0, 4)
    }

    /// Stream-ordered blocking read of the chain status word to detect post-launch refusal.
    pub(crate) fn decode_refused(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<bool, EngError> {
        let mut word = [0u8; 4];
        self.status.read_at(stream, 0, &mut word)?;
        let refused =
            crate::kernels::cuda::resident::sparse_decode::status_refused(u32::from_le_bytes(word));
        if refused {
            self.fallbacks.set(self.fallbacks.get() + 1);
        }
        Ok(refused)
    }

    /// Count of post-launch dense fallbacks taken by this session.
    pub(crate) fn fallbacks(&self) -> u64 {
        self.fallbacks.get()
    }

    /// Per-plane host chain-launch counts recorded by this session.
    pub(crate) fn plane_launches(&self) -> Vec<u64> {
        self.launches.iter().map(|c| c.get()).collect()
    }

    pub(crate) fn note_launch(&self, plane: usize) {
        if let Some(counter) = self.launches.get(plane) {
            counter.set(counter.get() + 1);
        }
    }

    /// Advances the sketch-valid prefix after appending one row at `pos`.
    pub(crate) fn note_appended(&self, pos: usize) {
        self.sketch_prefix.note_appended(pos);
    }

    /// Advances the sketch-valid prefix after committing `rows` prefill tokens starting at `p0`.
    pub(crate) fn note_prefill(&self, p0: usize, rows: usize) {
        self.sketch_prefix.note_prefill(p0, rows);
    }

    /// Clamps the sketch-valid prefix to `tokens` on checkpoint restore or reset.
    pub(crate) fn note_restore(&self, tokens: usize) {
        self.sketch_prefix.note_restore(tokens);
        if let Some(bt) = self.sketch_block_tokens.or(self.block_tokens) {
            let keep = tokens.div_ceil(bt);
            for cell in &self.bounds_reset_from {
                cell.set(cell.get().min(keep));
            }
        }
    }

    /// True when `[0..visible_keys)` is covered by this session's sketch prefix.
    pub(crate) fn sketch_covers(&self, visible_keys: usize) -> bool {
        visible_keys <= self.sketch_prefix.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> SparseGeometry {
        SparseGeometry {
            n_q_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            layers: 28,
            capacity: 1 << 17,
        }
    }

    #[test]
    fn plane_of_maps_ordinals_within_layers() {
        let mut g = geom();
        g.layers = 10;
        for ordinal in 0..10 {
            assert_eq!(g.plane_of(ordinal), Some(ordinal));
        }
        assert_eq!(g.plane_of(10), None);
    }

    #[test]
    fn head_dim_admission_matches_the_decode_wrapper() {
        let mut g = geom();
        g.head_dim = 64;
        assert!(g.check(&SparseConfig::default()).is_err());
        g.head_dim = 128;
        assert!(g.check(&SparseConfig::default()).is_ok());
        g.head_dim = 256;
        assert!(g.check(&SparseConfig::default()).is_ok());
    }

    #[test]
    fn basis_valid_for_requires_the_sink_recent_window() {
        let cfg = SparseConfig::default();
        let need = cfg.sink + cfg.recent;
        assert!(!cfg.basis_valid_for(need - 1));
        assert!(!cfg.basis_valid_for(need));
        assert!(cfg.basis_valid_for(need + 1));
    }

    #[test]
    fn sketch_prefix_grows_only_over_the_contiguous_session_appends() {
        let p = sketch_binding::SketchPrefix::new();
        assert_eq!(p.get(), 0, "a fresh session has no valid sketch");
        p.note_appended(0);
        p.note_appended(1);
        assert_eq!(p.get(), 2, "contiguous appends grow the prefix");
        p.note_appended(60);
        assert_eq!(p.get(), 2, "an append past a hole never grows the prefix");
        p.note_appended(2);
        assert_eq!(
            p.get(),
            3,
            "the prefix resumes growing only when contiguous"
        );
    }

    #[test]
    fn sketch_prefix_rewinds_with_a_restore() {
        let p = sketch_binding::SketchPrefix::new();
        for pos in 0..100 {
            p.note_appended(pos);
        }
        p.note_restore(60);
        assert_eq!(p.get(), 60);
        p.note_appended(60);
        assert_eq!(p.get(), 61, "re-appends grow the rewound prefix again");
        let q = sketch_binding::SketchPrefix::new();
        q.note_restore(60);
        assert_eq!(q.get(), 0);
        q.note_appended(60);
        assert_eq!(q.get(), 0);
    }

    #[test]
    fn sketch_prefix_grows_only_over_committed_contiguous_prefill() {
        let p = sketch_binding::SketchPrefix::new();
        p.note_prefill(0, 2048);
        assert_eq!(p.get(), 2048, "a prefill from zero commits its rows");
        p.note_prefill(2048, 512);
        assert_eq!(p.get(), 2560);
        p.note_prefill(4096, 512);
        assert_eq!(p.get(), 2560);
        p.note_prefill(1024, 512);
        assert_eq!(p.get(), 2560);
        p.note_appended(2560);
        assert_eq!(p.get(), 2561);
        p.note_restore(2048);
        assert_eq!(p.get(), 2048);
        p.note_prefill(4096, 512);
        assert_eq!(p.get(), 2048, "a prefill past the hole stays fail-closed");
        p.note_prefill(2048, 256);
        assert_eq!(p.get(), 2304);
    }

    #[test]
    fn plane_bytes_matches_the_hand_formula() {
        let cfg = SparseConfig::default();
        let bytes = plane_bytes(&geom(), &cfg);
        let sketch = 28.0 * 8.0 * (1 << 17) as f64 * 16.0 * 2.0;
        assert!((bytes as f64 - sketch).abs() > 1.0, "sketch must dominate");
        assert_eq!(
            bytes,
            939_524_096 + 8 * 16 * 128 * 4 + 8 * (1 << 17) * 4 + 8 * 324 * 4 + 32 + 4
        );
        let with_blocks = plane_bytes_with_block_tokens(&geom(), &cfg, Some(128));
        assert_eq!(with_blocks, bytes + 8 * ((1 << 17) / 128) * 4);
        let block_only = plane_bytes_with_full_options(&geom(), &cfg, Some(128), true, true);
        let bounds = 28u64 * 8 * ((1 << 17) / 128) * 2 * 16 * 2;
        let block_scores = 8u64 * ((1 << 17) / 128) * 4;
        let partials = score_partials_bytes(geom().n_q_head, cfg.rank);
        assert_eq!(
            block_only,
            with_blocks - (939_524_096 + 8 * (1 << 17) * 4) + bounds + block_scores + partials
        );
        assert_eq!(
            939_524_096u64 / bounds,
            64,
            "block bounds must be 64x smaller than per-token sketch at bt=128"
        );
        let sub16 = plane_bytes_with_sketch_options(&geom(), &cfg, Some(128), true, true, Some(16));
        assert_eq!(sub16 - block_only, (bounds + block_scores) * 7);
        assert_eq!(
            939_524_096u64 / (bounds * 8),
            8,
            "sub-block 16 bounds must be 8x smaller than per-token sketch"
        );
    }

    #[test]
    fn geometry_refusals() {
        let cfg = SparseConfig::default();
        let mut g = geom();
        g.n_q_head = 30;
        assert!(g.check(&cfg).is_err());
        let mut g = geom();
        g.head_dim = 100;
        assert!(g.check(&cfg).is_err());
        let mut g = geom();
        g.capacity = 60;
        assert!(g.check(&cfg).is_err());
        let bad = SparseConfig { rank: 512, ..cfg };
        assert!(geom().check(&bad).is_err());
    }

    #[test]
    fn basis_is_deterministic_and_orthonormal() {
        let (h, d, r) = (4usize, 64usize, 6usize);
        let a = projection_basis(h, d, r);
        let b = projection_basis(h, d, r);
        assert_eq!(a, b, "same seed, same bits");
        for head in 0..h {
            let base = head * r * d;
            for i in 0..r {
                for j in 0..r {
                    let dot: f32 = (0..d)
                        .map(|k| a[base + i * d + k] * a[base + j * d + k])
                        .sum();
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - want).abs() < 1e-4,
                        "head {head} rows {i},{j} dot {dot}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn sparse_exec_block_sums_allocation_and_zero_block_tokens_refusal() {
        if !crate::kernels::cuda::device_present(
            "sparse_exec::sparse_exec_block_sums_allocation_and_zero_block_tokens_refusal",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let g = SparseGeometry {
            n_q_head: 16,
            n_kv_head: 2,
            head_dim: 256,
            layers: 1,
            capacity: 524_288,
        };
        let cfg = SparseConfig::default();
        assert!(matches!(
            SparseExec::new_with_block_tokens(&ctx, g, cfg, 0, 0),
            Err(EngError::BadRequest(_))
        ));
        let exec = SparseExec::new_with_block_tokens(&ctx, g, cfg, 0, 128).expect("alloc sparse");
        assert_eq!(exec.blocks(), 4096);
        assert_eq!(exec.block_sums_range().expect("range").bytes(), 32_768);
        assert_eq!(exec.block_sums_buffer().expect("buf").bytes(), 32_768);
        // Sub-block Quest bounds (16 tokens) must keep bounds_reset_from and note_restore in sub-blocks.
        let sub_g = SparseGeometry {
            n_q_head: 16,
            n_kv_head: 2,
            head_dim: 256,
            layers: 1,
            capacity: 1024,
        };
        let sub = SparseExec::new_with_sketch_options(&ctx, sub_g, cfg, 0, 128, true, true, 16)
            .expect("alloc sub16");
        assert_eq!(sub.blocks(), 8);
        assert_eq!(sub.sketch_blocks(), 64);
        assert_eq!(sub.sketch_sub_blocks_per_block(), 8);
        assert!(sub.bounds_all_ready());
        sub.note_restore(128);
        assert!(sub.bounds_covers(0, 1));
        assert!(!sub.bounds_covers(0, 2));
        assert!(!sub.bounds_all_ready());
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn score_blocks_and_read_exercises_split_fallback_status_and_refusals() {
        use crate::family::step::block_sketch::score_blocks_minmax_cpu;
        use crate::kernels::cuda::resident::sparse_block_sketch::{
            BlockSketchAppendData, BlockSketchAppendShape, BlockSketchScoreShape,
            sketch_score_split_count,
        };
        if !crate::kernels::cuda::device_present(
            "sparse_exec::score_blocks_and_read_exercises_split_fallback_status_and_refusals",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (hq, hkv, hd, rank, cap) = (16usize, 2usize, 256usize, 16usize, 2048usize);
        let g = SparseGeometry {
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            layers: 1,
            capacity: cap,
        };
        let cfg = SparseConfig {
            rank,
            ..SparseConfig::default()
        };
        let exec = SparseExec::new_with_sketch_options(&ctx, g, cfg, 0, 128, true, true, 1)
            .expect("alloc splitk sparse exec");
        assert_eq!(exec.sketch_blocks(), cap);
        assert_eq!(sketch_score_split_count(hkv, 1, cap), 4);
        assert!(exec.admitted_bytes >= score_partials_bytes(hq, rank));

        let mut k = vec![0.0f32; 16 * hkv * hd];
        for (i, v) in k.iter_mut().enumerate() {
            *v = (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02;
        }
        let k_bytes: Vec<u8> = k.iter().flat_map(|v| v.to_le_bytes()).collect();
        let k_dev = ctx.upload(&k_bytes).expect("k");
        let basis = projection_basis(hkv, hd, rank);
        for p0 in (0..cap).step_by(16) {
            ctx.sparse_block_sketch_append_chunk(
                &stream,
                BlockSketchAppendShape {
                    rows: 16,
                    n_kv_head: hkv,
                    head_dim: hd,
                    rank,
                    cells: cap,
                    block_tokens: 1,
                    blocks: cap,
                },
                BlockSketchAppendData {
                    k: k_dev.range(0, k_bytes.len()).expect("kr"),
                    basis: exec.basis_range().expect("bas"),
                    bounds: exec.block_bounds_plane(0).expect("bd"),
                },
                p0,
            )
            .expect("append bounds");
        }
        let mut bounds_raw = vec![0u8; hkv * cap * 2 * rank * 2];
        exec.block_bounds
            .as_ref()
            .expect("bounds buf")
            .read_at(&stream, 0, &mut bounds_raw)
            .expect("read bounds");
        let bounds_u16: Vec<u16> = bounds_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();

        let score_bytes = hkv * cap * 4;
        let q_single: Vec<f32> = (0..hq * hd)
            .map(|i| (((i * 17 + 3) % 71) as f32 - 35.0) * 0.01)
            .collect();
        let q1_dev = ctx
            .upload(
                &q_single
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("q1");
        let scale = 1.0 / (rank as f32).sqrt();
        let sh1 = BlockSketchScoreShape {
            n_samples: 1,
            q_stride_floats: 0,
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            blocks: cap,
            past_blocks: cap,
            scale,
            q_total_rows: 0,
        };
        let mut raw = vec![0u8; score_bytes];
        // Invalid read spans must be refused before launching.
        assert!(
            exec.score_blocks_and_read(
                &ctx,
                &stream,
                sh1,
                q1_dev.range(0, q_single.len() * 4).expect("q1r"),
                exec.block_bounds_plane(0).expect("bd"),
                0,
                &mut raw,
            )
            .is_err()
        );
        assert!(
            exec.score_blocks_and_read(
                &ctx,
                &stream,
                sh1,
                q1_dev.range(0, q_single.len() * 4).expect("q1r"),
                exec.block_bounds_plane(0).expect("bd"),
                score_bytes + 4,
                &mut raw,
            )
            .is_err()
        );

        // Active split-reduce path (n_splits == 4) parity against host reference.
        exec.clear_status(&stream).expect("clear status");
        let st1 = exec
            .score_blocks_and_read(
                &ctx,
                &stream,
                sh1,
                q1_dev.range(0, q_single.len() * 4).expect("q1r"),
                exec.block_bounds_plane(0).expect("bd"),
                score_bytes,
                &mut raw,
            )
            .expect("split score");
        assert_eq!(st1, 0);
        let ref1 = score_blocks_minmax_cpu(
            &q_single,
            hq * hd,
            &basis,
            &bounds_u16,
            1,
            hq,
            hkv,
            hd,
            rank,
            cap,
            cap,
            scale,
        )
        .expect("ref1");
        for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            let got = f32::from_le_bytes(*chunk);
            assert!(
                (got - ref1[i]).abs() <= 1e-4,
                "split[{i}] got={got} ref={}",
                ref1[i]
            );
        }

        // n_samples == 9 (> MAX_SCORE_PARTIALS_SAMPLES) must fall back cleanly to unsplit score.
        let q9 = vec![0.02f32; 9 * hq * hd];
        let q9_dev = ctx
            .upload(&q9.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .expect("q9");
        let sh9 = BlockSketchScoreShape {
            n_samples: 9,
            q_stride_floats: hq * hd,
            n_q_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            rank,
            blocks: cap,
            past_blocks: cap,
            scale,
            q_total_rows: 0,
        };
        exec.clear_status(&stream).expect("clear status 9");
        let st9 = exec
            .score_blocks_and_read(
                &ctx,
                &stream,
                sh9,
                q9_dev.range(0, q9.len() * 4).expect("q9r"),
                exec.block_bounds_plane(0).expect("bd"),
                score_bytes,
                &mut raw,
            )
            .expect("fallback score");
        assert_eq!(st9, 0);

        // Inverted bounds (lo > hi) must surface status mask 4 through scores_pinned.
        let mut inv = vec![0u8; 2 * rank * 2];
        inv[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // +1.0
        inv[rank * 2..rank * 2 + 2].copy_from_slice(&0xbc00u16.to_le_bytes()); // -1.0
        exec.block_bounds
            .as_ref()
            .expect("bounds buf")
            .write_at(&stream, 0, &inv)
            .expect("poison bounds");
        exec.clear_status(&stream).expect("clear status inv");
        let st_inv = exec
            .score_blocks_and_read(
                &ctx,
                &stream,
                sh1,
                q1_dev.range(0, q_single.len() * 4).expect("q1r"),
                exec.block_bounds_plane(0).expect("bd"),
                score_bytes,
                &mut raw,
            )
            .expect("poisoned split score");
        assert_eq!(st_inv, 4);
    }
}
