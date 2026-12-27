//! Safe launch wrappers for Level-2 Quest-style min/max block-summary sketches.
//!
//! All entries enqueue strictly on `stream` with zero allocations, zero copies, and zero syncs.
//! `sparse_block_sketch_score` clears `block_scores` on `stream` before running the multi-query
//! upper-bound softmax reduction.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::sparse_block_sketch::{
    BlockSketchAppendDataRaw, sparse_block_sketch_append_chunk_launch,
    sparse_block_sketch_append_launch,
};
use crate::kernels::cuda::native::resident::sparse_block_sketch::{
    BlockSketchAppendFusedDataRaw, BlockSketchAppendInts, BlockSketchResetInts,
    BlockSketchScoreDataRaw, BlockSketchScoreInts, BlockSketchWordsRaw,
    sparse_block_sketch_append_chunk_fused_launch, sparse_block_sketch_append_fused_launch,
    sparse_block_sketch_reset_launch, sparse_block_sketch_score_launch,
    sparse_block_sketch_score_split_launch,
};

pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 1024;
pub(crate) const MAX_N_KV_HEAD: usize = 64;
pub(crate) const MAX_GROUP: usize = 16;
pub(crate) const MAX_PROJECTION: usize = 4096;
pub(crate) const MIN_RANK: usize = 2;
pub(crate) const MAX_RANK: usize = 1024;
pub(crate) const MAX_DECODE_ROWS: usize = 16;
pub(crate) const MAX_CHUNK_ROWS: usize = 65_535;
pub(crate) const MAX_SAMPLES: usize = 65_535;
pub(crate) const MAX_CELLS: usize = (1 << 30) - 1;
pub(crate) const MAX_BLOCKS: usize = 1 << 24;
pub(crate) const MAX_SCORE_SPLITS: usize = 64;

/// Bytes required for `sparse_block_sketch_score_split`'s combined `(m, l)` partials and
/// precomputed `qz` buffer: `n_q_head * n_samples * (2 * n_splits + rank) * 4`.
pub(crate) fn score_split_partials_bytes(
    n_q_head: usize,
    n_samples: usize,
    n_splits: usize,
    rank: usize,
) -> Option<usize> {
    let per_head_sample = n_splits.checked_mul(2)?.checked_add(rank)?;
    n_q_head
        .checked_mul(n_samples)?
        .checked_mul(per_head_sample)?
        .checked_mul(4)
}

/// Picks a split factor targeting up to 128 total CTAs while keeping at least 512 sub-blocks per
/// split. The function caps the split factor at 32 splits so per-CTA `Q*basis` recomputation
/// never dominates.
pub(crate) fn sketch_score_split_count(
    n_kv_head: usize,
    n_samples: usize,
    past_blocks: usize,
) -> usize {
    if past_blocks < 1024 || n_kv_head == 0 || n_samples == 0 {
        return 1;
    }
    let base = n_kv_head.saturating_mul(n_samples).max(1);
    let by_ctas = 128usize.div_ceil(base);
    let cap = (past_blocks / 512).clamp(1, 32);
    by_ctas.clamp(1, cap)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockSketchResetShape {
    pub(crate) n_kv_head: usize,
    pub(crate) blocks: usize,
    pub(crate) rank: usize,
    pub(crate) blk_begin: usize,
    pub(crate) blk_end: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockSketchAppendShape {
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) rank: usize,
    pub(crate) cells: usize,
    pub(crate) block_tokens: usize,
    pub(crate) blocks: usize,
}

impl BlockSketchAppendShape {
    fn k_bytes(&self) -> usize {
        self.rows
            .saturating_mul(self.n_kv_head)
            .saturating_mul(self.head_dim)
            .saturating_mul(4)
    }

    fn basis_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.rank)
            .saturating_mul(self.head_dim)
            .saturating_mul(4)
    }

    fn bounds_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.blocks)
            .saturating_mul(2)
            .saturating_mul(self.rank)
            .saturating_mul(2)
    }

    fn sketch_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells)
            .saturating_mul(self.rank)
            .saturating_mul(2)
    }
}

pub(crate) struct BlockSketchAppendData<'a> {
    pub(crate) k: DeviceRange<'a>,
    pub(crate) basis: DeviceRange<'a>,
    pub(crate) bounds: DeviceRange<'a>,
}

pub(crate) struct BlockSketchAppendFusedData<'a> {
    pub(crate) k: DeviceRange<'a>,
    pub(crate) basis: DeviceRange<'a>,
    pub(crate) sketch: DeviceRange<'a>,
    pub(crate) bounds: DeviceRange<'a>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockSketchScoreShape {
    pub(crate) n_samples: usize,
    pub(crate) q_stride_floats: usize,
    pub(crate) n_q_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) rank: usize,
    pub(crate) blocks: usize,
    pub(crate) past_blocks: usize,
    pub(crate) scale: f32,
    pub(crate) q_total_rows: usize,
}

pub(crate) struct BlockSketchScoreData<'a> {
    pub(crate) q: DeviceRange<'a>,
    pub(crate) basis: DeviceRange<'a>,
    pub(crate) bounds: DeviceRange<'a>,
    pub(crate) block_scores: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, v: usize) -> Result<c_int, EngError> {
    c_int::try_from(v).map_err(|_| rule(tag, &format!("value {v} exceeds i32::MAX")))
}

fn check_append_shape(
    tag: &str,
    s: &BlockSketchAppendShape,
    max_rows: usize,
) -> Result<BlockSketchAppendInts, EngError> {
    if !(1..=max_rows).contains(&s.rows) {
        return Err(rule(tag, &format!("rows {} not in 1..={max_rows}", s.rows)));
    }
    if !(1..=MAX_N_KV_HEAD).contains(&s.n_kv_head) {
        return Err(rule(
            tag,
            &format!("n_kv_head {} not in 1..={MAX_N_KV_HEAD}", s.n_kv_head),
        ));
    }
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
    {
        return Err(rule(
            tag,
            &format!(
                "head_dim {} must be multiple of {MIN_HEAD_DIM} in {MIN_HEAD_DIM}..={MAX_HEAD_DIM}",
                s.head_dim
            ),
        ));
    }
    if !(MIN_RANK..=MAX_RANK.min(s.head_dim)).contains(&s.rank) || !s.rank.is_multiple_of(2) {
        return Err(rule(
            tag,
            &format!(
                "rank {} must be even in {MIN_RANK}..=min(head_dim, {MAX_RANK})",
                s.rank
            ),
        ));
    }
    if s.cells < s.rows || s.cells > MAX_CELLS {
        return Err(rule(
            tag,
            &format!("cells {} not in {}..={MAX_CELLS}", s.cells, s.rows),
        ));
    }
    if s.block_tokens < 1 || s.block_tokens > s.cells {
        return Err(rule(
            tag,
            &format!("block_tokens {} not in 1..={}", s.block_tokens, s.cells),
        ));
    }
    let want_blocks = s.cells.div_ceil(s.block_tokens);
    if s.blocks < 1 || s.blocks > MAX_BLOCKS || s.blocks != want_blocks {
        return Err(rule(
            tag,
            &format!(
                "blocks {} must equal ceil(cells/block_tokens)={want_blocks} in 1..={MAX_BLOCKS}",
                s.blocks
            ),
        ));
    }
    Ok(BlockSketchAppendInts {
        rows: to_int(tag, s.rows)?,
        n_kv_head: to_int(tag, s.n_kv_head)?,
        head_dim: to_int(tag, s.head_dim)?,
        rank: to_int(tag, s.rank)?,
        cells: to_int(tag, s.cells)?,
        block_tokens: to_int(tag, s.block_tokens)?,
        blocks: to_int(tag, s.blocks)?,
    })
}

fn check_append_ranges(
    data: &BlockSketchAppendData<'_>,
    shape: &BlockSketchAppendShape,
) -> Result<(), EngError> {
    require_fit("k", &data.k, shape.k_bytes(), 4)?;
    require_fit("basis", &data.basis, shape.basis_bytes(), 4)?;
    require_fit("bounds", &data.bounds, shape.bounds_bytes(), 4)?;
    let bounds = Claim::of("bounds", &data.bounds, shape.bounds_bytes());
    require_apart(&bounds, &Claim::of("k", &data.k, shape.k_bytes()))?;
    require_apart(
        &bounds,
        &Claim::of("basis", &data.basis, shape.basis_bytes()),
    )
}

fn check_append_fused_ranges(
    data: &BlockSketchAppendFusedData<'_>,
    shape: &BlockSketchAppendShape,
) -> Result<(), EngError> {
    require_fit("k", &data.k, shape.k_bytes(), 4)?;
    require_fit("basis", &data.basis, shape.basis_bytes(), 4)?;
    require_fit("sketch", &data.sketch, shape.sketch_bytes(), 4)?;
    require_fit("bounds", &data.bounds, shape.bounds_bytes(), 4)?;
    let sketch = Claim::of("sketch", &data.sketch, shape.sketch_bytes());
    let bounds = Claim::of("bounds", &data.bounds, shape.bounds_bytes());
    let k = Claim::of("k", &data.k, shape.k_bytes());
    let basis = Claim::of("basis", &data.basis, shape.basis_bytes());
    require_apart(&sketch, &bounds)?;
    require_apart(&sketch, &k)?;
    require_apart(&sketch, &basis)?;
    require_apart(&bounds, &k)?;
    require_apart(&bounds, &basis)
}

impl CudaContext {
    /// Initializes blocks `[blk_begin, blk_end)` of one layer's `[n_kv_head][blocks][2][rank]`
    /// fp16 bounds plane to `lo=+inf, hi=-inf`.
    pub(crate) fn sparse_block_sketch_reset(
        &self,
        stream: &DeviceStream,
        bounds: DeviceRange<'_>,
        shape: BlockSketchResetShape,
    ) -> Result<(), EngError> {
        const TAG: &str = "sparse_block_sketch_reset";
        self.ensure_usable()?;
        let BlockSketchResetShape {
            n_kv_head,
            blocks,
            rank,
            blk_begin,
            blk_end,
        } = shape;
        if !(1..=MAX_N_KV_HEAD).contains(&n_kv_head)
            || !(1..=MAX_BLOCKS).contains(&blocks)
            || !(MIN_RANK..=MAX_RANK).contains(&rank)
            || !rank.is_multiple_of(2)
            || blk_begin >= blk_end
            || blk_end > blocks
        {
            return Err(rule(TAG, "invalid reset geometry or block range"));
        }
        let pairs = rank / 2;
        let total = (blk_end - blk_begin)
            .checked_mul(pairs)
            .ok_or_else(|| rule(TAG, "grid overflow"))?;
        if total.div_ceil(256) > 65_535 {
            return Err(rule(TAG, "reset span exceeds grid.y limit"));
        }
        let need = n_kv_head
            .checked_mul(blocks)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(rank))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule(TAG, "bounds byte size overflow"))?;
        require_fit("bounds", &bounds, need, 4)?;
        let raw_bounds = self.raw_range(&bounds)?;
        let ints = BlockSketchResetInts {
            n_kv_head: to_int(TAG, n_kv_head)?,
            blocks: to_int(TAG, blocks)?,
            rank: to_int(TAG, rank)?,
            blk_begin: to_int(TAG, blk_begin)?,
            blk_end: to_int(TAG, blk_end)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_reset_launch(raw_stream, raw_bounds, ints)
        })
    }

    /// Folds `shape.rows` decode tokens at device word `*pos` into one layer's block bounds.
    pub(crate) fn sparse_block_sketch_append(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchAppendShape,
        data: BlockSketchAppendData<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_append_shape("sparse_block_sketch_append", &shape, MAX_DECODE_ROWS)?;
        check_append_ranges(&data, &shape)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let status_claim = Claim::of("status", &status, 4);
        for other in [
            Claim::of("k", &data.k, shape.k_bytes()),
            Claim::of("basis", &data.basis, shape.basis_bytes()),
            Claim::of("bounds", &data.bounds, shape.bounds_bytes()),
            Claim::of("pos", &pos, 4),
        ] {
            require_apart(&status_claim, &other)?;
        }
        let raw = BlockSketchAppendDataRaw {
            k: self.raw_range(&data.k)?,
            basis: self.raw_range(&data.basis)?,
            bounds: self.raw_range(&data.bounds)?,
            ints,
        };
        let words = BlockSketchWordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_append_launch(raw_stream, raw, words)
        })
    }

    /// Folds `shape.rows` prefill tokens at host base position `pos0` into one layer's block bounds.
    pub(crate) fn sparse_block_sketch_append_chunk(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchAppendShape,
        data: BlockSketchAppendData<'_>,
        pos0: usize,
    ) -> Result<(), EngError> {
        const TAG: &str = "sparse_block_sketch_append_chunk";
        self.ensure_usable()?;
        let ints = check_append_shape(TAG, &shape, MAX_CHUNK_ROWS)?;
        if pos0
            .checked_add(shape.rows)
            .is_none_or(|end| end > shape.cells)
        {
            return Err(rule(
                TAG,
                &format!(
                    "pos0 {pos0} + rows {} exceeds cells {}",
                    shape.rows, shape.cells
                ),
            ));
        }
        let pos0 = to_int(TAG, pos0)?;
        check_append_ranges(&data, &shape)?;
        let raw = BlockSketchAppendDataRaw {
            k: self.raw_range(&data.k)?,
            basis: self.raw_range(&data.basis)?,
            bounds: self.raw_range(&data.bounds)?,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_append_chunk_launch(raw_stream, raw, pos0)
        })
    }

    /// Writes `shape.rows` decode tokens at device word `*pos` into both `sketch` and `bounds` in
    /// one projection pass.
    pub(crate) fn sparse_block_sketch_append_fused(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchAppendShape,
        data: BlockSketchAppendFusedData<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_append_shape("sparse_block_sketch_append_fused", &shape, MAX_DECODE_ROWS)?;
        check_append_fused_ranges(&data, &shape)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let status_claim = Claim::of("status", &status, 4);
        for other in [
            Claim::of("k", &data.k, shape.k_bytes()),
            Claim::of("basis", &data.basis, shape.basis_bytes()),
            Claim::of("sketch", &data.sketch, shape.sketch_bytes()),
            Claim::of("bounds", &data.bounds, shape.bounds_bytes()),
            Claim::of("pos", &pos, 4),
        ] {
            require_apart(&status_claim, &other)?;
        }
        let raw = BlockSketchAppendFusedDataRaw {
            k: self.raw_range(&data.k)?,
            basis: self.raw_range(&data.basis)?,
            sketch: self.raw_range(&data.sketch)?,
            bounds: self.raw_range(&data.bounds)?,
            ints,
        };
        let words = BlockSketchWordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_append_fused_launch(raw_stream, raw, words)
        })
    }

    /// Writes `shape.rows` prefill tokens at host base position `pos0` into both `sketch` and
    /// `bounds` in one projection pass, reducing bounds updates to at most one `atomicCAS` pair
    /// per `(kvh, blk, pair)`.
    pub(crate) fn sparse_block_sketch_append_chunk_fused(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchAppendShape,
        data: BlockSketchAppendFusedData<'_>,
        pos0: usize,
    ) -> Result<(), EngError> {
        const TAG: &str = "sparse_block_sketch_append_chunk_fused";
        self.ensure_usable()?;
        let ints = check_append_shape(TAG, &shape, MAX_CHUNK_ROWS)?;
        if pos0
            .checked_add(shape.rows)
            .is_none_or(|end| end > shape.cells)
        {
            return Err(rule(
                TAG,
                &format!(
                    "pos0 {pos0} + rows {} exceeds cells {}",
                    shape.rows, shape.cells
                ),
            ));
        }
        let pos0 = to_int(TAG, pos0)?;
        check_append_fused_ranges(&data, &shape)?;
        let raw = BlockSketchAppendFusedDataRaw {
            k: self.raw_range(&data.k)?,
            basis: self.raw_range(&data.basis)?,
            sketch: self.raw_range(&data.sketch)?,
            bounds: self.raw_range(&data.bounds)?,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_append_chunk_fused_launch(raw_stream, raw, pos0)
        })
    }

    /// Computes Quest upper-bound block softmax masses across `n_samples` strided query rows in a
    /// single fused launch, clearing `block_scores` first on `stream`.
    pub(crate) fn sparse_block_sketch_score(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchScoreShape,
        data: BlockSketchScoreData<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "sparse_block_sketch_score";
        self.ensure_usable()?;
        let group = shape.n_q_head.checked_div(shape.n_kv_head).unwrap_or(0);
        if !(1..=MAX_SAMPLES).contains(&shape.n_samples)
            || !(1..=MAX_N_KV_HEAD).contains(&shape.n_kv_head)
            || !(1..=MAX_GROUP).contains(&group)
            || group * shape.n_kv_head != shape.n_q_head
            || !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(MIN_RANK..=MAX_RANK.min(shape.head_dim)).contains(&shape.rank)
            || !shape.rank.is_multiple_of(2)
            || group * shape.rank > MAX_PROJECTION
            || !(1..=MAX_BLOCKS).contains(&shape.blocks)
            || !(1..=shape.blocks).contains(&shape.past_blocks)
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule(TAG, "invalid block-sketch score shape"));
        }
        let q_row = shape
            .n_q_head
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule(TAG, "q_row overflow"))?;
        let q_floats = if shape.n_samples == 1 {
            if shape.q_total_rows != 0 {
                return Err(rule(TAG, "q_total_rows must be 0 when n_samples == 1"));
            }
            q_row
        } else {
            if shape.q_stride_floats < q_row {
                return Err(rule(
                    TAG,
                    &format!("q_stride_floats {} < q_row {q_row}", shape.q_stride_floats),
                ));
            }
            let span_rows = if shape.q_total_rows == 0 {
                shape.n_samples
            } else {
                if shape.q_total_rows < shape.n_samples {
                    return Err(rule(
                        TAG,
                        &format!(
                            "q_total_rows {} < n_samples {}",
                            shape.q_total_rows, shape.n_samples
                        ),
                    ));
                }
                shape.q_total_rows
            };
            (span_rows - 1)
                .checked_mul(shape.q_stride_floats)
                .and_then(|v| v.checked_add(q_row))
                .ok_or_else(|| rule(TAG, "q span overflow"))?
        };
        let q_bytes = q_floats
            .checked_mul(4)
            .ok_or_else(|| rule(TAG, "q bytes overflow"))?;
        let b_bytes = shape.n_kv_head * shape.rank * shape.head_dim * 4;
        let bounds_bytes = shape.n_kv_head * shape.blocks * 2 * shape.rank * 2;
        let out_bytes = shape.n_kv_head * shape.blocks * 4;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("basis", &data.basis, b_bytes, 4)?;
        require_fit("bounds", &data.bounds, bounds_bytes, 4)?;
        require_fit("block_scores", &data.block_scores, out_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let out_claim = Claim::of("block_scores", &data.block_scores, out_bytes);
        let status_claim = Claim::of("status", &data.status, 4);
        for read in [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("basis", &data.basis, b_bytes),
            Claim::of("bounds", &data.bounds, bounds_bytes),
        ] {
            require_apart(&out_claim, &read)?;
            require_apart(&status_claim, &read)?;
        }
        require_apart(&out_claim, &status_claim)?;
        let raw = BlockSketchScoreDataRaw {
            q: self.raw_range(&data.q)?,
            basis: self.raw_range(&data.basis)?,
            bounds: self.raw_range(&data.bounds)?,
            block_scores: self.raw_range(&data.block_scores)?,
            status: self.raw_range(&data.status)?,
            ints: BlockSketchScoreInts {
                n_samples: to_int(TAG, shape.n_samples)?,
                q_stride_floats: to_int(TAG, shape.q_stride_floats)?,
                n_q_head: to_int(TAG, shape.n_q_head)?,
                n_kv_head: to_int(TAG, shape.n_kv_head)?,
                head_dim: to_int(TAG, shape.head_dim)?,
                rank: to_int(TAG, shape.rank)?,
                blocks: to_int(TAG, shape.blocks)?,
                past_blocks: to_int(TAG, shape.past_blocks)?,
                scale: shape.scale,
                q_total_rows: to_int(TAG, shape.q_total_rows)?,
            },
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_score_launch(raw_stream, raw)
        })
    }

    /// Multi-CTA split-reduce variant of [`Self::sparse_block_sketch_score`], splitting
    /// `past_blocks` across `n_splits` (`1..=MAX_SCORE_SPLITS`) threadblocks in `grid.z` to
    /// saturate GPU SMs on long contexts. `partials` holds
    /// `n_q_head * n_samples * (2 * n_splits + rank)` `f32` entries (`(m, l)` partials followed by
    /// precomputed `qz`).
    pub(crate) fn sparse_block_sketch_score_split(
        &self,
        stream: &DeviceStream,
        shape: BlockSketchScoreShape,
        n_splits: usize,
        data: BlockSketchScoreData<'_>,
        partials: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "sparse_block_sketch_score_split";
        self.ensure_usable()?;
        let group = shape.n_q_head.checked_div(shape.n_kv_head).unwrap_or(0);
        if !(1..=MAX_SCORE_SPLITS).contains(&n_splits)
            || !(1..=MAX_SAMPLES).contains(&shape.n_samples)
            || !(1..=MAX_N_KV_HEAD).contains(&shape.n_kv_head)
            || !(1..=MAX_GROUP).contains(&group)
            || group * shape.n_kv_head != shape.n_q_head
            || !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(MIN_RANK..=MAX_RANK.min(shape.head_dim)).contains(&shape.rank)
            || !shape.rank.is_multiple_of(2)
            || group * shape.rank > MAX_PROJECTION
            || !(1..=MAX_BLOCKS).contains(&shape.blocks)
            || !(1..=shape.blocks).contains(&shape.past_blocks)
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule(TAG, "invalid block-sketch split score shape"));
        }
        let q_row = shape
            .n_q_head
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule(TAG, "q_row overflow"))?;
        let q_floats = if shape.n_samples == 1 {
            if shape.q_total_rows != 0 {
                return Err(rule(TAG, "q_total_rows must be 0 when n_samples == 1"));
            }
            q_row
        } else {
            if shape.q_stride_floats < q_row {
                return Err(rule(
                    TAG,
                    &format!("q_stride_floats {} < q_row {q_row}", shape.q_stride_floats),
                ));
            }
            let span_rows = if shape.q_total_rows == 0 {
                shape.n_samples
            } else {
                if shape.q_total_rows < shape.n_samples {
                    return Err(rule(
                        TAG,
                        &format!(
                            "q_total_rows {} < n_samples {}",
                            shape.q_total_rows, shape.n_samples
                        ),
                    ));
                }
                shape.q_total_rows
            };
            (span_rows - 1)
                .checked_mul(shape.q_stride_floats)
                .and_then(|v| v.checked_add(q_row))
                .ok_or_else(|| rule(TAG, "q span overflow"))?
        };
        let q_bytes = q_floats
            .checked_mul(4)
            .ok_or_else(|| rule(TAG, "q bytes overflow"))?;
        let b_bytes = shape.n_kv_head * shape.rank * shape.head_dim * 4;
        let bounds_bytes = shape.n_kv_head * shape.blocks * 2 * shape.rank * 2;
        let out_bytes = shape.n_kv_head * shape.blocks * 4;
        let part_bytes =
            score_split_partials_bytes(shape.n_q_head, shape.n_samples, n_splits, shape.rank)
                .ok_or_else(|| rule(TAG, "partials byte size overflow"))?;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("basis", &data.basis, b_bytes, 4)?;
        require_fit("bounds", &data.bounds, bounds_bytes, 4)?;
        require_fit("block_scores", &data.block_scores, out_bytes, 4)?;
        require_fit("partials", &partials, part_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let out_claim = Claim::of("block_scores", &data.block_scores, out_bytes);
        let part_claim = Claim::of("partials", &partials, part_bytes);
        let status_claim = Claim::of("status", &data.status, 4);
        for read in [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("basis", &data.basis, b_bytes),
            Claim::of("bounds", &data.bounds, bounds_bytes),
        ] {
            require_apart(&out_claim, &read)?;
            require_apart(&part_claim, &read)?;
            require_apart(&status_claim, &read)?;
        }
        require_apart(&out_claim, &status_claim)?;
        require_apart(&out_claim, &part_claim)?;
        require_apart(&part_claim, &status_claim)?;
        let n_splits_i = to_int(TAG, n_splits)?;
        let raw = BlockSketchScoreDataRaw {
            q: self.raw_range(&data.q)?,
            basis: self.raw_range(&data.basis)?,
            bounds: self.raw_range(&data.bounds)?,
            block_scores: self.raw_range(&data.block_scores)?,
            status: self.raw_range(&data.status)?,
            ints: BlockSketchScoreInts {
                n_samples: to_int(TAG, shape.n_samples)?,
                q_stride_floats: to_int(TAG, shape.q_stride_floats)?,
                n_q_head: to_int(TAG, shape.n_q_head)?,
                n_kv_head: to_int(TAG, shape.n_kv_head)?,
                head_dim: to_int(TAG, shape.head_dim)?,
                rank: to_int(TAG, shape.rank)?,
                blocks: to_int(TAG, shape.blocks)?,
                past_blocks: to_int(TAG, shape.past_blocks)?,
                scale: shape.scale,
                q_total_rows: to_int(TAG, shape.q_total_rows)?,
            },
        };
        let raw_partials = self.raw_range(&partials)?;
        self.launch_on(stream, move |raw_stream| {
            sparse_block_sketch_score_split_launch(raw_stream, raw, raw_partials, n_splits_i)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
