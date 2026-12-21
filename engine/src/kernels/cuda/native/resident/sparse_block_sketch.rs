//! Raw FFI to `native/resident/sparse_block_sketch.cu` (`sparse_block_sketch.h`).
//!
//! Safety invariants:
//! - Every entry runs only inside `CudaContext::launch_on` on the owning thread under the dispatch
//!   guard and only enqueues stream work.
//! - Every `RawRange` is proved inside a live allocation, 4-byte aligned, sized for the kernel's
//!   extent, and disjoint (`super::Span`) between written and read/other ranges before calling C.
//! - Device allocations outlive queued work because `inference_cuda_free` synchronizes first.
//! - All `extern "C"` declarations and `repr(C)` structs stay private to this module.

use std::ffi::{c_float, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

#[repr(C)]
struct ResetArgsRaw {
    bounds: *mut c_void,
    n_kv_head: c_int,
    blocks: c_int,
    rank: c_int,
    blk_begin: c_int,
    blk_end: c_int,
}

#[repr(C)]
struct AppendArgsRaw {
    k: *const c_void,
    basis: *const c_void,
    bounds: *mut c_void,
    pos: *const c_void,
    status: *mut c_void,
    m: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    cells: c_int,
    block_tokens: c_int,
    blocks: c_int,
}

#[repr(C)]
struct AppendChunkArgsRaw {
    k: *const c_void,
    basis: *const c_void,
    bounds: *mut c_void,
    pos0: c_int,
    t: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    cells: c_int,
    block_tokens: c_int,
    blocks: c_int,
}

#[repr(C)]
struct AppendFusedArgsRaw {
    k: *const c_void,
    basis: *const c_void,
    sketch: *mut c_void,
    bounds: *mut c_void,
    pos: *const c_void,
    status: *mut c_void,
    m: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    cells: c_int,
    block_tokens: c_int,
    blocks: c_int,
}

#[repr(C)]
struct AppendChunkFusedArgsRaw {
    k: *const c_void,
    basis: *const c_void,
    sketch: *mut c_void,
    bounds: *mut c_void,
    pos0: c_int,
    t: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    cells: c_int,
    block_tokens: c_int,
    blocks: c_int,
}

#[repr(C)]
struct ScoreArgsRaw {
    q: *const c_void,
    basis: *const c_void,
    bounds: *const c_void,
    block_scores: *mut c_void,
    status: *mut c_void,
    n_samples: c_int,
    q_stride_floats: c_int,
    n_q_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    blocks: c_int,
    past_blocks: c_int,
    scale: c_float,
    q_total_rows: c_int,
}

#[repr(C)]
struct ScoreSplitArgsRaw {
    q: *const c_void,
    basis: *const c_void,
    bounds: *const c_void,
    block_scores: *mut c_void,
    status: *mut c_void,
    partials: *mut c_void,
    n_samples: c_int,
    q_stride_floats: c_int,
    n_q_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    rank: c_int,
    blocks: c_int,
    past_blocks: c_int,
    scale: c_float,
    q_total_rows: c_int,
    n_splits: c_int,
}

const _: () = assert!(
    size_of::<ScoreSplitArgsRaw>() == 96
        && align_of::<ScoreSplitArgsRaw>() == 8
        && offset_of!(ScoreSplitArgsRaw, partials) == 40
        && offset_of!(ScoreSplitArgsRaw, n_samples) == 48
        && offset_of!(ScoreSplitArgsRaw, n_splits) == 88
);

const _: () = assert!(
    size_of::<ResetArgsRaw>() == 32
        && align_of::<ResetArgsRaw>() == 8
        && offset_of!(ResetArgsRaw, blk_begin) == 20
        && offset_of!(ResetArgsRaw, blk_end) == 24
);
const _: () = assert!(
    size_of::<AppendArgsRaw>() == 72
        && align_of::<AppendArgsRaw>() == 8
        && offset_of!(AppendArgsRaw, m) == 40
        && offset_of!(AppendArgsRaw, block_tokens) == 60
        && offset_of!(AppendArgsRaw, blocks) == 64
);
const _: () = assert!(
    size_of::<AppendChunkArgsRaw>() == 56
        && align_of::<AppendChunkArgsRaw>() == 8
        && offset_of!(AppendChunkArgsRaw, pos0) == 24
        && offset_of!(AppendChunkArgsRaw, block_tokens) == 48
        && offset_of!(AppendChunkArgsRaw, blocks) == 52
);
const _: () = assert!(
    size_of::<AppendFusedArgsRaw>() == 80
        && align_of::<AppendFusedArgsRaw>() == 8
        && offset_of!(AppendFusedArgsRaw, sketch) == 16
        && offset_of!(AppendFusedArgsRaw, bounds) == 24
        && offset_of!(AppendFusedArgsRaw, m) == 48
        && offset_of!(AppendFusedArgsRaw, blocks) == 72
);
const _: () = assert!(
    size_of::<AppendChunkFusedArgsRaw>() == 64
        && align_of::<AppendChunkFusedArgsRaw>() == 8
        && offset_of!(AppendChunkFusedArgsRaw, sketch) == 16
        && offset_of!(AppendChunkFusedArgsRaw, bounds) == 24
        && offset_of!(AppendChunkFusedArgsRaw, pos0) == 32
        && offset_of!(AppendChunkFusedArgsRaw, blocks) == 60
);
const _: () = assert!(
    size_of::<ScoreArgsRaw>() == 80
        && align_of::<ScoreArgsRaw>() == 8
        && offset_of!(ScoreArgsRaw, n_samples) == 40
        && offset_of!(ScoreArgsRaw, past_blocks) == 68
        && offset_of!(ScoreArgsRaw, scale) == 72
        && offset_of!(ScoreArgsRaw, q_total_rows) == 76
);

unsafe extern "C" {
    #[link_name = "inference_cuda_sparse_block_sketch_reset_launch"]
    fn reset_launch_raw(
        args: *const ResetArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_append_launch"]
    fn append_launch_raw(
        args: *const AppendArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_append_chunk_launch"]
    fn append_chunk_launch_raw(
        args: *const AppendChunkArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_append_fused_launch"]
    fn append_fused_launch_raw(
        args: *const AppendFusedArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_append_chunk_fused_launch"]
    fn append_chunk_fused_launch_raw(
        args: *const AppendChunkFusedArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_score_launch"]
    fn score_launch_raw(
        args: *const ScoreArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_sparse_block_sketch_score_split_launch"]
    fn score_split_launch_raw(
        args: *const ScoreSplitArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct BlockSketchResetInts {
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) blocks: c_int,
    pub(in crate::kernels::cuda) rank: c_int,
    pub(in crate::kernels::cuda) blk_begin: c_int,
    pub(in crate::kernels::cuda) blk_end: c_int,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct BlockSketchAppendInts {
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) rank: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) block_tokens: c_int,
    pub(in crate::kernels::cuda) blocks: c_int,
}

pub(in crate::kernels::cuda) struct BlockSketchAppendDataRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) basis: RawRange<'a>,
    pub(in crate::kernels::cuda) bounds: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: BlockSketchAppendInts,
}

pub(in crate::kernels::cuda) struct BlockSketchAppendFusedDataRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) basis: RawRange<'a>,
    pub(in crate::kernels::cuda) sketch: RawRange<'a>,
    pub(in crate::kernels::cuda) bounds: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: BlockSketchAppendInts,
}

pub(in crate::kernels::cuda) struct BlockSketchWordsRaw<'a> {
    pub(in crate::kernels::cuda) pos: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct BlockSketchScoreInts {
    pub(in crate::kernels::cuda) n_samples: c_int,
    pub(in crate::kernels::cuda) q_stride_floats: c_int,
    pub(in crate::kernels::cuda) n_q_head: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) rank: c_int,
    pub(in crate::kernels::cuda) blocks: c_int,
    pub(in crate::kernels::cuda) past_blocks: c_int,
    pub(in crate::kernels::cuda) scale: c_float,
    pub(in crate::kernels::cuda) q_total_rows: c_int,
}

pub(in crate::kernels::cuda) struct BlockSketchScoreDataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) basis: RawRange<'a>,
    pub(in crate::kernels::cuda) bounds: RawRange<'a>,
    pub(in crate::kernels::cuda) block_scores: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: BlockSketchScoreInts,
}

fn size(n: c_int) -> Result<usize, DeviceFailure> {
    usize::try_from(n).map_err(|_| invalid_argument())
}

fn product(factors: &[usize]) -> Result<usize, DeviceFailure> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(invalid_argument)
}

fn fits(range: &RawRange<'_>, need: usize) -> bool {
    range.bytes >= need && range.offset.is_multiple_of(4)
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_reset_launch(
    stream: &RawStream,
    bounds: RawRange<'_>,
    ints: BlockSketchResetInts,
) -> Result<(), DeviceFailure> {
    let need = product(&[
        size(ints.n_kv_head)?,
        size(ints.blocks)?,
        2,
        size(ints.rank)?,
        2,
    ])?;
    if !fits(&bounds, need) {
        return Err(invalid_argument());
    }
    let args = ResetArgsRaw {
        bounds: bounds.address(),
        n_kv_head: ints.n_kv_head,
        blocks: ints.blocks,
        rank: ints.rank,
        blk_begin: ints.blk_begin,
        blk_end: ints.blk_end,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `bounds` is proved in-bounds, 4-aligned, and sized for the full plane; allocations
    // outlive queued work, `stream` is live, and `launch_on` holds the dispatch guard.
    let status = unsafe { reset_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

fn check_append_data(
    io: &BlockSketchAppendDataRaw<'_>,
) -> Result<(usize, usize, usize), DeviceFailure> {
    let (rows, hkv, hd, rank, blocks) = (
        size(io.ints.rows)?,
        size(io.ints.n_kv_head)?,
        size(io.ints.head_dim)?,
        size(io.ints.rank)?,
        size(io.ints.blocks)?,
    );
    let k_need = product(&[rows, hkv, hd, 4])?;
    let b_need = product(&[hkv, rank, hd, 4])?;
    let bounds_need = product(&[hkv, blocks, 2, rank, 2])?;
    if !(fits(&io.k, k_need) && fits(&io.basis, b_need) && fits(&io.bounds, bounds_need)) {
        return Err(invalid_argument());
    }
    let written = Span::of(&io.bounds, bounds_need);
    if !written.apart(&Span::of(&io.k, k_need)) || !written.apart(&Span::of(&io.basis, b_need)) {
        return Err(invalid_argument());
    }
    Ok((k_need, b_need, bounds_need))
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_append_launch(
    stream: &RawStream,
    io: BlockSketchAppendDataRaw<'_>,
    words: BlockSketchWordsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (k_need, b_need, bounds_need) = check_append_data(&io)?;
    if !(fits(&words.pos, 4) && fits(&words.status, 4)) {
        return Err(invalid_argument());
    }
    let status_span = Span::of(&words.status, 4);
    if ![
        Span::of(&io.k, k_need),
        Span::of(&io.basis, b_need),
        Span::of(&io.bounds, bounds_need),
        Span::of(&words.pos, 4),
    ]
    .iter()
    .all(|s| status_span.apart(s))
    {
        return Err(invalid_argument());
    }
    let i = io.ints;
    let args = AppendArgsRaw {
        k: io.k.address().cast_const(),
        basis: io.basis.address().cast_const(),
        bounds: io.bounds.address(),
        pos: words.pos.address().cast_const(),
        status: words.status.address(),
        m: i.rows,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        cells: i.cells,
        block_tokens: i.block_tokens,
        blocks: i.blocks,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_append_data` and status checks proved sizes, 4-alignment, and disjointness.
    let status = unsafe { append_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_append_chunk_launch(
    stream: &RawStream,
    io: BlockSketchAppendDataRaw<'_>,
    pos0: c_int,
) -> Result<(), DeviceFailure> {
    let _ = check_append_data(&io)?;
    let i = io.ints;
    let args = AppendChunkArgsRaw {
        k: io.k.address().cast_const(),
        basis: io.basis.address().cast_const(),
        bounds: io.bounds.address(),
        pos0,
        t: i.rows,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        cells: i.cells,
        block_tokens: i.block_tokens,
        blocks: i.blocks,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_append_data` proved sizes, 4-alignment, and disjointness; C rechecks `pos0+t<=cells`.
    let status = unsafe { append_chunk_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

fn check_append_fused_data(
    io: &BlockSketchAppendFusedDataRaw<'_>,
) -> Result<(usize, usize, usize, usize), DeviceFailure> {
    let (rows, hkv, hd, rank, cells, blocks) = (
        size(io.ints.rows)?,
        size(io.ints.n_kv_head)?,
        size(io.ints.head_dim)?,
        size(io.ints.rank)?,
        size(io.ints.cells)?,
        size(io.ints.blocks)?,
    );
    let k_need = product(&[rows, hkv, hd, 4])?;
    let b_need = product(&[hkv, rank, hd, 4])?;
    let sketch_need = product(&[hkv, cells, rank, 2])?;
    let bounds_need = product(&[hkv, blocks, 2, rank, 2])?;
    if !(fits(&io.k, k_need)
        && fits(&io.basis, b_need)
        && fits(&io.sketch, sketch_need)
        && fits(&io.bounds, bounds_need))
    {
        return Err(invalid_argument());
    }
    let sketch_span = Span::of(&io.sketch, sketch_need);
    let bounds_span = Span::of(&io.bounds, bounds_need);
    let k_span = Span::of(&io.k, k_need);
    let b_span = Span::of(&io.basis, b_need);
    if !sketch_span.apart(&bounds_span)
        || !sketch_span.apart(&k_span)
        || !sketch_span.apart(&b_span)
        || !bounds_span.apart(&k_span)
        || !bounds_span.apart(&b_span)
    {
        return Err(invalid_argument());
    }
    Ok((k_need, b_need, sketch_need, bounds_need))
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_append_fused_launch(
    stream: &RawStream,
    io: BlockSketchAppendFusedDataRaw<'_>,
    words: BlockSketchWordsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (k_need, b_need, sketch_need, bounds_need) = check_append_fused_data(&io)?;
    if !(fits(&words.pos, 4) && fits(&words.status, 4)) {
        return Err(invalid_argument());
    }
    let status_span = Span::of(&words.status, 4);
    if ![
        Span::of(&io.k, k_need),
        Span::of(&io.basis, b_need),
        Span::of(&io.sketch, sketch_need),
        Span::of(&io.bounds, bounds_need),
        Span::of(&words.pos, 4),
    ]
    .iter()
    .all(|s| status_span.apart(s))
    {
        return Err(invalid_argument());
    }
    let i = io.ints;
    let args = AppendFusedArgsRaw {
        k: io.k.address().cast_const(),
        basis: io.basis.address().cast_const(),
        sketch: io.sketch.address(),
        bounds: io.bounds.address(),
        pos: words.pos.address().cast_const(),
        status: words.status.address(),
        m: i.rows,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        cells: i.cells,
        block_tokens: i.block_tokens,
        blocks: i.blocks,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_append_fused_data` and status checks proved sizes, 4-alignment, and disjointness.
    let status = unsafe { append_fused_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_append_chunk_fused_launch(
    stream: &RawStream,
    io: BlockSketchAppendFusedDataRaw<'_>,
    pos0: c_int,
) -> Result<(), DeviceFailure> {
    let _ = check_append_fused_data(&io)?;
    let i = io.ints;
    let args = AppendChunkFusedArgsRaw {
        k: io.k.address().cast_const(),
        basis: io.basis.address().cast_const(),
        sketch: io.sketch.address(),
        bounds: io.bounds.address(),
        pos0,
        t: i.rows,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        cells: i.cells,
        block_tokens: i.block_tokens,
        blocks: i.blocks,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_append_fused_data` proved sizes, 4-alignment, and disjointness; C rechecks `pos0+t<=cells`.
    let status =
        unsafe { append_chunk_fused_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_score_launch(
    stream: &RawStream,
    io: BlockSketchScoreDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (ns, hq, hkv, hd, rank, blocks) = (
        size(i.n_samples)?,
        size(i.n_q_head)?,
        size(i.n_kv_head)?,
        size(i.head_dim)?,
        size(i.rank)?,
        size(i.blocks)?,
    );
    let q_row = product(&[hq, hd])?;
    let q_floats = if ns == 1 {
        if i.q_total_rows != 0 {
            return Err(invalid_argument());
        }
        q_row
    } else {
        let stride = size(i.q_stride_floats)?;
        let span_rows = if i.q_total_rows == 0 {
            ns
        } else {
            let tr = size(i.q_total_rows)?;
            if tr < ns {
                return Err(invalid_argument());
            }
            tr
        };
        if stride < q_row {
            return Err(invalid_argument());
        }
        (span_rows - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(q_row))
            .ok_or_else(invalid_argument)?
    };
    let q_need = product(&[q_floats, 4])?;
    let b_need = product(&[hkv, rank, hd, 4])?;
    let bounds_need = product(&[hkv, blocks, 2, rank, 2])?;
    let out_need = product(&[hkv, blocks, 4])?;
    if !(fits(&io.q, q_need)
        && fits(&io.basis, b_need)
        && fits(&io.bounds, bounds_need)
        && fits(&io.block_scores, out_need)
        && fits(&io.status, 4))
    {
        return Err(invalid_argument());
    }
    let out_span = Span::of(&io.block_scores, out_need);
    let status_span = Span::of(&io.status, 4);
    let reads = [
        Span::of(&io.q, q_need),
        Span::of(&io.basis, b_need),
        Span::of(&io.bounds, bounds_need),
    ];
    if !reads
        .iter()
        .all(|r| out_span.apart(r) && status_span.apart(r))
        || !out_span.apart(&status_span)
    {
        return Err(invalid_argument());
    }
    let args = ScoreArgsRaw {
        q: io.q.address().cast_const(),
        basis: io.basis.address().cast_const(),
        bounds: io.bounds.address().cast_const(),
        block_scores: io.block_scores.address(),
        status: io.status.address(),
        n_samples: i.n_samples,
        q_stride_floats: i.q_stride_floats,
        n_q_head: i.n_q_head,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        blocks: i.blocks,
        past_blocks: i.past_blocks,
        scale: i.scale,
        q_total_rows: i.q_total_rows,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-alignment, and pairwise disjointness of `block_scores`/`status` from all
    // other ranges were proved above and are rechecked by the C entry.
    let status = unsafe { score_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn sparse_block_sketch_score_split_launch(
    stream: &RawStream,
    io: BlockSketchScoreDataRaw<'_>,
    partials: RawRange<'_>,
    n_splits: c_int,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (ns, hq, hkv, hd, rank, blocks, splits) = (
        size(i.n_samples)?,
        size(i.n_q_head)?,
        size(i.n_kv_head)?,
        size(i.head_dim)?,
        size(i.rank)?,
        size(i.blocks)?,
        size(n_splits)?,
    );
    if ns == 0 || !(1..=64).contains(&splits) || hkv == 0 || !hq.is_multiple_of(hkv) {
        return Err(invalid_argument());
    }
    let group = hq / hkv;
    let q_row = product(&[hq, hd])?;
    let q_floats = if ns == 1 {
        if i.q_total_rows != 0 {
            return Err(invalid_argument());
        }
        q_row
    } else {
        let stride = size(i.q_stride_floats)?;
        let span_rows = if i.q_total_rows == 0 {
            ns
        } else {
            let tr = size(i.q_total_rows)?;
            if tr < ns {
                return Err(invalid_argument());
            }
            tr
        };
        if stride < q_row {
            return Err(invalid_argument());
        }
        (span_rows - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(q_row))
            .ok_or_else(invalid_argument)?
    };
    let q_need = product(&[q_floats, 4])?;
    let b_need = product(&[hkv, rank, hd, 4])?;
    let bounds_need = product(&[hkv, blocks, 2, rank, 2])?;
    let out_need = product(&[hkv, blocks, 4])?;
    let ml_floats = product(&[hkv, ns, splits, group, 2])?;
    let qz_floats = product(&[hkv, ns, group, rank])?;
    let part_floats = ml_floats
        .checked_add(qz_floats)
        .ok_or_else(invalid_argument)?;
    let part_need = product(&[part_floats, 4])?;
    if !(fits(&io.q, q_need)
        && fits(&io.basis, b_need)
        && fits(&io.bounds, bounds_need)
        && fits(&io.block_scores, out_need)
        && fits(&partials, part_need)
        && fits(&io.status, 4))
    {
        return Err(invalid_argument());
    }
    let out_span = Span::of(&io.block_scores, out_need);
    let status_span = Span::of(&io.status, 4);
    let part_span = Span::of(&partials, part_need);
    let reads = [
        Span::of(&io.q, q_need),
        Span::of(&io.basis, b_need),
        Span::of(&io.bounds, bounds_need),
    ];
    if !reads
        .iter()
        .all(|r| out_span.apart(r) && status_span.apart(r) && part_span.apart(r))
        || !out_span.apart(&status_span)
        || !out_span.apart(&part_span)
        || !status_span.apart(&part_span)
    {
        return Err(invalid_argument());
    }
    let args = ScoreSplitArgsRaw {
        q: io.q.address().cast_const(),
        basis: io.basis.address().cast_const(),
        bounds: io.bounds.address().cast_const(),
        block_scores: io.block_scores.address(),
        status: io.status.address(),
        partials: partials.address(),
        n_samples: i.n_samples,
        q_stride_floats: i.q_stride_floats,
        n_q_head: i.n_q_head,
        n_kv_head: i.n_kv_head,
        head_dim: i.head_dim,
        rank: i.rank,
        blocks: i.blocks,
        past_blocks: i.past_blocks,
        scale: i.scale,
        q_total_rows: i.q_total_rows,
        n_splits,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-alignment, and pairwise disjointness of `block_scores`/`status`/`partials`
    // from all other ranges were proved above and are rechecked by the C entry.
    let status = unsafe { score_split_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
