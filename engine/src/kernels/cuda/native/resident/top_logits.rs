//! FFI for the fixed-size top-five trace and compact row-score reduction.
use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};
use std::ffi::{c_int, c_void};

#[repr(C)]
struct Args {
    out: *mut c_void,
    x: *const c_void,
    n: c_int,
}
const _: () = assert!(size_of::<Args>() == 24 && std::mem::offset_of!(Args, n) == 16);
unsafe extern "C" {
    fn inference_cuda_top_logits_launch(
        a: *const Args,
        stream: *mut c_void,
        stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) fn launch(
    stream: &RawStream,
    out: RawRange<'_>,
    x: RawRange<'_>,
    n: usize,
) -> Result<(), DeviceFailure> {
    let bytes = n.checked_mul(4).ok_or_else(invalid_argument)?;
    if !(5..=4_194_304).contains(&n)
        || out.bytes < 44
        || x.bytes < bytes
        || !out.offset.is_multiple_of(4)
        || !x.offset.is_multiple_of(4)
        || !Span::of(&out, 44).apart(&Span::of(&x, bytes))
    {
        return Err(invalid_argument());
    }
    let args = Args {
        out: out.address(),
        x: x.address().cast_const(),
        n: n as c_int,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: The checks above prove live, aligned, disjoint input and output extents.
    // The adapter repeats them. Buffer release waits for all queued device work.
    let status = unsafe { inference_cuda_top_logits_launch(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

#[repr(C)]
struct ScoreArgs {
    out: *mut c_void,
    x: *const c_void,
    n: c_int,
    selected: c_int,
}
const _: () =
    assert!(size_of::<ScoreArgs>() == 24 && std::mem::offset_of!(ScoreArgs, selected) == 20);
unsafe extern "C" {
    fn inference_cuda_row_score_launch(
        a: *const ScoreArgs,
        stream: *mut c_void,
        stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) fn launch_score(
    stream: &RawStream,
    out: RawRange<'_>,
    x: RawRange<'_>,
    n: usize,
    selected: u32,
) -> Result<(), DeviceFailure> {
    let bytes = n.checked_mul(4).ok_or_else(invalid_argument)?;
    if !(2..=4_194_304).contains(&n)
        || out.bytes < 60
        || x.bytes < bytes
        || !out.offset.is_multiple_of(4)
        || !x.offset.is_multiple_of(4)
        || usize::try_from(selected).map_or(true, |selected| selected >= n)
        || !Span::of(&out, 60).apart(&Span::of(&x, bytes))
    {
        return Err(invalid_argument());
    }
    let selected = c_int::try_from(selected).map_err(|_| invalid_argument())?;
    let args = ScoreArgs {
        out: out.address(),
        x: x.address().cast_const(),
        n: n as c_int,
        selected,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: The checks above prove live, aligned, disjoint input and output extents.
    // The adapter repeats them. Buffer release waits for all queued device work.
    let status = unsafe { inference_cuda_row_score_launch(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) const ROW_SCORE_BATCH_MAX: usize = 64;

#[repr(C)]
struct ScoreBatchArgs {
    out: *mut c_void,
    x: *const c_void,
    n: c_int,
    row_stride: c_int,
    count: c_int,
    pad: c_int,
    selected: [u32; ROW_SCORE_BATCH_MAX],
}
const _: () = assert!(
    size_of::<ScoreBatchArgs>() == 32 + 4 * ROW_SCORE_BATCH_MAX
        && std::mem::offset_of!(ScoreBatchArgs, selected) == 32
);
unsafe extern "C" {
    fn inference_cuda_row_score_batch_launch(
        a: *const ScoreBatchArgs,
        stream: *mut c_void,
        stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) fn launch_score_batch(
    stream: &RawStream,
    out: RawRange<'_>,
    x: RawRange<'_>,
    n: usize,
    row_stride: usize,
    selected: &[u32],
) -> Result<(), DeviceFailure> {
    let count = selected.len();
    if !(2..=4_194_304).contains(&n)
        || !(n..=4_194_304).contains(&row_stride)
        || !(1..=ROW_SCORE_BATCH_MAX).contains(&count)
    {
        return Err(invalid_argument());
    }
    let out_bytes = count.checked_mul(60).ok_or_else(invalid_argument)?;
    let in_bytes = (count - 1)
        .checked_mul(row_stride)
        .and_then(|s| s.checked_add(n))
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    if out.bytes < out_bytes
        || x.bytes < in_bytes
        || !out.offset.is_multiple_of(4)
        || !x.offset.is_multiple_of(4)
        || !Span::of(&out, out_bytes).apart(&Span::of(&x, in_bytes))
    {
        return Err(invalid_argument());
    }
    let mut ids = [0u32; ROW_SCORE_BATCH_MAX];
    for (dst, &token) in ids.iter_mut().zip(selected.iter()) {
        if usize::try_from(token).map_or(true, |t| t >= n) {
            return Err(invalid_argument());
        }
        *dst = token;
    }
    let args = ScoreBatchArgs {
        out: out.address(),
        x: x.address().cast_const(),
        n: n as c_int,
        row_stride: row_stride as c_int,
        count: count as c_int,
        pad: 0,
        selected: ids,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: The checks above prove live, aligned, disjoint input and output extents and valid
    // selected token ids. The adapter repeats them.
    let status =
        unsafe { inference_cuda_row_score_batch_launch(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) const ROW_SCORE_ACCUM_BYTES: usize = 80;
pub(in crate::kernels::cuda) const ROW_SCORE_TILE_FIRST: u32 = 1;
pub(in crate::kernels::cuda) const ROW_SCORE_TILE_LAST: u32 = 2;

#[repr(C)]
struct ScoreBatchTileArgs {
    out: *mut c_void,
    accum: *mut c_void,
    x: *const c_void,
    tile_n: c_int,
    row_stride: c_int,
    count: c_int,
    vocab_offset: c_int,
    total_vocab: c_int,
    flags: u32,
    selected: [u32; ROW_SCORE_BATCH_MAX],
}
const _: () = assert!(
    size_of::<ScoreBatchTileArgs>() == 48 + 4 * ROW_SCORE_BATCH_MAX
        && std::mem::offset_of!(ScoreBatchTileArgs, selected) == 48
);
unsafe extern "C" {
    fn inference_cuda_row_score_batch_tile_launch(
        a: *const ScoreBatchTileArgs,
        stream: *mut c_void,
        stage: *mut c_int,
    ) -> c_int;
}

#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::cuda) fn launch_score_batch_tile(
    stream: &RawStream,
    out: RawRange<'_>,
    accum: RawRange<'_>,
    x: RawRange<'_>,
    tile_n: usize,
    row_stride: usize,
    vocab_offset: usize,
    total_vocab: usize,
    flags: u32,
    selected: &[u32],
) -> Result<(), DeviceFailure> {
    let count = selected.len();
    if !(2..=4_194_304).contains(&total_vocab)
        || !(1..=total_vocab).contains(&tile_n)
        || !(tile_n..=4_194_304).contains(&row_stride)
        || !(1..=ROW_SCORE_BATCH_MAX).contains(&count)
        || vocab_offset
            .checked_add(tile_n)
            .is_none_or(|end| end > total_vocab)
        || (flags & !(ROW_SCORE_TILE_FIRST | ROW_SCORE_TILE_LAST)) != 0
    {
        return Err(invalid_argument());
    }
    let out_bytes = count.checked_mul(60).ok_or_else(invalid_argument)?;
    let accum_bytes = count
        .checked_mul(ROW_SCORE_ACCUM_BYTES)
        .ok_or_else(invalid_argument)?;
    let in_bytes = (count - 1)
        .checked_mul(row_stride)
        .and_then(|s| s.checked_add(tile_n))
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    if out.bytes < out_bytes
        || accum.bytes < accum_bytes
        || x.bytes < in_bytes
        || !out.offset.is_multiple_of(4)
        || !accum.offset.is_multiple_of(8)
        || !x.offset.is_multiple_of(4)
    {
        return Err(invalid_argument());
    }
    let out_span = Span::of(&out, out_bytes);
    let accum_span = Span::of(&accum, accum_bytes);
    let x_span = Span::of(&x, in_bytes);
    if !out_span.apart(&x_span) || !out_span.apart(&accum_span) || !accum_span.apart(&x_span) {
        return Err(invalid_argument());
    }
    let mut ids = [0u32; ROW_SCORE_BATCH_MAX];
    for (dst, &token) in ids.iter_mut().zip(selected.iter()) {
        if usize::try_from(token).ok().is_none_or(|t| t >= total_vocab) {
            return Err(invalid_argument());
        }
        *dst = token;
    }
    let args = ScoreBatchTileArgs {
        out: out.address(),
        accum: accum.address(),
        x: x.address().cast_const(),
        tile_n: tile_n as c_int,
        row_stride: row_stride as c_int,
        count: count as c_int,
        vocab_offset: vocab_offset as c_int,
        total_vocab: total_vocab as c_int,
        flags,
        selected: ids,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: The checks above prove live, aligned, pairwise-disjoint output, accumulator, and
    // input extents plus valid token bounds. The adapter repeats them.
    let status =
        unsafe { inference_cuda_row_score_batch_tile_launch(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
