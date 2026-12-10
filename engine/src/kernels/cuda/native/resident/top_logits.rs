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
