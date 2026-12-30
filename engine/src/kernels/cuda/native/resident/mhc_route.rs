//! Raw FFI to the mHC stream routing entries of `native/resident/mhc_route.cu` (declared in
//! `native/resident/mhc_route.h`). These entries route, merge, and average over the two residual
//! streams of the SenseNova Loop mHC layers. This is a child module of `native/resident.rs`, so it
//! inherits the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this file relies on (as `attn_decode.rs`):
//! - Only `CudaContext::launch_on` calls the entries, on the thread that owns the context and under
//!   the dispatch guard.
//! - Every range is a `RawRange`, proved inside its live allocation. This module proves sizes,
//!   alignment, and disjointness (`super::Span`) again before the call. The C entries check
//!   pointer/scalar/alignment conditions, not allocation extents or overlap.
//! - The `extern` declarations, the `repr(C)` mirrors, and every raw pointer are private to this
//!   file. Nothing is re-exported.

use std::ffi::{c_int, c_void};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

#[repr(C)]
struct MhcRouteArgsRaw {
    logits: *const c_void,
    bias: *const c_void,
    a: *const c_void,
    b: *const c_void,
    input: *mut c_void,
    route: *mut c_void,
    hidden: c_int,
    pre_scale: f32,
    iterations: c_int,
    fixed_identity: c_int,
    rows: c_int,
    ld_ab: c_int,
}

#[repr(C)]
struct MhcMergeArgsRaw {
    a: *mut c_void,
    b: *mut c_void,
    branch: *const c_void,
    route: *const c_void,
    hidden: c_int,
    rows: c_int,
    ld_ab: c_int,
}

#[repr(C)]
struct MhcAverageArgsRaw {
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    hidden: c_int,
    rows: c_int,
    ld_ab: c_int,
}

unsafe extern "C" {
    #[link_name = "inference_cuda_mhc_route_launch"]
    fn mhc_route_launch_raw(
        args: *const MhcRouteArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_mhc_merge_launch"]
    fn mhc_merge_launch_raw(
        args: *const MhcMergeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_mhc_average_launch"]
    fn mhc_average_launch_raw(
        args: *const MhcAverageArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct MhcRouteRaw<'a> {
    pub(in crate::kernels::cuda) logits: RawRange<'a>,
    pub(in crate::kernels::cuda) bias: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) a: RawRange<'a>,
    pub(in crate::kernels::cuda) b: RawRange<'a>,
    pub(in crate::kernels::cuda) input: RawRange<'a>,
    pub(in crate::kernels::cuda) route: RawRange<'a>,
    pub(in crate::kernels::cuda) hidden: usize,
    pub(in crate::kernels::cuda) pre_scale: f32,
    pub(in crate::kernels::cuda) iterations: usize,
    pub(in crate::kernels::cuda) fixed_identity: bool,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ld_ab: usize,
}

pub(in crate::kernels::cuda) struct MhcMergeRaw<'a> {
    pub(in crate::kernels::cuda) a: RawRange<'a>,
    pub(in crate::kernels::cuda) b: RawRange<'a>,
    pub(in crate::kernels::cuda) branch: RawRange<'a>,
    pub(in crate::kernels::cuda) route: RawRange<'a>,
    pub(in crate::kernels::cuda) hidden: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ld_ab: usize,
}

pub(in crate::kernels::cuda) struct MhcAverageRaw<'a> {
    pub(in crate::kernels::cuda) a: RawRange<'a>,
    pub(in crate::kernels::cuda) b: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) hidden: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ld_ab: usize,
}

const F32: usize = size_of::<f32>();
const ROUTE_FLOATS: usize = 6;
/// Rows of one chunk: the mmq chunk cap.
const MAX_ROWS: usize = 4096;

fn dim_int(value: usize) -> Result<c_int, DeviceFailure> {
    c_int::try_from(value).map_err(|_| invalid_argument())
}

fn row(hidden: usize) -> Result<usize, DeviceFailure> {
    hidden.checked_mul(F32).ok_or_else(invalid_argument)
}

/// The bytes from the first row's start through the last row's end: `rows` rows of `row_bytes`,
/// consecutive ones `stride` apart (the last needs only its own bytes).
fn rows_extent(rows: usize, stride: usize, row_bytes: usize) -> Result<usize, DeviceFailure> {
    rows.checked_sub(1)
        .and_then(|lead| lead.checked_mul(stride))
        .and_then(|lead| lead.checked_add(row_bytes))
        .ok_or_else(invalid_argument)
}

/// Checks the row count and the stream stride, and returns the bytes one stream half covers. The
/// stride rule alone does not keep the two streams apart. [`streams_apart`] proves that from
/// their starts.
fn streams(rows: usize, ld_ab: usize, hidden: usize) -> Result<usize, DeviceFailure> {
    if rows == 0 || rows > MAX_ROWS || ld_ab < 2 * hidden {
        return Err(invalid_argument());
    }
    let stride = ld_ab.checked_mul(F32).ok_or_else(invalid_argument)?;
    rows_extent(rows, stride, row(hidden)?)
}

/// Reports whether no element of `a`'s rows is an element of `b`'s rows. Each stream is `rows` rows
/// of `hidden` f32 values, spaced `ld_ab` apart from its start. The starts are byte offsets inside
/// one allocation (two allocations never share an element). The rows repeat every `ld_ab`. Thus the
/// streams are apart in these two cases, and in no other. First, the upper start lies past the last
/// row of the lower stream. Second, the gap between the starts, taken mod `ld_ab`, is at least
/// `hidden` and leaves at least `hidden` before the next row. That second case covers the
/// `[a || b]` rows of a chunk, with or without padding. The callers hold `rows >= 1`
/// and `ld_ab >= 2 * hidden`.
pub(in crate::kernels::cuda) fn streams_apart(
    same_allocation: bool,
    first: usize,
    second: usize,
    rows: usize,
    ld_ab: usize,
    hidden: usize,
) -> bool {
    if !same_allocation {
        return true;
    }
    let (low, high) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    let gap = (high - low) / F32;
    let last = (rows - 1) * ld_ab + hidden;
    gap >= last || (hidden..=ld_ab - hidden).contains(&(gap % ld_ab))
}

pub(in crate::kernels::cuda) fn mhc_route_launch(
    stream: &RawStream,
    io: MhcRouteRaw<'_>,
) -> Result<(), DeviceFailure> {
    let row_bytes = row(io.hidden)?;
    let stream_bytes = streams(io.rows, io.ld_ab, io.hidden)?;
    let logit_row = 8 * F32;
    let logits = logit_row * io.rows;
    let route_bytes = ROUTE_FLOATS * F32 * io.rows;
    let input_bytes = rows_extent(io.rows, row_bytes, row_bytes)?;
    let mut reads = vec![Span::of(&io.logits, logits)];
    if let Some(bias) = &io.bias {
        if !bias.fits(logit_row, 4) {
            return Err(invalid_argument());
        }
        reads.push(Span::of(bias, logit_row));
    }
    reads.push(Span::of(&io.a, stream_bytes));
    reads.push(Span::of(&io.b, stream_bytes));
    let sized = io.logits.fits(logits, 4)
        && io.a.fits(stream_bytes, 4)
        && io.b.fits(stream_bytes, 4)
        && io.input.fits(input_bytes, 4)
        && io.route.fits(route_bytes, 4);
    let written = [
        Span::of(&io.input, input_bytes),
        Span::of(&io.route, route_bytes),
    ];
    let apart = Span::written_apart(&written, &reads);
    let scalars = io.pre_scale.is_finite() && io.iterations <= 32;
    if !(sized && apart && scalars) {
        return Err(invalid_argument());
    }
    let args = MhcRouteArgsRaw {
        logits: io.logits.address().cast_const(),
        bias: io
            .bias
            .as_ref()
            .map_or(std::ptr::null(), |bias| bias.address().cast_const()),
        a: io.a.address().cast_const(),
        b: io.b.address().cast_const(),
        input: io.input.address(),
        route: io.route.address(),
        hidden: dim_int(io.hidden)?,
        pre_scale: io.pre_scale,
        iterations: io.iterations as c_int,
        fixed_identity: io.fixed_identity as c_int,
        rows: dim_int(io.rows)?,
        ld_ab: dim_int(io.ld_ab)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the claims above proved every range inside its live allocation, large enough,
    // aligned, and the written ranges disjoint from every other range. The C entry checks
    // pointer/scalar conditions, not allocation extents or overlap. Allocations stay valid
    // until work finishes because `inference_cuda_free` synchronizes the device first.
    let status = unsafe { mhc_route_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn mhc_merge_launch(
    stream: &RawStream,
    io: MhcMergeRaw<'_>,
) -> Result<(), DeviceFailure> {
    let row_bytes = row(io.hidden)?;
    let stream_bytes = streams(io.rows, io.ld_ab, io.hidden)?;
    let branch_bytes = rows_extent(io.rows, row_bytes, row_bytes)?;
    let route_bytes = ROUTE_FLOATS * F32 * io.rows;
    if !io.a.fits(stream_bytes, 4)
        || !io.b.fits(stream_bytes, 4)
        || !io.branch.fits(branch_bytes, 4)
        || !io.route.fits(route_bytes, 4)
        || !Span::of(&io.a, stream_bytes).apart(&Span::of(&io.branch, branch_bytes))
        || !Span::of(&io.b, stream_bytes).apart(&Span::of(&io.branch, branch_bytes))
        || !Span::of(&io.route, route_bytes).apart(&Span::of(&io.a, stream_bytes))
        || !Span::of(&io.route, route_bytes).apart(&Span::of(&io.b, stream_bytes))
        || !Span::of(&io.route, route_bytes).apart(&Span::of(&io.branch, branch_bytes))
        // a and b are written in place after one read of both, so no element may be both:
        // one row's halves are two apart ranges, and a chunk's halves interleave inside their
        // [a || b] rows.
        || !streams_apart(
            io.a.same_allocation(&io.b),
            io.a.offset,
            io.b.offset,
            io.rows,
            io.ld_ab,
            io.hidden,
        )
    {
        return Err(invalid_argument());
    }
    let args = MhcMergeArgsRaw {
        a: io.a.address(),
        b: io.b.address(),
        branch: io.branch.address().cast_const(),
        route: io.route.address().cast_const(),
        hidden: dim_int(io.hidden)?,
        rows: dim_int(io.rows)?,
        ld_ab: dim_int(io.ld_ab)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: as `mhc_route_launch` above; a and b are the same range in and out (in place).
    let status = unsafe { mhc_merge_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn mhc_average_launch(
    stream: &RawStream,
    io: MhcAverageRaw<'_>,
) -> Result<(), DeviceFailure> {
    let row_bytes = row(io.hidden)?;
    let stream_bytes = streams(io.rows, io.ld_ab, io.hidden)?;
    let out_bytes = rows_extent(io.rows, row_bytes, row_bytes)?;
    if !io.a.fits(stream_bytes, 4)
        || !io.b.fits(stream_bytes, 4)
        || !io.out.fits(out_bytes, 4)
        || !Span::of(&io.out, out_bytes).apart(&Span::of(&io.a, stream_bytes))
        || !Span::of(&io.out, out_bytes).apart(&Span::of(&io.b, stream_bytes))
    {
        return Err(invalid_argument());
    }
    let args = MhcAverageArgsRaw {
        a: io.a.address().cast_const(),
        b: io.b.address().cast_const(),
        out: io.out.address(),
        hidden: dim_int(io.hidden)?,
        rows: dim_int(io.rows)?,
        ld_ab: dim_int(io.ld_ab)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: as `mhc_route_launch` above.
    let status = unsafe { mhc_average_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
