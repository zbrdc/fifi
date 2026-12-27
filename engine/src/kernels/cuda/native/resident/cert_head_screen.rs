//! Raw FFI to `inference_cuda_cert_head_screen_launch` of `native/resident/cert_head_screen.cu`
//! (declared in `native/resident/cert_head_screen.h`). Child of `native::resident`.
//!
//! Safety invariants this module relies on:
//! - `RawRange::new` proved every range inside its live device allocation. This module re-proves
//!   the dimension limits, byte sizes and alignments. The module also re-proves that all four
//!   written spans (`bounds_out`, `state`, `cand_ids`, `cand_count`) are mutually disjoint. The
//!   module further re-proves that the written spans are disjoint from all five read spans (`w_q`,
//!   `row_scale`, `err_l2`, `err_linf`, `x`). The C entry repeats these checks on the raw device
//!   addresses before any CUDA call.
//! - Launch-only: a fault in queued work surfaces at the next synchronize. Allocations stay valid
//!   until then because `inference_cuda_free` synchronizes the device first.
//! - Every call runs under the process dispatch guard on the thread that owns the context. No raw
//!   pointer and no unsafe function leaves this module.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the resident decode step")
)]

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Byte footprint of `inference_cuda_cert_head_screen_state`.
pub(in crate::kernels::cuda) const STATE_BYTES: usize = 32;
/// Maximum vocabulary size accepted by the kernel (`2^30`).
pub(in crate::kernels::cuda) const MAX_VOCAB: usize = 1 << 30;
/// Maximum hidden width accepted by the kernel (`2^24`).
pub(in crate::kernels::cuda) const MAX_HIDDEN: usize = 1 << 24;

unsafe extern "C" {
    #[link_name = "inference_cuda_cert_head_screen_launch"]
    fn cert_head_screen_launch_raw(
        args: *const CertHeadScreenArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// Mirror of `inference_cuda_cert_head_screen_args`, field for field.
#[repr(C)]
struct CertHeadScreenArgsRepr {
    w_q: *const c_void,
    row_scale: *const c_void,
    err_l2: *const c_void,
    err_linf: *const c_void,
    x: *const c_void,
    bounds_out: *mut c_void,
    state: *mut c_void,
    cand_ids: *mut c_void,
    cand_count: *mut c_void,
    vocab: usize,
    hidden: usize,
    max_candidates: usize,
}

const _: () = assert!(
    size_of::<CertHeadScreenArgsRepr>() == 96
        && offset_of!(CertHeadScreenArgsRepr, w_q) == 0
        && offset_of!(CertHeadScreenArgsRepr, row_scale) == 8
        && offset_of!(CertHeadScreenArgsRepr, err_l2) == 16
        && offset_of!(CertHeadScreenArgsRepr, err_linf) == 24
        && offset_of!(CertHeadScreenArgsRepr, x) == 32
        && offset_of!(CertHeadScreenArgsRepr, bounds_out) == 40
        && offset_of!(CertHeadScreenArgsRepr, state) == 48
        && offset_of!(CertHeadScreenArgsRepr, cand_ids) == 56
        && offset_of!(CertHeadScreenArgsRepr, cand_count) == 64
        && offset_of!(CertHeadScreenArgsRepr, vocab) == 72
        && offset_of!(CertHeadScreenArgsRepr, hidden) == 80
        && offset_of!(CertHeadScreenArgsRepr, max_candidates) == 88
);

pub(in crate::kernels::cuda) struct CertHeadScreenRaw<'a> {
    pub(in crate::kernels::cuda) w_q: RawRange<'a>,
    pub(in crate::kernels::cuda) row_scale: RawRange<'a>,
    pub(in crate::kernels::cuda) err_l2: RawRange<'a>,
    pub(in crate::kernels::cuda) err_linf: RawRange<'a>,
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) bounds_out: RawRange<'a>,
    pub(in crate::kernels::cuda) state: RawRange<'a>,
    pub(in crate::kernels::cuda) cand_ids: RawRange<'a>,
    pub(in crate::kernels::cuda) cand_count: RawRange<'a>,
    pub(in crate::kernels::cuda) vocab: usize,
    pub(in crate::kernels::cuda) hidden: usize,
    pub(in crate::kernels::cuda) max_candidates: usize,
}

struct ScreenSizes {
    w_q: usize,
    scale: usize,
    err: usize,
    x: usize,
    bounds: usize,
    cand_ids: usize,
    cand_count: usize,
}

fn screen_sizes(call: &CertHeadScreenRaw<'_>) -> Result<ScreenSizes, DeviceFailure> {
    Ok(ScreenSizes {
        w_q: call
            .vocab
            .checked_mul(call.hidden)
            .ok_or_else(invalid_argument)?,
        scale: call
            .vocab
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_argument)?,
        err: call
            .vocab
            .checked_mul(size_of::<f64>())
            .ok_or_else(invalid_argument)?,
        x: call
            .hidden
            .checked_mul(size_of::<f32>())
            .ok_or_else(invalid_argument)?,
        bounds: call
            .vocab
            .checked_mul(2 * size_of::<f64>())
            .ok_or_else(invalid_argument)?,
        cand_ids: call
            .max_candidates
            .checked_mul(size_of::<u32>())
            .ok_or_else(invalid_argument)?,
        cand_count: size_of::<u32>(),
    })
}

fn check_ranges_sized_aligned(
    ranges: &[(&RawRange<'_>, usize, usize)],
) -> Result<(), DeviceFailure> {
    for &(range, bytes, align) in ranges {
        if range.bytes < bytes || !range.offset.is_multiple_of(align) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

fn check_outputs_disjoint<'a>(
    outputs: &[Span<'a>],
    inputs: &[Span<'a>],
) -> Result<(), DeviceFailure> {
    for (i, out) in outputs.iter().enumerate() {
        for other_out in &outputs[i + 1..] {
            if !out.apart(other_out) {
                return Err(invalid_argument());
            }
        }
        for inp in inputs {
            if !out.apart(inp) {
                return Err(invalid_argument());
            }
        }
    }
    Ok(())
}

fn check_cert_head_screen(call: &CertHeadScreenRaw<'_>) -> Result<(), DeviceFailure> {
    if !(1..=MAX_VOCAB).contains(&call.vocab)
        || !(1..=MAX_HIDDEN).contains(&call.hidden)
        || !(1..=MAX_VOCAB).contains(&call.max_candidates)
    {
        return Err(invalid_argument());
    }
    let s = screen_sizes(call)?;
    check_ranges_sized_aligned(&[
        (&call.w_q, s.w_q, 1),
        (&call.row_scale, s.scale, 4),
        (&call.err_l2, s.err, 8),
        (&call.err_linf, s.err, 8),
        (&call.x, s.x, 4),
        (&call.bounds_out, s.bounds, 8),
        (&call.state, STATE_BYTES, 8),
        (&call.cand_ids, s.cand_ids, 4),
        (&call.cand_count, s.cand_count, 4),
    ])?;
    let outputs = [
        Span::of(&call.bounds_out, s.bounds),
        Span::of(&call.state, STATE_BYTES),
        Span::of(&call.cand_ids, s.cand_ids),
        Span::of(&call.cand_count, s.cand_count),
    ];
    let inputs = [
        Span::of(&call.w_q, s.w_q),
        Span::of(&call.row_scale, s.scale),
        Span::of(&call.err_l2, s.err),
        Span::of(&call.err_linf, s.err),
        Span::of(&call.x, s.x),
    ];
    check_outputs_disjoint(&outputs, &inputs)
}

pub(in crate::kernels::cuda) fn cert_head_screen_launch(
    stream: &RawStream,
    call: &CertHeadScreenRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_cert_head_screen(call)?;
    let args = CertHeadScreenArgsRepr {
        w_q: call.w_q.address().cast_const(),
        row_scale: call.row_scale.address().cast_const(),
        err_l2: call.err_l2.address().cast_const(),
        err_linf: call.err_linf.address().cast_const(),
        x: call.x.address().cast_const(),
        bounds_out: call.bounds_out.address(),
        state: call.state.address(),
        cand_ids: call.cand_ids.address(),
        cand_count: call.cand_count.address(),
        vocab: call.vocab,
        hidden: call.hidden,
        max_candidates: call.max_candidates,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_cert_head_screen` proved every range inside its live allocation,
    // large enough, aligned, and all written spans mutually disjoint and disjoint from
    // all read spans; the C entry repeats the checks on the addresses. Allocations stay
    // valid until queued work finishes because `inference_cuda_free` synchronizes first.
    let status =
        unsafe { cert_head_screen_launch_raw(&raw const args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
