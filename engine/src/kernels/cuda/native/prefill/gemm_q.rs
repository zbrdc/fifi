//! Raw FFI to the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
//! and universal Q8_1 quantizer in `native/prefill/gemm_q.cu` (`gemm_q.h`).
//!
//! Child module of `native/prefill.rs`, inheriting `allow(unsafe_code)`.
//! Safety invariants:
//! - Every `RawRange` is proved inside its live allocation before reaching this module.
//! - `check_quantize` and `check_dense` re-prove capacities, alignments, and disjointness
//!   of written ranges (`y` for quantize; `dst` and `fixup` for dense) before any native call.
//! - Both launch entries only enqueue on `stream` and never allocate or synchronize.
//! - No raw pointer or unsafe function leaves this module.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged in-house prefill quantized GEMM pending qualification"
    )
)]

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};
use crate::kernels::cuda::prefill::gemm_q::{GemmQType, gemm_q_act_bytes};

/// Mirror of `inference_cuda_gemm_q_quantize_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQQuantizeArgsRaw {
    x: *const c_void,
    y: *mut c_void,
    k: c_int,
    row_stride: c_int,
    m: c_int,
    pad_: c_int,
}

/// Mirror of `inference_cuda_gemm_q_dense_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQDenseArgsRaw {
    w: *const c_void,
    y: *const c_void,
    dst: *mut c_void,
    fixup: *mut c_void,
    y_scale: *const f32,
    fixup_bytes: usize,
    ty: c_int,
    k: c_int,
    n: c_int,
    m: c_int,
    ld: c_int,
    col_off: c_int,
}

const _: () = assert!(
    size_of::<GemmQQuantizeArgsRaw>() == 32
        && offset_of!(GemmQQuantizeArgsRaw, x) == 0
        && offset_of!(GemmQQuantizeArgsRaw, y) == 8
        && offset_of!(GemmQQuantizeArgsRaw, k) == 16
        && offset_of!(GemmQQuantizeArgsRaw, row_stride) == 20
        && offset_of!(GemmQQuantizeArgsRaw, m) == 24
        && offset_of!(GemmQQuantizeArgsRaw, pad_) == 28
);

const _: () = assert!(
    size_of::<GemmQDenseArgsRaw>() == 72
        && offset_of!(GemmQDenseArgsRaw, w) == 0
        && offset_of!(GemmQDenseArgsRaw, y) == 8
        && offset_of!(GemmQDenseArgsRaw, dst) == 16
        && offset_of!(GemmQDenseArgsRaw, fixup) == 24
        && offset_of!(GemmQDenseArgsRaw, y_scale) == 32
        && offset_of!(GemmQDenseArgsRaw, fixup_bytes) == 40
        && offset_of!(GemmQDenseArgsRaw, ty) == 48
        && offset_of!(GemmQDenseArgsRaw, k) == 52
        && offset_of!(GemmQDenseArgsRaw, n) == 56
        && offset_of!(GemmQDenseArgsRaw, m) == 60
        && offset_of!(GemmQDenseArgsRaw, ld) == 64
        && offset_of!(GemmQDenseArgsRaw, col_off) == 68
);

unsafe extern "C" {
    #[link_name = "inference_cuda_gemm_q_act_bytes"]
    fn gemm_q_act_bytes_raw(k: c_int, m: c_int) -> usize;
    #[link_name = "inference_cuda_gemm_q_fixup_bytes"]
    fn gemm_q_fixup_bytes_raw(nsm: c_int) -> usize;
    #[link_name = "inference_cuda_gemm_q_quantize"]
    fn gemm_q_quantize_raw(
        args: *const GemmQQuantizeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_gemm_q_dense"]
    fn gemm_q_dense_raw(
        args: *const GemmQDenseArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// Converted integers of one quantize call, checked by the safe wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct GemmQQuantizeInts {
    pub(in crate::kernels::cuda) k: c_int,
    pub(in crate::kernels::cuda) row_stride: c_int,
    pub(in crate::kernels::cuda) m: c_int,
}

/// Converted integers of one dense GEMM call, checked by the safe wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct GemmQDenseInts {
    pub(in crate::kernels::cuda) ty: c_int,
    pub(in crate::kernels::cuda) k: c_int,
    pub(in crate::kernels::cuda) n: c_int,
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
    pub(in crate::kernels::cuda) col_off: c_int,
}

pub(in crate::kernels::cuda) struct GemmQQuantizeRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: GemmQQuantizeInts,
}

pub(in crate::kernels::cuda) struct GemmQDenseRaw<'a> {
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) dst: RawRange<'a>,
    pub(in crate::kernels::cuda) fixup: RawRange<'a>,
    pub(in crate::kernels::cuda) y_scale: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) ints: GemmQDenseInts,
}

fn size(n: c_int) -> Result<usize, DeviceFailure> {
    usize::try_from(n).map_err(|_| invalid_argument())
}

fn type_of(ggml: c_int) -> Result<GemmQType, DeviceFailure> {
    GemmQType::ALL
        .into_iter()
        .find(|ty| ty.ggml() == ggml)
        .ok_or_else(invalid_argument)
}

fn check_quantize(io: &GemmQQuantizeRaw<'_>) -> Result<(), DeviceFailure> {
    let (k, stride, m) = (
        size(io.ints.k)?,
        size(io.ints.row_stride)?,
        size(io.ints.m)?,
    );
    let x_need = m
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|lead| lead.checked_add(k))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let y_need = gemm_q_act_bytes(k, m).map_err(|_| invalid_argument())?;
    let sized = io.x.bytes() >= x_need && io.y.bytes() >= y_need;
    let aligned = io.x.offset().is_multiple_of(16) && io.y.offset().is_multiple_of(16);
    let apart = Span::of(&io.y, y_need).apart(&Span::of(&io.x, x_need));
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_dense(io: &GemmQDenseRaw<'_>) -> Result<(), DeviceFailure> {
    let ints = io.ints;
    let ty = type_of(ints.ty)?;
    if io.y_scale.is_some() && ty != GemmQType::Nvfp4 {
        return Err(invalid_argument());
    }
    let (k, n, m) = (size(ints.k)?, size(ints.n)?, size(ints.m)?);
    let (ld, col_off) = (size(ints.ld)?, size(ints.col_off)?);
    let w_need = ty.weight_bytes(n, k).ok_or_else(invalid_argument)?;
    let y_need = gemm_q_act_bytes(k, m).map_err(|_| invalid_argument())?;
    let dst_need = m
        .checked_sub(1)
        .and_then(|last| last.checked_mul(ld))
        .and_then(|lead| lead.checked_add(col_off))
        .and_then(|reach| reach.checked_add(n))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let ys_need = m.checked_mul(4).ok_or_else(invalid_argument)?;

    let sized = io.w.bytes() >= w_need
        && io.y.bytes() >= y_need
        && io.dst.bytes() >= dst_need
        && io.y_scale.as_ref().is_none_or(|ys| ys.bytes() >= ys_need);
    let aligned = io.w.offset().is_multiple_of(16)
        && io.y.offset().is_multiple_of(16)
        && io.dst.offset().is_multiple_of(4)
        && io.fixup.offset().is_multiple_of(16)
        && io
            .y_scale
            .as_ref()
            .is_none_or(|ys| ys.offset().is_multiple_of(4));

    let (w, y) = (Span::of(&io.w, w_need), Span::of(&io.y, y_need));
    let dst = Span::of(&io.dst, dst_need);
    let fixup = Span::of(&io.fixup, io.fixup.bytes());
    let apart = dst.apart(&w)
        && dst.apart(&y)
        && fixup.apart(&w)
        && fixup.apart(&y)
        && fixup.apart(&dst)
        && io.y_scale.as_ref().is_none_or(|ys| {
            let ys_span = Span::of(ys, ys_need);
            dst.apart(&ys_span) && fixup.apart(&ys_span)
        });
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

/// Pure host query of the C activation-buffer sizing oracle.
pub(in crate::kernels::cuda) fn gemm_q_act_bytes_c(k: c_int, m: c_int) -> usize {
    // SAFETY: Pure host arithmetic in C with no pointer dereferences or side effects.
    unsafe { gemm_q_act_bytes_raw(k, m) }
}

/// Pure host query of the C fixup-scratch sizing oracle.
pub(in crate::kernels::cuda) fn gemm_q_fixup_bytes_c(nsm: c_int) -> usize {
    // SAFETY: Pure host arithmetic in C with no pointer dereferences or side effects.
    unsafe { gemm_q_fixup_bytes_raw(nsm) }
}

pub(in crate::kernels::cuda) fn gemm_q_quantize_launch(
    stream: &RawStream,
    io: GemmQQuantizeRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_quantize(&io)?;
    let args = GemmQQuantizeArgsRaw {
        x: io.x.address().cast_const(),
        y: io.y.address(),
        k: io.ints.k,
        row_stride: io.ints.row_stride,
        m: io.ints.m,
        pad_: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_quantize` proved `x` and `y` in bounds of live allocations, 16-byte aligned,
    // and disjoint. `args` lives across the call and the C entry copies it before returning.
    // `stream` is live for the call.
    let status = unsafe { gemm_q_quantize_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn gemm_q_dense_launch(
    stream: &RawStream,
    io: GemmQDenseRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_dense(&io)?;
    let args = GemmQDenseArgsRaw {
        w: io.w.address().cast_const(),
        y: io.y.address().cast_const(),
        dst: io.dst.address(),
        fixup: io.fixup.address(),
        y_scale: io.y_scale.as_ref().map_or(std::ptr::null(), |ys| {
            ys.address().cast::<f32>().cast_const()
        }),
        fixup_bytes: io.fixup.bytes(),
        ty: io.ints.ty,
        k: io.ints.k,
        n: io.ints.n,
        m: io.ints.m,
        ld: io.ints.ld,
        col_off: io.ints.col_off,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_dense` proved every range inside its live allocation, large enough for the
    // call, aligned, and written ranges (`dst`, `fixup`) disjoint from every other range. The C
    // entry repeats shape, alignment, overlap, and fixup-capacity checks before enqueueing any
    // kernel. `args` and `stream` are live across the call.
    let status = unsafe { gemm_q_dense_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
