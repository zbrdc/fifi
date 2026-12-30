//! Raw FFI to the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
//! and universal Q8_1 quantizer in `native/prefill/gemm_q.cu` (`gemm_q.h`).
//!
//! Child module of `native/prefill.rs`, inheriting `allow(unsafe_code)`. Safety invariants:
//! - Every `RawRange` is proved inside its live allocation before reaching this module.
//! - `check_quantize` and `check_dense` re-prove capacities, alignments, and disjointness of
//!   written ranges (`y` for quantize, and `dst` and `fixup` for dense) before any native call.
//! - Both launch entries only enqueue on `stream` and never allocate or synchronize.
//! - No raw pointer or unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::super::size;
use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};
use crate::kernels::cuda::native::resident::matvec_gguf;
use crate::kernels::cuda::prefill::gemm_q::{
    GemmQType, gemm_q_act_bytes, gemm_q_grouped_act_bytes,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;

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
    table: *const c_void,
    table_bytes: usize,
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
    size_of::<GemmQDenseArgsRaw>() == 88
        && offset_of!(GemmQDenseArgsRaw, w) == 0
        && offset_of!(GemmQDenseArgsRaw, y) == 8
        && offset_of!(GemmQDenseArgsRaw, dst) == 16
        && offset_of!(GemmQDenseArgsRaw, fixup) == 24
        && offset_of!(GemmQDenseArgsRaw, y_scale) == 32
        && offset_of!(GemmQDenseArgsRaw, fixup_bytes) == 40
        && offset_of!(GemmQDenseArgsRaw, table) == 48
        && offset_of!(GemmQDenseArgsRaw, table_bytes) == 56
        && offset_of!(GemmQDenseArgsRaw, ty) == 64
        && offset_of!(GemmQDenseArgsRaw, k) == 68
        && offset_of!(GemmQDenseArgsRaw, n) == 72
        && offset_of!(GemmQDenseArgsRaw, m) == 76
        && offset_of!(GemmQDenseArgsRaw, ld) == 80
        && offset_of!(GemmQDenseArgsRaw, col_off) == 84
);

/// Mirror of `inference_cuda_gemm_q_build_ids_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQBuildIdsArgsRaw {
    ids: *const c_void,
    ids_g: *mut c_void,
    ids_src1: *mut c_void,
    ids_dst: *mut c_void,
    expert_bounds: *mut c_void,
    status: *mut c_void,
    weights: *const f32,
    n_experts: c_int,
    m: c_int,
    top_k: c_int,
    pad_: c_int,
}

/// Mirror of `inference_cuda_gemm_q_zero_inactive_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQZeroInactiveArgsRaw {
    ids_g: *const c_void,
    dst: *mut c_void,
    total_cols: c_int,
    rows: c_int,
    ld: c_int,
    pad_: c_int,
}

/// Mirror of `inference_cuda_gemm_q_quantize_gather_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQQuantizeGatherArgsRaw {
    x: *const c_void,
    ids_dst: *const c_void,
    y: *mut c_void,
    k: c_int,
    row_stride: c_int,
    total_cols: c_int,
    x_div: c_int,
    src_rows: c_int,
    pad_: c_int,
}

/// Mirror of `inference_cuda_gemm_q_mmid_args` (`gemm_q.h`), field for field.
#[repr(C)]
struct GemmQMmidArgsRaw {
    w: *const c_void,
    y: *const c_void,
    ids_dst: *const c_void,
    expert_bounds: *const c_void,
    dst: *mut c_void,
    y_scale: *const f32,
    expert_stride: usize,
    table: *const c_void,
    table_bytes: usize,
    ty: c_int,
    k: c_int,
    n: c_int,
    n_experts: c_int,
    total_cols: c_int,
    m: c_int,
    ld: c_int,
    col_off: c_int,
}

const _: () = assert!(
    size_of::<GemmQBuildIdsArgsRaw>() == 72
        && offset_of!(GemmQBuildIdsArgsRaw, ids) == 0
        && offset_of!(GemmQBuildIdsArgsRaw, ids_g) == 8
        && offset_of!(GemmQBuildIdsArgsRaw, ids_src1) == 16
        && offset_of!(GemmQBuildIdsArgsRaw, ids_dst) == 24
        && offset_of!(GemmQBuildIdsArgsRaw, expert_bounds) == 32
        && offset_of!(GemmQBuildIdsArgsRaw, status) == 40
        && offset_of!(GemmQBuildIdsArgsRaw, weights) == 48
        && offset_of!(GemmQBuildIdsArgsRaw, n_experts) == 56
        && offset_of!(GemmQBuildIdsArgsRaw, m) == 60
        && offset_of!(GemmQBuildIdsArgsRaw, top_k) == 64
        && offset_of!(GemmQBuildIdsArgsRaw, pad_) == 68
);

const _: () = assert!(
    size_of::<GemmQZeroInactiveArgsRaw>() == 32
        && offset_of!(GemmQZeroInactiveArgsRaw, ids_g) == 0
        && offset_of!(GemmQZeroInactiveArgsRaw, dst) == 8
        && offset_of!(GemmQZeroInactiveArgsRaw, total_cols) == 16
        && offset_of!(GemmQZeroInactiveArgsRaw, rows) == 20
        && offset_of!(GemmQZeroInactiveArgsRaw, ld) == 24
        && offset_of!(GemmQZeroInactiveArgsRaw, pad_) == 28
);

const _: () = assert!(
    size_of::<GemmQQuantizeGatherArgsRaw>() == 48
        && offset_of!(GemmQQuantizeGatherArgsRaw, x) == 0
        && offset_of!(GemmQQuantizeGatherArgsRaw, ids_dst) == 8
        && offset_of!(GemmQQuantizeGatherArgsRaw, y) == 16
        && offset_of!(GemmQQuantizeGatherArgsRaw, k) == 24
        && offset_of!(GemmQQuantizeGatherArgsRaw, row_stride) == 28
        && offset_of!(GemmQQuantizeGatherArgsRaw, total_cols) == 32
        && offset_of!(GemmQQuantizeGatherArgsRaw, x_div) == 36
        && offset_of!(GemmQQuantizeGatherArgsRaw, src_rows) == 40
        && offset_of!(GemmQQuantizeGatherArgsRaw, pad_) == 44
);

const _: () = assert!(
    size_of::<GemmQMmidArgsRaw>() == 104
        && offset_of!(GemmQMmidArgsRaw, w) == 0
        && offset_of!(GemmQMmidArgsRaw, y) == 8
        && offset_of!(GemmQMmidArgsRaw, ids_dst) == 16
        && offset_of!(GemmQMmidArgsRaw, expert_bounds) == 24
        && offset_of!(GemmQMmidArgsRaw, dst) == 32
        && offset_of!(GemmQMmidArgsRaw, y_scale) == 40
        && offset_of!(GemmQMmidArgsRaw, expert_stride) == 48
        && offset_of!(GemmQMmidArgsRaw, table) == 56
        && offset_of!(GemmQMmidArgsRaw, table_bytes) == 64
        && offset_of!(GemmQMmidArgsRaw, ty) == 72
        && offset_of!(GemmQMmidArgsRaw, k) == 76
        && offset_of!(GemmQMmidArgsRaw, n) == 80
        && offset_of!(GemmQMmidArgsRaw, n_experts) == 84
        && offset_of!(GemmQMmidArgsRaw, total_cols) == 88
        && offset_of!(GemmQMmidArgsRaw, m) == 92
        && offset_of!(GemmQMmidArgsRaw, ld) == 96
        && offset_of!(GemmQMmidArgsRaw, col_off) == 100
);

unsafe extern "C" {
    #[cfg(test)]
    #[link_name = "inference_cuda_gemm_q_act_bytes"]
    fn gemm_q_act_bytes_raw(k: c_int, m: c_int) -> usize;
    #[cfg(test)]
    #[link_name = "inference_cuda_gemm_q_fixup_bytes"]
    fn gemm_q_fixup_bytes_raw(nsm: c_int) -> usize;
    #[cfg(test)]
    #[link_name = "inference_cuda_gemm_q_grouped_act_bytes"]
    fn gemm_q_grouped_act_bytes_raw(k: c_int, total_cols: c_int) -> usize;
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
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    fn inference_cuda_gemm_q_dense_full_k(
        args: *const GemmQDenseArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    fn inference_cuda_gemm_q_dense_partitioned(
        args: *const GemmQDenseArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
        partition_sms: c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_gemm_q_build_ids"]
    fn gemm_q_build_ids_raw(
        args: *const GemmQBuildIdsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_gemm_q_zero_inactive"]
    fn gemm_q_zero_inactive_raw(
        args: *const GemmQZeroInactiveArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_gemm_q_quantize_gather"]
    fn gemm_q_quantize_gather_raw(
        args: *const GemmQQuantizeGatherArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_gemm_q_mmid"]
    fn gemm_q_mmid_raw(
        args: *const GemmQMmidArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg(test)]
    #[link_name = "inference_cuda_gemm_q_codebook_mmid_tile"]
    fn gemm_q_codebook_mmid_tile_raw(
        ty: c_int,
        rows: c_int,
        n_experts: c_int,
        total_cols: c_int,
        m: c_int,
        device: c_int,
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
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    pub(in crate::kernels::cuda) partition_sms: Option<c_int>,
    pub(in crate::kernels::cuda) ints: GemmQDenseInts,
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
#[cfg(test)]
pub(in crate::kernels::cuda) fn gemm_q_act_bytes_c(k: c_int, m: c_int) -> usize {
    // SAFETY: Pure host arithmetic in C with no pointer dereferences or side effects.
    unsafe { gemm_q_act_bytes_raw(k, m) }
}

/// Pure host query of the C fixup-scratch sizing oracle.
#[cfg(test)]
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

fn table_for(ty: GemmQType) -> (*const c_void, usize) {
    let slice: &'static [u8] = match ty {
        GemmQType::Iq2Xxs => matvec_gguf::table_of(QuantType::Iq2Xxs),
        GemmQType::Iq2Xs => matvec_gguf::table_of(QuantType::Iq2Xs),
        GemmQType::Iq3Xxs => matvec_gguf::table_of(QuantType::Iq3Xxs),
        GemmQType::Iq1S => matvec_gguf::table_of(QuantType::Iq1S),
        GemmQType::Iq4Nl => matvec_gguf::table_of(QuantType::Iq4Nl),
        GemmQType::Iq3S => matvec_gguf::table_of(QuantType::Iq3S),
        GemmQType::Iq2S => matvec_gguf::table_of(QuantType::Iq2S),
        GemmQType::Iq4Xs => matvec_gguf::table_of(QuantType::Iq4Xs),
        GemmQType::Iq1M => matvec_gguf::table_of(QuantType::Iq1M),
        GemmQType::Mxfp4 => matvec_gguf::table_of(QuantType::Mxfp4),
        GemmQType::Q50
        | GemmQType::Q80
        | GemmQType::Q4K
        | GemmQType::Q5K
        | GemmQType::Q6K
        | GemmQType::Nvfp4
        | GemmQType::Q20
        | GemmQType::Q40
        | GemmQType::Q2K
        | GemmQType::Q3K => &[],
    };
    if slice.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (slice.as_ptr().cast::<c_void>(), slice.len())
    }
}

#[cfg(all(test, feature = "cuda-arms-qualification"))]
pub(in crate::kernels::cuda) fn full_k_requested() -> bool {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FULL.get_or_init(
        || match std::env::var("FIFI_TEST_GEMM_Q_FULL_K").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            Ok("1") => true,
            _ => panic!("FIFI_TEST_GEMM_Q_FULL_K must be 0 or 1"),
        },
    )
}

pub(in crate::kernels::cuda) fn gemm_q_dense_launch(
    stream: &RawStream,
    io: GemmQDenseRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_dense(&io)?;
    let (table, table_bytes) = table_for(type_of(io.ints.ty)?);
    let args = GemmQDenseArgsRaw {
        w: io.w.address().cast_const(),
        y: io.y.address().cast_const(),
        dst: io.dst.address(),
        fixup: io.fixup.address(),
        y_scale: io.y_scale.as_ref().map_or(std::ptr::null(), |ys| {
            ys.address().cast::<f32>().cast_const()
        }),
        fixup_bytes: io.fixup.bytes(),
        table,
        table_bytes,
        ty: io.ints.ty,
        k: io.ints.k,
        n: io.ints.n,
        m: io.ints.m,
        ld: io.ints.ld,
        col_off: io.ints.col_off,
    };
    let launch = gemm_q_dense_raw;
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    let launch = if full_k_requested() {
        inference_cuda_gemm_q_dense_full_k
    } else {
        launch
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_dense` proved every range inside its live allocation, large enough for the
    // call, aligned, and written ranges (`dst`, `fixup`) disjoint from every other range. The C
    // entry repeats shape, alignment, overlap, and fixup-capacity checks before enqueueing any
    // kernel. `args` and `stream` are live across the call.
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    if let Some(sms) = io.partition_sms {
        if full_k_requested() || sms < 1 {
            return Err(invalid_argument());
        }
        let status = unsafe {
            inference_cuda_gemm_q_dense_partitioned(&args, stream.as_ptr(), &mut stage, sms)
        };
        return checked(status, stage);
    }
    let status = unsafe { launch(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)?;
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| eprintln!("GEMM_Q dense: submitted full_k={}", full_k_requested()));
    }
    Ok(())
}

/// Converted integers of one grouped id-builder call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct GemmQBuildIdsInts {
    pub(in crate::kernels::cuda) n_experts: c_int,
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) top_k: c_int,
}

/// Converted integers of one gather-quantize call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct GemmQQuantizeGatherInts {
    pub(in crate::kernels::cuda) k: c_int,
    pub(in crate::kernels::cuda) row_stride: c_int,
    pub(in crate::kernels::cuda) total_cols: c_int,
    pub(in crate::kernels::cuda) x_div: c_int,
    pub(in crate::kernels::cuda) src_rows: c_int,
}

/// Converted integers of one grouped `mmid` GEMM call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct GemmQMmidInts {
    pub(in crate::kernels::cuda) ty: c_int,
    pub(in crate::kernels::cuda) k: c_int,
    pub(in crate::kernels::cuda) n: c_int,
    pub(in crate::kernels::cuda) n_experts: c_int,
    pub(in crate::kernels::cuda) total_cols: c_int,
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
    pub(in crate::kernels::cuda) col_off: c_int,
    pub(in crate::kernels::cuda) expert_stride: usize,
}

pub(in crate::kernels::cuda) struct GemmQBuildIdsRaw<'a> {
    pub(in crate::kernels::cuda) ids: RawRange<'a>,
    pub(in crate::kernels::cuda) ids_g: RawRange<'a>,
    pub(in crate::kernels::cuda) ids_src1: RawRange<'a>,
    pub(in crate::kernels::cuda) ids_dst: RawRange<'a>,
    pub(in crate::kernels::cuda) expert_bounds: RawRange<'a>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) weights: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) ints: GemmQBuildIdsInts,
}

#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct GemmQZeroInactiveInts {
    pub(in crate::kernels::cuda) total_cols: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
}

pub(in crate::kernels::cuda) struct GemmQZeroInactiveRaw<'a> {
    pub(in crate::kernels::cuda) ids_g: RawRange<'a>,
    pub(in crate::kernels::cuda) dst: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: GemmQZeroInactiveInts,
}

pub(in crate::kernels::cuda) struct GemmQQuantizeGatherRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) ids_dst: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: GemmQQuantizeGatherInts,
}

pub(in crate::kernels::cuda) struct GemmQMmidRaw<'a> {
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) ids_dst: RawRange<'a>,
    pub(in crate::kernels::cuda) expert_bounds: RawRange<'a>,
    pub(in crate::kernels::cuda) dst: RawRange<'a>,
    pub(in crate::kernels::cuda) y_scale: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) ints: GemmQMmidInts,
}

fn check_build_ids(io: &GemmQBuildIdsRaw<'_>) -> Result<(), DeviceFailure> {
    let (e, m, top_k) = (
        size(io.ints.n_experts)?,
        size(io.ints.m)?,
        size(io.ints.top_k)?,
    );
    let rows = m
        .checked_mul(top_k)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let bounds = e
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let sized = io.ids.bytes() >= rows
        && io.ids_g.bytes() >= rows
        && io.ids_src1.bytes() >= rows
        && io.ids_dst.bytes() >= rows
        && io.expert_bounds.bytes() >= bounds
        && io.status.as_ref().is_none_or(|s| s.bytes() >= 4)
        && io.weights.as_ref().is_none_or(|w| w.bytes() >= rows);
    let aligned = io.ids.offset().is_multiple_of(4)
        && io.ids_g.offset().is_multiple_of(4)
        && io.ids_src1.offset().is_multiple_of(4)
        && io.ids_dst.offset().is_multiple_of(4)
        && io.expert_bounds.offset().is_multiple_of(4)
        && io
            .status
            .as_ref()
            .is_none_or(|s| s.offset().is_multiple_of(4))
        && io
            .weights
            .as_ref()
            .is_none_or(|w| w.offset().is_multiple_of(4));
    let mut written = vec![
        Span::of(&io.ids_g, rows),
        Span::of(&io.ids_src1, rows),
        Span::of(&io.ids_dst, rows),
        Span::of(&io.expert_bounds, bounds),
    ];
    if let Some(status) = &io.status {
        written.push(Span::of(status, 4));
    }
    let mut read = vec![Span::of(&io.ids, rows)];
    if let Some(weights) = &io.weights {
        read.push(Span::of(weights, rows));
    }
    if !(sized && aligned && Span::written_apart(&written, &read)) {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_zero_inactive(io: &GemmQZeroInactiveRaw<'_>) -> Result<(), DeviceFailure> {
    let (total_cols, rows, ld) = (
        size(io.ints.total_cols)?,
        size(io.ints.rows)?,
        size(io.ints.ld)?,
    );
    if total_cols == 0 || rows == 0 || ld < rows {
        return Err(invalid_argument());
    }
    let ids_need = total_cols.checked_mul(4).ok_or_else(invalid_argument)?;
    let dst_need = (total_cols - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(rows))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let sized = io.ids_g.bytes() >= ids_need && io.dst.bytes() >= dst_need;
    let aligned = io.ids_g.offset().is_multiple_of(4) && io.dst.offset().is_multiple_of(4);
    let apart = Span::of(&io.dst, dst_need).apart(&Span::of(&io.ids_g, ids_need));
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_quantize_gather(io: &GemmQQuantizeGatherRaw<'_>) -> Result<(), DeviceFailure> {
    let (k, stride, total_cols, x_div, src_rows) = (
        size(io.ints.k)?,
        size(io.ints.row_stride)?,
        size(io.ints.total_cols)?,
        size(io.ints.x_div)?,
        size(io.ints.src_rows)?,
    );
    if x_div == 0 || !total_cols.is_multiple_of(x_div) || src_rows < total_cols / x_div {
        return Err(invalid_argument());
    }
    let x_need = src_rows
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|lead| lead.checked_add(k))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let ids_need = total_cols.checked_mul(4).ok_or_else(invalid_argument)?;
    let y_need = gemm_q_grouped_act_bytes(k, total_cols).map_err(|_| invalid_argument())?;
    let sized = io.x.bytes() >= x_need && io.ids_dst.bytes() >= ids_need && io.y.bytes() >= y_need;
    let aligned = io.x.offset().is_multiple_of(16)
        && io.ids_dst.offset().is_multiple_of(4)
        && io.y.offset().is_multiple_of(16);
    let y_span = Span::of(&io.y, y_need);
    let apart =
        y_span.apart(&Span::of(&io.x, x_need)) && y_span.apart(&Span::of(&io.ids_dst, ids_need));
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_mmid(io: &GemmQMmidRaw<'_>) -> Result<(), DeviceFailure> {
    let ints = io.ints;
    let ty = type_of(ints.ty)?;
    if io.y_scale.is_some() && ty != GemmQType::Nvfp4 {
        return Err(invalid_argument());
    }
    let (k, n, n_experts, total_cols) = (
        size(ints.k)?,
        size(ints.n)?,
        size(ints.n_experts)?,
        size(ints.total_cols)?,
    );
    let (ld, col_off) = (size(ints.ld)?, size(ints.col_off)?);
    let one_expert = ty.weight_bytes(n, k).ok_or_else(invalid_argument)?;
    if n_experts == 0 || ints.expert_stride < one_expert || !ints.expert_stride.is_multiple_of(16) {
        return Err(invalid_argument());
    }
    let w_need = (n_experts - 1)
        .checked_mul(ints.expert_stride)
        .and_then(|v| v.checked_add(one_expert))
        .ok_or_else(invalid_argument)?;
    let y_need = gemm_q_grouped_act_bytes(k, total_cols).map_err(|_| invalid_argument())?;
    let ids_need = total_cols.checked_mul(4).ok_or_else(invalid_argument)?;
    let bounds_need = n_experts
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let dst_need = total_cols
        .checked_sub(1)
        .and_then(|last| last.checked_mul(ld))
        .and_then(|lead| lead.checked_add(col_off))
        .and_then(|reach| reach.checked_add(n))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let ys_need = total_cols.checked_mul(4).ok_or_else(invalid_argument)?;

    let sized = io.w.bytes() >= w_need
        && io.y.bytes() >= y_need
        && io.ids_dst.bytes() >= ids_need
        && io.expert_bounds.bytes() >= bounds_need
        && io.dst.bytes() >= dst_need
        && io.y_scale.as_ref().is_none_or(|ys| ys.bytes() >= ys_need);
    let aligned = io.w.offset().is_multiple_of(16)
        && io.y.offset().is_multiple_of(16)
        && io.ids_dst.offset().is_multiple_of(4)
        && io.expert_bounds.offset().is_multiple_of(4)
        && io.dst.offset().is_multiple_of(4)
        && io
            .y_scale
            .as_ref()
            .is_none_or(|ys| ys.offset().is_multiple_of(4));

    let dst = Span::of(&io.dst, dst_need);
    let apart = dst.apart(&Span::of(&io.w, w_need))
        && dst.apart(&Span::of(&io.y, y_need))
        && dst.apart(&Span::of(&io.ids_dst, ids_need))
        && dst.apart(&Span::of(&io.expert_bounds, bounds_need))
        && io
            .y_scale
            .as_ref()
            .is_none_or(|ys| dst.apart(&Span::of(ys, ys_need)));
    if !(sized && aligned && apart) {
        return Err(invalid_argument());
    }
    Ok(())
}

/// Pure host query of the C grouped activation-buffer sizing oracle.
#[cfg(test)]
pub(in crate::kernels::cuda) fn gemm_q_grouped_act_bytes_c(k: c_int, total_cols: c_int) -> usize {
    // SAFETY: Pure host arithmetic in C with no pointer dereferences or side effects.
    unsafe { gemm_q_grouped_act_bytes_raw(k, total_cols) }
}

pub(in crate::kernels::cuda) fn gemm_q_build_ids_launch(
    stream: &RawStream,
    io: GemmQBuildIdsRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_build_ids(&io)?;
    let args = GemmQBuildIdsArgsRaw {
        ids: io.ids.address().cast_const(),
        ids_g: io.ids_g.address(),
        ids_src1: io.ids_src1.address(),
        ids_dst: io.ids_dst.address(),
        expert_bounds: io.expert_bounds.address(),
        status: io
            .status
            .as_ref()
            .map_or(std::ptr::null_mut(), RawRange::address),
        weights: io
            .weights
            .as_ref()
            .map_or(std::ptr::null(), |w| w.address().cast::<f32>().cast_const()),
        n_experts: io.ints.n_experts,
        m: io.ints.m,
        top_k: io.ints.top_k,
        pad_: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_build_ids` proved every range inside its live allocation, sized, 4-byte
    // aligned, and every written output disjoint from `ids`, optional `weights`, and each other.
    // `args` and `stream` remain live across the call.
    let status = unsafe { gemm_q_build_ids_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn gemm_q_zero_inactive_launch(
    stream: &RawStream,
    io: GemmQZeroInactiveRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_zero_inactive(&io)?;
    let args = GemmQZeroInactiveArgsRaw {
        ids_g: io.ids_g.address().cast_const(),
        dst: io.dst.address(),
        total_cols: io.ints.total_cols,
        rows: io.ints.rows,
        ld: io.ints.ld,
        pad_: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_zero_inactive` proved `ids_g` and `dst` inside live allocations, sized,
    // 4-byte aligned, and disjoint. `args` and `stream` remain live across the call.
    let status = unsafe { gemm_q_zero_inactive_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn gemm_q_quantize_gather_launch(
    stream: &RawStream,
    io: GemmQQuantizeGatherRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_quantize_gather(&io)?;
    let args = GemmQQuantizeGatherArgsRaw {
        x: io.x.address().cast_const(),
        ids_dst: io.ids_dst.address().cast_const(),
        y: io.y.address(),
        k: io.ints.k,
        row_stride: io.ints.row_stride,
        total_cols: io.ints.total_cols,
        x_div: io.ints.x_div,
        src_rows: io.ints.src_rows,
        pad_: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_quantize_gather` proved `x`, `ids_dst`, and `y` in bounds of live
    // allocations, aligned, and `y` disjoint from `x` and `ids_dst`. `args` and `stream` stay
    // live across the call.
    let status = unsafe { gemm_q_quantize_gather_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn gemm_q_mmid_launch(
    stream: &RawStream,
    io: GemmQMmidRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_mmid(&io)?;
    let (table, table_bytes) = table_for(type_of(io.ints.ty)?);
    let args = GemmQMmidArgsRaw {
        w: io.w.address().cast_const(),
        y: io.y.address().cast_const(),
        ids_dst: io.ids_dst.address().cast_const(),
        expert_bounds: io.expert_bounds.address().cast_const(),
        dst: io.dst.address(),
        y_scale: io.y_scale.as_ref().map_or(std::ptr::null(), |ys| {
            ys.address().cast::<f32>().cast_const()
        }),
        expert_stride: io.ints.expert_stride,
        table,
        table_bytes,
        ty: io.ints.ty,
        k: io.ints.k,
        n: io.ints.n,
        n_experts: io.ints.n_experts,
        total_cols: io.ints.total_cols,
        m: io.ints.m,
        ld: io.ints.ld,
        col_off: io.ints.col_off,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_mmid` proved every range inside its live allocation, sized, aligned, and
    // `dst` disjoint from every read range. The C entry repeats shape, alignment, and overlap
    // checks before enqueueing any kernel. `args` and `stream` stay live across the call.
    let status = unsafe { gemm_q_mmid_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

#[cfg(test)]
pub(in crate::kernels::cuda) fn gemm_q_codebook_mmid_tile(
    ty: GemmQType,
    rows: usize,
    n_experts: usize,
    total_cols: usize,
    m: usize,
) -> c_int {
    // SAFETY: pure read-only dispatch query against the active CUDA device (`device = -1`);
    // takes only integer arguments and never touches device memory or launches kernels.
    unsafe {
        gemm_q_codebook_mmid_tile_raw(
            ty.ggml(),
            rows as c_int,
            n_experts as c_int,
            total_cols as c_int,
            m as c_int,
            -1,
        )
    }
}
