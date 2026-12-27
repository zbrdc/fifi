//! Raw FFI to inference_cuda_attn_decode_gemma_launch of
//! native/resident/attn_decode_gemma.cu (declared in native/resident/
//! attn_decode_gemma.h). Child of native::resident.
//!
//! Safety invariants this module relies on:
//! - RawRange::new proved each range in bounds. This module re-proves the code, scale, q, out
//!   and kv_len sizes and alignment. It also proves that out, which the kernel writes, shares
//!   no byte with q, the code planes or the scale planes. The C entry repeats the checks on
//!   the addresses.
//! - Launch-only: a fault surfaces at the next synchronize. Allocations stay valid until then
//!   because inference_cuda_free synchronizes the device first.
//! - Every call runs under the process dispatch guard on the owning thread (decisions 0023
//!   and 0024). No raw pointer leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

unsafe extern "C" {
    #[link_name = "inference_cuda_attn_decode_gemma_launch"]
    fn attn_decode_gemma_launch_raw(
        args: *const AttnDecodeGemmaArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_gemma_launch_q8"]
    fn attn_decode_gemma_launch_q8_raw(
        args: *const AttnDecodeGemmaArgsRepr,
        out_q8: *mut c_void,
        rounded_q8: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_gemma_part_floats"]
    fn attn_decode_gemma_part_floats_raw(
        m: c_int,
        n_q_head: c_int,
        head_dim: c_int,
        max_splits: c_int,
    ) -> usize;
    #[link_name = "inference_cuda_attn_decode_gemma_split_plan_raw"]
    fn attn_decode_gemma_split_plan_raw(
        n_keys: c_int,
        max_splits: c_int,
        min_keys: c_int,
        chunk: *mut c_int,
        n_active: *mut c_int,
    ) -> c_int;
}

/// Floats of the split partial buffer: m * n_q_head * max_splits * (2 + head_dim).
pub(in crate::kernels::cuda) fn attn_decode_gemma_part_floats(
    m: usize,
    n_q_head: usize,
    head_dim: usize,
    max_splits: usize,
) -> Option<usize> {
    let m = c_int::try_from(m).ok()?;
    let n_q_head = c_int::try_from(n_q_head).ok()?;
    let head_dim = c_int::try_from(head_dim).ok()?;
    let max_splits = c_int::try_from(max_splits).ok()?;
    // SAFETY: passes four plain ints; the FFI is a pure arithmetic function.
    let floats = unsafe { attn_decode_gemma_part_floats_raw(m, n_q_head, head_dim, max_splits) };
    (floats > 0).then_some(floats)
}

/// Host mirror of the device split plan. It pins to the same (chunk, n_active) as the kernels.
/// Returns `None` for arguments that the FFI refuses.
pub(in crate::kernels::cuda) fn attn_decode_gemma_split_plan(
    n_keys: usize,
    max_splits: usize,
    min_keys: usize,
) -> Option<(usize, usize)> {
    let n_keys = c_int::try_from(n_keys).ok()?;
    let max_splits = c_int::try_from(max_splits).ok()?;
    let min_keys = c_int::try_from(min_keys).ok()?;
    let mut chunk = 0_i32;
    let mut n_active = 0_i32;
    // SAFETY: passes plain ints and pointers to two live ints.
    let rc = unsafe {
        attn_decode_gemma_split_plan_raw(n_keys, max_splits, min_keys, &mut chunk, &mut n_active)
    };
    (rc == 0).then_some((chunk.max(0) as usize, n_active.max(0) as usize))
}

/// Mirror of inference_cuda_attn_decode_gemma_args, field for field.
#[repr(C)]
struct AttnDecodeGemmaArgsRepr {
    out: *mut c_void,
    status: *mut c_void,
    q: *const c_void,
    k_codes: *const c_void,
    k_scales: *const c_void,
    v_codes: *const c_void,
    v_scales: *const c_void,
    kv_len: *const c_void,
    m: c_int,
    n_q_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    window: c_int,
    scale: f32,
    part: *mut c_void,
    split: c_int,
    max_splits: c_int,
    min_keys: c_int,
    ring: c_int,
}

const _: () = assert!(
    size_of::<AttnDecodeGemmaArgsRepr>() == 120
        && offset_of!(AttnDecodeGemmaArgsRepr, out) == 0
        && offset_of!(AttnDecodeGemmaArgsRepr, status) == 8
        && offset_of!(AttnDecodeGemmaArgsRepr, q) == 16
        && offset_of!(AttnDecodeGemmaArgsRepr, k_codes) == 24
        && offset_of!(AttnDecodeGemmaArgsRepr, k_scales) == 32
        && offset_of!(AttnDecodeGemmaArgsRepr, v_codes) == 40
        && offset_of!(AttnDecodeGemmaArgsRepr, v_scales) == 48
        && offset_of!(AttnDecodeGemmaArgsRepr, kv_len) == 56
        && offset_of!(AttnDecodeGemmaArgsRepr, m) == 64
        && offset_of!(AttnDecodeGemmaArgsRepr, n_q_head) == 68
        && offset_of!(AttnDecodeGemmaArgsRepr, n_kv_head) == 72
        && offset_of!(AttnDecodeGemmaArgsRepr, head_dim) == 76
        && offset_of!(AttnDecodeGemmaArgsRepr, cells) == 80
        && offset_of!(AttnDecodeGemmaArgsRepr, window) == 84
        && offset_of!(AttnDecodeGemmaArgsRepr, scale) == 88
        && offset_of!(AttnDecodeGemmaArgsRepr, part) == 96
        && offset_of!(AttnDecodeGemmaArgsRepr, split) == 104
        && offset_of!(AttnDecodeGemmaArgsRepr, max_splits) == 108
        && offset_of!(AttnDecodeGemmaArgsRepr, min_keys) == 112
        && offset_of!(AttnDecodeGemmaArgsRepr, ring) == 116
);

/// One attention launch over the KV8 planes.
pub(in crate::kernels::cuda) struct AttnDecodeGemmaRaw<'a> {
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) kv_len: RawRange<'a>,
    pub(in crate::kernels::cuda) m: usize,
    pub(in crate::kernels::cuda) n_q_head: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) window: usize,
    pub(in crate::kernels::cuda) scale: f32,
    pub(in crate::kernels::cuda) part: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) split: bool,
    pub(in crate::kernels::cuda) max_splits: usize,
    pub(in crate::kernels::cuda) min_keys: usize,
    pub(in crate::kernels::cuda) ring: usize,
}

fn plane_bytes(kv_heads: usize, cells: usize, head_dim: usize) -> Option<(usize, usize)> {
    let codes = kv_heads.checked_mul(cells)?.checked_mul(head_dim)?;
    let scales = kv_heads
        .checked_mul(cells)?
        .checked_mul(head_dim.checked_div(32)?)?
        .checked_mul(2)?;
    Some((codes, scales))
}

fn check_gemma_dims(call: &AttnDecodeGemmaRaw<'_>) -> Result<(), DeviceFailure> {
    let dims = (1..=64).contains(&call.m)
        && matches!(
            (call.n_q_head, call.n_kv_head),
            (16, 1) | (16, 8) | (8, 2) | (32, 16) | (32, 4)
        )
        && matches!(call.head_dim, 256 | 512)
        && (1..=i32::MAX as usize).contains(&call.cells)
        && call.window <= call.cells
        && crate::family::kv_ring::ring_admits(call.ring, call.window, call.m, call.cells)
        && call.scale.is_finite()
        && call.scale.abs() < 1e30;
    if !dims {
        return Err(invalid_argument());
    }
    Ok(())
}

fn check_gemma_ranges<'a>(
    call: &AttnDecodeGemmaRaw<'a>,
    q_bytes: usize,
    reads: &[(&RawRange<'a>, usize, usize)],
) -> Result<Span<'a>, DeviceFailure> {
    if call.out.bytes < q_bytes || !call.out.offset.is_multiple_of(4) {
        return Err(invalid_argument());
    }
    let output = Span::of(&call.out, q_bytes);
    for &(range, bytes, alignment) in reads {
        if range.bytes < bytes
            || !range.offset.is_multiple_of(alignment)
            || !output.apart(&Span::of(range, bytes))
        {
            return Err(invalid_argument());
        }
    }
    Ok(output)
}

fn check_gemma_status<'a>(
    call: &AttnDecodeGemmaRaw<'a>,
    output: &Span<'a>,
    reads: &[(&RawRange<'a>, usize, usize)],
) -> Result<(), DeviceFailure> {
    let Some(status) = &call.status else {
        return Ok(());
    };
    let status_span = Span::of(status, 4);
    if status.bytes < 4 || !status.offset.is_multiple_of(4) || !status_span.apart(output) {
        return Err(invalid_argument());
    }
    for &(range, bytes, _) in reads {
        if !status_span.apart(&Span::of(range, bytes)) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

fn check_gemma_split<'a>(
    call: &AttnDecodeGemmaRaw<'a>,
    output: &Span<'a>,
    reads: &[(&RawRange<'a>, usize, usize)],
) -> Result<(), DeviceFailure> {
    if !call.split {
        return Ok(());
    }
    let part = call.part.as_ref().ok_or_else(invalid_argument)?;
    let part_floats =
        attn_decode_gemma_part_floats(call.m, call.n_q_head, call.head_dim, call.max_splits)
            .ok_or_else(invalid_argument)?;
    let part_bytes = part_floats.checked_mul(4).ok_or_else(invalid_argument)?;
    let part_span = Span::of(part, part_bytes);
    if !(1..=128).contains(&call.max_splits)
        || call.min_keys < 8
        || part.bytes < part_bytes
        || !part.offset.is_multiple_of(16)
        || !output.apart(&part_span)
        || (call.status.as_ref()).is_some_and(|status| !part_span.apart(&Span::of(status, 4)))
    {
        return Err(invalid_argument());
    }
    for &(range, bytes, _) in reads {
        if !part_span.apart(&Span::of(range, bytes)) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

fn check_attn_decode_gemma(call: &AttnDecodeGemmaRaw<'_>) -> Result<(), DeviceFailure> {
    let (codes, scales) =
        plane_bytes(call.n_kv_head, call.cells, call.head_dim).ok_or_else(invalid_argument)?;
    let q_bytes = call
        .m
        .checked_mul(call.n_q_head)
        .and_then(|v| v.checked_mul(call.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let reads = [
        (&call.q, q_bytes, 4),
        (&call.k_codes, codes, 1),
        (&call.k_scales, scales, 2),
        (&call.v_codes, codes, 1),
        (&call.v_scales, scales, 2),
        (&call.kv_len, 4, 4),
    ];
    check_gemma_dims(call)?;
    let output = check_gemma_ranges(call, q_bytes, &reads)?;
    check_gemma_status(call, &output, &reads)?;
    check_gemma_split(call, &output, &reads)
}

pub(in crate::kernels::cuda) fn attn_decode_gemma_launch(
    stream: &RawStream,
    call: &AttnDecodeGemmaRaw<'_>,
) -> Result<(), DeviceFailure> {
    attn_decode_gemma_launch_inner(stream, call, None)
}

pub(in crate::kernels::cuda) fn attn_decode_gemma_launch_q8(
    stream: &RawStream,
    call: &AttnDecodeGemmaRaw<'_>,
    out_q8: &RawRange<'_>,
) -> Result<(), DeviceFailure> {
    attn_decode_gemma_launch_inner(stream, call, Some(out_q8))
}

fn check_out_q8(call: &AttnDecodeGemmaRaw<'_>, out_q8: &RawRange<'_>) -> Result<(), DeviceFailure> {
    let width = call
        .n_q_head
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    if !width.is_multiple_of(512) {
        return Err(invalid_argument());
    }
    let q8_bytes = call
        .m
        .checked_mul(width / 32)
        .and_then(|v| v.checked_mul(36))
        .ok_or_else(invalid_argument)?;
    let q_bytes = call
        .m
        .checked_mul(width)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let (codes, scales) =
        plane_bytes(call.n_kv_head, call.cells, call.head_dim).ok_or_else(invalid_argument)?;
    if out_q8.bytes < q8_bytes || !out_q8.offset.is_multiple_of(4) {
        return Err(invalid_argument());
    }
    let q8_span = Span::of(out_q8, q8_bytes);
    let checks = [
        (&call.out, q_bytes),
        (&call.q, q_bytes),
        (&call.k_codes, codes),
        (&call.k_scales, scales),
        (&call.v_codes, codes),
        (&call.v_scales, scales),
        (&call.kv_len, 4),
    ];
    if checks
        .iter()
        .any(|(range, bytes)| !q8_span.apart(&Span::of(range, *bytes)))
        || call
            .status
            .as_ref()
            .is_some_and(|s| !q8_span.apart(&Span::of(s, 4)))
    {
        return Err(invalid_argument());
    }
    if call.split {
        let part = call.part.as_ref().ok_or_else(invalid_argument)?;
        let part_bytes =
            attn_decode_gemma_part_floats(call.m, call.n_q_head, call.head_dim, call.max_splits)
                .and_then(|f| f.checked_mul(4))
                .ok_or_else(invalid_argument)?;
        if !q8_span.apart(&Span::of(part, part_bytes)) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

fn attn_decode_gemma_launch_inner(
    stream: &RawStream,
    call: &AttnDecodeGemmaRaw<'_>,
    out_q8: Option<&RawRange<'_>>,
) -> Result<(), DeviceFailure> {
    check_attn_decode_gemma(call)?;
    if let Some(q8) = out_q8 {
        check_out_q8(call, q8)?;
    }
    let args = AttnDecodeGemmaArgsRepr {
        out: call.out.address(),
        status: call
            .status
            .as_ref()
            .map(|s| s.address())
            .unwrap_or(std::ptr::null_mut()),
        q: call.q.address().cast_const(),
        k_codes: call.k_codes.address().cast_const(),
        k_scales: call.k_scales.address().cast_const(),
        v_codes: call.v_codes.address().cast_const(),
        v_scales: call.v_scales.address().cast_const(),
        kv_len: call.kv_len.address().cast_const(),
        m: c_int::try_from(call.m).map_err(|_| invalid_argument())?,
        n_q_head: c_int::try_from(call.n_q_head).map_err(|_| invalid_argument())?,
        n_kv_head: c_int::try_from(call.n_kv_head).map_err(|_| invalid_argument())?,
        head_dim: c_int::try_from(call.head_dim).map_err(|_| invalid_argument())?,
        cells: c_int::try_from(call.cells).map_err(|_| invalid_argument())?,
        window: c_int::try_from(call.window).map_err(|_| invalid_argument())?,
        scale: call.scale,
        part: call
            .part
            .as_ref()
            .map(|p| p.address())
            .unwrap_or(std::ptr::null_mut()),
        split: c_int::from(call.split),
        max_splits: c_int::try_from(call.max_splits).map_err(|_| invalid_argument())?,
        min_keys: c_int::try_from(call.min_keys).map_err(|_| invalid_argument())?,
        ring: c_int::try_from(call.ring).map_err(|_| invalid_argument())?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: check_attn_decode_gemma (and check_out_q8 when present) proved the ranges inside
    // their live allocations, large enough, aligned, and outputs disjoint from all reads and from
    // each other; the adapter repeats the checks on the addresses. The allocations stay valid
    // until the queued launch finishes because inference_cuda_free synchronizes the device first.
    let status = match out_q8 {
        Some(q8) => unsafe {
            attn_decode_gemma_launch_q8_raw(
                &args,
                q8.address(),
                c_int::from(super::rounded_q8_1()),
                stream.0.as_ptr(),
                &mut stage,
            )
        },
        None => unsafe { attn_decode_gemma_launch_raw(&args, stream.0.as_ptr(), &mut stage) },
    };
    checked(status, stage)
}
