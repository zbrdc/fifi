use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Mirror of `inference_cuda_attn_full_rows_args` in `attn_full_rows.h`, field for field.
#[repr(C)]
struct AttnFullRowsArgsRaw {
    q: *const c_void,
    gate: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    m: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    q_off: c_int,
    gate_off: c_int,
    gate_step: c_int,
    k_off: c_int,
    v_off: c_int,
    out_off: c_int,
    ld_q: c_int,
    ld_gate: c_int,
    ld_k: c_int,
    ld_v: c_int,
    ld_out: c_int,
    scale: f32,
}

const _: () = assert!(
    size_of::<AttnFullRowsArgsRaw>() == 104
        && offset_of!(AttnFullRowsArgsRaw, q) == 0
        && offset_of!(AttnFullRowsArgsRaw, gate) == 8
        && offset_of!(AttnFullRowsArgsRaw, k) == 16
        && offset_of!(AttnFullRowsArgsRaw, v) == 24
        && offset_of!(AttnFullRowsArgsRaw, out) == 32
        && offset_of!(AttnFullRowsArgsRaw, m) == 40
        && offset_of!(AttnFullRowsArgsRaw, n_head) == 44
        && offset_of!(AttnFullRowsArgsRaw, n_kv_head) == 48
        && offset_of!(AttnFullRowsArgsRaw, head_dim) == 52
        && offset_of!(AttnFullRowsArgsRaw, q_off) == 56
        && offset_of!(AttnFullRowsArgsRaw, gate_off) == 60
        && offset_of!(AttnFullRowsArgsRaw, gate_step) == 64
        && offset_of!(AttnFullRowsArgsRaw, k_off) == 68
        && offset_of!(AttnFullRowsArgsRaw, v_off) == 72
        && offset_of!(AttnFullRowsArgsRaw, out_off) == 76
        && offset_of!(AttnFullRowsArgsRaw, ld_q) == 80
        && offset_of!(AttnFullRowsArgsRaw, ld_gate) == 84
        && offset_of!(AttnFullRowsArgsRaw, ld_k) == 88
        && offset_of!(AttnFullRowsArgsRaw, ld_v) == 92
        && offset_of!(AttnFullRowsArgsRaw, ld_out) == 96
        && offset_of!(AttnFullRowsArgsRaw, scale) == 100
);

unsafe extern "C" {
    #[link_name = "inference_cuda_attn_full_rows_launch"]
    fn attn_full_rows_launch_raw(
        args: *const AttnFullRowsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// Every integer argument of the launch, already bounded and converted by the wrapper before
/// `launch_on`, so no conversion can fail inside the launch closure.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct AttnFullRowsInts {
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) n_head: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) q_off: c_int,
    pub(in crate::kernels::cuda) gate_off: c_int,
    pub(in crate::kernels::cuda) gate_step: c_int,
    pub(in crate::kernels::cuda) k_off: c_int,
    pub(in crate::kernels::cuda) v_off: c_int,
    pub(in crate::kernels::cuda) out_off: c_int,
    pub(in crate::kernels::cuda) ld_q: c_int,
    pub(in crate::kernels::cuda) ld_gate: c_int,
    pub(in crate::kernels::cuda) ld_k: c_int,
    pub(in crate::kernels::cuda) ld_v: c_int,
    pub(in crate::kernels::cuda) ld_out: c_int,
}

pub(in crate::kernels::cuda) struct AttnFullRowsRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    /// `None` passes a NULL gate: the kernel applies no output gate.
    pub(in crate::kernels::cuda) gate: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: AttnFullRowsInts,
    pub(in crate::kernels::cuda) scale: f32,
}

/// Bytes of the five row extents the kernel's rules name: `(m - 1) * ld + off + width` floats
/// each, the gates `gate_off + (n_head - 1) * gate_step + head_dim` wide.
#[derive(Debug, PartialEq, Eq)]
struct Extents {
    q: usize,
    gate: usize,
    k: usize,
    v: usize,
    out: usize,
}

fn extent(
    ints: &AttnFullRowsInts,
    ld: c_int,
    off: c_int,
    width: usize,
) -> Result<usize, DeviceFailure> {
    let size = |n: c_int| usize::try_from(n).map_err(|_| invalid_argument());
    let before = size(ints.m)?.checked_sub(1).ok_or_else(invalid_argument)?;
    let ld = size(ld)?;
    let off = size(off)?;
    before
        .checked_mul(ld)
        .and_then(|floats| floats.checked_add(off))
        .and_then(|floats| floats.checked_add(width))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)
}

fn extents(ints: &AttnFullRowsInts) -> Result<Extents, DeviceFailure> {
    let size = |n: c_int| usize::try_from(n).map_err(|_| invalid_argument());
    let head_dim = size(ints.head_dim)?;
    let width = |heads: c_int| {
        size(heads)?
            .checked_mul(head_dim)
            .ok_or_else(invalid_argument)
    };
    // The gates sit `gate_step` apart; the last one is `head_dim` wide.
    let gate_step = size(ints.gate_step)?;
    let gate_width = size(ints.n_head)?
        .checked_sub(1)
        .and_then(|heads| heads.checked_mul(gate_step))
        .and_then(|floats| floats.checked_add(head_dim))
        .ok_or_else(invalid_argument)?;
    Ok(Extents {
        q: extent(ints, ints.ld_q, ints.q_off, width(ints.n_head)?)?,
        gate: extent(ints, ints.ld_gate, ints.gate_off, gate_width)?,
        k: extent(ints, ints.ld_k, ints.k_off, width(ints.n_kv_head)?)?,
        v: extent(ints, ints.ld_v, ints.v_off, width(ints.n_kv_head)?)?,
        out: extent(ints, ints.ld_out, ints.out_off, width(ints.n_head)?)?,
    })
}

fn check_attn_full_rows(io: &AttnFullRowsRaw<'_>) -> Result<(), DeviceFailure> {
    let need = extents(&io.ints)?;
    // A NULL gate has no extent; its offset and leading dimension stay bounded by the shape.
    let out = Span::of(&io.out, need.out);
    let gate = io.gate.as_ref();
    let sized = io.q.bytes() >= need.q
        && io.k.bytes() >= need.k
        && io.v.bytes() >= need.v
        && io.out.bytes() >= need.out
        && gate.is_none_or(|g| g.bytes() >= need.gate);
    let aligned = io.q.offset().is_multiple_of(16)
        && io.k.offset().is_multiple_of(16)
        && io.v.offset().is_multiple_of(16)
        && io.out.offset().is_multiple_of(16)
        && gate.is_none_or(|g| g.offset().is_multiple_of(16));
    let apart = out.apart(&Span::of(&io.q, need.q))
        && out.apart(&Span::of(&io.k, need.k))
        && out.apart(&Span::of(&io.v, need.v))
        && gate.is_none_or(|g| out.apart(&Span::of(g, need.gate)));
    if !(sized && aligned && apart && io.scale.is_finite()) {
        return Err(invalid_argument());
    }
    Ok(())
}

/// Queues the full-mask attention kernel on `stream` over all `m` keys. The safe wrapper
/// `prefill::attn_full_rows` states the computation. A `Some` gate scales the output.
pub(in crate::kernels::cuda) fn attn_full_rows_launch(
    stream: &RawStream,
    io: AttnFullRowsRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_attn_full_rows(&io)?;
    let args = AttnFullRowsArgsRaw {
        q: io.q.address().cast_const(),
        gate: io
            .gate
            .as_ref()
            .map_or(std::ptr::null(), |g| g.address().cast_const()),
        k: io.k.address().cast_const(),
        v: io.v.address().cast_const(),
        out: io.out.address(),
        m: io.ints.m,
        n_head: io.ints.n_head,
        n_kv_head: io.ints.n_kv_head,
        head_dim: io.ints.head_dim,
        q_off: io.ints.q_off,
        gate_off: io.ints.gate_off,
        gate_step: io.ints.gate_step,
        k_off: io.ints.k_off,
        v_off: io.ints.v_off,
        out_off: io.ints.out_off,
        ld_q: io.ints.ld_q,
        ld_gate: io.ints.ld_gate,
        ld_k: io.ints.ld_k,
        ld_v: io.ints.ld_v,
        ld_out: io.ints.ld_out,
        scale: io.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_attn_full_rows` proved every range inside its live allocation, large
    // enough for the extent the kernel touches, 16-byte aligned, and the written `out` extent
    // disjoint from every input extent, so each pointer in `args` addresses bytes the kernel
    // may touch; the C entry repeats these checks on the addresses. The allocations stay valid
    // until the queued work finishes because `inference_cuda_free` synchronizes the device
    // first. `args` lives across the call and the entry reads it before returning. `stream` is
    // live for the call.
    let status = unsafe { attn_full_rows_launch_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
