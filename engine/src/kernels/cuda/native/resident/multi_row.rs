//! Raw FFI to the many-rows entries of the resident decode step, all declared in
//! `native/resident/multi_row.h`. `native/resident/multi_row.cu` holds the conv, delta,
//! and attention-prep entries. `kv8_append.cu` and `attn_decode_q8.cu` hold the append and decode
//! entries. One launch advances `n` rows, each the single token of a sequence of its own. The
//! recurrent state or the KV planes of a row come from a device table. Child of `native::resident`,
//! so it inherits the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this file relies on:
//! - The entries are called only through `CudaContext::launch_on`, on the owning thread and under
//!   the dispatch guard. They only enqueue and return the launch status.
//! - Every range is a `RawRange`, proved inside a live allocation. This module proves again the
//!   sizes, alignment, and disjointness (`super::Span`) of each named range on the extents the
//!   kernels touch. The C entries repeat the alignment and shape checks on the addresses.
//! - A table range holds the addresses or records the safe layer wrote from live, proved ranges of
//!   the same context (`resident::multi_row`). That layer owns the proof that those addresses stay
//!   inside live allocations, apart where a kernel writes, and sized for the geometry. This file
//!   checks only that the table range itself holds `n` entries at the alignment the kernel reads.
//! - A device allocation outlives the queued work because `inference_cuda_free` synchronizes the
//!   device before `cudaFree`.
//! - The C argument structs are live locals that an entry reads only during the call (the kernel
//!   arguments are copied at launch). Their `repr(C)` mirrors are private here and pinned by
//!   `const` asserts to the field order of `multi_row.h`. No raw pointer leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Most rows of one launch (`INFERENCE_CUDA_MULTI_ROW_MAX`).
pub(in crate::kernels::cuda) const MULTI_ROW_MAX: usize = 256;
/// Bytes of one entry of a state table (an address) and of a KV row table (`inference_cuda_kv_row`).
pub(in crate::kernels::cuda) const STATE_ENTRY_BYTES: usize = 8;
pub(in crate::kernels::cuda) const KV_ROW_BYTES: usize = 64;
/// Bytes of the `StepParams` block a row names (position at byte 4, `kv_len` at 8, status at 16).
pub(in crate::kernels::cuda) const STEP_BYTES: usize = 32;

/// Mirror of `inference_cuda_kv_row`. The safe layer writes this layout into a KV row table.
#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct KvRowRaw {
    pub(in crate::kernels::cuda) k_codes: u64,
    pub(in crate::kernels::cuda) k_scales: u64,
    pub(in crate::kernels::cuda) v_codes: u64,
    pub(in crate::kernels::cuda) v_scales: u64,
    pub(in crate::kernels::cuda) step: u64,
    pub(in crate::kernels::cuda) cells: u64,
    pub(in crate::kernels::cuda) reserved: [u64; 2],
}

const _: () = assert!(
    size_of::<KvRowRaw>() == KV_ROW_BYTES
        && offset_of!(KvRowRaw, step) == 32
        && offset_of!(KvRowRaw, cells) == 40
);

#[repr(C)]
struct ConvArgsRaw {
    proj: *const c_void,
    w: *const c_void,
    states: *const *mut c_void,
    out: *mut c_void,
    n: c_int,
    ld: c_int,
    channels: c_int,
}

#[repr(C)]
struct DeltaArgsRaw {
    conv: *const c_void,
    proj: *const c_void,
    a: *const c_void,
    dt_bias: *const c_void,
    norm_w: *const c_void,
    states: *const *mut c_void,
    out: *mut c_void,
    n: c_int,
    conv_ld: c_int,
    ld: c_int,
    z_off: c_int,
    beta_off: c_int,
    alpha_off: c_int,
    n_k_heads: c_int,
    n_v_heads: c_int,
    eps: f32,
}

#[repr(C)]
struct PrepArgsRaw {
    proj: *const c_void,
    q_norm: *const c_void,
    k_norm: *const c_void,
    k_rows: *mut c_void,
    v_rows: *mut c_void,
    q: *mut c_void,
    rows: *const c_void,
    inv_freq: *const c_void,
    n: c_int,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    n_rot: c_int,
    cells: c_int,
    ring: c_int,
    eps: f32,
    rope_base: f32,
}

#[repr(C)]
struct AppendArgsRaw {
    k: *const c_void,
    v: *const c_void,
    rows: *const c_void,
    n: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    code_scale: c_int,
    ring: c_int,
}

#[repr(C)]
struct GemmaArgsRaw {
    q: *const c_void,
    rows: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    n: c_int,
    n_q_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    window: c_int,
    split: c_int,
    max_splits: c_int,
    min_keys: c_int,
    ring: c_int,
    scale: f32,
}

#[repr(C)]
struct DecodeArgsRaw {
    q: *const c_void,
    proj: *const c_void,
    rows: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    n: c_int,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    max_splits: c_int,
    min_keys: c_int,
    window: c_int,
    ring: c_int,
    scale: f32,
}

#[repr(C)]
struct Append16ArgsRaw {
    k: *const c_void,
    v: *const c_void,
    rows: *const c_void,
    n: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    ring: c_int,
}

const _: () = assert!(
    size_of::<Append16ArgsRaw>() == 48
        && offset_of!(Append16ArgsRaw, n) == 24
        && offset_of!(Append16ArgsRaw, ring) == 40
        && size_of::<ConvArgsRaw>() == 48
        && offset_of!(ConvArgsRaw, n) == 32
        && size_of::<DeltaArgsRaw>() == 96
        && offset_of!(DeltaArgsRaw, n) == 56
        && offset_of!(DeltaArgsRaw, eps) == 88
        && size_of::<PrepArgsRaw>() == 104
        && offset_of!(PrepArgsRaw, n) == 64
        && offset_of!(PrepArgsRaw, cells) == 88
        && offset_of!(PrepArgsRaw, ring) == 92
        && offset_of!(PrepArgsRaw, eps) == 96
        && offset_of!(PrepArgsRaw, rope_base) == 100
        && size_of::<AppendArgsRaw>() == 48
        && offset_of!(AppendArgsRaw, n) == 24
        && size_of::<GemmaArgsRaw>() == 80
        && offset_of!(GemmaArgsRaw, n) == 32
        && offset_of!(GemmaArgsRaw, scale) == 72
        && offset_of!(AppendArgsRaw, ring) == 44
        && size_of::<DecodeArgsRaw>() == 88
        && offset_of!(DecodeArgsRaw, n) == 40
        && offset_of!(DecodeArgsRaw, scale) == 80
);

unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_conv_multi_launch"]
    fn conv_raw(args: *const ConvArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_gdn_conv_multi_ieee_launch"]
    fn conv_ieee_raw(args: *const ConvArgsRaw, stream: *mut c_void, out_stage: *mut c_int)
    -> c_int;
    #[link_name = "inference_cuda_gdn_delta_multi_launch"]
    fn delta_raw(args: *const DeltaArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_gdn_delta_multi_ieee_launch"]
    fn delta_ieee_raw(
        args: *const DeltaArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_prep_multi_launch"]
    fn prep_raw(args: *const PrepArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_kv8_append_multi_launch"]
    fn append_raw(args: *const AppendArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_kv8_append_multi_hadamard_launch"]
    fn append_hadamard_raw(
        args: *const AppendArgsRaw,
        sign_seed: u64,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_gemma_multi_launch"]
    fn gemma_raw(args: *const GemmaArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_attn_decode_gemma_multi_launch_q8"]
    fn gemma_q8_raw(
        args: *const GemmaArgsRaw,
        out_q8: *mut c_void,
        rounded_q8: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_q8_multi_launch"]
    fn decode_raw(args: *const DecodeArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_attn_decode_q8_multi_short_launch"]
    fn decode_short_raw(
        args: *const DecodeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg(test)]
    #[link_name = "inference_cuda_attn_decode_q8_row_split_limit"]
    fn row_split_limit_raw(pos: c_int, max_splits: c_int) -> c_int;
    #[link_name = "inference_cuda_attn_decode_q8_multi_hadamard_launch"]
    fn decode_hadamard_raw(
        args: *const DecodeArgsRaw,
        sign_seed: u64,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_multi_launch"]
    fn decode16_raw(
        args: *const DecodeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv16_append_multi_launch"]
    fn append16_raw(
        args: *const Append16ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

fn int(value: usize) -> Result<c_int, DeviceFailure> {
    c_int::try_from(value).map_err(|_| invalid_argument())
}

/// The table range of `n` entries of `entry` bytes, 8-aligned.
fn table_ok(table: &RawRange<'_>, n: usize, entry: usize) -> bool {
    (1..=MULTI_ROW_MAX).contains(&n) && n.checked_mul(entry).is_some_and(|need| table.fits(need, 8))
}

pub(in crate::kernels::cuda) struct ConvMultiRaw<'a> {
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) states: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) channels: usize,
}

pub(in crate::kernels::cuda) fn gdn_conv_multi_launch(
    stream: &RawStream,
    call: ConvMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    let float = size_of::<f32>();
    let proj_need = call
        .n
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(call.ld))
        .and_then(|floats| floats.checked_add(call.channels))
        .and_then(|floats| floats.checked_mul(float))
        .ok_or_else(invalid_argument)?;
    let out_need = call
        .n
        .checked_mul(call.channels)
        .and_then(|floats| floats.checked_mul(float))
        .ok_or_else(invalid_argument)?;
    let w_need = call
        .channels
        .checked_mul(4 * float)
        .ok_or_else(invalid_argument)?;
    let sized = table_ok(&call.states, call.n, STATE_ENTRY_BYTES)
        && call.proj.fits(proj_need, 4)
        && call.w.fits(w_need, 16)
        && call.out.fits(out_need, 4)
        && call.ld >= call.channels;
    let out = Span::of(&call.out, out_need);
    let apart = out.apart(&Span::of(&call.proj, proj_need))
        && out.apart(&Span::of(&call.w, w_need))
        && out.apart(&Span::of(&call.states, call.n * STATE_ENTRY_BYTES));
    if !(sized && apart) {
        return Err(invalid_argument());
    }
    let args = ConvArgsRaw {
        proj: call.proj.address().cast_const(),
        w: call.w.address().cast_const(),
        states: call.states.address().cast_const().cast(),
        out: call.out.address(),
        n: int(call.n)?,
        ld: int(call.ld)?,
        channels: int(call.channels)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the ranges are proved inside live allocations above, sized for the call and aligned
    // (`w` to 16, the table to 8, the rest to 4), and `out` shares no byte with another range; the
    // entry repeats the alignment and shape checks. The state addresses in the table were proved
    // by the safe layer. The allocations outlive the queued work (`inference_cuda_free`
    // synchronizes first). `args` is a live local the entry reads only during the call; `stream`
    // is a live handle and `stage` a live, writable c_int.
    let status = unsafe {
        if super::exact_transcendentals() {
            conv_ieee_raw(&args, stream.as_ptr(), &mut stage)
        } else {
            conv_raw(&args, stream.as_ptr(), &mut stage)
        }
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct DeltaMultiRaw<'a> {
    pub(in crate::kernels::cuda) conv: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    pub(in crate::kernels::cuda) a: RawRange<'a>,
    pub(in crate::kernels::cuda) dt_bias: RawRange<'a>,
    pub(in crate::kernels::cuda) norm_w: RawRange<'a>,
    pub(in crate::kernels::cuda) states: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) conv_ld: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) offsets: [usize; 3],
    pub(in crate::kernels::cuda) n_k_heads: usize,
    pub(in crate::kernels::cuda) n_v_heads: usize,
    pub(in crate::kernels::cuda) eps: f32,
}

pub(in crate::kernels::cuda) fn gdn_delta_multi_launch(
    stream: &RawStream,
    call: DeltaMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    const D: usize = 128;
    let f = size_of::<f32>();
    let rows = call.n.checked_sub(1).ok_or_else(invalid_argument)?;
    let conv_cols = (2 * call.n_k_heads + call.n_v_heads) * D;
    let z_end = call.offsets[0] + call.n_v_heads * D;
    let proj_cols = z_end
        .max(call.offsets[1] + call.n_v_heads)
        .max(call.offsets[2] + call.n_v_heads);
    let conv_need = (rows * call.conv_ld + conv_cols) * f;
    let proj_need = (rows * call.ld + proj_cols) * f;
    let head_bytes = call.n_v_heads * f;
    let out_need = call.n * call.n_v_heads * D * f;
    let sized = table_ok(&call.states, call.n, STATE_ENTRY_BYTES)
        && call.conv.fits(conv_need, 4)
        && call.proj.fits(proj_need, 4)
        && call.a.fits(head_bytes, 4)
        && call.dt_bias.fits(head_bytes, 4)
        && call.norm_w.fits(D * f, 4)
        && call.out.fits(out_need, 4)
        && call.conv_ld >= conv_cols
        && call.ld >= proj_cols;
    let out = Span::of(&call.out, out_need);
    let apart = [
        Span::of(&call.conv, conv_need),
        Span::of(&call.proj, proj_need),
        Span::of(&call.a, head_bytes),
        Span::of(&call.dt_bias, head_bytes),
        Span::of(&call.norm_w, D * f),
        Span::of(&call.states, call.n * STATE_ENTRY_BYTES),
    ]
    .iter()
    .all(|read| out.apart(read));
    if !(sized && apart) {
        return Err(invalid_argument());
    }
    let args = DeltaArgsRaw {
        conv: call.conv.address().cast_const(),
        proj: call.proj.address().cast_const(),
        a: call.a.address().cast_const(),
        dt_bias: call.dt_bias.address().cast_const(),
        norm_w: call.norm_w.address().cast_const(),
        states: call.states.address().cast_const().cast(),
        out: call.out.address(),
        n: int(call.n)?,
        conv_ld: int(call.conv_ld)?,
        ld: int(call.ld)?,
        z_off: int(call.offsets[0])?,
        beta_off: int(call.offsets[1])?,
        alpha_off: int(call.offsets[2])?,
        n_k_heads: int(call.n_k_heads)?,
        n_v_heads: int(call.n_v_heads)?,
        eps: call.eps,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_conv_multi_launch`: every range proved live, sized and aligned above, `out`
    // apart from every other range, the entry repeating the shape checks (including `eps`), the
    // state addresses proved by the safe layer, `args` and `stage` live for the call.
    let status = unsafe {
        if super::exact_transcendentals() {
            delta_ieee_raw(&args, stream.as_ptr(), &mut stage)
        } else {
            delta_raw(&args, stream.as_ptr(), &mut stage)
        }
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct PrepMultiRaw<'a> {
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    /// The per-head RMSNorm weights of the query and key heads, or `None` for a layer whose
    /// heads are not normalized.
    pub(in crate::kernels::cuda) norms: Option<(RawRange<'a>, RawRange<'a>)>,
    pub(in crate::kernels::cuda) k_rows: RawRange<'a>,
    pub(in crate::kernels::cuda) v_rows: RawRange<'a>,
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) inv_freq: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) heads: [usize; 2],
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) n_rot: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) ring: usize,
    pub(in crate::kernels::cuda) eps: f32,
    pub(in crate::kernels::cuda) rope_base: f32,
}

pub(in crate::kernels::cuda) fn attn_prep_multi_launch(
    stream: &RawStream,
    call: PrepMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    let d = call.head_dim;
    let f = size_of::<f32>();
    let [n_head, n_kv_head] = call.heads;
    let rot_ok = call.n_rot == 0 || ((2..=d).contains(&call.n_rot) && call.n_rot.is_power_of_two());
    let row_width = (n_head * 2 + n_kv_head * 2) * d;
    let rows = call.n.checked_sub(1).ok_or_else(invalid_argument)?;
    let proj_need = (rows * call.ld + row_width) * f;
    let q_need = call.n * n_head * d * f;
    let kv_need = call.n * n_kv_head * d * f;
    let inv_freq_need = (call.n_rot / 2) * f;
    let sized = (d == 128 || d == 256)
        && rot_ok
        && table_ok(&call.table, call.n, KV_ROW_BYTES)
        && call.proj.fits(proj_need, 4)
        && call
            .norms
            .as_ref()
            .is_none_or(|(q_norm, k_norm)| q_norm.fits(d * f, 4) && k_norm.fits(d * f, 4))
        && call.q.fits(q_need, 16)
        && call.k_rows.fits(kv_need, 16)
        && call.v_rows.fits(kv_need, 16)
        && call
            .inv_freq
            .as_ref()
            .is_none_or(|r| r.fits(inv_freq_need, 4))
        && call.ld >= row_width
        && call.ring <= call.cells;
    let writes = [
        Span::of(&call.q, q_need),
        Span::of(&call.k_rows, kv_need),
        Span::of(&call.v_rows, kv_need),
    ];
    let mut reads = vec![
        Span::of(&call.proj, proj_need),
        Span::of(&call.table, call.n * KV_ROW_BYTES),
    ];
    if let Some((q_norm, k_norm)) = &call.norms {
        reads.push(Span::of(q_norm, d * f));
        reads.push(Span::of(k_norm, d * f));
    }
    if let Some(inv_freq) = &call.inv_freq {
        reads.push(Span::of(inv_freq, inv_freq_need));
    }
    let apart = writes.iter().enumerate().all(|(i, w)| {
        reads.iter().all(|r| w.apart(r)) && writes[i + 1..].iter().all(|other| w.apart(other))
    });
    if !(sized && apart) {
        return Err(invalid_argument());
    }
    let norms = call.norms.as_ref();
    let args = PrepArgsRaw {
        proj: call.proj.address().cast_const(),
        q_norm: norms.map_or(std::ptr::null(), |(q, _)| q.address().cast_const()),
        k_norm: norms.map_or(std::ptr::null(), |(_, k)| k.address().cast_const()),
        k_rows: call.k_rows.address(),
        v_rows: call.v_rows.address(),
        q: call.q.address(),
        rows: call.table.address().cast_const(),
        inv_freq: call
            .inv_freq
            .as_ref()
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        n: int(call.n)?,
        ld: int(call.ld)?,
        n_head: int(n_head)?,
        n_kv_head: int(n_kv_head)?,
        head_dim: int(d)?,
        n_rot: int(call.n_rot)?,
        cells: int(call.cells)?,
        ring: int(call.ring)?,
        eps: call.eps,
        rope_base: call.rope_base,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_conv_multi_launch`: the ranges proved live, sized and aligned (`q`, `k_rows`
    // and `v_rows` to 16, the table to 8) with the three written ranges apart from each other and
    // from every read range; the entry repeats the shape and scalar checks; the table's step and
    // plane addresses were proved by the safe layer; `args` and `stage` are live for the call.
    let status = unsafe { prep_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct AppendMultiRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) code_scale: u32,
    pub(in crate::kernels::cuda) ring: usize,
}

pub(in crate::kernels::cuda) fn kv8_append_multi_launch(
    stream: &RawStream,
    call: AppendMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    kv8_append_multi_inner(stream, call, None)
}

/// The Hadamard form of the entry above. Each row's K and V are rotated in registers before the
/// quantization. The result is the bytes of `kv8_append_hadamard_launch` on that row alone.
pub(in crate::kernels::cuda) fn kv8_append_multi_hadamard_launch(
    stream: &RawStream,
    call: AppendMultiRaw<'_>,
    sign_seed: u64,
) -> Result<(), DeviceFailure> {
    kv8_append_multi_inner(stream, call, Some(sign_seed))
}

fn kv8_append_multi_inner(
    stream: &RawStream,
    call: AppendMultiRaw<'_>,
    sign_seed: Option<u64>,
) -> Result<(), DeviceFailure> {
    let need = call.n * call.n_kv_head * call.head_dim * size_of::<f32>();
    let sized =
        table_ok(&call.table, call.n, KV_ROW_BYTES) && call.k.fits(need, 4) && call.v.fits(need, 4);
    if !sized {
        return Err(invalid_argument());
    }
    let args = AppendArgsRaw {
        k: call.k.address().cast_const(),
        v: call.v.address().cast_const(),
        rows: call.table.address().cast_const(),
        n: int(call.n)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        cells: int(call.cells)?,
        code_scale: c_int::try_from(call.code_scale).map_err(|_| invalid_argument())?,
        ring: int(call.ring)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the `k` and `v` rows and the table are proved live, sized and aligned above (rows to
    // 4, the table to 8); the entry repeats the shape checks; the planes and step blocks the table
    // names were proved, and proved apart, by the safe layer, which is the only writer of the
    // table. `args` and `stage` are live for the call.
    let status = unsafe {
        match sign_seed {
            Some(seed) => append_hadamard_raw(&args, seed, stream.as_ptr(), &mut stage),
            None => append_raw(&args, stream.as_ptr(), &mut stage),
        }
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Append16MultiRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) ring: usize,
}

pub(in crate::kernels::cuda) fn kv16_append_multi_launch(
    stream: &RawStream,
    call: Append16MultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    let need = call.n * call.n_kv_head * call.head_dim * size_of::<f32>();
    let sized =
        table_ok(&call.table, call.n, KV_ROW_BYTES) && call.k.fits(need, 4) && call.v.fits(need, 4);
    if !sized {
        return Err(invalid_argument());
    }
    let args = Append16ArgsRaw {
        k: call.k.address().cast_const(),
        v: call.v.address().cast_const(),
        rows: call.table.address().cast_const(),
        n: int(call.n)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        cells: int(call.cells)?,
        ring: int(call.ring)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the `k` and `v` rows and the table are proved live, sized and aligned above (rows to
    // 4, the table to 8); the entry repeats the shape checks; the planes and step blocks the table
    // names were proved, and proved apart, by the safe layer, which is the only writer of the
    // table. `args` and `stage` are live for the call.
    let status = unsafe { append16_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct DecodeMultiRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) part: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) heads: [usize; 2],
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) split: [usize; 2],
    pub(in crate::kernels::cuda) span: [usize; 2],
    pub(in crate::kernels::cuda) scale: f32,
}

/// The entry of one cache form: the KV8 planes (`inference_cuda_attn_decode_q8_multi_launch`)
/// or the fp16 planes (`inference_cuda_attn_decode_multi_launch`). Both take the same arguments.
type DecodeEntry = unsafe extern "C" fn(*const DecodeArgsRaw, *mut c_void, *mut c_int) -> c_int;

pub(in crate::kernels::cuda) fn attn_decode_q8_multi_launch(
    stream: &RawStream,
    call: DecodeMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    decode_multi_launch(stream, call, Some(decode_raw), None)
}

/// The Hadamard form of the entry above. Each row's query is rotated and pre-scaled in registers.
/// The combine applies the inverse and the gate. The f32 result is the bytes of
/// `attn_decode_q8_hadamard_launch` on that row alone. This entry writes no q8 row: the step
/// quantizes `out` with `quantize_q8_1_rows`, which the chain test pins to the in-kernel store.
pub(in crate::kernels::cuda) fn attn_decode_q8_multi_hadamard_launch(
    stream: &RawStream,
    call: DecodeMultiRaw<'_>,
    sign_seed: u64,
) -> Result<(), DeviceFailure> {
    decode_multi_launch(stream, call, None, Some(sign_seed))
}

/// The plain entry with the single-row decode's short rule on. A row below 256 keys runs the
/// short kernel. Every row takes the split plan of its own position bucket. With the rule on,
/// each row's f32 output is the bytes of `inference_cuda_attn_decode_q8_with_q8_launch` on that
/// row alone. The q8 row comes from `quantize_q8_1_rows`. A launch with a window or a ring keeps
/// every row on the split kernels: the short kernel is for plain linear slots.
pub(in crate::kernels::cuda) fn attn_decode_q8_multi_short_launch(
    stream: &RawStream,
    call: DecodeMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    decode_multi_launch(stream, call, Some(decode_short_raw), None)
}

/// HOST twin of the per-row split limit under the short rule. It ships in every build, so the
/// pin test that ties the device rule to `LoopStep::decode_row_splits` runs in each test build.
#[cfg(test)]
pub(in crate::kernels::cuda) fn attn_decode_q8_row_split_limit(pos: i32, max_splits: i32) -> i32 {
    // Safety: pure arithmetic inside.
    unsafe { row_split_limit_raw(pos, max_splits) }
}

pub(in crate::kernels::cuda) fn attn_decode_multi_launch(
    stream: &RawStream,
    call: DecodeMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    decode_multi_launch(stream, call, Some(decode16_raw), None)
}

fn decode_multi_launch(
    stream: &RawStream,
    call: DecodeMultiRaw<'_>,
    entry: Option<DecodeEntry>,
    sign_seed: Option<u64>,
) -> Result<(), DeviceFailure> {
    let f = size_of::<f32>();
    let [n_head, n_kv_head] = call.heads;
    let q_need = call.n * n_head * call.head_dim * f;
    let out_need = q_need;
    let part_need = call
        .n
        .checked_mul(n_head)
        .and_then(|v| v.checked_mul(call.split[0]))
        .and_then(|v| v.checked_mul((2 + call.head_dim) * f))
        .ok_or_else(invalid_argument)?;
    let proj_need = call
        .n
        .checked_sub(1)
        .map(|rows| (rows * call.ld + n_head * 2 * call.head_dim) * f)
        .ok_or_else(invalid_argument)?;
    let sized = table_ok(&call.table, call.n, KV_ROW_BYTES)
        && call.q.fits(q_need, 16)
        && call.part.fits(part_need, 16)
        && call.out.fits(out_need, 4)
        && call
            .proj
            .as_ref()
            .is_none_or(|proj| proj.fits(proj_need, 4));
    let out = Span::of(&call.out, out_need);
    let part = Span::of(&call.part, part_need);
    let mut reads = vec![
        Span::of(&call.q, q_need),
        Span::of(&call.table, call.n * KV_ROW_BYTES),
    ];
    if let Some(proj) = &call.proj {
        reads.push(Span::of(proj, proj_need));
    }
    let apart = out.apart(&part) && reads.iter().all(|read| out.apart(read) && part.apart(read));
    if !(sized && apart) {
        return Err(invalid_argument());
    }
    let args = DecodeArgsRaw {
        q: call.q.address().cast_const(),
        proj: call
            .proj
            .as_ref()
            .map_or(std::ptr::null(), |proj| proj.address().cast_const()),
        rows: call.table.address().cast_const(),
        part: call.part.address(),
        out: call.out.address(),
        n: int(call.n)?,
        ld: if call.proj.is_some() {
            int(call.ld)?
        } else {
            0
        },
        n_head: int(n_head)?,
        n_kv_head: int(n_kv_head)?,
        head_dim: int(call.head_dim)?,
        cells: int(call.cells)?,
        max_splits: int(call.split[0])?,
        min_keys: int(call.split[1])?,
        window: int(call.span[0])?,
        ring: int(call.span[1])?,
        scale: call.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the ranges are proved live, sized and aligned above (`q` and `part` to 16, the table
    // to 8, the rest to 4) with `out` and `part` apart from each other and from every read range;
    // the entry repeats the shape checks of the single-row entry; the plane and step addresses in
    // the table were proved by the safe layer; `args` and `stage` are live for the call. A seed is
    // the Hadamard entry of the KV8 planes and comes with no plain entry; the fp16 caller passes
    // the plain entry and no seed.
    let status = unsafe {
        match (sign_seed, entry) {
            (Some(seed), _) => decode_hadamard_raw(&args, seed, stream.as_ptr(), &mut stage),
            (None, Some(entry)) => entry(&args, stream.as_ptr(), &mut stage),
            (None, None) => return Err(invalid_argument()),
        }
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct GemmaMultiRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) part: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) heads: [usize; 2],
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) cells: usize,
    pub(in crate::kernels::cuda) window: usize,
    pub(in crate::kernels::cuda) ring: usize,
    pub(in crate::kernels::cuda) split: [usize; 2],
    pub(in crate::kernels::cuda) scale: f32,
}

pub(in crate::kernels::cuda) fn attn_decode_gemma_multi_launch(
    stream: &RawStream,
    call: GemmaMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    attn_decode_gemma_multi_launch_inner(stream, call, None)
}

pub(in crate::kernels::cuda) fn attn_decode_gemma_multi_launch_q8(
    stream: &RawStream,
    call: GemmaMultiRaw<'_>,
    out_q8: RawRange<'_>,
) -> Result<(), DeviceFailure> {
    attn_decode_gemma_multi_launch_inner(stream, call, Some(out_q8))
}

fn attn_decode_gemma_multi_launch_inner(
    stream: &RawStream,
    call: GemmaMultiRaw<'_>,
    out_q8: Option<RawRange<'_>>,
) -> Result<(), DeviceFailure> {
    let f = size_of::<f32>();
    let [n_q_head, _] = call.heads;
    let width = n_q_head
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    let q_need = call.n * width * f;
    let part_need = match &call.part {
        Some(_) => call
            .n
            .checked_mul(n_q_head)
            .and_then(|v| v.checked_mul(call.split[0]))
            .and_then(|v| v.checked_mul((2 + call.head_dim) * f))
            .ok_or_else(invalid_argument)?,
        None => 0,
    };
    let sized = table_ok(&call.table, call.n, KV_ROW_BYTES)
        && call.q.fits(q_need, 4)
        && call.out.fits(q_need, 4)
        && call.part.as_ref().is_none_or(|p| p.fits(part_need, 16));
    let out = Span::of(&call.out, q_need);
    let mut reads = vec![
        Span::of(&call.q, q_need),
        Span::of(&call.table, call.n * KV_ROW_BYTES),
    ];
    let mut apart = true;
    if let Some(part) = &call.part {
        let span = Span::of(part, part_need);
        apart = out.apart(&span);
        reads.push(span);
    }
    apart = apart && reads.iter().all(|read| out.apart(read));
    if let Some(q8) = &out_q8 {
        if !width.is_multiple_of(512) {
            return Err(invalid_argument());
        }
        let q8_need = call
            .n
            .checked_mul(width / 32)
            .and_then(|v| v.checked_mul(36))
            .ok_or_else(invalid_argument)?;
        let q8_span = Span::of(q8, q8_need);
        apart = apart
            && q8.fits(q8_need, 4)
            && q8_span.apart(&out)
            && reads.iter().all(|read| q8_span.apart(read));
    }
    if !(sized && apart) {
        return Err(invalid_argument());
    }
    let args = GemmaArgsRaw {
        q: call.q.address().cast_const(),
        rows: call.table.address().cast_const(),
        part: call
            .part
            .as_ref()
            .map_or(std::ptr::null_mut(), |p| p.address()),
        out: call.out.address(),
        n: int(call.n)?,
        n_q_head: int(n_q_head)?,
        n_kv_head: int(call.heads[1])?,
        head_dim: int(call.head_dim)?,
        cells: int(call.cells)?,
        window: int(call.window)?,
        split: int(usize::from(call.part.is_some()))?,
        max_splits: int(call.split[0])?,
        min_keys: int(call.split[1])?,
        ring: int(call.ring)?,
        scale: call.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: the ranges are proved live, sized and aligned above (`part` to 16, the table to 8,
    // the rest to 4) with `out` (and `out_q8` when present) apart from every other range. The
    // entry checks the shape, the alignment and the split rules (a `part` pointer, `max_splits` 1
    // to 128, `min_keys` at least 8) of the single-row entry on the arguments, but not extents: the
    // extents of every row's planes and step block were proved, and proved apart from the outputs,
    // by the safe layer, which is the only writer of the table. `args` and `stage` are live for
    // the call.
    let status = match &out_q8 {
        Some(q8) => unsafe {
            gemma_q8_raw(
                &args,
                q8.address(),
                c_int::from(super::rounded_q8_1()),
                stream.as_ptr(),
                &mut stage,
            )
        },
        None => unsafe { gemma_raw(&args, stream.as_ptr(), &mut stage) },
    };
    checked(status, stage)
}
