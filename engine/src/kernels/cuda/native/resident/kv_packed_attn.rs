//! Raw FFI to the shared compile-time-specialized packed KV append and peak decode attention
//! kernels (`native/resident/kv_packed_attn.cu`, declared in `native/resident/kv_packed_attn.h`).
#![allow(
    dead_code,
    reason = "Phase C P1/P2 packed KV kernels exercised by device parity and benchmark gates before serving promotion"
)]

use std::ffi::{c_float, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, checked};

pub(in crate::kernels::cuda) const PACKED_HADAMARD_SKIP_SEED: u64 = u64::MAX;

pub(in crate::kernels::cuda) const KV_PACKED_INT4_SYM_G32: c_int = 0;
pub(in crate::kernels::cuda) const KV_PACKED_INT4_SYM_G64: c_int = 1;
pub(in crate::kernels::cuda) const KV_PACKED_INT4_ASYM_G32: c_int = 2;
pub(in crate::kernels::cuda) const KV_PACKED_INT6_SYM_G32: c_int = 3;
pub(in crate::kernels::cuda) const KV_PACKED_INT5_SYM_G32: c_int = 4;
pub(in crate::kernels::cuda) const KV_PACKED_INT8_SYM_G32: c_int = 5;

#[repr(C)]
struct KvPackedPackArgsRaw {
    k: *const c_void,
    v: *const c_void,
    k_lo: *mut c_void,
    k_hi: *mut c_void,
    k_scales: *mut c_void,
    v_lo: *mut c_void,
    v_hi: *mut c_void,
    v_scales: *mut c_void,
    k_sink: *mut c_void,
    v_sink: *mut c_void,
    pos_ptr: *const c_void,
    status_ptr: *mut c_void,
    sign_seed: u64,
    k_mode: c_int,
    v_mode: c_int,
    pos0: c_int,
    rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    sink_tokens: c_int,
}

#[repr(C)]
struct AttnPackedDecodeArgsRaw {
    q: *const c_void,
    k_lo: *const c_void,
    k_hi: *const c_void,
    k_scales: *const c_void,
    v_lo: *const c_void,
    v_hi: *const c_void,
    v_scales: *const c_void,
    k_sink: *const c_void,
    v_sink: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    kv_len_ptr: *const c_void,
    proj: *const c_void,
    sign_seed: u64,
    scale: c_float,
    k_mode: c_int,
    v_mode: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    kv_len: c_int,
    splits: c_int,
    sink_tokens: c_int,
    apply_inverse_out: c_int,
    m: c_int,
    ld: c_int,
    p0: c_int,
}

const _: () = assert!(
    size_of::<KvPackedPackArgsRaw>() == 136
        && align_of::<KvPackedPackArgsRaw>() == 8
        && offset_of!(KvPackedPackArgsRaw, sign_seed) == 96
        && offset_of!(KvPackedPackArgsRaw, sink_tokens) == 132
);
const _: () = assert!(
    size_of::<AttnPackedDecodeArgsRaw>() == 168
        && align_of::<AttnPackedDecodeArgsRaw>() == 8
        && offset_of!(AttnPackedDecodeArgsRaw, sign_seed) == 104
        && offset_of!(AttnPackedDecodeArgsRaw, p0) == 164
);

unsafe extern "C" {
    #[link_name = "inference_cuda_kv_packed_pack_launch"]
    fn kv_packed_pack_launch_raw(
        args: *const KvPackedPackArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_packed_decode_launch"]
    fn attn_packed_decode_launch_raw(
        args: *const AttnPackedDecodeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_packed_prefill_launch"]
    fn attn_packed_prefill_launch_raw(
        args: *const AttnPackedDecodeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct KvPackedPackRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) k_lo: RawRange<'a>,
    pub(in crate::kernels::cuda) k_hi: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_lo: RawRange<'a>,
    pub(in crate::kernels::cuda) v_hi: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) k_sink: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) v_sink: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) pos_ptr: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) status_ptr: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) k_mode: c_int,
    pub(in crate::kernels::cuda) v_mode: c_int,
    pub(in crate::kernels::cuda) pos0: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) sink_tokens: c_int,
}

pub(in crate::kernels::cuda) fn kv_packed_pack_launch(
    stream: &RawStream,
    raw: KvPackedPackRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = KvPackedPackArgsRaw {
        k: raw.k.address().cast_const(),
        v: raw.v.address().cast_const(),
        k_lo: raw.k_lo.address(),
        k_hi: raw.k_hi.map_or(std::ptr::null_mut(), |r| r.address()),
        k_scales: raw.k_scales.address(),
        v_lo: raw.v_lo.address(),
        v_hi: raw.v_hi.map_or(std::ptr::null_mut(), |r| r.address()),
        v_scales: raw.v_scales.address(),
        k_sink: raw.k_sink.map_or(std::ptr::null_mut(), |r| r.address()),
        v_sink: raw.v_sink.map_or(std::ptr::null_mut(), |r| r.address()),
        pos_ptr: raw
            .pos_ptr
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        status_ptr: raw.status_ptr.map_or(std::ptr::null_mut(), |r| r.address()),
        sign_seed: raw.sign_seed,
        k_mode: raw.k_mode,
        v_mode: raw.v_mode,
        pos0: raw.pos0,
        rows: raw.rows,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        sink_tokens: raw.sink_tokens,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller (`resident::kv_packed_attn`) validated extents, alignments, and disjointness;
    // C entry re-checks bounds before launching on borrowed `stream`.
    let status =
        unsafe { kv_packed_pack_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct AttnPackedDecodeRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_lo: RawRange<'a>,
    pub(in crate::kernels::cuda) k_hi: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_lo: RawRange<'a>,
    pub(in crate::kernels::cuda) v_hi: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) k_sink: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) v_sink: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) part: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) kv_len_ptr: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) scale: c_float,
    pub(in crate::kernels::cuda) k_mode: c_int,
    pub(in crate::kernels::cuda) v_mode: c_int,
    pub(in crate::kernels::cuda) n_head: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) kv_len: c_int,
    pub(in crate::kernels::cuda) splits: c_int,
    pub(in crate::kernels::cuda) sink_tokens: c_int,
    pub(in crate::kernels::cuda) apply_inverse_out: bool,
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
    pub(in crate::kernels::cuda) p0: c_int,
}

fn build_decode_args(raw: &AttnPackedDecodeRaw<'_>) -> AttnPackedDecodeArgsRaw {
    AttnPackedDecodeArgsRaw {
        q: raw.q.address().cast_const(),
        k_lo: raw.k_lo.address().cast_const(),
        k_hi: raw
            .k_hi
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        k_scales: raw.k_scales.address().cast_const(),
        v_lo: raw.v_lo.address().cast_const(),
        v_hi: raw
            .v_hi
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        v_scales: raw.v_scales.address().cast_const(),
        k_sink: raw
            .k_sink
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        v_sink: raw
            .v_sink
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        part: raw.part.map_or(std::ptr::null_mut(), |r| r.address()),
        out: raw.out.address(),
        kv_len_ptr: raw
            .kv_len_ptr
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        proj: raw
            .proj
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        sign_seed: raw.sign_seed,
        scale: raw.scale,
        k_mode: raw.k_mode,
        v_mode: raw.v_mode,
        n_head: raw.n_head,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        kv_len: raw.kv_len,
        splits: raw.splits,
        sink_tokens: raw.sink_tokens,
        apply_inverse_out: c_int::from(raw.apply_inverse_out),
        m: raw.m,
        ld: raw.ld,
        p0: raw.p0,
    }
}

pub(in crate::kernels::cuda) fn attn_packed_decode_launch(
    stream: &RawStream,
    raw: AttnPackedDecodeRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = build_decode_args(&raw);
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status =
        unsafe { attn_packed_decode_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn attn_packed_prefill_launch(
    stream: &RawStream,
    raw: AttnPackedDecodeRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = build_decode_args(&raw);
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status =
        unsafe { attn_packed_prefill_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
