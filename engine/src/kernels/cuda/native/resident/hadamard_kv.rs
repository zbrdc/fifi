//! Raw FFI to the opt-in Hadamard KV transform and packed Int4G32 KV kernels
//! (`native/resident/hadamard_kv.cu`, declared in `native/resident/hadamard_kv.h`).
#![allow(
    dead_code,
    reason = "staged packed-Int4 KV kernels exercised by qualification device tests before serving integration"
)]

use std::ffi::{c_float, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, checked};

/// Sentinel `sign_seed` skipping FWHT inside `kv4_pack_launch` when inputs are already rotated.
pub(in crate::kernels::cuda) const HADAMARD_SKIP_SEED: u64 = u64::MAX;

#[repr(C)]
struct HadamardRowsArgsRaw {
    x: *mut c_void,
    proj: *const c_void,
    sign_seed: u64,
    rows: c_int,
    n_head: c_int,
    head_dim: c_int,
    ld: c_int,
    inverse: c_int,
    reserved: c_int,
}

#[repr(C)]
struct KvInt4CarrierArgsRaw {
    k: *const c_void,
    v: *const c_void,
    k_codes: *mut c_void,
    k_scales: *mut c_void,
    v_codes: *mut c_void,
    v_scales: *mut c_void,
    pos_dev: *const c_void,
    status: *mut c_void,
    pos0: c_int,
    rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    sink_tokens: c_int,
}

#[repr(C)]
struct KvAsym4Fp16ArgsRaw {
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    pos_dev: *const c_void,
    status: *mut c_void,
    sign_seed: u64,
    pos0: c_int,
    rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    reserved: c_int,
}

#[repr(C)]
struct Kv4PackArgsRaw {
    k: *const c_void,
    v: *const c_void,
    k_packed: *mut c_void,
    k_scales: *mut c_void,
    v_packed: *mut c_void,
    v_scales: *mut c_void,
    sign_seed: u64,
    pos0: c_int,
    rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    reserved: c_int,
}

#[repr(C)]
struct AttnDecodeQ4ArgsRaw {
    q: *const c_void,
    k_packed: *const c_void,
    k_scales: *const c_void,
    v_packed: *const c_void,
    v_scales: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    scale: c_float,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    cells: c_int,
    kv_len: c_int,
    splits: c_int,
    reserved: c_int,
}

const _: () = assert!(
    size_of::<HadamardRowsArgsRaw>() == 48
        && align_of::<HadamardRowsArgsRaw>() == 8
        && offset_of!(HadamardRowsArgsRaw, sign_seed) == 16
        && offset_of!(HadamardRowsArgsRaw, inverse) == 40
);
const _: () = assert!(
    size_of::<KvInt4CarrierArgsRaw>() == 88
        && align_of::<KvInt4CarrierArgsRaw>() == 8
        && offset_of!(KvInt4CarrierArgsRaw, pos_dev) == 48
        && offset_of!(KvInt4CarrierArgsRaw, sink_tokens) == 84
);
const _: () = assert!(
    size_of::<KvAsym4Fp16ArgsRaw>() == 64
        && align_of::<KvAsym4Fp16ArgsRaw>() == 8
        && offset_of!(KvAsym4Fp16ArgsRaw, sign_seed) == 32
        && offset_of!(KvAsym4Fp16ArgsRaw, cells) == 56
);
const _: () = assert!(
    size_of::<Kv4PackArgsRaw>() == 80
        && align_of::<Kv4PackArgsRaw>() == 8
        && offset_of!(Kv4PackArgsRaw, sign_seed) == 48
        && offset_of!(Kv4PackArgsRaw, cells) == 72
);
const _: () = assert!(
    size_of::<AttnDecodeQ4ArgsRaw>() == 88
        && align_of::<AttnDecodeQ4ArgsRaw>() == 8
        && offset_of!(AttnDecodeQ4ArgsRaw, out) == 48
        && offset_of!(AttnDecodeQ4ArgsRaw, splits) == 80
);

unsafe extern "C" {
    #[link_name = "inference_cuda_hadamard_rows_launch"]
    fn hadamard_rows_launch_raw(
        args: *const HadamardRowsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv_int4_carrier_launch"]
    fn kv_int4_carrier_launch_raw(
        args: *const KvInt4CarrierArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv_asym4_fp16_launch"]
    fn kv_asym4_fp16_launch_raw(
        args: *const KvAsym4Fp16ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv4_pack_launch"]
    fn kv4_pack_launch_raw(
        args: *const Kv4PackArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_attn_decode_q4_launch"]
    fn attn_decode_q4_launch_raw(
        args: *const AttnDecodeQ4ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct HadamardRowsRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
    pub(in crate::kernels::cuda) inverse: bool,
}

pub(in crate::kernels::cuda) fn hadamard_rows_launch(
    stream: &RawStream,
    raw: HadamardRowsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = HadamardRowsArgsRaw {
        x: raw.x.address(),
        proj: raw
            .proj
            .map_or(std::ptr::null(), |p| p.address().cast_const()),
        sign_seed: raw.sign_seed,
        rows: raw.rows,
        n_head: raw.n_head,
        head_dim: raw.head_dim,
        ld: raw.ld,
        inverse: c_int::from(raw.inverse),
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller (`resident::hadamard_kv`) validated bounds, alignments, and disjointness;
    // C entry repeats alignment and dimension checks before launching on borrowed `stream`.
    let status =
        unsafe { hadamard_rows_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct KvInt4CarrierRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) pos_dev: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) pos0: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) sink_tokens: c_int,
}

pub(in crate::kernels::cuda) fn kv_int4_carrier_launch(
    stream: &RawStream,
    raw: KvInt4CarrierRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = KvInt4CarrierArgsRaw {
        k: raw.k.address().cast_const(),
        v: raw.v.address().cast_const(),
        k_codes: raw.k_codes.address(),
        k_scales: raw.k_scales.address(),
        v_codes: raw.v_codes.address(),
        v_scales: raw.v_scales.address(),
        pos_dev: raw
            .pos_dev
            .map_or(std::ptr::null(), |p| p.address().cast_const()),
        status: raw.status.map_or(std::ptr::null_mut(), |s| s.address()),
        pos0: raw.pos0,
        rows: raw.rows,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        sink_tokens: raw.sink_tokens,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status =
        unsafe { kv_int4_carrier_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct KvAsym4Fp16Raw<'a> {
    pub(in crate::kernels::cuda) k_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) v_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) pos_dev: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) pos0: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
}

pub(in crate::kernels::cuda) fn kv_asym4_fp16_launch(
    stream: &RawStream,
    raw: KvAsym4Fp16Raw<'_>,
) -> Result<(), DeviceFailure> {
    let args = KvAsym4Fp16ArgsRaw {
        k_cache: raw.k_cache.address(),
        v_cache: raw.v_cache.address(),
        pos_dev: raw
            .pos_dev
            .map_or(std::ptr::null(), |p| p.address().cast_const()),
        status: raw.status.map_or(std::ptr::null_mut(), |s| s.address()),
        sign_seed: raw.sign_seed,
        pos0: raw.pos0,
        rows: raw.rows,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status =
        unsafe { kv_asym4_fp16_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Kv4PackRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) k_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) pos0: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
}

pub(in crate::kernels::cuda) fn kv4_pack_launch(
    stream: &RawStream,
    raw: Kv4PackRaw<'_>,
) -> Result<(), DeviceFailure> {
    let args = Kv4PackArgsRaw {
        k: raw.k.address().cast_const(),
        v: raw.v.address().cast_const(),
        k_packed: raw.k_packed.address(),
        k_scales: raw.k_scales.address(),
        v_packed: raw.v_packed.address(),
        v_scales: raw.v_scales.address(),
        sign_seed: raw.sign_seed,
        pos0: raw.pos0,
        rows: raw.rows,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status = unsafe { kv4_pack_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct AttnDecodeQ4Raw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) part: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) scale: c_float,
    pub(in crate::kernels::cuda) n_head: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) kv_len: c_int,
    pub(in crate::kernels::cuda) splits: c_int,
}

pub(in crate::kernels::cuda) fn attn_decode_q4_launch(
    stream: &RawStream,
    raw: AttnDecodeQ4Raw<'_>,
) -> Result<(), DeviceFailure> {
    let args = AttnDecodeQ4ArgsRaw {
        q: raw.q.address().cast_const(),
        k_packed: raw.k_packed.address().cast_const(),
        k_scales: raw.k_scales.address().cast_const(),
        v_packed: raw.v_packed.address().cast_const(),
        v_scales: raw.v_scales.address().cast_const(),
        part: raw.part.address(),
        out: raw.out.address(),
        scale: raw.scale,
        n_head: raw.n_head,
        n_kv_head: raw.n_kv_head,
        head_dim: raw.head_dim,
        cells: raw.cells,
        kv_len: raw.kv_len,
        splits: raw.splits,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Caller validated extents, alignments, and disjointness; C entry re-checks bounds.
    let status =
        unsafe { attn_decode_q4_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
