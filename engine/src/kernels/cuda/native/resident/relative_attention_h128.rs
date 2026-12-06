//! Raw FFI for the shared `H_128` Walsh-Hadamard + symmetric `Int4G32` / `Int8G32` relative
//! attention CUDA kernels (`native/resident/relative_attention_h128.cu`).
#![allow(
    dead_code,
    reason = "staged opt-in Inkling H_128 relative-attention kernels under qualification"
)]

use std::ffi::{c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, checked};

#[repr(C)]
struct RelativeH128ArgsRaw {
    out: *mut c_void,
    keys: *mut c_void,
    values: *mut c_void,
    sink_keys: *mut c_void,
    sink_values: *mut c_void,
    split_scratch: *mut c_void,
    status: *mut c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    relative: *const c_void,
    table: *const c_void,
    sinks: *const c_void,
    gates: *const c_void,
    pos_dev: *const c_void,
    sign_seed: u64,
    query_heads: c_int,
    kv_heads: c_int,
    relative_dims: c_int,
    relative_extent: c_int,
    capacity: c_int,
    kv_format: c_int,
    sink_tokens: c_int,
    splits: c_int,
    first_pos: c_int,
    rows: c_int,
}

const _: () = assert!(
    size_of::<RelativeH128ArgsRaw>() == 168
        && align_of::<RelativeH128ArgsRaw>() == 8
        && offset_of!(RelativeH128ArgsRaw, sign_seed) == 120
        && offset_of!(RelativeH128ArgsRaw, query_heads) == 128
        && offset_of!(RelativeH128ArgsRaw, rows) == 164
);

unsafe extern "C" {
    #[link_name = "inference_cuda_relative_h128_decode_launch"]
    fn relative_h128_decode_launch_raw(
        args: *const RelativeH128ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_relative_h128_tile_launch"]
    fn relative_h128_tile_launch_raw(
        args: *const RelativeH128ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct RelativeH128Raw<'a> {
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) keys: RawRange<'a>,
    pub(in crate::kernels::cuda) values: RawRange<'a>,
    pub(in crate::kernels::cuda) sink_keys: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sink_values: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) split_scratch: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) relative: RawRange<'a>,
    pub(in crate::kernels::cuda) table: RawRange<'a>,
    pub(in crate::kernels::cuda) sinks: RawRange<'a>,
    pub(in crate::kernels::cuda) gates: RawRange<'a>,
    pub(in crate::kernels::cuda) pos_dev: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sign_seed: u64,
    pub(in crate::kernels::cuda) query_heads: c_int,
    pub(in crate::kernels::cuda) kv_heads: c_int,
    pub(in crate::kernels::cuda) relative_dims: c_int,
    pub(in crate::kernels::cuda) relative_extent: c_int,
    pub(in crate::kernels::cuda) capacity: c_int,
    pub(in crate::kernels::cuda) kv_format: c_int,
    pub(in crate::kernels::cuda) sink_tokens: c_int,
    pub(in crate::kernels::cuda) splits: c_int,
    pub(in crate::kernels::cuda) first_pos: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
}

fn build_args(raw: &RelativeH128Raw<'_>) -> RelativeH128ArgsRaw {
    RelativeH128ArgsRaw {
        out: raw.out.address(),
        keys: raw.keys.address(),
        values: raw.values.address(),
        sink_keys: raw
            .sink_keys
            .as_ref()
            .map_or(std::ptr::null_mut(), |r| r.address()),
        sink_values: raw
            .sink_values
            .as_ref()
            .map_or(std::ptr::null_mut(), |r| r.address()),
        split_scratch: raw
            .split_scratch
            .as_ref()
            .map_or(std::ptr::null_mut(), |r| r.address()),
        status: raw.status.address(),
        q: raw.q.address().cast_const(),
        k: raw.k.address().cast_const(),
        v: raw.v.address().cast_const(),
        relative: raw.relative.address().cast_const(),
        table: raw.table.address().cast_const(),
        sinks: raw.sinks.address().cast_const(),
        gates: raw.gates.address().cast_const(),
        pos_dev: raw
            .pos_dev
            .as_ref()
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        sign_seed: raw.sign_seed,
        query_heads: raw.query_heads,
        kv_heads: raw.kv_heads,
        relative_dims: raw.relative_dims,
        relative_extent: raw.relative_extent,
        capacity: raw.capacity,
        kv_format: raw.kv_format,
        sink_tokens: raw.sink_tokens,
        splits: raw.splits,
        first_pos: raw.first_pos,
        rows: raw.rows,
    }
}

pub(in crate::kernels::cuda) fn relative_h128_decode_launch(
    stream: &RawStream,
    raw: &RelativeH128Raw<'_>,
) -> Result<(), DeviceFailure> {
    let args = build_args(raw);
    let mut stage = STAGE_NONE;
    // SAFETY: Caller (`resident::relative_attention_h128`) validated sizes, alignments, and disjointness;
    // C entry re-validates arguments before launching on borrowed `stream`.
    let status =
        unsafe { relative_h128_decode_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn relative_h128_tile_launch(
    stream: &RawStream,
    raw: &RelativeH128Raw<'_>,
) -> Result<(), DeviceFailure> {
    let args = build_args(raw);
    let mut stage = STAGE_NONE;
    // SAFETY: Caller (`resident::relative_attention_h128`) validated sizes, alignments, and disjointness;
    // C entry re-validates arguments before launching on borrowed `stream`.
    let status =
        unsafe { relative_h128_tile_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
