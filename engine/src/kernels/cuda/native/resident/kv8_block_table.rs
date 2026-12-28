//! Raw FFI to the Honeycomb block-table KV8 kernels of `native/resident/kv8_block_table.cu`
//! (declared in `native/resident/kv8_block_table.h`). Child module of `native/resident.rs`, so it
//! inherits the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this file relies on:
//! - Every launch entry is called only through `CudaContext::launch_on`, on the owning thread
//!   and under the dispatch guard. Every entry is launch-only and never synchronizes.
//! - Every `RawRange` is proved inside a live allocation. Extents, alignment and disjointness
//!   (`super::Span`) are proved here before each call. The C entries repeat pointer, alignment
//!   and scalar checks before any launch.
//! - Device row tables (`Kv8BtRowRaw`) are populated exclusively by the safe wrapper
//!   (`resident::kv8_block_table`), which proves every referenced `block_table` and `StepParams`
//!   range live, sized, aligned, and disjoint where written (`StepParams.status`).
//! - Allocations outlive queued work because `inference_cuda_free` synchronizes the device first.
//! - No raw pointer or unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Default physical block size in tokens (`INFERENCE_CUDA_KV8_BT_BLOCK_TOKENS`).
pub(in crate::kernels::cuda) const BLOCK_TOKENS: usize = 128;
/// Checks that `bt` is a supported KV8 block-table block width (`{16, 32, 64, 128, 256}`).
pub(in crate::kernels::cuda) const fn valid_block_tokens(bt: usize) -> bool {
    matches!(bt, 16 | 32 | 64 | 128 | 256)
}
/// Returns the maximum physical block count keeping `total_blocks * bt < 2^30`.
pub(in crate::kernels::cuda) const fn max_blocks_for(bt: usize) -> usize {
    match ((1usize << 30) - 1).checked_div(bt) {
        Some(n) => n,
        None => 0,
    }
}
/// Maximum batched rows in a multi-row launch (`INFERENCE_CUDA_KV8_BT_MAX_ROWS`).
pub(in crate::kernels::cuda) const MAX_ROWS: usize = 256;
/// Bytes per `inference_cuda_kv8_bt_row` descriptor.
pub(in crate::kernels::cuda) const BT_ROW_BYTES: usize = 24;
/// Bytes per `StepParams` block.
pub(in crate::kernels::cuda) const STEP_BYTES: usize = 32;
/// Head-major slab layout (`[n_kv_head][stride_blocks * block_tokens][elem]`, `INFERENCE_CUDA_KV8_BT_LAYOUT_HEAD_MAJOR`).
pub(in crate::kernels::cuda) const LAYOUT_HEAD_MAJOR: u32 = 0;
/// Block-major slab layout (`[total_blocks][n_kv_head][block_tokens][elem]`, `INFERENCE_CUDA_KV8_BT_LAYOUT_BLOCK_MAJOR`).
pub(in crate::kernels::cuda) const LAYOUT_BLOCK_MAJOR: u32 = 1;

/// Mirror of `inference_cuda_kv8_bt_row`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct Kv8BtRowRaw {
    pub(in crate::kernels::cuda) block_table: u64,
    pub(in crate::kernels::cuda) step: u64,
    pub(in crate::kernels::cuda) max_blocks: c_int,
    pub(in crate::kernels::cuda) reserved: c_int,
}

#[repr(C)]
struct ChunkArgsRaw {
    k: *const c_void,
    v: *const c_void,
    k_codes: *mut c_void,
    k_scales: *mut c_void,
    v_codes: *mut c_void,
    v_scales: *mut c_void,
    block_table: *const c_void,
    status: *mut c_void,
    pos0: c_int,
    t: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    total_blocks: c_int,
    max_blocks: c_int,
    code_scale: c_int,
    layout_mode: c_int,
    code_stride_blocks: c_int,
    scale_stride_blocks: c_int,
    block_tokens: c_int,
    reserved: c_int,
}

#[repr(C)]
struct AppendMultiArgsRaw {
    k: *const c_void,
    v: *const c_void,
    k_codes: *mut c_void,
    k_scales: *mut c_void,
    v_codes: *mut c_void,
    v_scales: *mut c_void,
    rows: *const c_void,
    n: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    total_blocks: c_int,
    code_scale: c_int,
    layout_mode: c_int,
    code_stride_blocks: c_int,
    scale_stride_blocks: c_int,
    block_tokens: c_int,
    reserved: c_int,
}

#[repr(C)]
struct DecodeMultiArgsRaw {
    q: *const c_void,
    proj: *const c_void,
    k_codes: *const c_void,
    k_scales: *const c_void,
    v_codes: *const c_void,
    v_scales: *const c_void,
    rows: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    n: c_int,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    total_blocks: c_int,
    max_splits: c_int,
    min_keys: c_int,
    window: c_int,
    scale: f32,
    layout_mode: c_int,
    code_stride_blocks: c_int,
    scale_stride_blocks: c_int,
    block_tokens: c_int,
}

#[repr(C)]
struct CascadeDecodeMultiArgsRaw {
    base: DecodeMultiArgsRaw,
    shared_prefix_tokens: c_int,
    reserved: c_int,
}

#[repr(C)]
struct CopyBlockArgsRaw {
    k_codes: *mut c_void,
    k_scales: *mut c_void,
    v_codes: *mut c_void,
    v_scales: *mut c_void,
    n_kv_head: c_int,
    head_dim: c_int,
    total_blocks: c_int,
    src_block: c_int,
    dst_block: c_int,
    valid_tokens: c_int,
    layout_mode: c_int,
    code_stride_blocks: c_int,
    scale_stride_blocks: c_int,
    block_tokens: c_int,
}

#[repr(C)]
struct PrefillArgsRaw {
    q: *const c_void,
    proj: *const c_void,
    k_codes: *const c_void,
    k_scales: *const c_void,
    v_codes: *const c_void,
    v_scales: *const c_void,
    block_table: *const c_void,
    out: *mut c_void,
    pos0: c_int,
    m: c_int,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    total_blocks: c_int,
    max_blocks: c_int,
    window: c_int,
    scale: f32,
    layout_mode: c_int,
    code_stride_blocks: c_int,
    scale_stride_blocks: c_int,
    block_tokens: c_int,
}

const _: () = assert!(
    size_of::<Kv8BtRowRaw>() == BT_ROW_BYTES
        && offset_of!(Kv8BtRowRaw, step) == 8
        && offset_of!(Kv8BtRowRaw, max_blocks) == 16
        && size_of::<ChunkArgsRaw>() == 112
        && offset_of!(ChunkArgsRaw, block_table) == 48
        && offset_of!(ChunkArgsRaw, pos0) == 64
        && offset_of!(ChunkArgsRaw, layout_mode) == 92
        && offset_of!(ChunkArgsRaw, block_tokens) == 104
        && size_of::<AppendMultiArgsRaw>() == 96
        && offset_of!(AppendMultiArgsRaw, rows) == 48
        && offset_of!(AppendMultiArgsRaw, n) == 56
        && offset_of!(AppendMultiArgsRaw, layout_mode) == 76
        && offset_of!(AppendMultiArgsRaw, block_tokens) == 88
        && size_of::<DecodeMultiArgsRaw>() == 128
        && offset_of!(DecodeMultiArgsRaw, rows) == 48
        && offset_of!(DecodeMultiArgsRaw, n) == 72
        && offset_of!(DecodeMultiArgsRaw, scale) == 108
        && offset_of!(DecodeMultiArgsRaw, layout_mode) == 112
        && offset_of!(DecodeMultiArgsRaw, block_tokens) == 124
        && size_of::<CascadeDecodeMultiArgsRaw>() == 136
        && offset_of!(CascadeDecodeMultiArgsRaw, shared_prefix_tokens) == 128
        && size_of::<CopyBlockArgsRaw>() == 72
        && offset_of!(CopyBlockArgsRaw, n_kv_head) == 32
        && offset_of!(CopyBlockArgsRaw, valid_tokens) == 52
        && offset_of!(CopyBlockArgsRaw, layout_mode) == 56
        && offset_of!(CopyBlockArgsRaw, block_tokens) == 68
        && size_of::<PrefillArgsRaw>() == 120
        && offset_of!(PrefillArgsRaw, block_table) == 48
        && offset_of!(PrefillArgsRaw, pos0) == 64
        && offset_of!(PrefillArgsRaw, scale) == 100
        && offset_of!(PrefillArgsRaw, layout_mode) == 104
        && offset_of!(PrefillArgsRaw, block_tokens) == 116
);

unsafe extern "C" {
    #[link_name = "inference_cuda_kv8_bt_chunk_launch"]
    fn chunk_raw(args: *const ChunkArgsRaw, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_append_multi_launch"]
    fn append_multi_raw(
        args: *const AppendMultiArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_decode_multi_launch"]
    fn decode_multi_raw(
        args: *const DecodeMultiArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_cascade_decode_multi_launch"]
    fn cascade_decode_multi_raw(
        args: *const CascadeDecodeMultiArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_cascade_suffix_combine_launch"]
    fn cascade_suffix_combine_raw(
        args: *const CascadeDecodeMultiArgsRaw,
        prefix_part: *const c_void,
        n_prefix_splits: c_int,
        prefix_min_keys: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_copy_block_launch"]
    fn copy_block_raw(
        args: *const CopyBlockArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_kv8_bt_prefill_launch"]
    fn prefill_raw(
        args: *const PrefillArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

fn fits(range: &RawRange<'_>, need: usize, align: usize) -> bool {
    range.bytes() >= need && range.offset().is_multiple_of(align)
}

fn int(value: usize) -> Result<c_int, DeviceFailure> {
    c_int::try_from(value).map_err(|_| invalid_argument())
}

fn product(factors: &[usize]) -> Result<usize, DeviceFailure> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(invalid_argument)
}

fn slab_bytes(
    layout_mode: u32,
    n_kv_head: usize,
    head_dim: usize,
    total_blocks: usize,
    code_stride_blocks: usize,
    scale_stride_blocks: usize,
    block_tokens: usize,
) -> Result<(usize, usize), DeviceFailure> {
    if !valid_block_tokens(block_tokens)
        || n_kv_head == 0
        || total_blocks < 2
        || total_blocks > max_blocks_for(block_tokens)
    {
        return Err(invalid_argument());
    }
    match layout_mode {
        LAYOUT_HEAD_MAJOR => {
            let max_blocks = max_blocks_for(block_tokens);
            if code_stride_blocks < total_blocks
                || code_stride_blocks > max_blocks
                || scale_stride_blocks < total_blocks
                || scale_stride_blocks > max_blocks
            {
                return Err(invalid_argument());
            }
            let code_span_blocks = (n_kv_head - 1)
                .checked_mul(code_stride_blocks)
                .and_then(|v| v.checked_add(total_blocks))
                .ok_or_else(invalid_argument)?;
            let scale_span_blocks = (n_kv_head - 1)
                .checked_mul(scale_stride_blocks)
                .and_then(|v| v.checked_add(total_blocks))
                .ok_or_else(invalid_argument)?;
            let codes = product(&[code_span_blocks, block_tokens, head_dim])?;
            let scales = product(&[scale_span_blocks, block_tokens, head_dim / 32, 2])?;
            Ok((codes, scales))
        }
        LAYOUT_BLOCK_MAJOR => {
            if code_stride_blocks != total_blocks || scale_stride_blocks != total_blocks {
                return Err(invalid_argument());
            }
            let cells = product(&[total_blocks, n_kv_head, block_tokens])?;
            let codes = product(&[cells, head_dim])?;
            let scales = product(&[cells, head_dim / 32, 2])?;
            Ok((codes, scales))
        }
        _ => Err(invalid_argument()),
    }
}

fn check_slab_apart(
    k_codes: &RawRange<'_>,
    k_scales: &RawRange<'_>,
    v_codes: &RawRange<'_>,
    v_scales: &RawRange<'_>,
    codes: usize,
    scales: usize,
) -> Result<[Span<'static>; 0], DeviceFailure> {
    let spans = [
        Span::of(k_codes, codes),
        Span::of(k_scales, scales),
        Span::of(v_codes, codes),
        Span::of(v_scales, scales),
    ];
    if !Span::written_apart(&spans, &[]) {
        return Err(invalid_argument());
    }
    Ok([])
}

pub(in crate::kernels::cuda) struct Kv8BtChunkRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) block_table: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) pos0: usize,
    pub(in crate::kernels::cuda) t: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) total_blocks: usize,
    pub(in crate::kernels::cuda) max_blocks: usize,
    pub(in crate::kernels::cuda) code_scale: u32,
    pub(in crate::kernels::cuda) layout_mode: u32,
    pub(in crate::kernels::cuda) code_stride_blocks: usize,
    pub(in crate::kernels::cuda) scale_stride_blocks: usize,
    pub(in crate::kernels::cuda) block_tokens: usize,
}

pub(in crate::kernels::cuda) fn kv8_bt_chunk_launch(
    stream: &RawStream,
    call: Kv8BtChunkRaw<'_>,
) -> Result<(), DeviceFailure> {
    let row_bytes = product(&[call.t, call.n_kv_head, call.head_dim, 4])?;
    let (codes, scales) = slab_bytes(
        call.layout_mode,
        call.n_kv_head,
        call.head_dim,
        call.total_blocks,
        call.code_stride_blocks,
        call.scale_stride_blocks,
        call.block_tokens,
    )?;
    if call.max_blocks == 0 || call.max_blocks > max_blocks_for(call.block_tokens) {
        return Err(invalid_argument());
    }
    let bt_bytes = product(&[call.max_blocks, 4])?;
    if !(fits(&call.k, row_bytes, 4)
        && fits(&call.v, row_bytes, 4)
        && fits(&call.k_codes, codes, 4)
        && fits(&call.k_scales, scales, 4)
        && fits(&call.v_codes, codes, 4)
        && fits(&call.v_scales, scales, 4)
        && fits(&call.block_table, bt_bytes, 4)
        && fits(&call.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    check_slab_apart(
        &call.k_codes,
        &call.k_scales,
        &call.v_codes,
        &call.v_scales,
        codes,
        scales,
    )?;
    let writes = [
        Span::of(&call.k_codes, codes),
        Span::of(&call.k_scales, scales),
        Span::of(&call.v_codes, codes),
        Span::of(&call.v_scales, scales),
        Span::of(&call.status, 4),
    ];
    let reads = [
        Span::of(&call.k, row_bytes),
        Span::of(&call.v, row_bytes),
        Span::of(&call.block_table, bt_bytes),
    ];
    if !Span::written_apart(&writes, &reads) {
        return Err(invalid_argument());
    }
    let args = ChunkArgsRaw {
        k: call.k.address().cast_const(),
        v: call.v.address().cast_const(),
        k_codes: call.k_codes.address(),
        k_scales: call.k_scales.address(),
        v_codes: call.v_codes.address(),
        v_scales: call.v_scales.address(),
        block_table: call.block_table.address().cast_const(),
        status: call.status.address(),
        pos0: int(call.pos0)?,
        t: int(call.t)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        total_blocks: int(call.total_blocks)?,
        max_blocks: int(call.max_blocks)?,
        code_scale: c_int::try_from(call.code_scale).map_err(|_| invalid_argument())?,
        layout_mode: c_int::try_from(call.layout_mode).map_err(|_| invalid_argument())?,
        code_stride_blocks: int(call.code_stride_blocks)?,
        scale_stride_blocks: int(call.scale_stride_blocks)?,
        block_tokens: int(call.block_tokens)?,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all ranges proved live, sized, aligned, and written ranges pairwise disjoint and
    // disjoint from reads; C entry repeats pointer/alignment/shape checks; allocations stay live
    // until queued work completes (`inference_cuda_free` synchronizes first).
    let status = unsafe { chunk_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Kv8BtAppendMultiRaw<'a> {
    pub(in crate::kernels::cuda) k: RawRange<'a>,
    pub(in crate::kernels::cuda) v: RawRange<'a>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) total_blocks: usize,
    pub(in crate::kernels::cuda) code_scale: u32,
    pub(in crate::kernels::cuda) layout_mode: u32,
    pub(in crate::kernels::cuda) code_stride_blocks: usize,
    pub(in crate::kernels::cuda) scale_stride_blocks: usize,
    pub(in crate::kernels::cuda) block_tokens: usize,
}

pub(in crate::kernels::cuda) fn kv8_bt_append_multi_launch(
    stream: &RawStream,
    call: Kv8BtAppendMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    if !(1..=MAX_ROWS).contains(&call.n) {
        return Err(invalid_argument());
    }
    let row_bytes = product(&[call.n, call.n_kv_head, call.head_dim, 4])?;
    let (codes, scales) = slab_bytes(
        call.layout_mode,
        call.n_kv_head,
        call.head_dim,
        call.total_blocks,
        call.code_stride_blocks,
        call.scale_stride_blocks,
        call.block_tokens,
    )?;
    let table_bytes = product(&[call.n, BT_ROW_BYTES])?;
    if !(fits(&call.k, row_bytes, 4)
        && fits(&call.v, row_bytes, 4)
        && fits(&call.k_codes, codes, 4)
        && fits(&call.k_scales, scales, 4)
        && fits(&call.v_codes, codes, 4)
        && fits(&call.v_scales, scales, 4)
        && fits(&call.rows, table_bytes, 8))
    {
        return Err(invalid_argument());
    }
    check_slab_apart(
        &call.k_codes,
        &call.k_scales,
        &call.v_codes,
        &call.v_scales,
        codes,
        scales,
    )?;
    let writes = [
        Span::of(&call.k_codes, codes),
        Span::of(&call.k_scales, scales),
        Span::of(&call.v_codes, codes),
        Span::of(&call.v_scales, scales),
    ];
    let reads = [
        Span::of(&call.k, row_bytes),
        Span::of(&call.v, row_bytes),
        Span::of(&call.rows, table_bytes),
    ];
    for w in &writes {
        if !reads.iter().all(|r| w.apart(r)) {
            return Err(invalid_argument());
        }
    }
    let args = AppendMultiArgsRaw {
        k: call.k.address().cast_const(),
        v: call.v.address().cast_const(),
        k_codes: call.k_codes.address(),
        k_scales: call.k_scales.address(),
        v_codes: call.v_codes.address(),
        v_scales: call.v_scales.address(),
        rows: call.rows.address().cast_const(),
        n: int(call.n)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        total_blocks: int(call.total_blocks)?,
        code_scale: c_int::try_from(call.code_scale).map_err(|_| invalid_argument())?,
        layout_mode: c_int::try_from(call.layout_mode).map_err(|_| invalid_argument())?,
        code_stride_blocks: int(call.code_stride_blocks)?,
        scale_stride_blocks: int(call.scale_stride_blocks)?,
        block_tokens: int(call.block_tokens)?,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: slab planes, k/v inputs, and row descriptor table are proved live, sized, aligned,
    // and non-overlapping above; per-row block_table and step addresses in `rows` were proved by
    // the safe wrapper.
    let status = unsafe { append_multi_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Kv8BtDecodeMultiRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: RawRange<'a>,
    pub(in crate::kernels::cuda) part: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) n_head: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) total_blocks: usize,
    pub(in crate::kernels::cuda) max_splits: usize,
    pub(in crate::kernels::cuda) min_keys: usize,
    pub(in crate::kernels::cuda) window: usize,
    pub(in crate::kernels::cuda) scale: f32,
    pub(in crate::kernels::cuda) layout_mode: u32,
    pub(in crate::kernels::cuda) code_stride_blocks: usize,
    pub(in crate::kernels::cuda) scale_stride_blocks: usize,
    pub(in crate::kernels::cuda) block_tokens: usize,
}

/// Checks the shared decode-attention operand ranges and builds the common raw launch args.
fn decode_multi_args(call: &Kv8BtDecodeMultiRaw<'_>) -> Result<DecodeMultiArgsRaw, DeviceFailure> {
    let q_need = product(&[call.n, call.n_head, call.head_dim, 4])?;
    let part_need = product(&[call.n, call.n_head, call.max_splits, 2 + call.head_dim, 4])?;
    let (codes, scales) = slab_bytes(
        call.layout_mode,
        call.n_kv_head,
        call.head_dim,
        call.total_blocks,
        call.code_stride_blocks,
        call.scale_stride_blocks,
        call.block_tokens,
    )?;
    let table_need = product(&[call.n, BT_ROW_BYTES])?;
    let proj_need = if call.proj.is_some() {
        let last = product(&[call.n - 1, call.ld, 4])?;
        last.checked_add(product(&[call.n_head, 2, call.head_dim, 4])?)
            .ok_or_else(invalid_argument)?
    } else {
        0
    };
    if !(fits(&call.q, q_need, 16)
        && fits(&call.part, part_need, 16)
        && fits(&call.out, q_need, 4)
        && fits(&call.k_codes, codes, 4)
        && fits(&call.k_scales, scales, 4)
        && fits(&call.v_codes, codes, 4)
        && fits(&call.v_scales, scales, 4)
        && fits(&call.rows, table_need, 8)
        && call.proj.as_ref().is_none_or(|p| fits(p, proj_need, 4)))
    {
        return Err(invalid_argument());
    }
    let out = Span::of(&call.out, q_need);
    let part = Span::of(&call.part, part_need);
    let mut reads = vec![
        Span::of(&call.q, q_need),
        Span::of(&call.k_codes, codes),
        Span::of(&call.k_scales, scales),
        Span::of(&call.v_codes, codes),
        Span::of(&call.v_scales, scales),
        Span::of(&call.rows, table_need),
    ];
    if let Some(proj) = &call.proj {
        reads.push(Span::of(proj, proj_need));
    }
    if !out.apart(&part) || !reads.iter().all(|r| out.apart(r) && part.apart(r)) {
        return Err(invalid_argument());
    }
    Ok(DecodeMultiArgsRaw {
        q: call.q.address().cast_const(),
        proj: call
            .proj
            .as_ref()
            .map_or(std::ptr::null(), |p| p.address().cast_const()),
        k_codes: call.k_codes.address().cast_const(),
        k_scales: call.k_scales.address().cast_const(),
        v_codes: call.v_codes.address().cast_const(),
        v_scales: call.v_scales.address().cast_const(),
        rows: call.rows.address().cast_const(),
        part: call.part.address(),
        out: call.out.address(),
        n: int(call.n)?,
        ld: if call.proj.is_some() {
            int(call.ld)?
        } else {
            0
        },
        n_head: int(call.n_head)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        total_blocks: int(call.total_blocks)?,
        max_splits: int(call.max_splits)?,
        min_keys: int(call.min_keys)?,
        window: int(call.window)?,
        scale: call.scale,
        layout_mode: c_int::try_from(call.layout_mode).map_err(|_| invalid_argument())?,
        code_stride_blocks: int(call.code_stride_blocks)?,
        scale_stride_blocks: int(call.scale_stride_blocks)?,
        block_tokens: int(call.block_tokens)?,
    })
}

pub(in crate::kernels::cuda) fn kv8_bt_decode_multi_launch(
    stream: &RawStream,
    call: Kv8BtDecodeMultiRaw<'_>,
) -> Result<(), DeviceFailure> {
    if !(1..=MAX_ROWS).contains(&call.n) {
        return Err(invalid_argument());
    }
    let args = decode_multi_args(&call)?;
    let mut stage = STAGE_NONE;
    // SAFETY: all input/output/scratch/table ranges proved live, sized, aligned, and `out`/`part`
    // disjoint from each other and every read; row descriptor pointers proved by safe wrapper.
    let status = unsafe { decode_multi_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn kv8_bt_cascade_decode_multi_launch(
    stream: &RawStream,
    call: Kv8BtDecodeMultiRaw<'_>,
    shared_prefix_tokens: usize,
) -> Result<(), DeviceFailure> {
    if !(2..=MAX_ROWS).contains(&call.n)
        || call.window != 0
        || call.max_splits < 2
        || !valid_block_tokens(call.block_tokens)
        || shared_prefix_tokens < call.block_tokens
        || !shared_prefix_tokens.is_multiple_of(call.block_tokens)
        || (shared_prefix_tokens / call.block_tokens) >= call.total_blocks
    {
        return Err(invalid_argument());
    }
    let args = CascadeDecodeMultiArgsRaw {
        base: decode_multi_args(&call)?,
        shared_prefix_tokens: int(shared_prefix_tokens)?,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all input/output/scratch/table ranges proved live, sized, aligned, and `out`/`part`
    // disjoint from each other and every read; row descriptor pointers proved by safe wrapper.
    let status = unsafe { cascade_decode_multi_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn kv8_bt_cascade_suffix_combine_launch(
    stream: &RawStream,
    call: Kv8BtDecodeMultiRaw<'_>,
    shared_prefix_tokens: usize,
    prefix_part: RawRange<'_>,
    n_prefix_splits: usize,
    prefix_min_keys: usize,
) -> Result<(), DeviceFailure> {
    if !(2..=MAX_ROWS).contains(&call.n)
        || call.window != 0
        || call.max_splits < 2
        || n_prefix_splits < 1
        || n_prefix_splits >= call.max_splits
        || prefix_min_keys < 32
        || !prefix_min_keys.is_multiple_of(32)
        || prefix_min_keys > (1 << 20)
        || !valid_block_tokens(call.block_tokens)
        || shared_prefix_tokens < call.block_tokens
        || !shared_prefix_tokens.is_multiple_of(call.block_tokens)
        || (shared_prefix_tokens / call.block_tokens) >= call.total_blocks
    {
        return Err(invalid_argument());
    }
    let g = call
        .n_head
        .checked_div(call.n_kv_head)
        .ok_or_else(invalid_argument)?;
    let q_tiles = call.n.div_ceil(8);
    let pre_floats = q_tiles
        .checked_mul(8)
        .and_then(|v| v.checked_mul(call.n_kv_head))
        .and_then(|v| v.checked_mul(n_prefix_splits))
        .and_then(|v| v.checked_mul(g))
        .and_then(|v| v.checked_mul(2 + call.head_dim))
        .ok_or_else(invalid_argument)?;
    let pre_bytes = pre_floats.checked_mul(4).ok_or_else(invalid_argument)?;
    if prefix_part.bytes() < pre_bytes || !prefix_part.offset().is_multiple_of(16) {
        return Err(invalid_argument());
    }
    let pre_span = Span::of(&prefix_part, pre_bytes);
    let out_bytes = call
        .n
        .checked_mul(call.n_head)
        .and_then(|v| v.checked_mul(call.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    let part_bytes = call
        .n
        .checked_mul(call.n_head)
        .and_then(|v| v.checked_mul(call.max_splits))
        .and_then(|v| v.checked_mul(2 + call.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    if !pre_span.apart(&Span::of(&call.out, out_bytes))
        || !pre_span.apart(&Span::of(&call.part, part_bytes))
    {
        return Err(invalid_argument());
    }
    let args = CascadeDecodeMultiArgsRaw {
        base: decode_multi_args(&call)?,
        shared_prefix_tokens: int(shared_prefix_tokens)?,
        reserved: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `decode_multi_args` and the checks above proved every input/output/scratch/table
    // range live, sized, aligned, and disjoint from `out`; `prefix_part` covers `pre_bytes`.
    let status = unsafe {
        cascade_suffix_combine_raw(
            &args,
            prefix_part.address().cast_const(),
            int(n_prefix_splits)?,
            int(prefix_min_keys)?,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Kv8BtCopyBlockRaw<'a> {
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) total_blocks: usize,
    pub(in crate::kernels::cuda) src_block: u32,
    pub(in crate::kernels::cuda) dst_block: u32,
    pub(in crate::kernels::cuda) valid_tokens: usize,
    pub(in crate::kernels::cuda) layout_mode: u32,
    pub(in crate::kernels::cuda) code_stride_blocks: usize,
    pub(in crate::kernels::cuda) scale_stride_blocks: usize,
    pub(in crate::kernels::cuda) block_tokens: usize,
}

pub(in crate::kernels::cuda) fn kv8_bt_copy_block_launch(
    stream: &RawStream,
    call: Kv8BtCopyBlockRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (codes, scales) = slab_bytes(
        call.layout_mode,
        call.n_kv_head,
        call.head_dim,
        call.total_blocks,
        call.code_stride_blocks,
        call.scale_stride_blocks,
        call.block_tokens,
    )?;
    if call.valid_tokens == 0 || call.valid_tokens > call.block_tokens {
        return Err(invalid_argument());
    }
    if !(fits(&call.k_codes, codes, 4)
        && fits(&call.k_scales, scales, 4)
        && fits(&call.v_codes, codes, 4)
        && fits(&call.v_scales, scales, 4))
    {
        return Err(invalid_argument());
    }
    check_slab_apart(
        &call.k_codes,
        &call.k_scales,
        &call.v_codes,
        &call.v_scales,
        codes,
        scales,
    )?;
    let args = CopyBlockArgsRaw {
        k_codes: call.k_codes.address(),
        k_scales: call.k_scales.address(),
        v_codes: call.v_codes.address(),
        v_scales: call.v_scales.address(),
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        total_blocks: int(call.total_blocks)?,
        src_block: int(call.src_block as usize)?,
        dst_block: int(call.dst_block as usize)?,
        valid_tokens: int(call.valid_tokens)?,
        layout_mode: c_int::try_from(call.layout_mode).map_err(|_| invalid_argument())?,
        code_stride_blocks: int(call.code_stride_blocks)?,
        scale_stride_blocks: int(call.scale_stride_blocks)?,
        block_tokens: int(call.block_tokens)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all 4 slab planes are proved live, sized, 4-aligned, and pairwise disjoint; C entry
    // enforces `1 <= src_block, dst_block < total_blocks` and `src_block != dst_block` so source
    // and destination block cells never alias.
    let status = unsafe { copy_block_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Kv8BtPrefillRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) k_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) k_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) v_codes: RawRange<'a>,
    pub(in crate::kernels::cuda) v_scales: RawRange<'a>,
    pub(in crate::kernels::cuda) block_table: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) pos0: usize,
    pub(in crate::kernels::cuda) m: usize,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) n_head: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) total_blocks: usize,
    pub(in crate::kernels::cuda) max_blocks: usize,
    pub(in crate::kernels::cuda) window: usize,
    pub(in crate::kernels::cuda) scale: f32,
    pub(in crate::kernels::cuda) layout_mode: u32,
    pub(in crate::kernels::cuda) code_stride_blocks: usize,
    pub(in crate::kernels::cuda) scale_stride_blocks: usize,
    pub(in crate::kernels::cuda) block_tokens: usize,
}

pub(in crate::kernels::cuda) fn kv8_bt_prefill_launch(
    stream: &RawStream,
    call: Kv8BtPrefillRaw<'_>,
) -> Result<(), DeviceFailure> {
    if !(1..=65535).contains(&call.m) {
        return Err(invalid_argument());
    }
    let q_need = product(&[call.m, call.n_head, call.head_dim, 4])?;
    let (codes, scales) = slab_bytes(
        call.layout_mode,
        call.n_kv_head,
        call.head_dim,
        call.total_blocks,
        call.code_stride_blocks,
        call.scale_stride_blocks,
        call.block_tokens,
    )?;
    if call.max_blocks == 0 || call.max_blocks > max_blocks_for(call.block_tokens) {
        return Err(invalid_argument());
    }
    let bt_need = product(&[call.max_blocks, 4])?;
    let proj_need = if call.proj.is_some() {
        let min_ld = product(&[call.n_head, 2, call.head_dim])?;
        if call.ld < min_ld {
            return Err(invalid_argument());
        }
        product(&[call.m, call.ld, 4])?
    } else {
        0
    };
    if !(fits(&call.q, q_need, 16)
        && fits(&call.out, q_need, 4)
        && call.proj.as_ref().is_none_or(|p| fits(p, proj_need, 4))
        && fits(&call.k_codes, codes, 16)
        && fits(&call.k_scales, scales, 8)
        && fits(&call.v_codes, codes, 16)
        && fits(&call.v_scales, scales, 8)
        && fits(&call.block_table, bt_need, 4))
    {
        return Err(invalid_argument());
    }
    let out = Span::of(&call.out, q_need);
    let mut reads = vec![
        Span::of(&call.q, q_need),
        Span::of(&call.k_codes, codes),
        Span::of(&call.k_scales, scales),
        Span::of(&call.v_codes, codes),
        Span::of(&call.v_scales, scales),
        Span::of(&call.block_table, bt_need),
    ];
    if let Some(p) = &call.proj {
        reads.push(Span::of(p, proj_need));
    }
    if !reads.iter().all(|r| out.apart(r)) {
        return Err(invalid_argument());
    }
    let args = PrefillArgsRaw {
        q: call.q.address().cast_const(),
        proj: call
            .proj
            .as_ref()
            .map_or(std::ptr::null(), |p| p.address().cast_const()),
        k_codes: call.k_codes.address().cast_const(),
        k_scales: call.k_scales.address().cast_const(),
        v_codes: call.v_codes.address().cast_const(),
        v_scales: call.v_scales.address().cast_const(),
        block_table: call.block_table.address().cast_const(),
        out: call.out.address(),
        pos0: int(call.pos0)?,
        m: int(call.m)?,
        ld: int(call.ld)?,
        n_head: int(call.n_head)?,
        n_kv_head: int(call.n_kv_head)?,
        head_dim: int(call.head_dim)?,
        total_blocks: int(call.total_blocks)?,
        max_blocks: int(call.max_blocks)?,
        window: int(call.window)?,
        scale: call.scale,
        layout_mode: c_int::try_from(call.layout_mode).map_err(|_| invalid_argument())?,
        code_stride_blocks: int(call.code_stride_blocks)?,
        scale_stride_blocks: int(call.scale_stride_blocks)?,
        block_tokens: int(call.block_tokens)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all input/output/slab/block_table ranges proved live, sized, aligned, and `out`
    // disjoint from every read; C entry repeats pointer/alignment/shape checks.
    let status = unsafe { prefill_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
