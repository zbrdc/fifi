//! Raw FFI to `native/resident/derived_k2v1_attn.cu` (`derived_k2v1_attn.h`).
//!
//! Safety invariants:
//! - Called only through `CudaContext::launch_on` on the owning thread under the dispatch guard.
//! - Sizes, 4-byte alignment (including `i8` tables for `char4` vector loads), and disjointness of written ranges
//!   (`out_m`, `out_l`, `out_v`, `status`) from every read/other range are proved before calling C.
//! - Allocations outlive queued work because `inference_cuda_free` synchronizes before `cudaFree`.
//! - All `extern "C"` declarations and `repr(C)` structs stay private to this module.

use std::ffi::{c_float, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

#[repr(C)]
struct DerivedK2v1ArgsRaw {
    q: *const c_void,
    k_packed: *const c_void,
    k_inv8: *const c_void,
    k_aux: *const c_void,
    v_packed: *const c_void,
    v_inv8: *const c_void,
    v_aux: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    rows: c_int,
    k_row_words: c_int,
    v_row_words: c_int,
    n_splits: c_int,
    scale: c_float,
}

#[repr(C)]
struct DerivedK2v1GqaArgsRaw {
    q: *const c_void,
    k_packed: *const c_void,
    k_inv8: *const c_void,
    k_aux: *const c_void,
    v_packed: *const c_void,
    v_inv8: *const c_void,
    v_aux: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    rows: c_int,
    k_row_words: c_int,
    v_row_words: c_int,
    n_splits: c_int,
    gqa_group: c_int,
    tile_g: c_int,
    n_pages: c_int,
    table_shared: c_int,
    scale: c_float,
}

#[repr(C)]
struct DerivedK2v1GqaHeadsArgsRaw {
    q: *const c_void,
    k_packed: *const c_void,
    k_inv8: *const c_void,
    k_aux: *const c_void,
    v_packed: *const c_void,
    v_inv8: *const c_void,
    v_aux: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    rows: c_int,
    k_row_words: c_int,
    v_row_words: c_int,
    n_splits: c_int,
    gqa_group: c_int,
    tile_g: c_int,
    n_pages: c_int,
    table_shared: c_int,
    scale: c_float,
    n_kv_head: c_int,
    pad: c_int,
}

#[repr(C)]
struct DerivedK2v1MergeArgsRaw {
    in_m: *const c_void,
    in_l: *const c_void,
    in_v: *const c_void,
    out: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_pages: c_int,
    n_splits: c_int,
    sink_logit: c_float,
}

#[repr(C)]
struct DerivedExactTailArgsRaw {
    q: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    kv_len: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_kv_head: c_int,
    cache_rows: c_int,
    sink_exact: c_int,
    sealed_rows: c_int,
    n_splits: c_int,
    scale: c_float,
}

#[repr(C)]
struct DerivedQGramArgsRaw {
    q: *const c_void,
    q_gram: *mut c_void,
    status: *mut c_void,
    n_rows: c_int,
    sample_cap: c_int,
    n_kv_head: c_int,
    gqa_group: c_int,
    head_dim: c_int,
    zero_first: c_int,
}

const _: () = assert!(
    size_of::<DerivedQGramArgsRaw>() == 48
        && align_of::<DerivedQGramArgsRaw>() == 8
        && offset_of!(DerivedQGramArgsRaw, q_gram) == 8
        && offset_of!(DerivedQGramArgsRaw, status) == 16
        && offset_of!(DerivedQGramArgsRaw, n_rows) == 24
        && offset_of!(DerivedQGramArgsRaw, zero_first) == 44
);

#[repr(C)]
struct DerivedKvMuArgsRaw {
    kv_cache: *const c_void,
    mu_out: *mut c_void,
    status: *mut c_void,
    first_row: c_int,
    n_rows: c_int,
    cache_rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    ring_mode: c_int,
}

#[repr(C)]
struct DerivedKvCovArgsRaw {
    kv_cache: *const c_void,
    mu: *const c_void,
    cov_out: *mut c_void,
    status: *mut c_void,
    first_row: c_int,
    n_rows: c_int,
    cache_rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    ring_mode: c_int,
}

#[repr(C)]
struct DerivedVShapeArgsRaw {
    v_cache: *const c_void,
    mu: *const c_void,
    fwd: *const c_void,
    gain_den: *const c_void,
    shape_sq_out: *mut c_void,
    status: *mut c_void,
    first_row: c_int,
    n_rows: c_int,
    cache_rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    n_splits: c_int,
    ring_mode: c_int,
    pad: c_int,
}

#[repr(C)]
struct DerivedKvPackArgsRaw {
    kv_cache: *const c_void,
    mu: *const c_void,
    fwd: *const c_void,
    step: *const c_void,
    bits: *const c_void,
    perm: *const c_void,
    gain_den: *const c_void,
    out_packed: *mut c_void,
    status: *mut c_void,
    first_row: c_int,
    n_rows: c_int,
    cache_rows: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    row_words: c_int,
    is_v: c_int,
    ring_mode: c_int,
}

#[repr(C)]
struct DerivedExactTailRingArgsRaw {
    q: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    sink_k: *const c_void,
    sink_v: *const c_void,
    kv_len: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_kv_head: c_int,
    cache_rows: c_int,
    sink_exact: c_int,
    sealed_rows: c_int,
    n_splits: c_int,
    ring_mode: c_int,
    p0: c_int,
    m_rows: c_int,
    scale: c_float,
    pad: c_int,
}

#[repr(C)]
struct DerivedK2v1PrefillGqaArgsRaw {
    q: *const c_void,
    k_packed: *const c_void,
    k_inv8: *const c_void,
    k_aux: *const c_void,
    v_packed: *const c_void,
    v_inv8: *const c_void,
    v_aux: *const c_void,
    out_m: *mut c_void,
    out_l: *mut c_void,
    out_v: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    rows: c_int,
    k_row_words: c_int,
    v_row_words: c_int,
    n_splits: c_int,
    gqa_group: c_int,
    tile_g: c_int,
    n_pages: c_int,
    n_kv_head: c_int,
    m_rows: c_int,
    scale: c_float,
}

#[repr(C)]
struct DerivedK2v1MergeCombineRowsArgsRaw {
    drv_m: *const c_void,
    drv_l: *const c_void,
    drv_v: *const c_void,
    ex_m: *const c_void,
    ex_l: *const c_void,
    ex_v: *const c_void,
    sinks: *const c_void,
    proj: *const c_void,
    out: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_pages: c_int,
    n_splits: c_int,
    exact_splits: c_int,
    head_base: c_int,
    ld: c_int,
    n_kv_head: c_int,
    m_rows: c_int,
    pad: c_int,
}

#[repr(C)]
struct DerivedKvFitCovArgsRaw {
    q_gram: *const c_void,
    mu_f64: *const c_void,
    cov_f64: *const c_void,
    ws_f64: *mut c_void,
    ws_f32: *mut c_void,
    mu_out: *mut c_void,
    fwd_out: *mut c_void,
    inv_out: *mut c_void,
    sigma_out: *mut c_void,
    gain_den_out: *mut c_void,
    status: *mut c_void,
    n_tok: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    has_q_gram: c_int,
    is_v: c_int,
    qcov_reg_eps: c_float,
}

#[repr(C)]
struct DerivedKvFinishTableArgsRaw {
    mu: *const c_void,
    inv: *const c_void,
    sigma: *mut c_void,
    v_shape_sq: *const c_void,
    step_out: *mut c_void,
    bits_out: *mut c_void,
    perm_out: *mut c_void,
    inv8_out: *mut c_void,
    aux_out: *mut c_void,
    status: *mut c_void,
    n_tok: c_int,
    n_kv_head: c_int,
    head_dim: c_int,
    v_splits: c_int,
    is_v: c_int,
    avg_bits: c_float,
    uniform_bits: c_int,
    pad: c_int,
}

const _: () = assert!(
    size_of::<DerivedKvFitCovArgsRaw>() == 112
        && align_of::<DerivedKvFitCovArgsRaw>() == 8
        && offset_of!(DerivedKvFitCovArgsRaw, status) == 80
        && offset_of!(DerivedKvFitCovArgsRaw, n_tok) == 88
        && offset_of!(DerivedKvFitCovArgsRaw, qcov_reg_eps) == 108
);
const _: () = assert!(
    size_of::<DerivedKvFinishTableArgsRaw>() == 112
        && align_of::<DerivedKvFinishTableArgsRaw>() == 8
        && offset_of!(DerivedKvFinishTableArgsRaw, status) == 72
        && offset_of!(DerivedKvFinishTableArgsRaw, n_tok) == 80
        && offset_of!(DerivedKvFinishTableArgsRaw, avg_bits) == 100
        && offset_of!(DerivedKvFinishTableArgsRaw, uniform_bits) == 104
        && offset_of!(DerivedKvFinishTableArgsRaw, pad) == 108
);

const _: () = assert!(
    size_of::<DerivedKvMuArgsRaw>() == 48
        && align_of::<DerivedKvMuArgsRaw>() == 8
        && offset_of!(DerivedKvMuArgsRaw, status) == 16
        && offset_of!(DerivedKvMuArgsRaw, first_row) == 24
        && offset_of!(DerivedKvMuArgsRaw, ring_mode) == 44
);
const _: () = assert!(
    size_of::<DerivedKvCovArgsRaw>() == 56
        && align_of::<DerivedKvCovArgsRaw>() == 8
        && offset_of!(DerivedKvCovArgsRaw, status) == 24
        && offset_of!(DerivedKvCovArgsRaw, first_row) == 32
        && offset_of!(DerivedKvCovArgsRaw, ring_mode) == 52
);
const _: () = assert!(
    size_of::<DerivedVShapeArgsRaw>() == 80
        && align_of::<DerivedVShapeArgsRaw>() == 8
        && offset_of!(DerivedVShapeArgsRaw, status) == 40
        && offset_of!(DerivedVShapeArgsRaw, first_row) == 48
        && offset_of!(DerivedVShapeArgsRaw, n_splits) == 68
        && offset_of!(DerivedVShapeArgsRaw, ring_mode) == 72
        && offset_of!(DerivedVShapeArgsRaw, pad) == 76
);
const _: () = assert!(
    size_of::<DerivedKvPackArgsRaw>() == 104
        && align_of::<DerivedKvPackArgsRaw>() == 8
        && offset_of!(DerivedKvPackArgsRaw, status) == 64
        && offset_of!(DerivedKvPackArgsRaw, first_row) == 72
        && offset_of!(DerivedKvPackArgsRaw, ring_mode) == 100
);
const _: () = assert!(
    size_of::<DerivedExactTailRingArgsRaw>() == 128
        && align_of::<DerivedExactTailRingArgsRaw>() == 8
        && offset_of!(DerivedExactTailRingArgsRaw, status) == 72
        && offset_of!(DerivedExactTailRingArgsRaw, ring_mode) == 108
        && offset_of!(DerivedExactTailRingArgsRaw, p0) == 112
        && offset_of!(DerivedExactTailRingArgsRaw, m_rows) == 116
        && offset_of!(DerivedExactTailRingArgsRaw, scale) == 120
        && offset_of!(DerivedExactTailRingArgsRaw, pad) == 124
);
const _: () = assert!(
    size_of::<DerivedK2v1PrefillGqaArgsRaw>() == 136
        && align_of::<DerivedK2v1PrefillGqaArgsRaw>() == 8
        && offset_of!(DerivedK2v1PrefillGqaArgsRaw, status) == 80
        && offset_of!(DerivedK2v1PrefillGqaArgsRaw, n_kv_head) == 120
        && offset_of!(DerivedK2v1PrefillGqaArgsRaw, m_rows) == 124
        && offset_of!(DerivedK2v1PrefillGqaArgsRaw, scale) == 128
);
const _: () = assert!(
    size_of::<DerivedK2v1MergeCombineRowsArgsRaw>() == 120
        && align_of::<DerivedK2v1MergeCombineRowsArgsRaw>() == 8
        && offset_of!(DerivedK2v1MergeCombineRowsArgsRaw, ld) == 104
        && offset_of!(DerivedK2v1MergeCombineRowsArgsRaw, n_kv_head) == 108
        && offset_of!(DerivedK2v1MergeCombineRowsArgsRaw, m_rows) == 112
        && offset_of!(DerivedK2v1MergeCombineRowsArgsRaw, pad) == 116
);

#[repr(C)]
struct DerivedK2v1MergeCombineArgsRaw {
    drv_m: *const c_void,
    drv_l: *const c_void,
    drv_v: *const c_void,
    ex_m: *const c_void,
    ex_l: *const c_void,
    ex_v: *const c_void,
    sinks: *const c_void,
    proj: *const c_void,
    out: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_pages: c_int,
    n_splits: c_int,
    exact_splits: c_int,
    head_base: c_int,
    ld: c_int,
    pad: c_int,
}

#[repr(C)]
struct DerivedK2v1MergeCombineHeadsArgsRaw {
    drv_m: *const c_void,
    drv_l: *const c_void,
    drv_v: *const c_void,
    ex_m: *const c_void,
    ex_l: *const c_void,
    ex_v: *const c_void,
    sinks: *const c_void,
    proj: *const c_void,
    out: *mut c_void,
    status: *mut c_void,
    head_dim: c_int,
    gqa_group: c_int,
    n_pages: c_int,
    n_splits: c_int,
    exact_splits: c_int,
    head_base: c_int,
    ld: c_int,
    n_kv_head: c_int,
    pad0: c_int,
    pad1: c_int,
}

const _: () = assert!(
    size_of::<DerivedK2v1ArgsRaw>() == 112
        && align_of::<DerivedK2v1ArgsRaw>() == 8
        && offset_of!(DerivedK2v1ArgsRaw, status) == 80
        && offset_of!(DerivedK2v1ArgsRaw, head_dim) == 88
        && offset_of!(DerivedK2v1ArgsRaw, scale) == 108
);
const _: () = assert!(
    size_of::<DerivedK2v1GqaArgsRaw>() == 128
        && align_of::<DerivedK2v1GqaArgsRaw>() == 8
        && offset_of!(DerivedK2v1GqaArgsRaw, status) == 80
        && offset_of!(DerivedK2v1GqaArgsRaw, head_dim) == 88
        && offset_of!(DerivedK2v1GqaArgsRaw, gqa_group) == 108
        && offset_of!(DerivedK2v1GqaArgsRaw, tile_g) == 112
        && offset_of!(DerivedK2v1GqaArgsRaw, n_pages) == 116
        && offset_of!(DerivedK2v1GqaArgsRaw, table_shared) == 120
        && offset_of!(DerivedK2v1GqaArgsRaw, scale) == 124
);
const _: () = assert!(
    size_of::<DerivedK2v1MergeArgsRaw>() == 64
        && align_of::<DerivedK2v1MergeArgsRaw>() == 8
        && offset_of!(DerivedK2v1MergeArgsRaw, status) == 32
        && offset_of!(DerivedK2v1MergeArgsRaw, head_dim) == 40
        && offset_of!(DerivedK2v1MergeArgsRaw, sink_logit) == 56
);
const _: () = assert!(
    size_of::<DerivedExactTailArgsRaw>() == 96
        && align_of::<DerivedExactTailArgsRaw>() == 8
        && offset_of!(DerivedExactTailArgsRaw, status) == 56
        && offset_of!(DerivedExactTailArgsRaw, head_dim) == 64
        && offset_of!(DerivedExactTailArgsRaw, n_splits) == 88
        && offset_of!(DerivedExactTailArgsRaw, scale) == 92
);
const _: () = assert!(
    size_of::<DerivedK2v1MergeCombineArgsRaw>() == 112
        && align_of::<DerivedK2v1MergeCombineArgsRaw>() == 8
        && offset_of!(DerivedK2v1MergeCombineArgsRaw, status) == 72
        && offset_of!(DerivedK2v1MergeCombineArgsRaw, head_dim) == 80
        && offset_of!(DerivedK2v1MergeCombineArgsRaw, exact_splits) == 96
        && offset_of!(DerivedK2v1MergeCombineArgsRaw, pad) == 108
);
const _: () = assert!(
    size_of::<DerivedK2v1GqaHeadsArgsRaw>() == 136
        && align_of::<DerivedK2v1GqaHeadsArgsRaw>() == 8
        && offset_of!(DerivedK2v1GqaHeadsArgsRaw, scale) == 124
        && offset_of!(DerivedK2v1GqaHeadsArgsRaw, n_kv_head) == 128
        && offset_of!(DerivedK2v1GqaHeadsArgsRaw, pad) == 132
);
const _: () = assert!(
    size_of::<DerivedK2v1MergeCombineHeadsArgsRaw>() == 120
        && align_of::<DerivedK2v1MergeCombineHeadsArgsRaw>() == 8
        && offset_of!(DerivedK2v1MergeCombineHeadsArgsRaw, ld) == 104
        && offset_of!(DerivedK2v1MergeCombineHeadsArgsRaw, n_kv_head) == 108
        && offset_of!(DerivedK2v1MergeCombineHeadsArgsRaw, pad0) == 112
        && offset_of!(DerivedK2v1MergeCombineHeadsArgsRaw, pad1) == 116
);

unsafe extern "C" {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "single-page reader retained for parity and benchmark tests"
        )
    )]
    #[link_name = "inference_cuda_derived_k2v1_attn_launch"]
    fn derived_k2v1_attn_launch_raw(
        args: *const DerivedK2v1ArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_attn_gqa_launch"]
    fn derived_k2v1_attn_gqa_launch_raw(
        args: *const DerivedK2v1GqaArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_attn_gqa_exact_launch"]
    fn derived_k2v1_attn_gqa_exact_launch_raw(
        args: *const DerivedK2v1GqaArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_attn_gqa_heads_launch"]
    fn derived_k2v1_attn_gqa_heads_launch_raw(
        args: *const DerivedK2v1GqaHeadsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_attn_gqa_heads_exact_launch"]
    fn derived_k2v1_attn_gqa_heads_exact_launch_raw(
        args: *const DerivedK2v1GqaHeadsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_prefill_gqa_launch"]
    fn derived_k2v1_prefill_gqa_launch_raw(
        args: *const DerivedK2v1PrefillGqaArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_prefill_gqa_exact_launch"]
    fn derived_k2v1_prefill_gqa_exact_launch_raw(
        args: *const DerivedK2v1PrefillGqaArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "standalone merge retained for parity and benchmark tests"
        )
    )]
    #[link_name = "inference_cuda_derived_k2v1_merge_launch"]
    fn derived_k2v1_merge_launch_raw(
        args: *const DerivedK2v1MergeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "linear exact-tail launcher retained for parity tests"
        )
    )]
    #[link_name = "inference_cuda_derived_exact_tail_launch"]
    fn derived_exact_tail_launch_raw(
        args: *const DerivedExactTailArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_exact_tail_ring_launch"]
    fn derived_exact_tail_ring_launch_raw(
        args: *const DerivedExactTailRingArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_merge_combine_launch"]
    fn derived_k2v1_merge_combine_launch_raw(
        args: *const DerivedK2v1MergeCombineArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_merge_combine_heads_launch"]
    fn derived_k2v1_merge_combine_heads_launch_raw(
        args: *const DerivedK2v1MergeCombineHeadsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_merge_combine_rows_launch"]
    fn derived_k2v1_merge_combine_rows_launch_raw(
        args: *const DerivedK2v1MergeCombineRowsArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_q_gram_launch"]
    fn derived_q_gram_launch_raw(
        args: *const DerivedQGramArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_kv_mu_launch"]
    fn derived_kv_mu_launch_raw(
        args: *const DerivedKvMuArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_kv_cov_launch"]
    fn derived_kv_cov_launch_raw(
        args: *const DerivedKvCovArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_v_shape_launch"]
    fn derived_v_shape_launch_raw(
        args: *const DerivedVShapeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_kv_pack_launch"]
    fn derived_kv_pack_launch_raw(
        args: *const DerivedKvPackArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_kv_fit_cov_launch"]
    fn derived_kv_fit_cov_launch_raw(
        args: *const DerivedKvFitCovArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_kv_finish_table_launch"]
    fn derived_kv_finish_table_launch_raw(
        args: *const DerivedKvFinishTableArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct DerivedKvFitCovDataRaw<'a> {
    pub(in crate::kernels::cuda) q_gram: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) mu_f64: RawRange<'a>,
    pub(in crate::kernels::cuda) cov_f64: RawRange<'a>,
    pub(in crate::kernels::cuda) ws_f64: RawRange<'a>,
    pub(in crate::kernels::cuda) ws_f32: RawRange<'a>,
    pub(in crate::kernels::cuda) mu_out: RawRange<'a>,
    pub(in crate::kernels::cuda) fwd_out: RawRange<'a>,
    pub(in crate::kernels::cuda) inv_out: RawRange<'a>,
    pub(in crate::kernels::cuda) sigma_out: RawRange<'a>,
    pub(in crate::kernels::cuda) gain_den_out: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) n_tok: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) is_v: c_int,
    pub(in crate::kernels::cuda) qcov_reg_eps: c_float,
}

pub(in crate::kernels::cuda) struct DerivedKvFinishTableDataRaw<'a> {
    pub(in crate::kernels::cuda) mu: RawRange<'a>,
    pub(in crate::kernels::cuda) inv: RawRange<'a>,
    pub(in crate::kernels::cuda) sigma: RawRange<'a>,
    pub(in crate::kernels::cuda) v_shape_sq: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) step_out: RawRange<'a>,
    pub(in crate::kernels::cuda) bits_out: RawRange<'a>,
    pub(in crate::kernels::cuda) perm_out: RawRange<'a>,
    pub(in crate::kernels::cuda) inv8_out: RawRange<'a>,
    pub(in crate::kernels::cuda) aux_out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) n_tok: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) v_splits: c_int,
    pub(in crate::kernels::cuda) is_v: c_int,
    pub(in crate::kernels::cuda) avg_bits: c_float,
    pub(in crate::kernels::cuda) uniform_bits: c_int,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedKvWindowInts {
    pub(in crate::kernels::cuda) first_row: c_int,
    pub(in crate::kernels::cuda) n_rows: c_int,
    pub(in crate::kernels::cuda) cache_rows: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) ring_mode: c_int,
}

pub(in crate::kernels::cuda) struct DerivedExactTailRingDataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) v_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) sink_k: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) sink_v: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) kv_len: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out_m: RawRange<'a>,
    pub(in crate::kernels::cuda) out_l: RawRange<'a>,
    pub(in crate::kernels::cuda) out_v: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedExactTailInts,
    pub(in crate::kernels::cuda) ring_mode: c_int,
    pub(in crate::kernels::cuda) p0: c_int,
    pub(in crate::kernels::cuda) m_rows: c_int,
}

pub(in crate::kernels::cuda) struct DerivedKvMuDataRaw<'a> {
    pub(in crate::kernels::cuda) kv_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) mu_out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedKvWindowInts,
}

pub(in crate::kernels::cuda) struct DerivedKvCovDataRaw<'a> {
    pub(in crate::kernels::cuda) kv_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) mu: RawRange<'a>,
    pub(in crate::kernels::cuda) cov_out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedKvWindowInts,
}

pub(in crate::kernels::cuda) struct DerivedVShapeDataRaw<'a> {
    pub(in crate::kernels::cuda) v_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) mu: RawRange<'a>,
    pub(in crate::kernels::cuda) fwd: RawRange<'a>,
    pub(in crate::kernels::cuda) gain_den: RawRange<'a>,
    pub(in crate::kernels::cuda) shape_sq_out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedKvWindowInts,
    pub(in crate::kernels::cuda) n_splits: c_int,
}

pub(in crate::kernels::cuda) struct DerivedKvPackDataRaw<'a> {
    pub(in crate::kernels::cuda) kv_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) mu: RawRange<'a>,
    pub(in crate::kernels::cuda) fwd: RawRange<'a>,
    pub(in crate::kernels::cuda) step: RawRange<'a>,
    pub(in crate::kernels::cuda) bits: RawRange<'a>,
    pub(in crate::kernels::cuda) perm: RawRange<'a>,
    pub(in crate::kernels::cuda) gain_den: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedKvWindowInts,
    pub(in crate::kernels::cuda) row_words: c_int,
    pub(in crate::kernels::cuda) is_v: c_int,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedQGramInts {
    pub(in crate::kernels::cuda) n_rows: c_int,
    pub(in crate::kernels::cuda) sample_cap: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) zero_first: c_int,
}

pub(in crate::kernels::cuda) struct DerivedQGramDataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) q_gram: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedQGramInts,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedExactTailInts {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) cache_rows: c_int,
    pub(in crate::kernels::cuda) sink_exact: c_int,
    pub(in crate::kernels::cuda) sealed_rows: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) scale: c_float,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "linear exact-tail raw data retained for parity tests"
    )
)]
pub(in crate::kernels::cuda) struct DerivedExactTailDataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) v_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) kv_len: RawRange<'a>,
    pub(in crate::kernels::cuda) out_m: RawRange<'a>,
    pub(in crate::kernels::cuda) out_l: RawRange<'a>,
    pub(in crate::kernels::cuda) out_v: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedExactTailInts,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1MergeCombineInts {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) n_pages: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) exact_splits: c_int,
    pub(in crate::kernels::cuda) head_base: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
}

pub(in crate::kernels::cuda) struct DerivedK2v1MergeCombineDataRaw<'a> {
    pub(in crate::kernels::cuda) drv_m: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) drv_l: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) drv_v: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) ex_m: RawRange<'a>,
    pub(in crate::kernels::cuda) ex_l: RawRange<'a>,
    pub(in crate::kernels::cuda) ex_v: RawRange<'a>,
    pub(in crate::kernels::cuda) sinks: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedK2v1MergeCombineInts,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1MergeInts {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) n_pages: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) sink_logit: c_float,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
pub(in crate::kernels::cuda) struct DerivedK2v1MergeDataRaw<'a> {
    pub(in crate::kernels::cuda) in_m: RawRange<'a>,
    pub(in crate::kernels::cuda) in_l: RawRange<'a>,
    pub(in crate::kernels::cuda) in_v: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedK2v1MergeInts,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1GqaInts {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) k_row_words: c_int,
    pub(in crate::kernels::cuda) v_row_words: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) tile_g: c_int,
    pub(in crate::kernels::cuda) n_pages: c_int,
    pub(in crate::kernels::cuda) table_shared: c_int,
    pub(in crate::kernels::cuda) scale: c_float,
}

pub(in crate::kernels::cuda) struct DerivedK2v1GqaDataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) k_inv8: RawRange<'a>,
    pub(in crate::kernels::cuda) k_aux: RawRange<'a>,
    pub(in crate::kernels::cuda) v_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) v_inv8: RawRange<'a>,
    pub(in crate::kernels::cuda) v_aux: RawRange<'a>,
    pub(in crate::kernels::cuda) out_m: RawRange<'a>,
    pub(in crate::kernels::cuda) out_l: RawRange<'a>,
    pub(in crate::kernels::cuda) out_v: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedK2v1GqaInts,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "single-page reader retained for parity and benchmark tests"
    )
)]
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1Ints {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) k_row_words: c_int,
    pub(in crate::kernels::cuda) v_row_words: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) scale: c_float,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "single-page reader retained for parity and benchmark tests"
    )
)]
pub(in crate::kernels::cuda) struct DerivedK2v1DataRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) k_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) k_inv8: RawRange<'a>,
    pub(in crate::kernels::cuda) k_aux: RawRange<'a>,
    pub(in crate::kernels::cuda) v_packed: RawRange<'a>,
    pub(in crate::kernels::cuda) v_inv8: RawRange<'a>,
    pub(in crate::kernels::cuda) v_aux: RawRange<'a>,
    pub(in crate::kernels::cuda) out_m: RawRange<'a>,
    pub(in crate::kernels::cuda) out_l: RawRange<'a>,
    pub(in crate::kernels::cuda) out_v: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: DerivedK2v1Ints,
}

fn size(n: c_int) -> Result<usize, DeviceFailure> {
    usize::try_from(n).map_err(|_| invalid_argument())
}

fn product(factors: &[usize]) -> Result<usize, DeviceFailure> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(invalid_argument)
}

fn fits_aligned(r: &RawRange<'_>, need: usize, align: usize) -> bool {
    r.bytes >= need && r.offset.is_multiple_of(align)
}

fn check_fits_all(checks: &[(&RawRange<'_>, usize, usize)]) -> Result<(), DeviceFailure> {
    for &(r, need, align) in checks {
        if !fits_aligned(r, need, align) {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

struct K2v1GqaSlots {
    slots: usize,
    tbl_pages: usize,
}

struct K2v1GqaDims {
    hd: usize,
    rows: usize,
    kw: usize,
    vw: usize,
    splits: usize,
    gqa: usize,
    slots: usize,
    tbl_pages: usize,
    hkv: usize,
}

struct K2v1GqaExtents {
    q: usize,
    kp: usize,
    vp: usize,
    inv: usize,
    aux: usize,
    sp: usize,
    out_v: usize,
}

fn k2v1_gqa_slots(
    n_pages: usize,
    hkv: usize,
    table_shared: c_int,
) -> Result<K2v1GqaSlots, DeviceFailure> {
    if hkv > 65_535 {
        return Err(invalid_argument());
    }
    let slots = product(&[n_pages, hkv])?;
    if slots > 65_535 || (hkv > 1 && table_shared != 0) {
        return Err(invalid_argument());
    }
    let tbl_pages = match table_shared {
        0 => slots,
        1 => 1,
        _ => return Err(invalid_argument()),
    };
    Ok(K2v1GqaSlots { slots, tbl_pages })
}

fn k2v1_gqa_dims(
    ints: DerivedK2v1GqaInts,
    n_kv_head: c_int,
    exact_k2v1: bool,
) -> Result<K2v1GqaDims, DeviceFailure> {
    let (hd, rows, kw, vw, splits, gqa, n_pages, hkv) = (
        size(ints.head_dim)?,
        size(ints.rows)?,
        size(ints.k_row_words)?,
        size(ints.v_row_words)?,
        size(ints.n_splits)?,
        size(ints.gqa_group)?,
        size(ints.n_pages)?,
        size(n_kv_head)?,
    );
    let page_slots = k2v1_gqa_slots(n_pages, hkv, ints.table_shared)?;
    if exact_k2v1 && (kw > 32 || vw > 32) {
        return Err(invalid_argument());
    }
    Ok(K2v1GqaDims {
        hd,
        rows,
        kw,
        vw,
        splits,
        gqa,
        slots: page_slots.slots,
        tbl_pages: page_slots.tbl_pages,
        hkv,
    })
}

fn k2v1_gqa_extents(d: &K2v1GqaDims) -> Result<K2v1GqaExtents, DeviceFailure> {
    let total_parts = product(&[d.slots, d.splits])?;
    let _ = product(&[total_parts, d.gqa])?;
    Ok(K2v1GqaExtents {
        q: product(&[d.hkv, d.gqa, d.hd, 4])?,
        kp: product(&[d.slots, d.rows, d.kw, 4])?,
        vp: product(&[d.slots, d.rows, d.vw, 4])?,
        inv: product(&[d.tbl_pages, d.hd, d.hd])?,
        aux: product(&[d.tbl_pages, 3, d.hd, 4])?,
        sp: product(&[total_parts, d.gqa, 4])?,
        out_v: product(&[total_parts, d.gqa, d.hd, 4])?,
    })
}

fn validate_k2v1_gqa_io(
    io: &DerivedK2v1GqaDataRaw<'_>,
    n_kv_head: c_int,
    exact_k2v1: bool,
) -> Result<(), DeviceFailure> {
    let d = k2v1_gqa_dims(io.ints, n_kv_head, exact_k2v1)?;
    let e = k2v1_gqa_extents(&d)?;
    check_fits_all(&[
        (&io.q, e.q, 4),
        (&io.k_packed, e.kp, 4),
        (&io.k_inv8, e.inv, 4),
        (&io.k_aux, e.aux, 4),
        (&io.v_packed, e.vp, 4),
        (&io.v_inv8, e.inv, 4),
        (&io.v_aux, e.aux, 4),
        (&io.out_m, e.sp, 4),
        (&io.out_l, e.sp, 4),
        (&io.out_v, e.out_v, 4),
        (&io.status, 4, 4),
    ])?;
    check_disjoint(
        &[
            Span::of(&io.q, e.q),
            Span::of(&io.k_packed, e.kp),
            Span::of(&io.k_inv8, e.inv),
            Span::of(&io.k_aux, e.aux),
            Span::of(&io.v_packed, e.vp),
            Span::of(&io.v_inv8, e.inv),
            Span::of(&io.v_aux, e.aux),
        ],
        &[
            Span::of(&io.out_m, e.sp),
            Span::of(&io.out_l, e.sp),
            Span::of(&io.out_v, e.out_v),
            Span::of(&io.status, 4),
        ],
    )
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "single-page reader retained for parity and benchmark tests"
    )
)]
pub(in crate::kernels::cuda) fn derived_k2v1_attn_launch(
    stream: &RawStream,
    io: DerivedK2v1DataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, rows, kw, vw, splits) = (
        size(i.head_dim)?,
        size(i.rows)?,
        size(i.k_row_words)?,
        size(i.v_row_words)?,
        size(i.n_splits)?,
    );
    let q_need = product(&[hd, 4])?;
    let kp_need = product(&[rows, kw, 4])?;
    let vp_need = product(&[rows, vw, 4])?;
    let inv_need = product(&[hd, hd])?;
    let aux_need = product(&[3, hd, 4])?;
    let sp_need = product(&[splits, 4])?;
    let out_v_need = product(&[splits, hd, 4])?;
    if !(fits_aligned(&io.q, q_need, 4)
        && fits_aligned(&io.k_packed, kp_need, 4)
        && fits_aligned(&io.k_inv8, inv_need, 4)
        && fits_aligned(&io.k_aux, aux_need, 4)
        && fits_aligned(&io.v_packed, vp_need, 4)
        && fits_aligned(&io.v_inv8, inv_need, 4)
        && fits_aligned(&io.v_aux, aux_need, 4)
        && fits_aligned(&io.out_m, sp_need, 4)
        && fits_aligned(&io.out_l, sp_need, 4)
        && fits_aligned(&io.out_v, out_v_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let writes = [
        Span::of(&io.out_m, sp_need),
        Span::of(&io.out_l, sp_need),
        Span::of(&io.out_v, out_v_need),
        Span::of(&io.status, 4),
    ];
    let reads = [
        Span::of(&io.q, q_need),
        Span::of(&io.k_packed, kp_need),
        Span::of(&io.k_inv8, inv_need),
        Span::of(&io.k_aux, aux_need),
        Span::of(&io.v_packed, vp_need),
        Span::of(&io.v_inv8, inv_need),
        Span::of(&io.v_aux, aux_need),
    ];
    for (wi, w) in writes.iter().enumerate() {
        if !reads.iter().all(|r| w.apart(r)) {
            return Err(invalid_argument());
        }
        for w2 in &writes[wi + 1..] {
            if !w.apart(w2) {
                return Err(invalid_argument());
            }
        }
    }
    let args = DerivedK2v1ArgsRaw {
        q: io.q.address().cast_const(),
        k_packed: io.k_packed.address().cast_const(),
        k_inv8: io.k_inv8.address().cast_const(),
        k_aux: io.k_aux.address().cast_const(),
        v_packed: io.v_packed.address().cast_const(),
        v_inv8: io.v_inv8.address().cast_const(),
        v_aux: io.v_aux.address().cast_const(),
        out_m: io.out_m.address(),
        out_l: io.out_l.address(),
        out_v: io.out_v.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        rows: i.rows,
        k_row_words: i.k_row_words,
        v_row_words: i.v_row_words,
        n_splits: i.n_splits,
        scale: i.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignment, and pairwise disjointness of all written ranges were proved above
    // and are rechecked by the C entry; allocations outlive queued work and `launch_on` holds the
    // dispatch guard.
    let status =
        unsafe { derived_k2v1_attn_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_k2v1_attn_gqa_heads_launch(
    stream: &RawStream,
    io: DerivedK2v1GqaDataRaw<'_>,
    n_kv_head: c_int,
    exact_k2v1: bool,
) -> Result<(), DeviceFailure> {
    validate_k2v1_gqa_io(&io, n_kv_head, exact_k2v1)?;
    let i = io.ints;
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-byte alignment, and pairwise disjointness of all written ranges were
    // proved by `validate_k2v1_gqa_io` and are rechecked by the C entry.
    let status = if n_kv_head == 1 {
        let args = DerivedK2v1GqaArgsRaw {
            q: io.q.address().cast_const(),
            k_packed: io.k_packed.address().cast_const(),
            k_inv8: io.k_inv8.address().cast_const(),
            k_aux: io.k_aux.address().cast_const(),
            v_packed: io.v_packed.address().cast_const(),
            v_inv8: io.v_inv8.address().cast_const(),
            v_aux: io.v_aux.address().cast_const(),
            out_m: io.out_m.address(),
            out_l: io.out_l.address(),
            out_v: io.out_v.address(),
            status: io.status.address(),
            head_dim: i.head_dim,
            rows: i.rows,
            k_row_words: i.k_row_words,
            v_row_words: i.v_row_words,
            n_splits: i.n_splits,
            gqa_group: i.gqa_group,
            tile_g: i.tile_g,
            n_pages: i.n_pages,
            table_shared: i.table_shared,
            scale: i.scale,
        };
        unsafe {
            if exact_k2v1 {
                derived_k2v1_attn_gqa_exact_launch_raw(
                    &raw const args,
                    stream.0.as_ptr(),
                    &mut stage,
                )
            } else {
                derived_k2v1_attn_gqa_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
            }
        }
    } else {
        let args = DerivedK2v1GqaHeadsArgsRaw {
            q: io.q.address().cast_const(),
            k_packed: io.k_packed.address().cast_const(),
            k_inv8: io.k_inv8.address().cast_const(),
            k_aux: io.k_aux.address().cast_const(),
            v_packed: io.v_packed.address().cast_const(),
            v_inv8: io.v_inv8.address().cast_const(),
            v_aux: io.v_aux.address().cast_const(),
            out_m: io.out_m.address(),
            out_l: io.out_l.address(),
            out_v: io.out_v.address(),
            status: io.status.address(),
            head_dim: i.head_dim,
            rows: i.rows,
            k_row_words: i.k_row_words,
            v_row_words: i.v_row_words,
            n_splits: i.n_splits,
            gqa_group: i.gqa_group,
            tile_g: i.tile_g,
            n_pages: i.n_pages,
            table_shared: i.table_shared,
            scale: i.scale,
            n_kv_head,
            pad: 0,
        };
        unsafe {
            if exact_k2v1 {
                derived_k2v1_attn_gqa_heads_exact_launch_raw(
                    &raw const args,
                    stream.0.as_ptr(),
                    &mut stage,
                )
            } else {
                derived_k2v1_attn_gqa_heads_launch_raw(
                    &raw const args,
                    stream.0.as_ptr(),
                    &mut stage,
                )
            }
        }
    };
    checked(status, stage)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
pub(in crate::kernels::cuda) fn derived_k2v1_merge_launch(
    stream: &RawStream,
    io: DerivedK2v1MergeDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, n_pages, n_splits) = (
        size(i.head_dim)?,
        size(i.gqa_group)?,
        size(i.n_pages)?,
        size(i.n_splits)?,
    );
    let total_parts = product(&[n_pages, n_splits])?;
    let m_need = product(&[total_parts, gqa, 4])?;
    let v_need = product(&[m_need, hd])?;
    let out_need = product(&[gqa, hd, 4])?;
    if !(fits_aligned(&io.in_m, m_need, 4)
        && fits_aligned(&io.in_l, m_need, 4)
        && fits_aligned(&io.in_v, v_need, 4)
        && fits_aligned(&io.out, out_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let writes = [Span::of(&io.out, out_need), Span::of(&io.status, 4)];
    let reads = [
        Span::of(&io.in_m, m_need),
        Span::of(&io.in_l, m_need),
        Span::of(&io.in_v, v_need),
    ];
    for (wi, w) in writes.iter().enumerate() {
        if !reads.iter().all(|r| w.apart(r)) {
            return Err(invalid_argument());
        }
        for w2 in &writes[wi + 1..] {
            if !w.apart(w2) {
                return Err(invalid_argument());
            }
        }
    }
    let args = DerivedK2v1MergeArgsRaw {
        in_m: io.in_m.address().cast_const(),
        in_l: io.in_l.address().cast_const(),
        in_v: io.in_v.address().cast_const(),
        out: io.out.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        gqa_group: i.gqa_group,
        n_pages: i.n_pages,
        n_splits: i.n_splits,
        sink_logit: i.sink_logit,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-byte alignment, and pairwise disjointness of all written ranges were
    // proved above and are rechecked by the C entry.
    let status =
        unsafe { derived_k2v1_merge_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "linear exact-tail launcher retained for parity tests"
    )
)]
pub(in crate::kernels::cuda) fn derived_exact_tail_launch(
    stream: &RawStream,
    io: DerivedExactTailDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, hkv, cache_rows, n_splits) = (
        size(i.head_dim)?,
        size(i.gqa_group)?,
        size(i.n_kv_head)?,
        size(i.cache_rows)?,
        size(i.n_splits)?,
    );
    if i.sink_exact < 0 || i.sealed_rows < 0 || !(1..=64).contains(&n_splits) || hkv > 65_535 {
        return Err(invalid_argument());
    }
    let q_need = product(&[hkv, gqa, hd, 4])?;
    let kv_need = product(&[cache_rows, hkv, hd, 2])?;
    let m_need = product(&[hkv, gqa, n_splits, 4])?;
    let v_need = product(&[m_need, hd])?;
    if !(fits_aligned(&io.q, q_need, 4)
        && fits_aligned(&io.k_cache, kv_need, 2)
        && fits_aligned(&io.v_cache, kv_need, 2)
        && fits_aligned(&io.kv_len, 4, 4)
        && fits_aligned(&io.out_m, m_need, 4)
        && fits_aligned(&io.out_l, m_need, 4)
        && fits_aligned(&io.out_v, v_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let writes = [
        Span::of(&io.out_m, m_need),
        Span::of(&io.out_l, m_need),
        Span::of(&io.out_v, v_need),
        Span::of(&io.status, 4),
    ];
    let reads = [
        Span::of(&io.q, q_need),
        Span::of(&io.k_cache, kv_need),
        Span::of(&io.v_cache, kv_need),
        Span::of(&io.kv_len, 4),
    ];
    for (wi, w) in writes.iter().enumerate() {
        if !reads.iter().all(|r| w.apart(r)) {
            return Err(invalid_argument());
        }
        for w2 in &writes[wi + 1..] {
            if !w.apart(w2) {
                return Err(invalid_argument());
            }
        }
    }
    let args = DerivedExactTailArgsRaw {
        q: io.q.address().cast_const(),
        k_cache: io.k_cache.address().cast_const(),
        v_cache: io.v_cache.address().cast_const(),
        kv_len: io.kv_len.address().cast_const(),
        out_m: io.out_m.address(),
        out_l: io.out_l.address(),
        out_v: io.out_v.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        gqa_group: i.gqa_group,
        n_kv_head: i.n_kv_head,
        cache_rows: i.cache_rows,
        sink_exact: i.sink_exact,
        sealed_rows: i.sealed_rows,
        n_splits: i.n_splits,
        scale: i.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness of all written ranges were proved above
    // and are rechecked by the C entry.
    let status =
        unsafe { derived_exact_tail_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

#[derive(Clone, Copy)]
struct MergeCombineDims {
    hd: usize,
    hg: usize,
    m: usize,
}

struct MergeCombineDrvPtrs {
    drv_m: *const c_void,
    drv_l: *const c_void,
    drv_v: *const c_void,
}

struct MergeCombinePtrs {
    drv: MergeCombineDrvPtrs,
    sinks: *const c_void,
    proj: *const c_void,
}

fn validate_merge_combine_drv<'a>(
    io: &DerivedK2v1MergeCombineDataRaw<'a>,
    dims: MergeCombineDims,
    reads: &mut Vec<Span<'a>>,
) -> Result<MergeCombineDrvPtrs, DeviceFailure> {
    let i = io.ints;
    if i.n_pages == 0 {
        if i.n_splits != 0 || io.drv_m.is_some() || io.drv_l.is_some() || io.drv_v.is_some() {
            return Err(invalid_argument());
        }
        return Ok(MergeCombineDrvPtrs {
            drv_m: std::ptr::null(),
            drv_l: std::ptr::null(),
            drv_v: std::ptr::null(),
        });
    }
    let (Some(dm), Some(dl), Some(dv)) = (&io.drv_m, &io.drv_l, &io.drv_v) else {
        return Err(invalid_argument());
    };
    let n_pages = size(i.n_pages)?;
    let n_splits = size(i.n_splits)?;
    let drv_m_need = product(&[dims.m, n_pages, dims.hg, n_splits, 4])?;
    let drv_v_need = product(&[drv_m_need, dims.hd])?;
    check_fits_all(&[
        (dm, drv_m_need, 4),
        (dl, drv_m_need, 4),
        (dv, drv_v_need, 4),
    ])?;
    reads.push(Span::of(dm, drv_m_need));
    reads.push(Span::of(dl, drv_m_need));
    reads.push(Span::of(dv, drv_v_need));
    Ok(MergeCombineDrvPtrs {
        drv_m: dm.address().cast_const(),
        drv_l: dl.address().cast_const(),
        drv_v: dv.address().cast_const(),
    })
}

fn validate_merge_combine_sinks<'a>(
    sinks: Option<&RawRange<'a>>,
    hg: usize,
    reads: &mut Vec<Span<'a>>,
) -> Result<*const c_void, DeviceFailure> {
    let Some(s) = sinks else {
        return Ok(std::ptr::null());
    };
    let need = product(&[hg, 4])?;
    if !fits_aligned(s, need, 4) {
        return Err(invalid_argument());
    }
    reads.push(Span::of(s, need));
    Ok(s.address().cast_const())
}

fn validate_merge_combine_proj<'a>(
    proj: Option<&RawRange<'a>>,
    ints: DerivedK2v1MergeCombineInts,
    dims: MergeCombineDims,
    reads: &mut Vec<Span<'a>>,
) -> Result<*const c_void, DeviceFailure> {
    let Some(p) = proj else {
        return Ok(std::ptr::null());
    };
    if ints.head_base < 0 || ints.ld < 0 {
        return Err(invalid_argument());
    }
    let head_base = size(ints.head_base)?;
    let ld = size(ints.ld)?;
    let need_ld = head_base
        .checked_add(dims.hg)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_mul(dims.hd))
        .ok_or_else(invalid_argument)?;
    if ld < need_ld {
        return Err(invalid_argument());
    }
    let p_need = product(&[dims.m, ld, 4])?;
    if !fits_aligned(p, p_need, 4) {
        return Err(invalid_argument());
    }
    reads.push(Span::of(p, p_need));
    Ok(p.address().cast_const())
}

fn validate_merge_combine_io(
    io: &DerivedK2v1MergeCombineDataRaw<'_>,
    ex_splits: usize,
    dims: MergeCombineDims,
) -> Result<MergeCombinePtrs, DeviceFailure> {
    let ex_m_need = product(&[dims.m, dims.hg, ex_splits, 4])?;
    let ex_v_need = product(&[ex_m_need, dims.hd])?;
    let out_need = product(&[dims.m, dims.hg, dims.hd, 4])?;
    check_fits_all(&[
        (&io.ex_m, ex_m_need, 4),
        (&io.ex_l, ex_m_need, 4),
        (&io.ex_v, ex_v_need, 4),
        (&io.out, out_need, 4),
        (&io.status, 4, 4),
    ])?;
    let mut reads = vec![
        Span::of(&io.ex_m, ex_m_need),
        Span::of(&io.ex_l, ex_m_need),
        Span::of(&io.ex_v, ex_v_need),
    ];
    let drv = validate_merge_combine_drv(io, dims, &mut reads)?;
    let sinks = validate_merge_combine_sinks(io.sinks.as_ref(), dims.hg, &mut reads)?;
    let proj = validate_merge_combine_proj(io.proj.as_ref(), io.ints, dims, &mut reads)?;
    check_disjoint(
        &reads,
        &[Span::of(&io.out, out_need), Span::of(&io.status, 4)],
    )?;
    Ok(MergeCombinePtrs { drv, sinks, proj })
}

pub(in crate::kernels::cuda) fn derived_k2v1_merge_combine_heads_launch(
    stream: &RawStream,
    io: DerivedK2v1MergeCombineDataRaw<'_>,
    n_kv_head: c_int,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, ex_splits, hkv) = (
        size(i.head_dim)?,
        size(i.gqa_group)?,
        size(i.exact_splits)?,
        size(n_kv_head)?,
    );
    if i.n_pages < 0 || i.n_splits < 0 || !(1..=64).contains(&ex_splits) || hkv > 65_535 {
        return Err(invalid_argument());
    }
    let hg = product(&[hkv, gqa])?;
    let ptrs = validate_merge_combine_io(&io, ex_splits, MergeCombineDims { hd, hg, m: 1 })?;
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-byte alignment, and pairwise disjointness of all written ranges were
    // proved by `validate_merge_combine_io` and are rechecked by the C entry.
    let status = if n_kv_head == 1 {
        let args = DerivedK2v1MergeCombineArgsRaw {
            drv_m: ptrs.drv.drv_m,
            drv_l: ptrs.drv.drv_l,
            drv_v: ptrs.drv.drv_v,
            ex_m: io.ex_m.address().cast_const(),
            ex_l: io.ex_l.address().cast_const(),
            ex_v: io.ex_v.address().cast_const(),
            sinks: ptrs.sinks,
            proj: ptrs.proj,
            out: io.out.address(),
            status: io.status.address(),
            head_dim: i.head_dim,
            gqa_group: i.gqa_group,
            n_pages: i.n_pages,
            n_splits: i.n_splits,
            exact_splits: i.exact_splits,
            head_base: i.head_base,
            ld: i.ld,
            pad: 0,
        };
        unsafe {
            derived_k2v1_merge_combine_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
        }
    } else {
        let args = DerivedK2v1MergeCombineHeadsArgsRaw {
            drv_m: ptrs.drv.drv_m,
            drv_l: ptrs.drv.drv_l,
            drv_v: ptrs.drv.drv_v,
            ex_m: io.ex_m.address().cast_const(),
            ex_l: io.ex_l.address().cast_const(),
            ex_v: io.ex_v.address().cast_const(),
            sinks: ptrs.sinks,
            proj: ptrs.proj,
            out: io.out.address(),
            status: io.status.address(),
            head_dim: i.head_dim,
            gqa_group: i.gqa_group,
            n_pages: i.n_pages,
            n_splits: i.n_splits,
            exact_splits: i.exact_splits,
            head_base: i.head_base,
            ld: i.ld,
            n_kv_head,
            pad0: 0,
            pad1: 0,
        };
        unsafe {
            derived_k2v1_merge_combine_heads_launch_raw(
                &raw const args,
                stream.0.as_ptr(),
                &mut stage,
            )
        }
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_q_gram_launch(
    stream: &RawStream,
    io: DerivedQGramDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (n_rows, hkv, gqa, hd) = (
        size(i.n_rows)?,
        size(i.n_kv_head)?,
        size(i.gqa_group)?,
        size(i.head_dim)?,
    );
    if !(0..=256).contains(&i.sample_cap)
        || !(0..=1).contains(&i.zero_first)
        || hkv > 65_535
        || !(1..=16).contains(&gqa)
        || !(32..=256).contains(&hd)
        || !hd.is_multiple_of(32)
    {
        return Err(invalid_argument());
    }
    let tri_len = hd * (hd + 1) / 2;
    let q_need = product(&[n_rows, hkv, gqa, hd, 4])?;
    let gram_need = product(&[hkv, tri_len, 8])?;
    if !(fits_aligned(&io.q, q_need, 4)
        && fits_aligned(&io.q_gram, gram_need, 8)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let q_span = Span::of(&io.q, q_need);
    let g_span = Span::of(&io.q_gram, gram_need);
    let s_span = Span::of(&io.status, 4);
    if !(g_span.apart(&q_span) && s_span.apart(&q_span) && g_span.apart(&s_span)) {
        return Err(invalid_argument());
    }
    let args = DerivedQGramArgsRaw {
        q: io.q.address().cast_const(),
        q_gram: io.q_gram.address(),
        status: io.status.address(),
        n_rows: i.n_rows,
        sample_cap: i.sample_cap,
        n_kv_head: i.n_kv_head,
        gqa_group: i.gqa_group,
        head_dim: i.head_dim,
        zero_first: i.zero_first,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments (q_gram 8-byte for double*), and pairwise disjointness were proved
    // above and are rechecked by the C entry.
    let status =
        unsafe { derived_q_gram_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_k2v1_prefill_gqa_launch(
    stream: &RawStream,
    io: DerivedK2v1GqaDataRaw<'_>,
    n_kv_head: c_int,
    m_rows: c_int,
    exact_k2v1: bool,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, rows, kw, vw, splits, gqa, n_pages, hkv, m) = (
        size(i.head_dim)?,
        size(i.rows)?,
        size(i.k_row_words)?,
        size(i.v_row_words)?,
        size(i.n_splits)?,
        size(i.gqa_group)?,
        size(i.n_pages)?,
        size(n_kv_head)?,
        size(m_rows)?,
    );
    let tile_g = size(i.tile_g)?;
    if !(1..=65_535).contains(&hkv)
        || !(1..=65_535).contains(&m)
        || !(1..=65_535).contains(&n_pages)
        || !matches!(tile_g, 2 | 4 | 8)
        || i.table_shared != 0
        || (exact_k2v1 && (kw > 32 || vw > 32))
    {
        return Err(invalid_argument());
    }
    let g_tiles = gqa.div_ceil(tile_g);
    if product(&[m, g_tiles])? > 65_535 {
        return Err(invalid_argument());
    }
    let slots = product(&[n_pages, hkv])?;
    let q_need = product(&[m, hkv, gqa, hd, 4])?;
    let kp_need = product(&[slots, rows, kw, 4])?;
    let vp_need = product(&[slots, rows, vw, 4])?;
    let inv_need = product(&[slots, hd, hd])?;
    let aux_need = product(&[slots, 3, hd, 4])?;
    let sp_need = product(&[m, hkv, gqa, splits, 4])?;
    let out_v_need = product(&[sp_need, hd])?;
    if !(fits_aligned(&io.q, q_need, 4)
        && fits_aligned(&io.k_packed, kp_need, 4)
        && fits_aligned(&io.k_inv8, inv_need, 4)
        && fits_aligned(&io.k_aux, aux_need, 4)
        && fits_aligned(&io.v_packed, vp_need, 4)
        && fits_aligned(&io.v_inv8, inv_need, 4)
        && fits_aligned(&io.v_aux, aux_need, 4)
        && fits_aligned(&io.out_m, sp_need, 4)
        && fits_aligned(&io.out_l, sp_need, 4)
        && fits_aligned(&io.out_v, out_v_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    check_disjoint(
        &[
            Span::of(&io.q, q_need),
            Span::of(&io.k_packed, kp_need),
            Span::of(&io.k_inv8, inv_need),
            Span::of(&io.k_aux, aux_need),
            Span::of(&io.v_packed, vp_need),
            Span::of(&io.v_inv8, inv_need),
            Span::of(&io.v_aux, aux_need),
        ],
        &[
            Span::of(&io.out_m, sp_need),
            Span::of(&io.out_l, sp_need),
            Span::of(&io.out_v, out_v_need),
            Span::of(&io.status, 4),
        ],
    )?;
    let args = DerivedK2v1PrefillGqaArgsRaw {
        q: io.q.address().cast_const(),
        k_packed: io.k_packed.address().cast_const(),
        k_inv8: io.k_inv8.address().cast_const(),
        k_aux: io.k_aux.address().cast_const(),
        v_packed: io.v_packed.address().cast_const(),
        v_inv8: io.v_inv8.address().cast_const(),
        v_aux: io.v_aux.address().cast_const(),
        out_m: io.out_m.address(),
        out_l: io.out_l.address(),
        out_v: io.out_v.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        rows: i.rows,
        k_row_words: i.k_row_words,
        v_row_words: i.v_row_words,
        n_splits: i.n_splits,
        gqa_group: i.gqa_group,
        tile_g: i.tile_g,
        n_pages: i.n_pages,
        n_kv_head,
        m_rows,
        scale: i.scale,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status = unsafe {
        if exact_k2v1 {
            derived_k2v1_prefill_gqa_exact_launch_raw(
                &raw const args,
                stream.0.as_ptr(),
                &mut stage,
            )
        } else {
            derived_k2v1_prefill_gqa_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
        }
    };
    checked(status, stage)
}

fn exact_tail_i32_bounds_ok(
    p0: c_int,
    m_rows: c_int,
    sink_exact: c_int,
    sealed_rows: c_int,
) -> bool {
    p0 >= -1
        && (p0 < 0 || p0.checked_add(m_rows).is_some())
        && sink_exact.checked_add(sealed_rows).is_some()
}

struct ExactTailRingDims {
    hd: usize,
    gqa: usize,
    hkv: usize,
    cache_rows: usize,
    n_splits: usize,
    m: usize,
}

struct ExactTailSinkPtrs {
    k: *const c_void,
    v: *const c_void,
}

struct ExactTailRingPtrs {
    kv_len: *const c_void,
    sink_k: *const c_void,
    sink_v: *const c_void,
}

fn validate_exact_tail_ring_dims(
    io: &DerivedExactTailRingDataRaw<'_>,
) -> Result<ExactTailRingDims, DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, hkv, cache_rows, n_splits, m) = (
        size(i.head_dim)?,
        size(i.gqa_group)?,
        size(i.n_kv_head)?,
        size(i.cache_rows)?,
        size(i.n_splits)?,
        size(io.m_rows)?,
    );
    if i.sink_exact < 0
        || i.sealed_rows < 0
        || !(1..=64).contains(&n_splits)
        || !(1..=65_535).contains(&hkv)
        || !(1..=65_535).contains(&m)
        || !(0..=1).contains(&io.ring_mode)
        || !exact_tail_i32_bounds_ok(io.p0, io.m_rows, i.sink_exact, i.sealed_rows)
    {
        return Err(invalid_argument());
    }
    Ok(ExactTailRingDims {
        hd,
        gqa,
        hkv,
        cache_rows,
        n_splits,
        m,
    })
}

fn validate_exact_tail_kv_len<'a>(
    kv_len: Option<&RawRange<'a>>,
    p0: c_int,
    m: usize,
    reads: &mut Vec<Span<'a>>,
) -> Result<*const c_void, DeviceFailure> {
    if p0 == -1 {
        let Some(kvl) = kv_len else {
            return Err(invalid_argument());
        };
        if m != 1 || !fits_aligned(kvl, 4, 4) {
            return Err(invalid_argument());
        }
        reads.push(Span::of(kvl, 4));
        Ok(kvl.address().cast_const())
    } else {
        if kv_len.is_some() {
            return Err(invalid_argument());
        }
        Ok(std::ptr::null())
    }
}

fn validate_exact_tail_sinks<'a>(
    io: &DerivedExactTailRingDataRaw<'a>,
    hkv: usize,
    hd: usize,
    reads: &mut Vec<Span<'a>>,
) -> Result<ExactTailSinkPtrs, DeviceFailure> {
    let i = io.ints;
    if io.ring_mode == 0 {
        if io.sink_k.is_some() || io.sink_v.is_some() {
            return Err(invalid_argument());
        }
        return Ok(ExactTailSinkPtrs {
            k: std::ptr::null(),
            v: std::ptr::null(),
        });
    }
    if let (Some(sk), Some(sv)) = (&io.sink_k, &io.sink_v) {
        let sink_rows = size(i.sink_exact)?;
        let sink_need = product(&[sink_rows, hkv, hd, 2])?;
        check_fits_all(&[(sk, sink_need, 2), (sv, sink_need, 2)])?;
        reads.push(Span::of(sk, sink_need));
        reads.push(Span::of(sv, sink_need));
        return Ok(ExactTailSinkPtrs {
            k: sk.address().cast_const(),
            v: sv.address().cast_const(),
        });
    }
    if (i.sink_exact > 0 && i.sealed_rows > 0) || (io.sink_k.is_some() != io.sink_v.is_some()) {
        return Err(invalid_argument());
    }
    Ok(ExactTailSinkPtrs {
        k: std::ptr::null(),
        v: std::ptr::null(),
    })
}

fn validate_exact_tail_ring_io(
    io: &DerivedExactTailRingDataRaw<'_>,
) -> Result<ExactTailRingPtrs, DeviceFailure> {
    let d = validate_exact_tail_ring_dims(io)?;
    let q_need = product(&[d.m, d.hkv, d.gqa, d.hd, 4])?;
    let kv_need = product(&[d.cache_rows, d.hkv, d.hd, 2])?;
    let m_need = product(&[d.m, d.hkv, d.gqa, d.n_splits, 4])?;
    let v_need = product(&[m_need, d.hd])?;
    check_fits_all(&[
        (&io.q, q_need, 4),
        (&io.k_cache, kv_need, 2),
        (&io.v_cache, kv_need, 2),
        (&io.out_m, m_need, 4),
        (&io.out_l, m_need, 4),
        (&io.out_v, v_need, 4),
        (&io.status, 4, 4),
    ])?;
    let mut reads = vec![
        Span::of(&io.q, q_need),
        Span::of(&io.k_cache, kv_need),
        Span::of(&io.v_cache, kv_need),
    ];
    let kv_len = validate_exact_tail_kv_len(io.kv_len.as_ref(), io.p0, d.m, &mut reads)?;
    let sinks = validate_exact_tail_sinks(io, d.hkv, d.hd, &mut reads)?;
    check_disjoint(
        &reads,
        &[
            Span::of(&io.out_m, m_need),
            Span::of(&io.out_l, m_need),
            Span::of(&io.out_v, v_need),
            Span::of(&io.status, 4),
        ],
    )?;
    Ok(ExactTailRingPtrs {
        kv_len,
        sink_k: sinks.k,
        sink_v: sinks.v,
    })
}

pub(in crate::kernels::cuda) fn derived_exact_tail_ring_launch(
    stream: &RawStream,
    io: DerivedExactTailRingDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let ptrs = validate_exact_tail_ring_io(&io)?;
    let i = io.ints;
    let args = DerivedExactTailRingArgsRaw {
        q: io.q.address().cast_const(),
        k_cache: io.k_cache.address().cast_const(),
        v_cache: io.v_cache.address().cast_const(),
        sink_k: ptrs.sink_k,
        sink_v: ptrs.sink_v,
        kv_len: ptrs.kv_len,
        out_m: io.out_m.address(),
        out_l: io.out_l.address(),
        out_v: io.out_v.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        gqa_group: i.gqa_group,
        n_kv_head: i.n_kv_head,
        cache_rows: i.cache_rows,
        sink_exact: i.sink_exact,
        sealed_rows: i.sealed_rows,
        n_splits: i.n_splits,
        ring_mode: io.ring_mode,
        p0: io.p0,
        m_rows: io.m_rows,
        scale: i.scale,
        pad: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified by
    // `validate_exact_tail_ring_io` and rechecked in C.
    let status = unsafe {
        derived_exact_tail_ring_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_k2v1_merge_combine_rows_launch(
    stream: &RawStream,
    io: DerivedK2v1MergeCombineDataRaw<'_>,
    n_kv_head: c_int,
    m_rows: c_int,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, ex_splits, hkv, m) = (
        size(i.head_dim)?,
        size(i.gqa_group)?,
        size(i.exact_splits)?,
        size(n_kv_head)?,
        size(m_rows)?,
    );
    if i.n_pages < 0
        || i.n_splits < 0
        || !(1..=64).contains(&ex_splits)
        || !(1..=65_535).contains(&hkv)
        || !(1..=65_535).contains(&m)
        || product(&[m, hkv])? > 65_535
    {
        return Err(invalid_argument());
    }
    let hg = product(&[hkv, gqa])?;
    let ptrs = validate_merge_combine_io(&io, ex_splits, MergeCombineDims { hd, hg, m })?;
    let args = DerivedK2v1MergeCombineRowsArgsRaw {
        drv_m: ptrs.drv.drv_m,
        drv_l: ptrs.drv.drv_l,
        drv_v: ptrs.drv.drv_v,
        ex_m: io.ex_m.address().cast_const(),
        ex_l: io.ex_l.address().cast_const(),
        ex_v: io.ex_v.address().cast_const(),
        sinks: ptrs.sinks,
        proj: ptrs.proj,
        out: io.out.address(),
        status: io.status.address(),
        head_dim: i.head_dim,
        gqa_group: i.gqa_group,
        n_pages: i.n_pages,
        n_splits: i.n_splits,
        exact_splits: i.exact_splits,
        head_base: i.head_base,
        ld: i.ld,
        n_kv_head,
        m_rows,
        pad: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified by
    // `validate_merge_combine_io` and rechecked in C.
    let status = unsafe {
        derived_k2v1_merge_combine_rows_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
    };
    checked(status, stage)
}

fn check_window(i: DerivedKvWindowInts) -> Result<(usize, usize, usize), DeviceFailure> {
    if i.first_row < 0 || i.n_rows < 1 || i.cache_rows < 1 || !(0..=1).contains(&i.ring_mode) {
        return Err(invalid_argument());
    }
    let (first, n_rows, cache_rows) = (size(i.first_row)?, size(i.n_rows)?, size(i.cache_rows)?);
    if i.ring_mode == 0 {
        if first.checked_add(n_rows).is_none_or(|end| end > cache_rows) {
            return Err(invalid_argument());
        }
    } else if n_rows > cache_rows {
        return Err(invalid_argument());
    }
    let (hkv, hd) = (size(i.n_kv_head)?, size(i.head_dim)?);
    if !(1..=65_535).contains(&hkv) || !(32..=256).contains(&hd) || !hd.is_multiple_of(32) {
        return Err(invalid_argument());
    }
    Ok((cache_rows, hkv, hd))
}

fn check_disjoint(reads: &[Span], writes: &[Span]) -> Result<(), DeviceFailure> {
    for (wi, w) in writes.iter().enumerate() {
        if !reads.iter().all(|r| w.apart(r)) {
            return Err(invalid_argument());
        }
        for w2 in &writes[wi + 1..] {
            if !w.apart(w2) {
                return Err(invalid_argument());
            }
        }
    }
    Ok(())
}

pub(in crate::kernels::cuda) fn derived_kv_mu_launch(
    stream: &RawStream,
    io: DerivedKvMuDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (cache_rows, hkv, hd) = check_window(io.ints)?;
    let kv_need = product(&[cache_rows, hkv, hd, 2])?;
    let mu_need = product(&[hkv, hd, 8])?;
    if !(fits_aligned(&io.kv_cache, kv_need, 2)
        && fits_aligned(&io.mu_out, mu_need, 8)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    check_disjoint(
        &[Span::of(&io.kv_cache, kv_need)],
        &[Span::of(&io.mu_out, mu_need), Span::of(&io.status, 4)],
    )?;
    let args = DerivedKvMuArgsRaw {
        kv_cache: io.kv_cache.address().cast_const(),
        mu_out: io.mu_out.address(),
        status: io.status.address(),
        first_row: io.ints.first_row,
        n_rows: io.ints.n_rows,
        cache_rows: io.ints.cache_rows,
        n_kv_head: io.ints.n_kv_head,
        head_dim: io.ints.head_dim,
        ring_mode: io.ints.ring_mode,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status =
        unsafe { derived_kv_mu_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_kv_cov_launch(
    stream: &RawStream,
    io: DerivedKvCovDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (cache_rows, hkv, hd) = check_window(io.ints)?;
    let kv_need = product(&[cache_rows, hkv, hd, 2])?;
    let mu_need = product(&[hkv, hd, 8])?;
    let cov_need = product(&[hkv, hd * (hd + 1) / 2, 8])?;
    if !(fits_aligned(&io.kv_cache, kv_need, 2)
        && fits_aligned(&io.mu, mu_need, 8)
        && fits_aligned(&io.cov_out, cov_need, 8)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    check_disjoint(
        &[Span::of(&io.kv_cache, kv_need), Span::of(&io.mu, mu_need)],
        &[Span::of(&io.cov_out, cov_need), Span::of(&io.status, 4)],
    )?;
    let args = DerivedKvCovArgsRaw {
        kv_cache: io.kv_cache.address().cast_const(),
        mu: io.mu.address().cast_const(),
        cov_out: io.cov_out.address(),
        status: io.status.address(),
        first_row: io.ints.first_row,
        n_rows: io.ints.n_rows,
        cache_rows: io.ints.cache_rows,
        n_kv_head: io.ints.n_kv_head,
        head_dim: io.ints.head_dim,
        ring_mode: io.ints.ring_mode,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status =
        unsafe { derived_kv_cov_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_v_shape_launch(
    stream: &RawStream,
    io: DerivedVShapeDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (cache_rows, hkv, hd) = check_window(io.ints)?;
    let n_splits = size(io.n_splits)?;
    if !(1..=64).contains(&n_splits) || io.n_splits > io.ints.n_rows {
        return Err(invalid_argument());
    }
    let kv_need = product(&[cache_rows, hkv, hd, 2])?;
    let mu_need = product(&[hkv, hd, 4])?;
    let fwd_need = product(&[hkv, hd, hd, 4])?;
    let gden_need = product(&[hkv, 4])?;
    let out_need = product(&[hkv, n_splits, hd, 8])?;
    if !(fits_aligned(&io.v_cache, kv_need, 2)
        && fits_aligned(&io.mu, mu_need, 4)
        && fits_aligned(&io.fwd, fwd_need, 4)
        && fits_aligned(&io.gain_den, gden_need, 4)
        && fits_aligned(&io.shape_sq_out, out_need, 8)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    check_disjoint(
        &[
            Span::of(&io.v_cache, kv_need),
            Span::of(&io.mu, mu_need),
            Span::of(&io.fwd, fwd_need),
            Span::of(&io.gain_den, gden_need),
        ],
        &[
            Span::of(&io.shape_sq_out, out_need),
            Span::of(&io.status, 4),
        ],
    )?;
    let args = DerivedVShapeArgsRaw {
        v_cache: io.v_cache.address().cast_const(),
        mu: io.mu.address().cast_const(),
        fwd: io.fwd.address().cast_const(),
        gain_den: io.gain_den.address().cast_const(),
        shape_sq_out: io.shape_sq_out.address(),
        status: io.status.address(),
        first_row: io.ints.first_row,
        n_rows: io.ints.n_rows,
        cache_rows: io.ints.cache_rows,
        n_kv_head: io.ints.n_kv_head,
        head_dim: io.ints.head_dim,
        n_splits: io.n_splits,
        ring_mode: io.ints.ring_mode,
        pad: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status =
        unsafe { derived_v_shape_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_kv_pack_launch(
    stream: &RawStream,
    io: DerivedKvPackDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (cache_rows, hkv, hd) = check_window(io.ints)?;
    let n_rows = size(io.ints.n_rows)?;
    let row_words = size(io.row_words)?;
    if n_rows > 65_535 || !(0..=1).contains(&io.is_v) {
        return Err(invalid_argument());
    }
    let kv_need = product(&[cache_rows, hkv, hd, 2])?;
    let mu_need = product(&[hkv, hd, 4])?;
    let fwd_need = product(&[hkv, hd, hd, 4])?;
    let bits_need = product(&[hkv, hd])?;
    let perm_need = product(&[hkv, hd, 2])?;
    let out_need = product(&[hkv, n_rows, row_words, 4])?;
    if !(fits_aligned(&io.kv_cache, kv_need, 2)
        && fits_aligned(&io.mu, mu_need, 4)
        && fits_aligned(&io.fwd, fwd_need, 4)
        && fits_aligned(&io.step, mu_need, 4)
        && fits_aligned(&io.bits, bits_need, 1)
        && fits_aligned(&io.perm, perm_need, 2)
        && fits_aligned(&io.out_packed, out_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let mut reads = vec![
        Span::of(&io.kv_cache, kv_need),
        Span::of(&io.mu, mu_need),
        Span::of(&io.fwd, fwd_need),
        Span::of(&io.step, mu_need),
        Span::of(&io.bits, bits_need),
        Span::of(&io.perm, perm_need),
    ];
    let gain_den_ptr = if io.is_v == 1 {
        let Some(gd) = &io.gain_den else {
            return Err(invalid_argument());
        };
        let gd_need = product(&[hkv, 4])?;
        if row_words < 2 || !fits_aligned(gd, gd_need, 4) {
            return Err(invalid_argument());
        }
        reads.push(Span::of(gd, gd_need));
        gd.address().cast_const()
    } else {
        if io.gain_den.is_some() || row_words < 1 {
            return Err(invalid_argument());
        }
        std::ptr::null()
    };
    check_disjoint(
        &reads,
        &[Span::of(&io.out_packed, out_need), Span::of(&io.status, 4)],
    )?;
    let args = DerivedKvPackArgsRaw {
        kv_cache: io.kv_cache.address().cast_const(),
        mu: io.mu.address().cast_const(),
        fwd: io.fwd.address().cast_const(),
        step: io.step.address().cast_const(),
        bits: io.bits.address().cast_const(),
        perm: io.perm.address().cast_const(),
        gain_den: gain_den_ptr,
        out_packed: io.out_packed.address(),
        status: io.status.address(),
        first_row: io.ints.first_row,
        n_rows: io.ints.n_rows,
        cache_rows: io.ints.cache_rows,
        n_kv_head: io.ints.n_kv_head,
        head_dim: io.ints.head_dim,
        row_words: io.row_words,
        is_v: io.is_v,
        ring_mode: io.ints.ring_mode,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status =
        unsafe { derived_kv_pack_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_kv_fit_cov_launch(
    stream: &RawStream,
    io: DerivedKvFitCovDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let n_tok = size(io.n_tok)?;
    let hkv = size(io.n_kv_head)?;
    let hd = size(io.head_dim)?;
    if n_tok < 1
        || !(1..=65_535).contains(&hkv)
        || !(32..=256).contains(&hd)
        || !hd.is_multiple_of(32)
        || !(0..=1).contains(&io.is_v)
        || !io.qcov_reg_eps.is_finite()
        || io.qcov_reg_eps <= 0.0
    {
        return Err(invalid_argument());
    }
    let tri_len = hd * (hd + 1) / 2;
    let mu64_need = product(&[hkv, hd, 8])?;
    let tri_need = product(&[hkv, tri_len, 8])?;
    let ws64_need = product(&[hkv, 3, hd, hd, 8])?;
    let ws32_need = product(&[hkv, 2, hd, hd, 4])?;
    let mu32_need = product(&[hkv, hd, 4])?;
    let mat32_need = product(&[hkv, hd, hd, 4])?;
    if !(fits_aligned(&io.mu_f64, mu64_need, 8)
        && fits_aligned(&io.cov_f64, tri_need, 8)
        && fits_aligned(&io.ws_f64, ws64_need, 8)
        && fits_aligned(&io.ws_f32, ws32_need, 4)
        && fits_aligned(&io.mu_out, mu32_need, 4)
        && fits_aligned(&io.fwd_out, mat32_need, 4)
        && fits_aligned(&io.inv_out, mat32_need, 4)
        && fits_aligned(&io.sigma_out, mu32_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let mut reads = vec![
        Span::of(&io.mu_f64, mu64_need),
        Span::of(&io.cov_f64, tri_need),
    ];
    let mut writes = vec![
        Span::of(&io.ws_f64, ws64_need),
        Span::of(&io.ws_f32, ws32_need),
        Span::of(&io.mu_out, mu32_need),
        Span::of(&io.fwd_out, mat32_need),
        Span::of(&io.inv_out, mat32_need),
        Span::of(&io.sigma_out, mu32_need),
        Span::of(&io.status, 4),
    ];
    let (has_q_gram, q_gram_ptr) = match &io.q_gram {
        Some(qg) => {
            if !fits_aligned(qg, tri_need, 8) {
                return Err(invalid_argument());
            }
            reads.push(Span::of(qg, tri_need));
            (1, qg.address().cast_const())
        }
        None => (0, std::ptr::null()),
    };
    let gain_den_ptr = if io.is_v == 1 {
        let Some(gd) = &io.gain_den_out else {
            return Err(invalid_argument());
        };
        let gd_need = product(&[hkv, 4])?;
        if !fits_aligned(gd, gd_need, 4) {
            return Err(invalid_argument());
        }
        writes.push(Span::of(gd, gd_need));
        gd.address()
    } else {
        if io.gain_den_out.is_some() {
            return Err(invalid_argument());
        }
        std::ptr::null_mut()
    };
    check_disjoint(&reads, &writes)?;
    let args = DerivedKvFitCovArgsRaw {
        q_gram: q_gram_ptr,
        mu_f64: io.mu_f64.address().cast_const(),
        cov_f64: io.cov_f64.address().cast_const(),
        ws_f64: io.ws_f64.address(),
        ws_f32: io.ws_f32.address(),
        mu_out: io.mu_out.address(),
        fwd_out: io.fwd_out.address(),
        inv_out: io.inv_out.address(),
        sigma_out: io.sigma_out.address(),
        gain_den_out: gain_den_ptr,
        status: io.status.address(),
        n_tok: io.n_tok,
        n_kv_head: io.n_kv_head,
        head_dim: io.head_dim,
        has_q_gram,
        is_v: io.is_v,
        qcov_reg_eps: io.qcov_reg_eps,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status =
        unsafe { derived_kv_fit_cov_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn derived_kv_finish_table_launch(
    stream: &RawStream,
    io: DerivedKvFinishTableDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let n_tok = size(io.n_tok)?;
    let hkv = size(io.n_kv_head)?;
    let hd = size(io.head_dim)?;
    if n_tok < 1
        || !(1..=65_535).contains(&hkv)
        || !(32..=256).contains(&hd)
        || !hd.is_multiple_of(32)
        || !(0..=1).contains(&io.is_v)
        || !(0..=1).contains(&io.uniform_bits)
        || !io.avg_bits.is_finite()
        || !(0.0..=8.0).contains(&io.avg_bits)
    {
        return Err(invalid_argument());
    }
    let mu_need = product(&[hkv, hd, 4])?;
    let inv_need = product(&[hkv, hd, hd, 4])?;
    let bits_need = product(&[hkv, hd])?;
    let perm_need = product(&[hkv, hd, 2])?;
    let inv8_need = product(&[hkv, hd, hd])?;
    let aux_need = product(&[hkv, 3, hd, 4])?;
    if !(fits_aligned(&io.mu, mu_need, 4)
        && fits_aligned(&io.inv, inv_need, 4)
        && fits_aligned(&io.sigma, mu_need, 4)
        && fits_aligned(&io.step_out, mu_need, 4)
        && fits_aligned(&io.bits_out, bits_need, 1)
        && fits_aligned(&io.perm_out, perm_need, 2)
        && fits_aligned(&io.inv8_out, inv8_need, 1)
        && fits_aligned(&io.aux_out, aux_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let mut reads = vec![Span::of(&io.mu, mu_need), Span::of(&io.inv, inv_need)];
    let v_shape_ptr = if io.is_v == 1 {
        let v_splits = size(io.v_splits)?;
        let Some(vs) = &io.v_shape_sq else {
            return Err(invalid_argument());
        };
        let vs_need = product(&[hkv, v_splits, hd, 8])?;
        if !(1..=64).contains(&v_splits) || !fits_aligned(vs, vs_need, 8) {
            return Err(invalid_argument());
        }
        reads.push(Span::of(vs, vs_need));
        vs.address().cast_const()
    } else {
        if io.v_shape_sq.is_some() || io.v_splits != 0 {
            return Err(invalid_argument());
        }
        std::ptr::null()
    };
    let writes = [
        Span::of(&io.sigma, mu_need),
        Span::of(&io.step_out, mu_need),
        Span::of(&io.bits_out, bits_need),
        Span::of(&io.perm_out, perm_need),
        Span::of(&io.inv8_out, inv8_need),
        Span::of(&io.aux_out, aux_need),
        Span::of(&io.status, 4),
    ];
    check_disjoint(&reads, &writes)?;
    let args = DerivedKvFinishTableArgsRaw {
        mu: io.mu.address().cast_const(),
        inv: io.inv.address().cast_const(),
        sigma: io.sigma.address(),
        v_shape_sq: v_shape_ptr,
        step_out: io.step_out.address(),
        bits_out: io.bits_out.address(),
        perm_out: io.perm_out.address(),
        inv8_out: io.inv8_out.address(),
        aux_out: io.aux_out.address(),
        status: io.status.address(),
        n_tok: io.n_tok,
        n_kv_head: io.n_kv_head,
        head_dim: io.head_dim,
        v_splits: io.v_splits,
        is_v: io.is_v,
        avg_bits: io.avg_bits,
        uniform_bits: io.uniform_bits,
        pad: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, alignments, and pairwise disjointness verified above and rechecked in C.
    let status = unsafe {
        derived_kv_finish_table_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
    };
    checked(status, stage)
}
