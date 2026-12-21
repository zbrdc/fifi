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

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "single-page reader retained for parity and benchmark tests"
    )
)]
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

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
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
    #[link_name = "inference_cuda_derived_exact_tail_launch"]
    fn derived_exact_tail_launch_raw(
        args: *const DerivedExactTailArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_k2v1_merge_combine_launch"]
    fn derived_k2v1_merge_combine_launch_raw(
        args: *const DerivedK2v1MergeCombineArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_derived_q_gram_launch"]
    fn derived_q_gram_launch_raw(
        args: *const DerivedQGramArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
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

pub(in crate::kernels::cuda) fn derived_k2v1_attn_gqa_launch(
    stream: &RawStream,
    io: DerivedK2v1GqaDataRaw<'_>,
    exact_k2v1: bool,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, rows, kw, vw, splits, gqa, n_pages) = (
        size(i.head_dim)?,
        size(i.rows)?,
        size(i.k_row_words)?,
        size(i.v_row_words)?,
        size(i.n_splits)?,
        size(i.gqa_group)?,
        size(i.n_pages)?,
    );
    let tbl_pages = match i.table_shared {
        0 => n_pages,
        1 => 1,
        _ => return Err(invalid_argument()),
    };
    let total_parts = product(&[n_pages, splits])?;
    let _ = product(&[total_parts, gqa])?;
    let q_need = product(&[gqa, hd, 4])?;
    let kp_need = product(&[n_pages, rows, kw, 4])?;
    let vp_need = product(&[n_pages, rows, vw, 4])?;
    let inv_need = product(&[tbl_pages, hd, hd])?;
    let aux_need = product(&[tbl_pages, 3, hd, 4])?;
    let sp_need = product(&[total_parts, gqa, 4])?;
    let out_v_need = product(&[total_parts, gqa, hd, 4])?;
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
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-byte alignment, and pairwise disjointness of all written ranges were
    // proved above and are rechecked by the C entry.
    let status = unsafe {
        if exact_k2v1 {
            derived_k2v1_attn_gqa_exact_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
        } else {
            derived_k2v1_attn_gqa_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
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

pub(in crate::kernels::cuda) fn derived_k2v1_merge_combine_launch(
    stream: &RawStream,
    io: DerivedK2v1MergeCombineDataRaw<'_>,
) -> Result<(), DeviceFailure> {
    let i = io.ints;
    let (hd, gqa, ex_splits) = (size(i.head_dim)?, size(i.gqa_group)?, size(i.exact_splits)?);
    if i.n_pages < 0 || i.n_splits < 0 || !(1..=64).contains(&ex_splits) {
        return Err(invalid_argument());
    }
    let ex_m_need = product(&[gqa, ex_splits, 4])?;
    let ex_v_need = product(&[ex_m_need, hd])?;
    let out_need = product(&[gqa, hd, 4])?;
    if !(fits_aligned(&io.ex_m, ex_m_need, 4)
        && fits_aligned(&io.ex_l, ex_m_need, 4)
        && fits_aligned(&io.ex_v, ex_v_need, 4)
        && fits_aligned(&io.out, out_need, 4)
        && fits_aligned(&io.status, 4, 4))
    {
        return Err(invalid_argument());
    }
    let mut reads = vec![
        Span::of(&io.ex_m, ex_m_need),
        Span::of(&io.ex_l, ex_m_need),
        Span::of(&io.ex_v, ex_v_need),
    ];
    let (drv_m_ptr, drv_l_ptr, drv_v_ptr) = if i.n_pages == 0 {
        if i.n_splits != 0 || io.drv_m.is_some() || io.drv_l.is_some() || io.drv_v.is_some() {
            return Err(invalid_argument());
        }
        (std::ptr::null(), std::ptr::null(), std::ptr::null())
    } else {
        let (Some(dm), Some(dl), Some(dv)) = (&io.drv_m, &io.drv_l, &io.drv_v) else {
            return Err(invalid_argument());
        };
        let n_pages = size(i.n_pages)?;
        let n_splits = size(i.n_splits)?;
        let drv_m_need = product(&[n_pages, gqa, n_splits, 4])?;
        let drv_v_need = product(&[drv_m_need, hd])?;
        if !(fits_aligned(dm, drv_m_need, 4)
            && fits_aligned(dl, drv_m_need, 4)
            && fits_aligned(dv, drv_v_need, 4))
        {
            return Err(invalid_argument());
        }
        reads.push(Span::of(dm, drv_m_need));
        reads.push(Span::of(dl, drv_m_need));
        reads.push(Span::of(dv, drv_v_need));
        (
            dm.address().cast_const(),
            dl.address().cast_const(),
            dv.address().cast_const(),
        )
    };
    let sinks_ptr = match &io.sinks {
        Some(s) => {
            let need = product(&[gqa, 4])?;
            if !fits_aligned(s, need, 4) {
                return Err(invalid_argument());
            }
            reads.push(Span::of(s, need));
            s.address().cast_const()
        }
        None => std::ptr::null(),
    };
    let proj_ptr = match &io.proj {
        Some(p) => {
            if i.head_base < 0 || i.ld < 0 {
                return Err(invalid_argument());
            }
            let head_base = usize::try_from(i.head_base).map_err(|_| invalid_argument())?;
            let ld = usize::try_from(i.ld).map_err(|_| invalid_argument())?;
            let need_ld = head_base
                .checked_add(gqa)
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| v.checked_mul(hd))
                .ok_or_else(invalid_argument)?;
            if ld < need_ld {
                return Err(invalid_argument());
            }
            let p_need = product(&[ld, 4])?;
            if !fits_aligned(p, p_need, 4) {
                return Err(invalid_argument());
            }
            reads.push(Span::of(p, p_need));
            p.address().cast_const()
        }
        None => std::ptr::null(),
    };
    let writes = [Span::of(&io.out, out_need), Span::of(&io.status, 4)];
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
    let args = DerivedK2v1MergeCombineArgsRaw {
        drv_m: drv_m_ptr,
        drv_l: drv_l_ptr,
        drv_v: drv_v_ptr,
        ex_m: io.ex_m.address().cast_const(),
        ex_l: io.ex_l.address().cast_const(),
        ex_v: io.ex_v.address().cast_const(),
        sinks: sinks_ptr,
        proj: proj_ptr,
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
    let mut stage = STAGE_NONE;
    // SAFETY: sizes, 4-byte alignment, and pairwise disjointness of all written ranges were
    // proved above and are rechecked by the C entry.
    let status = unsafe {
        derived_k2v1_merge_combine_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage)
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
