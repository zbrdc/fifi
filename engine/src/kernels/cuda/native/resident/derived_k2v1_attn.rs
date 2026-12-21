//! Raw FFI to `native/resident/derived_k2v1_attn.cu` (`derived_k2v1_attn.h`).
//!
//! Safety invariants:
//! - Called only through `CudaContext::launch_on` on the owning thread under the dispatch guard.
//! - Sizes, 4-byte alignment (including `i8` tables for `char4` vector loads), and disjointness of written ranges
//!   (`out_m`, `out_l`, `out_v`, `status`) from every read/other range are proved before calling C.
//! - Allocations outlive queued work because `inference_cuda_free` synchronizes before `cudaFree`.
//! - All `extern "C"` declarations and `repr(C)` structs stay private to this module.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged code-domain DerivedStore K2V1 reader pending serving integration"
    )
)]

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

unsafe extern "C" {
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
    #[link_name = "inference_cuda_derived_k2v1_merge_launch"]
    fn derived_k2v1_merge_launch_raw(
        args: *const DerivedK2v1MergeArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1MergeInts {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) gqa_group: c_int,
    pub(in crate::kernels::cuda) n_pages: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) sink_logit: c_float,
}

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

#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct DerivedK2v1Ints {
    pub(in crate::kernels::cuda) head_dim: c_int,
    pub(in crate::kernels::cuda) rows: c_int,
    pub(in crate::kernels::cuda) k_row_words: c_int,
    pub(in crate::kernels::cuda) v_row_words: c_int,
    pub(in crate::kernels::cuda) n_splits: c_int,
    pub(in crate::kernels::cuda) scale: c_float,
}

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
