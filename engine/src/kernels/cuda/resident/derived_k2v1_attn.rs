//! Safe launch wrapper for the native CUDA code-domain `DerivedStore` `K2V1` attention reader.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::derived_k2v1_attn::{
    DerivedExactTailDataRaw, DerivedExactTailInts, DerivedExactTailRingDataRaw, DerivedK2v1DataRaw,
    DerivedK2v1GqaDataRaw, DerivedK2v1GqaInts, DerivedK2v1Ints, DerivedK2v1MergeCombineDataRaw,
    DerivedK2v1MergeCombineInts, DerivedK2v1MergeDataRaw, DerivedK2v1MergeInts,
    DerivedKvCovDataRaw, DerivedKvFinishTableDataRaw, DerivedKvFitCovDataRaw, DerivedKvMuDataRaw,
    DerivedKvPackDataRaw, DerivedKvWindowInts, DerivedQGramDataRaw, DerivedQGramInts,
    DerivedVShapeDataRaw, derived_exact_tail_launch, derived_exact_tail_ring_launch,
    derived_k2v1_attn_gqa_heads_launch, derived_k2v1_attn_launch,
    derived_k2v1_merge_combine_heads_launch, derived_k2v1_merge_combine_rows_launch,
    derived_k2v1_merge_launch, derived_k2v1_prefill_gqa_launch, derived_kv_cov_launch,
    derived_kv_finish_table_launch, derived_kv_fit_cov_launch, derived_kv_mu_launch,
    derived_kv_pack_launch, derived_q_gram_launch, derived_v_shape_launch,
};

pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 256;
pub(crate) const MAX_SPLITS: usize = 256;
pub(crate) const MAX_EXACT_SPLITS: usize = 64;
pub(crate) const MAX_GQA_GROUP: usize = 16;
pub(crate) const MAX_GQA_PAGES: usize = 65_535;

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedKvWindowShape {
    pub(crate) first_row: usize,
    pub(crate) n_rows: usize,
    pub(crate) cache_rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) ring_mode: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedQGramShape {
    pub(crate) n_rows: usize,
    pub(crate) sample_cap: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) gqa_group: usize,
    pub(crate) head_dim: usize,
    pub(crate) zero_first: bool,
}

pub(crate) struct DerivedQGramData<'a> {
    pub(crate) q: DeviceRange<'a>,
    pub(crate) q_gram: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedExactTailShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) cache_rows: usize,
    pub(crate) sink_exact: usize,
    pub(crate) sealed_rows: usize,
    pub(crate) n_splits: usize,
    pub(crate) scale: f32,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "linear exact-tail wrapper retained for parity tests"
    )
)]
pub(crate) struct DerivedExactTailData<'a> {
    pub(crate) q: DeviceRange<'a>,
    pub(crate) k_cache: DeviceRange<'a>,
    pub(crate) v_cache: DeviceRange<'a>,
    pub(crate) kv_len: DeviceRange<'a>,
    pub(crate) out_m: DeviceRange<'a>,
    pub(crate) out_l: DeviceRange<'a>,
    pub(crate) out_v: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1MergeCombineShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_pages: usize,
    pub(crate) n_splits: usize,
    pub(crate) exact_splits: usize,
    pub(crate) head_base: usize,
    pub(crate) ld: usize,
}

pub(crate) struct DerivedK2v1MergeCombineData<'a> {
    pub(crate) drv_m: Option<DeviceRange<'a>>,
    pub(crate) drv_l: Option<DeviceRange<'a>>,
    pub(crate) drv_v: Option<DeviceRange<'a>>,
    pub(crate) ex_m: DeviceRange<'a>,
    pub(crate) ex_l: DeviceRange<'a>,
    pub(crate) ex_v: DeviceRange<'a>,
    pub(crate) sinks: Option<DeviceRange<'a>>,
    pub(crate) proj: Option<DeviceRange<'a>>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1MergeShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_pages: usize,
    pub(crate) n_splits: usize,
    pub(crate) sink_logit: f32,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone merge retained for parity and benchmark tests"
    )
)]
pub(crate) struct DerivedK2v1MergeData<'a> {
    pub(crate) in_m: DeviceRange<'a>,
    pub(crate) in_l: DeviceRange<'a>,
    pub(crate) in_v: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1GqaShape {
    pub(crate) head_dim: usize,
    pub(crate) rows: usize,
    pub(crate) k_row_words: usize,
    pub(crate) v_row_words: usize,
    pub(crate) n_splits: usize,
    pub(crate) gqa_group: usize,
    pub(crate) tile_g: usize,
    pub(crate) scale: f32,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "single-page reader retained for parity and benchmark tests"
    )
)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1Shape {
    pub(crate) head_dim: usize,
    pub(crate) rows: usize,
    pub(crate) k_row_words: usize,
    pub(crate) v_row_words: usize,
    pub(crate) n_splits: usize,
    pub(crate) scale: f32,
}

pub(crate) struct DerivedK2v1Data<'a> {
    pub(crate) q: DeviceRange<'a>,
    pub(crate) k_packed: DeviceRange<'a>,
    pub(crate) k_inv8: DeviceRange<'a>,
    pub(crate) k_aux: DeviceRange<'a>,
    pub(crate) v_packed: DeviceRange<'a>,
    pub(crate) v_inv8: DeviceRange<'a>,
    pub(crate) v_aux: DeviceRange<'a>,
    pub(crate) out_m: DeviceRange<'a>,
    pub(crate) out_l: DeviceRange<'a>,
    pub(crate) out_v: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

fn rule(detail: &str) -> EngError {
    EngError::BadRequest(format!("derived_k2v1_attn: {detail}"))
}

fn to_int(v: usize) -> Result<c_int, EngError> {
    c_int::try_from(v).map_err(|_| rule("integer argument exceeds i32::MAX"))
}

fn exact_tail_i32_bounds_ok(
    p0: Option<usize>,
    m_rows: usize,
    has_kv_len: bool,
    sink_exact: usize,
    sealed_rows: usize,
) -> bool {
    let p_ok = match p0 {
        None => m_rows == 1 && has_kv_len,
        Some(p) => {
            !has_kv_len
                && p.checked_add(m_rows)
                    .is_some_and(|s| s <= i32::MAX as usize)
        }
    };
    let s_ok = sink_exact
        .checked_add(sealed_rows)
        .is_some_and(|s| s <= i32::MAX as usize);
    p_ok && s_ok
}

impl CudaContext {
    /// Launches `shape.n_splits` blocks evaluating one fitted `(K, V)` `DerivedPage` pair strictly
    /// in the packed code domain using the `V`-transform linearity identity.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "single-page reader retained for parity and benchmark tests"
        )
    )]
    pub(crate) fn derived_k2v1_attn(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1Shape,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || shape.rows == 0
            || shape.k_row_words == 0
            || shape.v_row_words < 2
            || !(1..=MAX_SPLITS.min(shape.rows)).contains(&shape.n_splits)
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_k2v1_attn shape"));
        }
        let q_bytes = shape.head_dim * 4;
        let kp_bytes = shape
            .rows
            .checked_mul(shape.k_row_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("k_packed span overflow"))?;
        let vp_bytes = shape
            .rows
            .checked_mul(shape.v_row_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("v_packed span overflow"))?;
        let inv_bytes = shape.head_dim * shape.head_dim;
        let aux_bytes = 3 * shape.head_dim * 4;
        let sp_bytes = shape.n_splits * 4;
        let out_v_bytes = shape.n_splits * shape.head_dim * 4;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("k_packed", &data.k_packed, kp_bytes, 4)?;
        require_fit("k_inv8", &data.k_inv8, inv_bytes, 4)?;
        require_fit("k_aux", &data.k_aux, aux_bytes, 4)?;
        require_fit("v_packed", &data.v_packed, vp_bytes, 4)?;
        require_fit("v_inv8", &data.v_inv8, inv_bytes, 4)?;
        require_fit("v_aux", &data.v_aux, aux_bytes, 4)?;
        require_fit("out_m", &data.out_m, sp_bytes, 4)?;
        require_fit("out_l", &data.out_l, sp_bytes, 4)?;
        require_fit("out_v", &data.out_v, out_v_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;

        let writes = [
            Claim::of("out_m", &data.out_m, sp_bytes),
            Claim::of("out_l", &data.out_l, sp_bytes),
            Claim::of("out_v", &data.out_v, out_v_bytes),
            Claim::of("status", &data.status, 4),
        ];
        let reads = [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("k_packed", &data.k_packed, kp_bytes),
            Claim::of("k_inv8", &data.k_inv8, inv_bytes),
            Claim::of("k_aux", &data.k_aux, aux_bytes),
            Claim::of("v_packed", &data.v_packed, vp_bytes),
            Claim::of("v_inv8", &data.v_inv8, inv_bytes),
            Claim::of("v_aux", &data.v_aux, aux_bytes),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1DataRaw {
            q: self.raw_range(&data.q)?,
            k_packed: self.raw_range(&data.k_packed)?,
            k_inv8: self.raw_range(&data.k_inv8)?,
            k_aux: self.raw_range(&data.k_aux)?,
            v_packed: self.raw_range(&data.v_packed)?,
            v_inv8: self.raw_range(&data.v_inv8)?,
            v_aux: self.raw_range(&data.v_aux)?,
            out_m: self.raw_range(&data.out_m)?,
            out_l: self.raw_range(&data.out_l)?,
            out_v: self.raw_range(&data.out_v)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1Ints {
                head_dim: to_int(shape.head_dim)?,
                rows: to_int(shape.rows)?,
                k_row_words: to_int(shape.k_row_words)?,
                v_row_words: to_int(shape.v_row_words)?,
                n_splits: to_int(shape.n_splits)?,
                scale: shape.scale,
            },
        };
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_attn_launch(raw_stream, raw)
        })
    }

    /// Evaluates `shape.gqa_group` (`1..=16`) query heads sharing one fitted `(K, V)` `DerivedPage`
    /// in tiles of `shape.tile_g` (`2`, `4`, or `8`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "single-page convenience wrapper retained for parity tests"
        )
    )]
    pub(crate) fn derived_k2v1_attn_gqa(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1GqaShape,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_pages(stream, shape, 1, true, data)
    }

    /// Evaluates `n_pages` contiguous fitted `(K, V)` `DerivedPage`s in one 3-D launch
    /// (`blockIdx.z = page_idx`), sharing transform tables when `table_shared` is `true` or
    /// indexing per-page tables when `false`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "convenience wrapper retained for parity tests")
    )]
    pub(crate) fn derived_k2v1_attn_gqa_pages(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1GqaShape,
        n_pages: usize,
        table_shared: bool,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_pages_with_mode(
            stream,
            shape,
            n_pages,
            table_shared,
            false,
            data,
        )
    }

    /// Like [`Self::derived_k2v1_attn_gqa_pages`], dispatching the compile-time specialized
    /// exact `K=2b, V=1b` 4-row contiguous ILP4 kernel when `exact_k2v1` is `true` (which
    /// raises `status |= 4` fail-closed on any non-uniform page).
    pub(crate) fn derived_k2v1_attn_gqa_pages_with_mode(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1GqaShape,
        n_pages: usize,
        table_shared: bool,
        exact_k2v1: bool,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_heads_with_mode(
            stream,
            shape,
            n_pages,
            1,
            table_shared,
            exact_k2v1,
            data,
        )
    }

    /// Batches `n_pages * n_kv_head` `[page][kvh]` slices in one 3-D launch
    /// (`grid.z = n_pages * n_kv_head <= 65_535`). Requires `table_shared == false` when
    /// `n_kv_head > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_k2v1_attn_gqa_heads_with_mode(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1GqaShape,
        n_pages: usize,
        n_kv_head: usize,
        table_shared: bool,
        exact_k2v1: bool,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || shape.rows == 0
            || shape.k_row_words == 0
            || shape.v_row_words < 2
            || !(1..=MAX_SPLITS.min(shape.rows)).contains(&shape.n_splits)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !matches!(shape.tile_g, 2 | 4 | 8)
            || !(1..=MAX_GQA_PAGES).contains(&n_pages)
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || (n_kv_head > 1 && table_shared)
            || (exact_k2v1 && (shape.k_row_words > 32 || shape.v_row_words > 32))
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_k2v1_attn_gqa shape"));
        }
        let slots = n_pages
            .checked_mul(n_kv_head)
            .ok_or_else(|| rule("slot count overflow"))?;
        if slots > MAX_GQA_PAGES {
            return Err(rule("n_pages * n_kv_head exceeds MAX_GQA_PAGES (65535)"));
        }
        let total_parts = slots
            .checked_mul(shape.n_splits)
            .ok_or_else(|| rule("part count overflow"))?;
        let _ = to_int(
            total_parts
                .checked_mul(shape.gqa_group)
                .ok_or_else(|| rule("split index overflow"))?,
        )?;
        let tbl_pages = if table_shared { 1 } else { slots };
        let q_bytes = n_kv_head
            .checked_mul(shape.gqa_group)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("q span overflow"))?;
        let kp_bytes = shape
            .rows
            .checked_mul(shape.k_row_words)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_mul(slots))
            .ok_or_else(|| rule("k_packed span overflow"))?;
        let vp_bytes = shape
            .rows
            .checked_mul(shape.v_row_words)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_mul(slots))
            .ok_or_else(|| rule("v_packed span overflow"))?;
        let inv_bytes = (shape.head_dim * shape.head_dim)
            .checked_mul(tbl_pages)
            .ok_or_else(|| rule("inv8 span overflow"))?;
        let aux_bytes = (3 * shape.head_dim * 4)
            .checked_mul(tbl_pages)
            .ok_or_else(|| rule("aux span overflow"))?;
        let sp_bytes = total_parts
            .checked_mul(shape.gqa_group)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("split span overflow"))?;
        let out_v_bytes = sp_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("out_v span overflow"))?;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("k_packed", &data.k_packed, kp_bytes, 4)?;
        require_fit("k_inv8", &data.k_inv8, inv_bytes, 4)?;
        require_fit("k_aux", &data.k_aux, aux_bytes, 4)?;
        require_fit("v_packed", &data.v_packed, vp_bytes, 4)?;
        require_fit("v_inv8", &data.v_inv8, inv_bytes, 4)?;
        require_fit("v_aux", &data.v_aux, aux_bytes, 4)?;
        require_fit("out_m", &data.out_m, sp_bytes, 4)?;
        require_fit("out_l", &data.out_l, sp_bytes, 4)?;
        require_fit("out_v", &data.out_v, out_v_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;

        let writes = [
            Claim::of("out_m", &data.out_m, sp_bytes),
            Claim::of("out_l", &data.out_l, sp_bytes),
            Claim::of("out_v", &data.out_v, out_v_bytes),
            Claim::of("status", &data.status, 4),
        ];
        let reads = [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("k_packed", &data.k_packed, kp_bytes),
            Claim::of("k_inv8", &data.k_inv8, inv_bytes),
            Claim::of("k_aux", &data.k_aux, aux_bytes),
            Claim::of("v_packed", &data.v_packed, vp_bytes),
            Claim::of("v_inv8", &data.v_inv8, inv_bytes),
            Claim::of("v_aux", &data.v_aux, aux_bytes),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1GqaDataRaw {
            q: self.raw_range(&data.q)?,
            k_packed: self.raw_range(&data.k_packed)?,
            k_inv8: self.raw_range(&data.k_inv8)?,
            k_aux: self.raw_range(&data.k_aux)?,
            v_packed: self.raw_range(&data.v_packed)?,
            v_inv8: self.raw_range(&data.v_inv8)?,
            v_aux: self.raw_range(&data.v_aux)?,
            out_m: self.raw_range(&data.out_m)?,
            out_l: self.raw_range(&data.out_l)?,
            out_v: self.raw_range(&data.out_v)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1GqaInts {
                head_dim: to_int(shape.head_dim)?,
                rows: to_int(shape.rows)?,
                k_row_words: to_int(shape.k_row_words)?,
                v_row_words: to_int(shape.v_row_words)?,
                n_splits: to_int(shape.n_splits)?,
                gqa_group: to_int(shape.gqa_group)?,
                tile_g: to_int(shape.tile_g)?,
                n_pages: to_int(n_pages)?,
                table_shared: c_int::from(table_shared),
                scale: shape.scale,
            },
        };
        let hkv_i = to_int(n_kv_head)?;
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_attn_gqa_heads_launch(raw_stream, raw, hkv_i, exact_k2v1)
        })
    }

    /// Reduces `[n_pages][gqa_group][n_splits]` `(in_m, in_l, in_v)` partials into normalized
    /// `[gqa_group][head_dim]` outputs on device via the 2-D 8-warp division-free merge kernel.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "standalone merge retained for parity and benchmark tests"
        )
    )]
    pub(crate) fn derived_k2v1_merge(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1MergeShape,
        data: DerivedK2v1MergeData<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || shape.n_pages == 0
            || shape.n_splits == 0
            || shape.sink_logit.is_nan()
            || shape.sink_logit == f32::INFINITY
        {
            return Err(rule("invalid derived_k2v1_merge shape"));
        }
        let total_parts = shape
            .n_pages
            .checked_mul(shape.n_splits)
            .ok_or_else(|| rule("merge part count overflow"))?;
        let _ = to_int(
            total_parts
                .checked_mul(shape.gqa_group)
                .ok_or_else(|| rule("merge index overflow"))?,
        )?;
        let m_bytes = total_parts
            .checked_mul(shape.gqa_group)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge in_m span overflow"))?;
        let v_bytes = m_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("merge in_v span overflow"))?;
        let out_bytes = shape
            .gqa_group
            .checked_mul(shape.head_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge out span overflow"))?;
        require_fit("in_m", &data.in_m, m_bytes, 4)?;
        require_fit("in_l", &data.in_l, m_bytes, 4)?;
        require_fit("in_v", &data.in_v, v_bytes, 4)?;
        require_fit("out", &data.out, out_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;

        let writes = [
            Claim::of("out", &data.out, out_bytes),
            Claim::of("status", &data.status, 4),
        ];
        let reads = [
            Claim::of("in_m", &data.in_m, m_bytes),
            Claim::of("in_l", &data.in_l, m_bytes),
            Claim::of("in_v", &data.in_v, v_bytes),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1MergeDataRaw {
            in_m: self.raw_range(&data.in_m)?,
            in_l: self.raw_range(&data.in_l)?,
            in_v: self.raw_range(&data.in_v)?,
            out: self.raw_range(&data.out)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1MergeInts {
                head_dim: to_int(shape.head_dim)?,
                gqa_group: to_int(shape.gqa_group)?,
                n_pages: to_int(shape.n_pages)?,
                n_splits: to_int(shape.n_splits)?,
                sink_logit: shape.sink_logit,
            },
        };
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_merge_launch(raw_stream, raw)
        })
    }

    /// Evaluates exact FP16 `sink` (`[0..sink_exact)`) and `tail`
    /// (`[sink_exact + sealed_rows..kv_len)`) rows across all `n_kv_head` KV heads in one
    /// device-`kv_len` launch (`sealed_rows == 0` selects exact-only `[0..kv_len)`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "linear exact-tail wrapper retained for parity tests"
        )
    )]
    pub(crate) fn derived_exact_tail(
        &self,
        stream: &DeviceStream,
        shape: DerivedExactTailShape,
        data: DerivedExactTailData<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !(1..=MAX_GQA_PAGES).contains(&shape.n_kv_head)
            || shape.cache_rows == 0
            || !(1..=MAX_EXACT_SPLITS).contains(&shape.n_splits)
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_exact_tail shape"));
        }
        let q_bytes = shape
            .n_kv_head
            .checked_mul(shape.gqa_group)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("exact tail q span overflow"))?;
        let kv_bytes = shape
            .cache_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("exact tail kv span overflow"))?;
        let m_bytes = shape
            .n_kv_head
            .checked_mul(shape.gqa_group)
            .and_then(|v| v.checked_mul(shape.n_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("exact tail out_m span overflow"))?;
        let v_bytes = m_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("exact tail out_v span overflow"))?;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("k_cache", &data.k_cache, kv_bytes, 2)?;
        require_fit("v_cache", &data.v_cache, kv_bytes, 2)?;
        require_fit("kv_len", &data.kv_len, 4, 4)?;
        require_fit("out_m", &data.out_m, m_bytes, 4)?;
        require_fit("out_l", &data.out_l, m_bytes, 4)?;
        require_fit("out_v", &data.out_v, v_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let writes = [
            Claim::of("out_m", &data.out_m, m_bytes),
            Claim::of("out_l", &data.out_l, m_bytes),
            Claim::of("out_v", &data.out_v, v_bytes),
            Claim::of("status", &data.status, 4),
        ];
        let reads = [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("k_cache", &data.k_cache, kv_bytes),
            Claim::of("v_cache", &data.v_cache, kv_bytes),
            Claim::of("kv_len", &data.kv_len, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedExactTailDataRaw {
            q: self.raw_range(&data.q)?,
            k_cache: self.raw_range(&data.k_cache)?,
            v_cache: self.raw_range(&data.v_cache)?,
            kv_len: self.raw_range(&data.kv_len)?,
            out_m: self.raw_range(&data.out_m)?,
            out_l: self.raw_range(&data.out_l)?,
            out_v: self.raw_range(&data.out_v)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedExactTailInts {
                head_dim: to_int(shape.head_dim)?,
                gqa_group: to_int(shape.gqa_group)?,
                n_kv_head: to_int(shape.n_kv_head)?,
                cache_rows: to_int(shape.cache_rows)?,
                sink_exact: to_int(shape.sink_exact)?,
                sealed_rows: to_int(shape.sealed_rows)?,
                n_splits: to_int(shape.n_splits)?,
                scale: shape.scale,
            },
        };
        self.launch_on(stream, move |raw_stream| {
            derived_exact_tail_launch(raw_stream, raw)
        })
    }

    /// Merges one KV head's derived page partials (`n_pages >= 0`) with its exact `sink + tail`
    /// partials, optional learned `sinks`, and optional `sigmoid(gate)` entirely on device.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "single-head wrapper retained for parity tests")
    )]
    pub(crate) fn derived_k2v1_merge_combine(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1MergeCombineShape,
        data: DerivedK2v1MergeCombineData<'_>,
    ) -> Result<(), EngError> {
        self.derived_k2v1_merge_combine_heads(stream, shape, 1, data)
    }

    /// Merges `[n_pages][n_kv_head][gqa_group][n_splits]` derived partials with
    /// `[n_kv_head][gqa_group][exact_splits]` exact partials across all KV heads in one launch.
    pub(crate) fn derived_k2v1_merge_combine_heads(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1MergeCombineShape,
        n_kv_head: usize,
        data: DerivedK2v1MergeCombineData<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || !(1..=MAX_EXACT_SPLITS).contains(&shape.exact_splits)
        {
            return Err(rule("invalid derived_k2v1_merge_combine shape"));
        }
        let hg = n_kv_head
            .checked_mul(shape.gqa_group)
            .ok_or_else(|| rule("merge_combine head count overflow"))?;
        let ex_m_bytes = hg
            .checked_mul(shape.exact_splits)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine ex_m span overflow"))?;
        let ex_v_bytes = ex_m_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("merge_combine ex_v span overflow"))?;
        let out_bytes = hg
            .checked_mul(shape.head_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine out span overflow"))?;
        require_fit("ex_m", &data.ex_m, ex_m_bytes, 4)?;
        require_fit("ex_l", &data.ex_l, ex_m_bytes, 4)?;
        require_fit("ex_v", &data.ex_v, ex_v_bytes, 4)?;
        require_fit("out", &data.out, out_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let mut reads = vec![
            Claim::of("ex_m", &data.ex_m, ex_m_bytes),
            Claim::of("ex_l", &data.ex_l, ex_m_bytes),
            Claim::of("ex_v", &data.ex_v, ex_v_bytes),
        ];
        let (drv_m, drv_l, drv_v) = if shape.n_pages == 0 {
            if shape.n_splits != 0
                || data.drv_m.is_some()
                || data.drv_l.is_some()
                || data.drv_v.is_some()
            {
                return Err(rule("n_pages=0 requires n_splits=0 and null drv buffers"));
            }
            (None, None, None)
        } else {
            if !(1..=MAX_SPLITS).contains(&shape.n_splits) {
                return Err(rule("n_splits must be in 1..=256 when n_pages > 0"));
            }
            let (Some(dm), Some(dl), Some(dv)) = (data.drv_m, data.drv_l, data.drv_v) else {
                return Err(rule("n_pages > 0 requires drv_m, drv_l, drv_v"));
            };
            let drv_m_bytes = shape
                .n_pages
                .checked_mul(hg)
                .and_then(|v| v.checked_mul(shape.n_splits))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| rule("merge_combine drv_m span overflow"))?;
            let drv_v_bytes = drv_m_bytes
                .checked_mul(shape.head_dim)
                .ok_or_else(|| rule("merge_combine drv_v span overflow"))?;
            require_fit("drv_m", &dm, drv_m_bytes, 4)?;
            require_fit("drv_l", &dl, drv_m_bytes, 4)?;
            require_fit("drv_v", &dv, drv_v_bytes, 4)?;
            reads.push(Claim::of("drv_m", &dm, drv_m_bytes));
            reads.push(Claim::of("drv_l", &dl, drv_m_bytes));
            reads.push(Claim::of("drv_v", &dv, drv_v_bytes));
            (
                Some(self.raw_range(&dm)?),
                Some(self.raw_range(&dl)?),
                Some(self.raw_range(&dv)?),
            )
        };
        let sinks = match data.sinks {
            Some(s) => {
                let bytes = hg
                    .checked_mul(4)
                    .ok_or_else(|| rule("merge_combine sinks span overflow"))?;
                require_fit("sinks", &s, bytes, 4)?;
                reads.push(Claim::of("sinks", &s, bytes));
                Some(self.raw_range(&s)?)
            }
            None => None,
        };
        let proj = match data.proj {
            Some(p) => {
                let need_ld = shape
                    .head_base
                    .checked_add(hg)
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| v.checked_mul(shape.head_dim))
                    .ok_or_else(|| rule("merge_combine ld overflow"))?;
                if shape.ld < need_ld {
                    return Err(rule("merge_combine ld smaller than head slice gate span"));
                }
                let bytes = shape
                    .ld
                    .checked_mul(4)
                    .ok_or_else(|| rule("merge_combine proj span overflow"))?;
                require_fit("proj", &p, bytes, 4)?;
                reads.push(Claim::of("proj", &p, bytes));
                Some(self.raw_range(&p)?)
            }
            None => None,
        };
        let writes = [
            Claim::of("out", &data.out, out_bytes),
            Claim::of("status", &data.status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1MergeCombineDataRaw {
            drv_m,
            drv_l,
            drv_v,
            ex_m: self.raw_range(&data.ex_m)?,
            ex_l: self.raw_range(&data.ex_l)?,
            ex_v: self.raw_range(&data.ex_v)?,
            sinks,
            proj,
            out: self.raw_range(&data.out)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1MergeCombineInts {
                head_dim: to_int(shape.head_dim)?,
                gqa_group: to_int(shape.gqa_group)?,
                n_pages: to_int(shape.n_pages)?,
                n_splits: to_int(shape.n_splits)?,
                exact_splits: to_int(shape.exact_splits)?,
                head_base: to_int(shape.head_base)?,
                ld: to_int(shape.ld)?,
            },
        };
        let hkv_i = to_int(n_kv_head)?;
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_merge_combine_heads_launch(raw_stream, raw, hkv_i)
        })
    }

    /// Accumulates per-KV-head causal `Q^T Q` symmetric upper triangles (`[n_kv_head][D*(D+1)/2]`
    /// in `f64`) strictly on device without host readback during prefill.
    pub(crate) fn derived_q_gram(
        &self,
        stream: &DeviceStream,
        shape: DerivedQGramShape,
        data: DerivedQGramData<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if shape.n_rows == 0
            || shape.sample_cap > 256
            || shape.n_kv_head == 0
            || shape.n_kv_head > MAX_GQA_PAGES
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
        {
            return Err(rule("invalid derived_q_gram shape"));
        }
        let tri_len = shape.head_dim * (shape.head_dim + 1) / 2;
        let q_bytes = shape
            .n_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.gqa_group))
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("derived_q_gram q span overflow"))?;
        let gram_bytes = shape
            .n_kv_head
            .checked_mul(tri_len)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| rule("derived_q_gram q_gram span overflow"))?;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("q_gram", &data.q_gram, gram_bytes, 8)?;
        require_fit("status", &data.status, 4, 4)?;
        let cq = Claim::of("q", &data.q, q_bytes);
        let cg = Claim::of("q_gram", &data.q_gram, gram_bytes);
        let cs = Claim::of("status", &data.status, 4);
        require_apart(&cg, &cq)?;
        require_apart(&cs, &cq)?;
        require_apart(&cg, &cs)?;
        let raw = DerivedQGramDataRaw {
            q: self.raw_range(&data.q)?,
            q_gram: self.raw_range(&data.q_gram)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedQGramInts {
                n_rows: to_int(shape.n_rows)?,
                sample_cap: to_int(shape.sample_cap)?,
                n_kv_head: to_int(shape.n_kv_head)?,
                gqa_group: to_int(shape.gqa_group)?,
                head_dim: to_int(shape.head_dim)?,
                zero_first: c_int::from(shape.zero_first),
            },
        };
        self.launch_on(stream, move |raw_stream| {
            derived_q_gram_launch(raw_stream, raw)
        })
    }

    fn check_kv_window(
        shape: DerivedKvWindowShape,
    ) -> Result<(DerivedKvWindowInts, usize, usize, usize), EngError> {
        let range_bad = if shape.ring_mode {
            shape.n_rows > shape.cache_rows
        } else {
            shape
                .first_row
                .checked_add(shape.n_rows)
                .is_none_or(|end| end > shape.cache_rows)
        };
        if shape.n_rows == 0
            || shape.cache_rows == 0
            || range_bad
            || shape.n_kv_head == 0
            || shape.n_kv_head > MAX_GQA_PAGES
            || !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
        {
            return Err(rule("invalid derived kv window shape"));
        }
        let kv_bytes = shape
            .cache_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("kv_cache span overflow"))?;
        let mu_f64_bytes = shape
            .n_kv_head
            .checked_mul(shape.head_dim)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| rule("mu span overflow"))?;
        let tri_len = shape.head_dim * (shape.head_dim + 1) / 2;
        let cov_bytes = shape
            .n_kv_head
            .checked_mul(tri_len)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| rule("cov span overflow"))?;
        let ints = DerivedKvWindowInts {
            first_row: to_int(shape.first_row)?,
            n_rows: to_int(shape.n_rows)?,
            cache_rows: to_int(shape.cache_rows)?,
            n_kv_head: to_int(shape.n_kv_head)?,
            head_dim: to_int(shape.head_dim)?,
            ring_mode: c_int::from(shape.ring_mode),
        };
        Ok((ints, kv_bytes, mu_f64_bytes, cov_bytes))
    }

    /// Evaluates sealed `[n_pages][n_kv_head]` derived pages for `m_rows` query rows,
    /// accumulating online-softmax partials directly across `n_pages` (`O(1)` VRAM in `n_pages`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_k2v1_prefill_gqa(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1GqaShape,
        n_pages: usize,
        n_kv_head: usize,
        m_rows: usize,
        exact_k2v1: bool,
        data: DerivedK2v1Data<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || shape.rows == 0
            || shape.k_row_words == 0
            || shape.v_row_words < 2
            || !(1..=MAX_SPLITS.min(shape.rows)).contains(&shape.n_splits)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !matches!(shape.tile_g, 2 | 4 | 8)
            || !(1..=MAX_GQA_PAGES).contains(&n_pages)
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || !(1..=MAX_GQA_PAGES).contains(&m_rows)
            || (exact_k2v1 && (shape.k_row_words > 32 || shape.v_row_words > 32))
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_k2v1_prefill_gqa shape"));
        }
        let g_tiles = shape.gqa_group.div_ceil(shape.tile_g);
        if m_rows
            .checked_mul(g_tiles)
            .is_none_or(|v| v > MAX_GQA_PAGES)
        {
            return Err(rule("m_rows * g_tiles exceeds MAX_GQA_PAGES"));
        }
        let slots = n_pages
            .checked_mul(n_kv_head)
            .ok_or_else(|| rule("prefill slot count overflow"))?;
        let q_bytes = m_rows
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(shape.gqa_group))
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("prefill q span overflow"))?;
        let kp_bytes = slots
            .checked_mul(shape.rows)
            .and_then(|v| v.checked_mul(shape.k_row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("prefill k_packed span overflow"))?;
        let vp_bytes = slots
            .checked_mul(shape.rows)
            .and_then(|v| v.checked_mul(shape.v_row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("prefill v_packed span overflow"))?;
        let inv_bytes = slots
            .checked_mul(shape.head_dim * shape.head_dim)
            .ok_or_else(|| rule("prefill inv8 span overflow"))?;
        let aux_bytes = slots
            .checked_mul(3 * shape.head_dim * 4)
            .ok_or_else(|| rule("prefill aux span overflow"))?;
        let sp_bytes = m_rows
            .checked_mul(n_kv_head)
            .and_then(|v| v.checked_mul(shape.gqa_group))
            .and_then(|v| v.checked_mul(shape.n_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("prefill partial span overflow"))?;
        let out_v_bytes = sp_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("prefill out_v span overflow"))?;
        require_fit("q", &data.q, q_bytes, 4)?;
        require_fit("k_packed", &data.k_packed, kp_bytes, 4)?;
        require_fit("k_inv8", &data.k_inv8, inv_bytes, 4)?;
        require_fit("k_aux", &data.k_aux, aux_bytes, 4)?;
        require_fit("v_packed", &data.v_packed, vp_bytes, 4)?;
        require_fit("v_inv8", &data.v_inv8, inv_bytes, 4)?;
        require_fit("v_aux", &data.v_aux, aux_bytes, 4)?;
        require_fit("out_m", &data.out_m, sp_bytes, 4)?;
        require_fit("out_l", &data.out_l, sp_bytes, 4)?;
        require_fit("out_v", &data.out_v, out_v_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let writes = [
            Claim::of("out_m", &data.out_m, sp_bytes),
            Claim::of("out_l", &data.out_l, sp_bytes),
            Claim::of("out_v", &data.out_v, out_v_bytes),
            Claim::of("status", &data.status, 4),
        ];
        let reads = [
            Claim::of("q", &data.q, q_bytes),
            Claim::of("k_packed", &data.k_packed, kp_bytes),
            Claim::of("k_inv8", &data.k_inv8, inv_bytes),
            Claim::of("k_aux", &data.k_aux, aux_bytes),
            Claim::of("v_packed", &data.v_packed, vp_bytes),
            Claim::of("v_inv8", &data.v_inv8, inv_bytes),
            Claim::of("v_aux", &data.v_aux, aux_bytes),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1GqaDataRaw {
            q: self.raw_range(&data.q)?,
            k_packed: self.raw_range(&data.k_packed)?,
            k_inv8: self.raw_range(&data.k_inv8)?,
            k_aux: self.raw_range(&data.k_aux)?,
            v_packed: self.raw_range(&data.v_packed)?,
            v_inv8: self.raw_range(&data.v_inv8)?,
            v_aux: self.raw_range(&data.v_aux)?,
            out_m: self.raw_range(&data.out_m)?,
            out_l: self.raw_range(&data.out_l)?,
            out_v: self.raw_range(&data.out_v)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1GqaInts {
                head_dim: to_int(shape.head_dim)?,
                rows: to_int(shape.rows)?,
                k_row_words: to_int(shape.k_row_words)?,
                v_row_words: to_int(shape.v_row_words)?,
                n_splits: to_int(shape.n_splits)?,
                gqa_group: to_int(shape.gqa_group)?,
                tile_g: to_int(shape.tile_g)?,
                n_pages: to_int(n_pages)?,
                table_shared: 0,
                scale: shape.scale,
            },
        };
        let (hkv_i, m_i) = (to_int(n_kv_head)?, to_int(m_rows)?);
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_prefill_gqa_launch(raw_stream, raw, hkv_i, m_i, exact_k2v1)
        })
    }

    /// Evaluates exact FP16 `sink` (separate `sink_k`/`sink_v` in ring mode) and wrapped
    /// `tail` rows for decode (`p0 = None`, device `kv_len`) or prefill (`p0 = Some(p0)`, `m_rows`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_exact_tail_ring(
        &self,
        stream: &DeviceStream,
        shape: DerivedExactTailShape,
        ring_mode: bool,
        p0: Option<usize>,
        m_rows: usize,
        q: DeviceRange<'_>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        sink_k: Option<DeviceRange<'_>>,
        sink_v: Option<DeviceRange<'_>>,
        kv_len: Option<DeviceRange<'_>>,
        out_m: DeviceRange<'_>,
        out_l: DeviceRange<'_>,
        out_v: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !(1..=MAX_GQA_PAGES).contains(&shape.n_kv_head)
            || shape.cache_rows == 0
            || !(1..=MAX_EXACT_SPLITS).contains(&shape.n_splits)
            || !(1..=MAX_GQA_PAGES).contains(&m_rows)
            || !exact_tail_i32_bounds_ok(
                p0,
                m_rows,
                kv_len.is_some(),
                shape.sink_exact,
                shape.sealed_rows,
            )
            || (!ring_mode && (sink_k.is_some() || sink_v.is_some()))
            || (ring_mode
                && shape.sink_exact > 0
                && shape.sealed_rows > 0
                && (sink_k.is_none() || sink_v.is_none()))
            || (sink_k.is_some() != sink_v.is_some())
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_exact_tail_ring shape"));
        }
        let q_bytes = m_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.gqa_group))
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("exact tail q span overflow"))?;
        let kv_bytes = shape
            .cache_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("exact tail kv span overflow"))?;
        let m_bytes = m_rows
            .checked_mul(shape.n_kv_head)
            .and_then(|v| v.checked_mul(shape.gqa_group))
            .and_then(|v| v.checked_mul(shape.n_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("exact tail out_m span overflow"))?;
        let v_bytes = m_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("exact tail out_v span overflow"))?;
        require_fit("q", &q, q_bytes, 4)?;
        require_fit("k_cache", &k_cache, kv_bytes, 2)?;
        require_fit("v_cache", &v_cache, kv_bytes, 2)?;
        require_fit("out_m", &out_m, m_bytes, 4)?;
        require_fit("out_l", &out_l, m_bytes, 4)?;
        require_fit("out_v", &out_v, v_bytes, 4)?;
        require_fit("status", &status, 4, 4)?;
        let mut reads = vec![
            Claim::of("q", &q, q_bytes),
            Claim::of("k_cache", &k_cache, kv_bytes),
            Claim::of("v_cache", &v_cache, kv_bytes),
        ];
        let (sk_raw, sv_raw) = match (sink_k, sink_v) {
            (Some(sk), Some(sv)) => {
                let s_bytes = shape
                    .sink_exact
                    .checked_mul(shape.n_kv_head)
                    .and_then(|v| v.checked_mul(shape.head_dim))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| rule("exact tail sink span overflow"))?;
                require_fit("sink_k", &sk, s_bytes, 2)?;
                require_fit("sink_v", &sv, s_bytes, 2)?;
                reads.push(Claim::of("sink_k", &sk, s_bytes));
                reads.push(Claim::of("sink_v", &sv, s_bytes));
                (Some(self.raw_range(&sk)?), Some(self.raw_range(&sv)?))
            }
            _ => (None, None),
        };
        let kv_len_raw = match kv_len {
            Some(kvl) => {
                require_fit("kv_len", &kvl, 4, 4)?;
                reads.push(Claim::of("kv_len", &kvl, 4));
                Some(self.raw_range(&kvl)?)
            }
            None => None,
        };
        let writes = [
            Claim::of("out_m", &out_m, m_bytes),
            Claim::of("out_l", &out_l, m_bytes),
            Claim::of("out_v", &out_v, v_bytes),
            Claim::of("status", &status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedExactTailRingDataRaw {
            q: self.raw_range(&q)?,
            k_cache: self.raw_range(&k_cache)?,
            v_cache: self.raw_range(&v_cache)?,
            sink_k: sk_raw,
            sink_v: sv_raw,
            kv_len: kv_len_raw,
            out_m: self.raw_range(&out_m)?,
            out_l: self.raw_range(&out_l)?,
            out_v: self.raw_range(&out_v)?,
            status: self.raw_range(&status)?,
            ints: DerivedExactTailInts {
                head_dim: to_int(shape.head_dim)?,
                gqa_group: to_int(shape.gqa_group)?,
                n_kv_head: to_int(shape.n_kv_head)?,
                cache_rows: to_int(shape.cache_rows)?,
                sink_exact: to_int(shape.sink_exact)?,
                sealed_rows: to_int(shape.sealed_rows)?,
                n_splits: to_int(shape.n_splits)?,
                scale: shape.scale,
            },
            ring_mode: c_int::from(ring_mode),
            p0: match p0 {
                Some(v) => to_int(v)?,
                None => -1,
            },
            m_rows: to_int(m_rows)?,
        };
        self.launch_on(stream, move |raw_stream| {
            derived_exact_tail_ring_launch(raw_stream, raw)
        })
    }

    /// Merges `[m_rows][n_pages][n_kv_head][gqa_group][n_splits]` derived partials with
    /// `[m_rows][n_kv_head][gqa_group][exact_splits]` exact partials across all KV heads and rows.
    pub(crate) fn derived_k2v1_merge_combine_rows(
        &self,
        stream: &DeviceStream,
        shape: DerivedK2v1MergeCombineShape,
        n_kv_head: usize,
        m_rows: usize,
        data: DerivedK2v1MergeCombineData<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !shape.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&shape.head_dim)
            || !(1..=MAX_GQA_GROUP).contains(&shape.gqa_group)
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || !(1..=MAX_GQA_PAGES).contains(&m_rows)
            || m_rows
                .checked_mul(n_kv_head)
                .is_none_or(|v| v > MAX_GQA_PAGES)
            || !(1..=MAX_EXACT_SPLITS).contains(&shape.exact_splits)
        {
            return Err(rule("invalid derived_k2v1_merge_combine_rows shape"));
        }
        let hg = n_kv_head
            .checked_mul(shape.gqa_group)
            .ok_or_else(|| rule("merge_combine head count overflow"))?;
        let ex_m_bytes = m_rows
            .checked_mul(hg)
            .and_then(|v| v.checked_mul(shape.exact_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine ex_m span overflow"))?;
        let ex_v_bytes = ex_m_bytes
            .checked_mul(shape.head_dim)
            .ok_or_else(|| rule("merge_combine ex_v span overflow"))?;
        let out_bytes = m_rows
            .checked_mul(hg)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine out span overflow"))?;
        require_fit("ex_m", &data.ex_m, ex_m_bytes, 4)?;
        require_fit("ex_l", &data.ex_l, ex_m_bytes, 4)?;
        require_fit("ex_v", &data.ex_v, ex_v_bytes, 4)?;
        require_fit("out", &data.out, out_bytes, 4)?;
        require_fit("status", &data.status, 4, 4)?;
        let mut reads = vec![
            Claim::of("ex_m", &data.ex_m, ex_m_bytes),
            Claim::of("ex_l", &data.ex_l, ex_m_bytes),
            Claim::of("ex_v", &data.ex_v, ex_v_bytes),
        ];
        let (drv_m, drv_l, drv_v) = if shape.n_pages == 0 {
            if shape.n_splits != 0
                || data.drv_m.is_some()
                || data.drv_l.is_some()
                || data.drv_v.is_some()
            {
                return Err(rule("n_pages=0 requires n_splits=0 and null drv buffers"));
            }
            (None, None, None)
        } else {
            if !(1..=MAX_SPLITS).contains(&shape.n_splits) {
                return Err(rule("n_splits must be in 1..=256 when n_pages > 0"));
            }
            let (Some(dm), Some(dl), Some(dv)) = (data.drv_m, data.drv_l, data.drv_v) else {
                return Err(rule("n_pages > 0 requires drv_m, drv_l, drv_v"));
            };
            let drv_m_bytes = m_rows
                .checked_mul(shape.n_pages)
                .and_then(|v| v.checked_mul(hg))
                .and_then(|v| v.checked_mul(shape.n_splits))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| rule("merge_combine drv_m span overflow"))?;
            let drv_v_bytes = drv_m_bytes
                .checked_mul(shape.head_dim)
                .ok_or_else(|| rule("merge_combine drv_v span overflow"))?;
            require_fit("drv_m", &dm, drv_m_bytes, 4)?;
            require_fit("drv_l", &dl, drv_m_bytes, 4)?;
            require_fit("drv_v", &dv, drv_v_bytes, 4)?;
            reads.push(Claim::of("drv_m", &dm, drv_m_bytes));
            reads.push(Claim::of("drv_l", &dl, drv_m_bytes));
            reads.push(Claim::of("drv_v", &dv, drv_v_bytes));
            (
                Some(self.raw_range(&dm)?),
                Some(self.raw_range(&dl)?),
                Some(self.raw_range(&dv)?),
            )
        };
        let sinks = match data.sinks {
            Some(s) => {
                let bytes = hg
                    .checked_mul(4)
                    .ok_or_else(|| rule("merge_combine sinks span overflow"))?;
                require_fit("sinks", &s, bytes, 4)?;
                reads.push(Claim::of("sinks", &s, bytes));
                Some(self.raw_range(&s)?)
            }
            None => None,
        };
        let proj = match data.proj {
            Some(p) => {
                let need_ld = shape
                    .head_base
                    .checked_add(hg)
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| v.checked_mul(shape.head_dim))
                    .ok_or_else(|| rule("merge_combine ld overflow"))?;
                if shape.ld < need_ld {
                    return Err(rule("merge_combine ld smaller than head slice gate span"));
                }
                let bytes = m_rows
                    .checked_mul(shape.ld)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| rule("merge_combine proj span overflow"))?;
                require_fit("proj", &p, bytes, 4)?;
                reads.push(Claim::of("proj", &p, bytes));
                Some(self.raw_range(&p)?)
            }
            None => None,
        };
        let writes = [
            Claim::of("out", &data.out, out_bytes),
            Claim::of("status", &data.status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedK2v1MergeCombineDataRaw {
            drv_m,
            drv_l,
            drv_v,
            ex_m: self.raw_range(&data.ex_m)?,
            ex_l: self.raw_range(&data.ex_l)?,
            ex_v: self.raw_range(&data.ex_v)?,
            sinks,
            proj,
            out: self.raw_range(&data.out)?,
            status: self.raw_range(&data.status)?,
            ints: DerivedK2v1MergeCombineInts {
                head_dim: to_int(shape.head_dim)?,
                gqa_group: to_int(shape.gqa_group)?,
                n_pages: to_int(shape.n_pages)?,
                n_splits: to_int(shape.n_splits)?,
                exact_splits: to_int(shape.exact_splits)?,
                head_base: to_int(shape.head_base)?,
                ld: to_int(shape.ld)?,
            },
        };
        let (hkv_i, m_i) = (to_int(n_kv_head)?, to_int(m_rows)?);
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_merge_combine_rows_launch(raw_stream, raw, hkv_i, m_i)
        })
    }

    /// Computes per-KV-head `f64` means across `[first_row..first_row+n_rows)` on device.
    pub(crate) fn derived_kv_mu(
        &self,
        stream: &DeviceStream,
        shape: DerivedKvWindowShape,
        kv_cache: DeviceRange<'_>,
        mu_out: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (ints, kv_bytes, mu_bytes, _) = Self::check_kv_window(shape)?;
        require_fit("kv_cache", &kv_cache, kv_bytes, 2)?;
        require_fit("mu_out", &mu_out, mu_bytes, 8)?;
        require_fit("status", &status, 4, 4)?;
        let ck = Claim::of("kv_cache", &kv_cache, kv_bytes);
        let cm = Claim::of("mu_out", &mu_out, mu_bytes);
        let cs = Claim::of("status", &status, 4);
        require_apart(&cm, &ck)?;
        require_apart(&cs, &ck)?;
        require_apart(&cm, &cs)?;
        let raw = DerivedKvMuDataRaw {
            kv_cache: self.raw_range(&kv_cache)?,
            mu_out: self.raw_range(&mu_out)?,
            status: self.raw_range(&status)?,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            derived_kv_mu_launch(raw_stream, raw)
        })
    }

    /// Computes centered per-KV-head `f64` upper-triangle covariance sums on device.
    pub(crate) fn derived_kv_cov(
        &self,
        stream: &DeviceStream,
        shape: DerivedKvWindowShape,
        kv_cache: DeviceRange<'_>,
        mu: DeviceRange<'_>,
        cov_out: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (ints, kv_bytes, mu_bytes, cov_bytes) = Self::check_kv_window(shape)?;
        require_fit("kv_cache", &kv_cache, kv_bytes, 2)?;
        require_fit("mu", &mu, mu_bytes, 8)?;
        require_fit("cov_out", &cov_out, cov_bytes, 8)?;
        require_fit("status", &status, 4, 4)?;
        let reads = [
            Claim::of("kv_cache", &kv_cache, kv_bytes),
            Claim::of("mu", &mu, mu_bytes),
        ];
        let writes = [
            Claim::of("cov_out", &cov_out, cov_bytes),
            Claim::of("status", &status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedKvCovDataRaw {
            kv_cache: self.raw_range(&kv_cache)?,
            mu: self.raw_range(&mu)?,
            cov_out: self.raw_range(&cov_out)?,
            status: self.raw_range(&status)?,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            derived_kv_cov_launch(raw_stream, raw)
        })
    }

    /// Accumulates split-row gain-normalized `V` shape squares (`sum (y_c / g)^2`) on device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_v_shape_sigma(
        &self,
        stream: &DeviceStream,
        shape: DerivedKvWindowShape,
        n_splits: usize,
        v_cache: DeviceRange<'_>,
        mu: DeviceRange<'_>,
        fwd: DeviceRange<'_>,
        gain_den: DeviceRange<'_>,
        shape_sq_out: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (ints, kv_bytes, _, _) = Self::check_kv_window(shape)?;
        if !(1..=MAX_EXACT_SPLITS).contains(&n_splits) || n_splits > shape.n_rows {
            return Err(rule("invalid derived_v_shape_sigma n_splits"));
        }
        let mu_bytes = shape.n_kv_head * shape.head_dim * 4;
        let fwd_bytes = mu_bytes * shape.head_dim;
        let gden_bytes = shape.n_kv_head * 4;
        let out_bytes = shape
            .n_kv_head
            .checked_mul(n_splits)
            .and_then(|v| v.checked_mul(shape.head_dim))
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| rule("shape_sq_out span overflow"))?;
        require_fit("v_cache", &v_cache, kv_bytes, 2)?;
        require_fit("mu", &mu, mu_bytes, 4)?;
        require_fit("fwd", &fwd, fwd_bytes, 4)?;
        require_fit("gain_den", &gain_den, gden_bytes, 4)?;
        require_fit("shape_sq_out", &shape_sq_out, out_bytes, 8)?;
        require_fit("status", &status, 4, 4)?;
        let reads = [
            Claim::of("v_cache", &v_cache, kv_bytes),
            Claim::of("mu", &mu, mu_bytes),
            Claim::of("fwd", &fwd, fwd_bytes),
            Claim::of("gain_den", &gain_den, gden_bytes),
        ];
        let writes = [
            Claim::of("shape_sq_out", &shape_sq_out, out_bytes),
            Claim::of("status", &status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedVShapeDataRaw {
            v_cache: self.raw_range(&v_cache)?,
            mu: self.raw_range(&mu)?,
            fwd: self.raw_range(&fwd)?,
            gain_den: self.raw_range(&gain_den)?,
            shape_sq_out: self.raw_range(&shape_sq_out)?,
            status: self.raw_range(&status)?,
            ints,
            n_splits: to_int(n_splits)?,
        };
        self.launch_on(stream, move |raw_stream| {
            derived_v_shape_launch(raw_stream, raw)
        })
    }

    /// Transforms, quantizes, and bit-packs FP16 K/V rows directly into device `u32` code words.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_kv_encode_pack(
        &self,
        stream: &DeviceStream,
        shape: DerivedKvWindowShape,
        row_words: usize,
        is_v: bool,
        kv_cache: DeviceRange<'_>,
        mu: DeviceRange<'_>,
        fwd: DeviceRange<'_>,
        step: DeviceRange<'_>,
        bits: DeviceRange<'_>,
        perm: DeviceRange<'_>,
        gain_den: Option<DeviceRange<'_>>,
        out_packed: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (ints, kv_bytes, _, _) = Self::check_kv_window(shape)?;
        if shape.n_rows > MAX_GQA_PAGES
            || (is_v && row_words < 2)
            || (!is_v && row_words == 0)
            || (is_v != gain_den.is_some())
        {
            return Err(rule("invalid derived_kv_encode_pack shape"));
        }
        let mu_bytes = shape.n_kv_head * shape.head_dim * 4;
        let fwd_bytes = mu_bytes * shape.head_dim;
        let bits_bytes = shape.n_kv_head * shape.head_dim;
        let perm_bytes = bits_bytes * 2;
        let out_bytes = shape
            .n_kv_head
            .checked_mul(shape.n_rows)
            .and_then(|v| v.checked_mul(row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("out_packed span overflow"))?;
        require_fit("kv_cache", &kv_cache, kv_bytes, 2)?;
        require_fit("mu", &mu, mu_bytes, 4)?;
        require_fit("fwd", &fwd, fwd_bytes, 4)?;
        require_fit("step", &step, mu_bytes, 4)?;
        require_fit("bits", &bits, bits_bytes, 1)?;
        require_fit("perm", &perm, perm_bytes, 2)?;
        require_fit("out_packed", &out_packed, out_bytes, 4)?;
        require_fit("status", &status, 4, 4)?;
        let mut reads = vec![
            Claim::of("kv_cache", &kv_cache, kv_bytes),
            Claim::of("mu", &mu, mu_bytes),
            Claim::of("fwd", &fwd, fwd_bytes),
            Claim::of("step", &step, mu_bytes),
            Claim::of("bits", &bits, bits_bytes),
            Claim::of("perm", &perm, perm_bytes),
        ];
        let gd_raw = match gain_den {
            Some(gd) => {
                let gd_bytes = shape.n_kv_head * 4;
                require_fit("gain_den", &gd, gd_bytes, 4)?;
                reads.push(Claim::of("gain_den", &gd, gd_bytes));
                Some(self.raw_range(&gd)?)
            }
            None => None,
        };
        let writes = [
            Claim::of("out_packed", &out_packed, out_bytes),
            Claim::of("status", &status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedKvPackDataRaw {
            kv_cache: self.raw_range(&kv_cache)?,
            mu: self.raw_range(&mu)?,
            fwd: self.raw_range(&fwd)?,
            step: self.raw_range(&step)?,
            bits: self.raw_range(&bits)?,
            perm: self.raw_range(&perm)?,
            gain_den: gd_raw,
            out_packed: self.raw_range(&out_packed)?,
            status: self.raw_range(&status)?,
            ints,
            row_words: to_int(row_words)?,
            is_v: c_int::from(is_v),
        };
        self.launch_on(stream, move |raw_stream| {
            derived_kv_pack_launch(raw_stream, raw)
        })
    }

    /// Fits per-KV-head `mu`, `fwd`, `inv`, `sigma`, and optional `V` `gain_den` entirely on
    /// device from accumulated `f64` moments (`q_gram`, `mu_f64`, `cov_f64`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_kv_fit_cov(
        &self,
        stream: &DeviceStream,
        n_tok: usize,
        n_kv_head: usize,
        head_dim: usize,
        is_v: bool,
        qcov_reg_eps: f32,
        q_gram: Option<DeviceRange<'_>>,
        mu_f64: DeviceRange<'_>,
        cov_f64: DeviceRange<'_>,
        ws_f64: DeviceRange<'_>,
        ws_f32: DeviceRange<'_>,
        mu_out: DeviceRange<'_>,
        fwd_out: DeviceRange<'_>,
        inv_out: DeviceRange<'_>,
        sigma_out: DeviceRange<'_>,
        gain_den_out: Option<DeviceRange<'_>>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_tok < 1
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || !head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&head_dim)
            || (is_v != gain_den_out.is_some())
            || !qcov_reg_eps.is_finite()
            || qcov_reg_eps <= 0.0
        {
            return Err(rule("invalid derived_kv_fit_cov shape"));
        }
        let tri_len = head_dim * (head_dim + 1) / 2;
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| rule("derived_kv_fit_cov span overflow"))
        };
        let mu64_bytes = mul(mul(n_kv_head, head_dim)?, 8)?;
        let tri_bytes = mul(mul(n_kv_head, tri_len)?, 8)?;
        let mat_elems = mul(mul(n_kv_head, head_dim)?, head_dim)?;
        let ws64_bytes = mul(mul(mat_elems, 3)?, 8)?;
        let ws32_bytes = mul(mul(mat_elems, 2)?, 4)?;
        let mu32_bytes = mul(mul(n_kv_head, head_dim)?, 4)?;
        let mat32_bytes = mul(mat_elems, 4)?;
        require_fit("mu_f64", &mu_f64, mu64_bytes, 8)?;
        require_fit("cov_f64", &cov_f64, tri_bytes, 8)?;
        require_fit("ws_f64", &ws_f64, ws64_bytes, 8)?;
        require_fit("ws_f32", &ws_f32, ws32_bytes, 4)?;
        require_fit("mu_out", &mu_out, mu32_bytes, 4)?;
        require_fit("fwd_out", &fwd_out, mat32_bytes, 4)?;
        require_fit("inv_out", &inv_out, mat32_bytes, 4)?;
        require_fit("sigma_out", &sigma_out, mu32_bytes, 4)?;
        require_fit("status", &status, 4, 4)?;
        let mut reads = vec![
            Claim::of("mu_f64", &mu_f64, mu64_bytes),
            Claim::of("cov_f64", &cov_f64, tri_bytes),
        ];
        let mut writes = vec![
            Claim::of("ws_f64", &ws_f64, ws64_bytes),
            Claim::of("ws_f32", &ws_f32, ws32_bytes),
            Claim::of("mu_out", &mu_out, mu32_bytes),
            Claim::of("fwd_out", &fwd_out, mat32_bytes),
            Claim::of("inv_out", &inv_out, mat32_bytes),
            Claim::of("sigma_out", &sigma_out, mu32_bytes),
            Claim::of("status", &status, 4),
        ];
        let q_gram_raw = match q_gram {
            Some(qg) => {
                require_fit("q_gram", &qg, tri_bytes, 8)?;
                reads.push(Claim::of("q_gram", &qg, tri_bytes));
                Some(self.raw_range(&qg)?)
            }
            None => None,
        };
        let gd_raw = match gain_den_out {
            Some(gd) => {
                let gd_bytes = n_kv_head * 4;
                require_fit("gain_den_out", &gd, gd_bytes, 4)?;
                writes.push(Claim::of("gain_den_out", &gd, gd_bytes));
                Some(self.raw_range(&gd)?)
            }
            None => None,
        };
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedKvFitCovDataRaw {
            q_gram: q_gram_raw,
            mu_f64: self.raw_range(&mu_f64)?,
            cov_f64: self.raw_range(&cov_f64)?,
            ws_f64: self.raw_range(&ws_f64)?,
            ws_f32: self.raw_range(&ws_f32)?,
            mu_out: self.raw_range(&mu_out)?,
            fwd_out: self.raw_range(&fwd_out)?,
            inv_out: self.raw_range(&inv_out)?,
            sigma_out: self.raw_range(&sigma_out)?,
            gain_den_out: gd_raw,
            status: self.raw_range(&status)?,
            n_tok: to_int(n_tok)?,
            n_kv_head: to_int(n_kv_head)?,
            head_dim: to_int(head_dim)?,
            is_v: c_int::from(is_v),
            qcov_reg_eps,
        };
        self.launch_on(stream, move |raw_stream| {
            derived_kv_fit_cov_launch(raw_stream, raw)
        })
    }

    /// Reduces `V` shape variance (when `is_v`), runs reverse water-filling (or uniform when
    /// `uniform_bits`) bit allocation, builds `perm`, and packs `inv8`/`aux` tables on device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_kv_finish_table(
        &self,
        stream: &DeviceStream,
        n_tok: usize,
        n_kv_head: usize,
        head_dim: usize,
        v_splits: usize,
        is_v: bool,
        avg_bits: f32,
        uniform_bits: bool,
        mu: DeviceRange<'_>,
        inv: DeviceRange<'_>,
        sigma: DeviceRange<'_>,
        v_shape_sq: Option<DeviceRange<'_>>,
        step_out: DeviceRange<'_>,
        bits_out: DeviceRange<'_>,
        perm_out: DeviceRange<'_>,
        inv8_out: DeviceRange<'_>,
        aux_out: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_tok < 1
            || !(1..=MAX_GQA_PAGES).contains(&n_kv_head)
            || !head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&head_dim)
            || (is_v != v_shape_sq.is_some())
            || (is_v && !(1..=MAX_EXACT_SPLITS).contains(&v_splits))
            || (!is_v && v_splits != 0)
            || !avg_bits.is_finite()
            || !(0.0..=8.0).contains(&avg_bits)
        {
            return Err(rule("invalid derived_kv_finish_table shape"));
        }
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| rule("derived_kv_finish_table span overflow"))
        };
        let mu_bytes = mul(mul(n_kv_head, head_dim)?, 4)?;
        let mat_elems = mul(mul(n_kv_head, head_dim)?, head_dim)?;
        let inv_bytes = mul(mat_elems, 4)?;
        let bits_bytes = mul(n_kv_head, head_dim)?;
        let perm_bytes = mul(bits_bytes, 2)?;
        let inv8_bytes = mat_elems;
        let aux_bytes = mul(mul(mul(n_kv_head, 3)?, head_dim)?, 4)?;
        require_fit("mu", &mu, mu_bytes, 4)?;
        require_fit("inv", &inv, inv_bytes, 4)?;
        require_fit("sigma", &sigma, mu_bytes, 4)?;
        require_fit("step_out", &step_out, mu_bytes, 4)?;
        require_fit("bits_out", &bits_out, bits_bytes, 1)?;
        require_fit("perm_out", &perm_out, perm_bytes, 2)?;
        require_fit("inv8_out", &inv8_out, inv8_bytes, 1)?;
        require_fit("aux_out", &aux_out, aux_bytes, 4)?;
        require_fit("status", &status, 4, 4)?;
        let mut reads = vec![
            Claim::of("mu", &mu, mu_bytes),
            Claim::of("inv", &inv, inv_bytes),
        ];
        let vs_raw = match v_shape_sq {
            Some(vs) => {
                let vs_bytes = n_kv_head * v_splits * head_dim * 8;
                require_fit("v_shape_sq", &vs, vs_bytes, 8)?;
                reads.push(Claim::of("v_shape_sq", &vs, vs_bytes));
                Some(self.raw_range(&vs)?)
            }
            None => None,
        };
        let writes = [
            Claim::of("sigma", &sigma, mu_bytes),
            Claim::of("step_out", &step_out, mu_bytes),
            Claim::of("bits_out", &bits_out, bits_bytes),
            Claim::of("perm_out", &perm_out, perm_bytes),
            Claim::of("inv8_out", &inv8_out, inv8_bytes),
            Claim::of("aux_out", &aux_out, aux_bytes),
            Claim::of("status", &status, 4),
        ];
        for (wi, w) in writes.iter().enumerate() {
            for r in &reads {
                require_apart(w, r)?;
            }
            for w2 in &writes[wi + 1..] {
                require_apart(w, w2)?;
            }
        }
        let raw = DerivedKvFinishTableDataRaw {
            mu: self.raw_range(&mu)?,
            inv: self.raw_range(&inv)?,
            sigma: self.raw_range(&sigma)?,
            v_shape_sq: vs_raw,
            step_out: self.raw_range(&step_out)?,
            bits_out: self.raw_range(&bits_out)?,
            perm_out: self.raw_range(&perm_out)?,
            inv8_out: self.raw_range(&inv8_out)?,
            aux_out: self.raw_range(&aux_out)?,
            status: self.raw_range(&status)?,
            n_tok: to_int(n_tok)?,
            n_kv_head: to_int(n_kv_head)?,
            head_dim: to_int(head_dim)?,
            v_splits: to_int(v_splits)?,
            is_v: c_int::from(is_v),
            avg_bits,
            uniform_bits: c_int::from(uniform_bits),
        };
        self.launch_on(stream, move |raw_stream| {
            derived_kv_finish_table_launch(raw_stream, raw)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
