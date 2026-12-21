//! Safe launch wrapper for the native CUDA code-domain `DerivedStore` `K2V1` attention reader.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged code-domain DerivedStore K2V1 reader pending serving integration"
    )
)]

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::derived_k2v1_attn::{
    DerivedK2v1DataRaw, DerivedK2v1GqaDataRaw, DerivedK2v1GqaInts, DerivedK2v1Ints,
    DerivedK2v1MergeDataRaw, DerivedK2v1MergeInts, derived_k2v1_attn_gqa_launch,
    derived_k2v1_attn_launch, derived_k2v1_merge_launch,
};

pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 256;
pub(crate) const MAX_SPLITS: usize = 256;
pub(crate) const MAX_GQA_GROUP: usize = 16;
pub(crate) const MAX_GQA_PAGES: usize = 65_535;

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1MergeShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_pages: usize,
    pub(crate) n_splits: usize,
    pub(crate) sink_logit: f32,
}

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

impl CudaContext {
    /// Launches `shape.n_splits` blocks evaluating one fitted `(K, V)` `DerivedPage` pair strictly
    /// in the packed code domain using the `V`-transform linearity identity.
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
            || !shape.scale.is_finite()
            || shape.scale <= 0.0
        {
            return Err(rule("invalid derived_k2v1_attn_gqa shape"));
        }
        let total_parts = n_pages
            .checked_mul(shape.n_splits)
            .ok_or_else(|| rule("part count overflow"))?;
        let _ = to_int(
            total_parts
                .checked_mul(shape.gqa_group)
                .ok_or_else(|| rule("split index overflow"))?,
        )?;
        let tbl_pages = if table_shared { 1 } else { n_pages };
        let q_bytes = shape
            .gqa_group
            .checked_mul(shape.head_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("q span overflow"))?;
        let kp_bytes = shape
            .rows
            .checked_mul(shape.k_row_words)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_mul(n_pages))
            .ok_or_else(|| rule("k_packed span overflow"))?;
        let vp_bytes = shape
            .rows
            .checked_mul(shape.v_row_words)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_mul(n_pages))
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
        self.launch_on(stream, move |raw_stream| {
            derived_k2v1_attn_gqa_launch(raw_stream, raw, exact_k2v1)
        })
    }

    /// Reduces `[n_pages][gqa_group][n_splits]` `(in_m, in_l, in_v)` partials into normalized
    /// `[gqa_group][head_dim]` outputs on device via the 2-D 8-warp division-free merge kernel.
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
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
