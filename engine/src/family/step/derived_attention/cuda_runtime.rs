//! Production CUDA runtime for `FIFI_KVQ_DERIVED_STATE` inside shared [`LoopStep`].
//!
//! Serves every `LoopStep` model family through one shared, zero-thread-local runtime:
//! - Default-off (`FIFI_KVQ_DERIVED_STATE=0`); explicit `=0` rollback is retained.
//! - Uses the cross-family `w5`/`w11` Pareto winner (`K4V4`, `chunk_rows = 8192`, `sink_exact = 4`,
//!   causal `QueryCov` metric) charged through the shared `Quota` and keyed by the caller's real
//!   tenant scope digest (`optional_tenant_scope_digest`).
//! - Accumulates causal `Q^T Q` on device with zero prefill D2H syncs; at each `chunk_rows` seal
//!   boundary computes `f64` moments on device (`31.63x` less D2H than FP16 KV), fits the table
//!   via `kvq_codec::fit_cov`/`fit_bits`, and encodes/packs directly into VRAM with `O(1)` D2D
//!   page growth (zero host KV mirror, zero packed-code H2D upload, zero `O(P^2)` re-upload).
//! - Steady-state decode (`n == 1`) performs zero D2H syncs and zero heap allocations, launching
//!   `derived_exact_tail` (all KV heads in one device-`kv_len` launch),
//!   `derived_k2v1_attn_gqa_pages_with_mode`, and `derived_k2v1_merge_combine` directly into
//!   `attended` (CUDA Graph capturable for `chunk_rows - 1` consecutive tokens between seals).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::EngError;
use crate::family::kvq_codec::{self, Table};
use crate::family::mem::quota::{Charge, Quota};
use crate::family::step::chunk_identity::optional_tenant_scope_digest;
use crate::family::step::derived_state::CodecConfig;
use crate::kernels::cuda::resident::derived_k2v1_attn::{
    DerivedExactTailData, DerivedExactTailShape, DerivedK2v1Data, DerivedK2v1GqaShape,
    DerivedK2v1MergeCombineData, DerivedK2v1MergeCombineShape, DerivedKvWindowShape,
    DerivedQGramData, DerivedQGramShape, MAX_EXACT_SPLITS, MAX_SPLITS,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Regularization factor scaled by mean diagonal of causal `Q^T Q` so Cholesky stays SPD.
const QCOV_REG_EPS: f64 = 1e-4;
/// Default derived-page codec selected from cross-family `w5`/`w11` Pareto receipts (`K4V4`).
pub(crate) const DEFAULT_CODEC: CodecConfig = CodecConfig {
    chunk_rows: 8192,
    key_bits: 4,
    value_bits: 4,
};
/// Default exact sink prefix rows retained verbatim beside derived pages.
pub(crate) const DEFAULT_SINK_EXACT: usize = 4;
/// Query-tile group width (`kTileG = 4` holds 2 CTAs/SM on SM86 with zero spills).
const DEFAULT_TILE_G: usize = 4;
/// Upper bound on query rows sampled per prefill chunk for causal `Q^T Q` accumulation.
const MAX_Q_SAMPLES_PER_CHUNK: usize = 256;

/// Tight upper bound on partial slots across every `1..=cap` page count for `auto_splits`,
/// preventing spurious `out_m/l/v` reallocations from split-count ceiling rounding.
fn tight_part_cap(sm_count: usize, cap: usize, gqa: usize, tile_g: usize) -> usize {
    let target_ctas = sm_count.max(1).saturating_mul(2);
    let g_tiles = gqa.div_ceil(tile_g.max(1)).max(1);
    target_ctas
        .div_ceil(g_tiles)
        .saturating_add(cap)
        .saturating_mul(gqa)
}

/// Hardware-aware split selector targeting `2` CTAs per SM for `tile_g = 4`.
pub(crate) fn auto_splits(
    sm_count: usize,
    n_pages: usize,
    gqa: usize,
    rows_per_page: usize,
    tile_g: usize,
) -> usize {
    let target_ctas = sm_count.max(1).saturating_mul(2);
    let g_tiles = gqa.div_ceil(tile_g.max(1)).max(1);
    let denom = n_pages.saturating_mul(g_tiles).max(1);
    target_ctas
        .div_ceil(denom)
        .clamp(1, MAX_SPLITS.min(rows_per_page.max(1)))
}

/// Hardware-aware split selector for exact `sink + tail` across all `n_kv_head` KV heads.
pub(crate) fn auto_exact_splits(sm_count: usize, n_kv_head: usize) -> usize {
    let target_ctas = sm_count.max(1).saturating_mul(2);
    target_ctas
        .div_ceil(n_kv_head.max(1))
        .clamp(1, MAX_EXACT_SPLITS)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DerivedRuntimeConfig {
    pub(crate) chunk_rows: usize,
    pub(crate) key_bits: u8,
    pub(crate) value_bits: u8,
    pub(crate) sink_exact: usize,
    pub(crate) tile_g: usize,
    pub(crate) quota_bytes: usize,
}

impl DerivedRuntimeConfig {
    pub(crate) fn default_k4v4_qcov(quota_bytes: usize) -> Self {
        Self {
            chunk_rows: DEFAULT_CODEC.chunk_rows,
            key_bits: DEFAULT_CODEC.key_bits,
            value_bits: DEFAULT_CODEC.value_bits,
            sink_exact: DEFAULT_SINK_EXACT,
            tile_g: DEFAULT_TILE_G,
            quota_bytes,
        }
    }
}

struct GpuHeadBatch {
    page_cap: usize,
    uploaded_pages: usize,
    n_splits: usize,
    rows_per_page: usize,
    k_row_words: usize,
    v_row_words: usize,
    exact_k2v1: bool,
    k_packed: DeviceBuffer,
    k_inv8: DeviceBuffer,
    k_aux: DeviceBuffer,
    v_packed: DeviceBuffer,
    v_inv8: DeviceBuffer,
    v_aux: DeviceBuffer,
    out_m: DeviceBuffer,
    out_l: DeviceBuffer,
    out_v: DeviceBuffer,
    _charge: Charge,
}

impl GpuHeadBatch {
    fn total_bytes(
        cap: usize,
        rows: usize,
        kw: usize,
        vw: usize,
        hd: usize,
        part_cap: usize,
    ) -> Result<usize, EngError> {
        let kp = cap
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(kw))
            .and_then(|v| v.checked_mul(4));
        let vp = cap
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(vw))
            .and_then(|v| v.checked_mul(4));
        let inv = cap.checked_mul(hd).and_then(|v| v.checked_mul(hd));
        let aux = cap
            .checked_mul(3)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4));
        let ml = part_cap.checked_mul(4);
        let ov = ml.and_then(|v| v.checked_mul(hd));
        kp.and_then(|a| a.checked_add(vp?))
            .and_then(|a| a.checked_add(inv?))
            .and_then(|a| a.checked_add(inv?))
            .and_then(|a| a.checked_add(aux?))
            .and_then(|a| a.checked_add(aux?))
            .and_then(|a| a.checked_add(ml?))
            .and_then(|a| a.checked_add(ml?))
            .and_then(|a| a.checked_add(ov?))
            .ok_or_else(|| bad("derived GPU batch byte size overflow"))
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc(
        ctx: &CudaContext,
        quota: &Quota,
        cap: usize,
        rows: usize,
        kw: usize,
        vw: usize,
        hd: usize,
        n_splits: usize,
        part_cap: usize,
        exact_k2v1: bool,
    ) -> Result<Self, EngError> {
        let bytes = Self::total_bytes(cap, rows, kw, vw, hd, part_cap)?;
        let charge = Charge::new(quota, bytes).map_err(|_| {
            bad(&format!(
                "derived GPU page needs {bytes} bytes, quota limit is {}",
                quota.limit()
            ))
        })?;
        Ok(Self {
            page_cap: cap,
            uploaded_pages: 0,
            n_splits,
            rows_per_page: rows,
            k_row_words: kw,
            v_row_words: vw,
            exact_k2v1,
            k_packed: ctx.allocate(cap * rows * kw * 4)?,
            k_inv8: ctx.allocate(cap * hd * hd)?,
            k_aux: ctx.allocate(cap * 3 * hd * 4)?,
            v_packed: ctx.allocate(cap * rows * vw * 4)?,
            v_inv8: ctx.allocate(cap * hd * hd)?,
            v_aux: ctx.allocate(cap * 3 * hd * 4)?,
            out_m: ctx.allocate(part_cap * 4)?,
            out_l: ctx.allocate(part_cap * 4)?,
            out_v: ctx.allocate(part_cap * hd * 4)?,
            _charge: charge,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_capacity(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        quota: &Quota,
        need_pages: usize,
        max_pages: usize,
        gqa: usize,
        hd: usize,
        sm_count: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<(), EngError> {
        let n_splits = auto_splits(sm_count, need_pages, gqa, self.rows_per_page, cfg.tile_g);
        let need_parts = need_pages
            .checked_mul(n_splits)
            .and_then(|v| v.checked_mul(gqa))
            .ok_or_else(|| bad("derived partial count overflow"))?;
        let have_parts = self.out_m.bytes() / 4;
        if need_pages <= self.page_cap {
            if need_parts > have_parts {
                let new_part_cap =
                    need_parts.max(tight_part_cap(sm_count, self.page_cap, gqa, cfg.tile_g));
                let bytes = Self::total_bytes(
                    self.page_cap,
                    self.rows_per_page,
                    self.k_row_words,
                    self.v_row_words,
                    hd,
                    new_part_cap,
                )?;
                let charge = Charge::new(quota, bytes).map_err(|_| {
                    bad(&format!(
                        "derived GPU partials need {bytes} bytes, quota limit is {}",
                        quota.limit()
                    ))
                })?;
                self.out_m = ctx.allocate(new_part_cap * 4)?;
                self.out_l = ctx.allocate(new_part_cap * 4)?;
                self.out_v = ctx.allocate(new_part_cap * hd * 4)?;
                self._charge = charge;
            }
            self.n_splits = n_splits;
            return Ok(());
        }
        let upper = max_pages.max(need_pages);
        let new_cap = need_pages.max(self.page_cap.saturating_mul(2)).min(upper);
        let new_part_cap = need_parts
            .max(have_parts)
            .max(tight_part_cap(sm_count, new_cap, gqa, cfg.tile_g));
        let mut next = Self::alloc(
            ctx,
            quota,
            new_cap,
            self.rows_per_page,
            self.k_row_words,
            self.v_row_words,
            hd,
            n_splits,
            new_part_cap,
            self.exact_k2v1,
        )?;
        let old_p = self.uploaded_pages;
        if old_p > 0 {
            let kp_b = old_p * self.rows_per_page * self.k_row_words * 4;
            let vp_b = old_p * self.rows_per_page * self.v_row_words * 4;
            let inv_b = old_p * hd * hd;
            let aux_b = old_p * 3 * hd * 4;
            ctx.copy_device(
                stream,
                self.k_packed.range(0, kp_b)?,
                next.k_packed.range(0, kp_b)?,
            )?;
            ctx.copy_device(
                stream,
                self.k_inv8.range(0, inv_b)?,
                next.k_inv8.range(0, inv_b)?,
            )?;
            ctx.copy_device(
                stream,
                self.k_aux.range(0, aux_b)?,
                next.k_aux.range(0, aux_b)?,
            )?;
            ctx.copy_device(
                stream,
                self.v_packed.range(0, vp_b)?,
                next.v_packed.range(0, vp_b)?,
            )?;
            ctx.copy_device(
                stream,
                self.v_inv8.range(0, inv_b)?,
                next.v_inv8.range(0, inv_b)?,
            )?;
            ctx.copy_device(
                stream,
                self.v_aux.range(0, aux_b)?,
                next.v_aux.range(0, aux_b)?,
            )?;
            next.uploaded_pages = old_p;
        }
        *self = next;
        Ok(())
    }
}

struct HeadState {
    q_gram: Vec<f64>,
    q_rows_seen: u64,
    gpu: Option<GpuHeadBatch>,
    #[cfg(test)]
    test_tables: Vec<(Table, Table, Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>)>,
}

impl HeadState {
    fn new(hd: usize) -> Self {
        Self {
            q_gram: vec![0.0; hd * hd],
            q_rows_seen: 0,
            gpu: None,
            #[cfg(test)]
            test_tables: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.q_gram.fill(0.0);
        self.q_rows_seen = 0;
        self.gpu = None;
        #[cfg(test)]
        self.test_tables.clear();
    }

    fn metric_matrix(&self, hd: usize) -> Vec<f64> {
        let mut mat = vec![0.0; hd * hd];
        if self.q_rows_seen > 0 {
            let mut trace = 0.0;
            for i in 0..hd {
                trace += self.q_gram[i * hd + i];
            }
            if trace.is_finite() && trace > 0.0 {
                let scale = hd as f64 / trace;
                for i in 0..hd {
                    for j in i..hd {
                        let v = self.q_gram[i * hd + j] * scale;
                        mat[i * hd + j] = v;
                        mat[j * hd + i] = v;
                    }
                    mat[i * hd + i] += QCOV_REG_EPS;
                }
                return mat;
            }
        }
        for i in 0..hd {
            mat[i * hd + i] = 1.0;
        }
        mat
    }
}

struct SealScratch {
    status: DeviceBuffer,
    mu_f64: DeviceBuffer,
    cov_f64: DeviceBuffer,
    mu_f32: DeviceBuffer,
    fwd_f32: DeviceBuffer,
    step_f32: DeviceBuffer,
    bits_u8: DeviceBuffer,
    perm_u16: DeviceBuffer,
    gden_f32: DeviceBuffer,
    v_splits: usize,
    v_sq_f64: DeviceBuffer,
    k_page_tmp: Option<(usize, DeviceBuffer)>,
    v_page_tmp: Option<(usize, DeviceBuffer)>,
}

impl SealScratch {
    fn new(
        ctx: &CudaContext,
        hkv: usize,
        hd: usize,
        chunk_rows: usize,
        sm_count: usize,
    ) -> Result<Self, EngError> {
        let tri_len = hd * (hd + 1) / 2;
        let v_splits = auto_exact_splits(sm_count, hkv)
            .min(chunk_rows.max(1))
            .clamp(1, 16);
        Ok(Self {
            status: ctx.allocate(4)?,
            mu_f64: ctx.allocate(hkv * hd * 8)?,
            cov_f64: ctx.allocate(hkv * tri_len * 8)?,
            mu_f32: ctx.allocate(hkv * hd * 4)?,
            fwd_f32: ctx.allocate(hkv * hd * hd * 4)?,
            step_f32: ctx.allocate(hkv * hd * 4)?,
            bits_u8: ctx.allocate(hkv * hd)?,
            perm_u16: ctx.allocate(hkv * hd * 2)?,
            gden_f32: ctx.allocate(hkv * 4)?,
            v_splits,
            v_sq_f64: ctx.allocate(hkv * v_splits * hd * 8)?,
            k_page_tmp: None,
            v_page_tmp: None,
        })
    }

    fn page_tmp(
        slot: &mut Option<(usize, DeviceBuffer)>,
        ctx: &CudaContext,
        hkv: usize,
        chunk_rows: usize,
        row_words: usize,
    ) -> Result<&DeviceBuffer, EngError> {
        let need = hkv
            .checked_mul(chunk_rows)
            .and_then(|v| v.checked_mul(row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("seal page tmp overflow"))?;
        if slot.as_ref().is_none_or(|(rw, _)| *rw != row_words) {
            *slot = Some((row_words, ctx.allocate(need)?));
        }
        Ok(&slot.as_ref().expect("tmp allocated").1)
    }
}

struct ExactScratch {
    hkv: usize,
    gqa: usize,
    hd: usize,
    splits: usize,
    ex_m: DeviceBuffer,
    ex_l: DeviceBuffer,
    ex_v: DeviceBuffer,
}

impl ExactScratch {
    fn new(
        ctx: &CudaContext,
        hkv: usize,
        gqa: usize,
        hd: usize,
        splits: usize,
    ) -> Result<Self, EngError> {
        let ml_bytes = hkv
            .checked_mul(gqa)
            .and_then(|v| v.checked_mul(splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("exact scratch ml overflow"))?;
        let v_bytes = ml_bytes
            .checked_mul(hd)
            .ok_or_else(|| bad("exact scratch v overflow"))?;
        Ok(Self {
            hkv,
            gqa,
            hd,
            splits,
            ex_m: ctx.allocate(ml_bytes)?,
            ex_l: ctx.allocate(ml_bytes)?,
            ex_v: ctx.allocate(v_bytes)?,
        })
    }
}

struct QGramScratch {
    buf: DeviceBuffer,
    status: DeviceBuffer,
}

impl QGramScratch {
    fn new(ctx: &CudaContext, hkv: usize, hd: usize) -> Result<Self, EngError> {
        let tri_len = hd * (hd + 1) / 2;
        let bytes = hkv
            .checked_mul(tri_len)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| bad("q_gram scratch overflow"))?;
        Ok(Self {
            buf: ctx.allocate(bytes)?,
            status: ctx.allocate(4)?,
        })
    }
}

struct SlotState {
    hkv: usize,
    hd: usize,
    heads: Vec<HeadState>,
    exact: Option<ExactScratch>,
    q_gram_dev: Option<QGramScratch>,
    seal: Option<SealScratch>,
    q_rows_seen: u64,
    q_gram_dirty: bool,
}

impl SlotState {
    fn new(hkv: usize, hd: usize) -> Self {
        let heads = (0..hkv).map(|_| HeadState::new(hd)).collect();
        Self {
            hkv,
            hd,
            heads,
            exact: None,
            q_gram_dev: None,
            seal: None,
            q_rows_seen: 0,
            q_gram_dirty: false,
        }
    }

    fn reset(&mut self) {
        for h in &mut self.heads {
            h.reset();
        }
        self.q_rows_seen = 0;
        self.q_gram_dirty = false;
    }

    fn sealed_pages(&self) -> usize {
        self.heads
            .first()
            .and_then(|h| h.gpu.as_ref())
            .map_or(0, |g| g.uploaded_pages)
    }

    fn ensure_seal(
        &mut self,
        ctx: &CudaContext,
        chunk_rows: usize,
        sm_count: usize,
    ) -> Result<&mut SealScratch, EngError> {
        if self.seal.is_none() {
            self.seal = Some(SealScratch::new(
                ctx, self.hkv, self.hd, chunk_rows, sm_count,
            )?);
        }
        Ok(self.seal.as_mut().expect("seal scratch initialized"))
    }

    fn ensure_q_gram(&mut self, ctx: &CudaContext) -> Result<&QGramScratch, EngError> {
        if self.q_gram_dev.is_none() {
            self.q_gram_dev = Some(QGramScratch::new(ctx, self.hkv, self.hd)?);
        }
        Ok(self
            .q_gram_dev
            .as_ref()
            .expect("q_gram scratch initialized"))
    }

    /// Reads accumulated symmetric `f64` `Q^T Q` triangles once at a seal boundary (zero D2H
    /// syncs during prefill chunks).
    fn sync_q_gram(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        if !self.q_gram_dirty {
            return Ok(());
        }
        let Some(dev) = self.q_gram_dev.as_ref() else {
            return Ok(());
        };
        let mut st_bytes = [0u8; 4];
        dev.status.read_at(stream, 0, &mut st_bytes)?;
        let st = i32::from_le_bytes(st_bytes);
        if st != 0 {
            return Err(bad(&format!(
                "derived_q_gram raised non-finite status {st:#x}"
            )));
        }
        let tri_len = self.hd * (self.hd + 1) / 2;
        let mut raw = vec![0u8; self.hkv * tri_len * 8];
        dev.buf.read_at(stream, 0, &mut raw)?;
        let chunks = raw.as_chunks::<8>().0;
        for kvh in 0..self.hkv {
            let src = &chunks[kvh * tri_len..(kvh + 1) * tri_len];
            let head = &mut self.heads[kvh];
            let mut off = 0usize;
            for i in 0..self.hd {
                for j in i..self.hd {
                    head.q_gram[i * self.hd + j] = f64::from_le_bytes(src[off]);
                    off += 1;
                }
            }
            head.q_rows_seen = self.q_rows_seen;
        }
        self.q_gram_dirty = false;
        Ok(())
    }

    fn sealed_pages(&self) -> usize {
        self.heads.first().map_or(0, |h| h.page_ids.len())
    }

    fn ensure_exact(
        &mut self,
        ctx: &CudaContext,
        gqa: usize,
        sm_count: usize,
    ) -> Result<&ExactScratch, EngError> {
        let splits = auto_exact_splits(sm_count, self.hkv);
        let stale = self.exact.as_ref().is_none_or(|e| {
            e.hkv != self.hkv || e.gqa != gqa || e.hd != self.hd || e.splits != splits
        });
        if stale {
            self.exact = Some(ExactScratch::new(ctx, self.hkv, gqa, self.hd, splits)?);
        }
        Ok(self.exact.as_ref().expect("exact scratch initialized"))
    }

    #[allow(clippy::too_many_arguments)]
    fn seal_missing_pages(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        quota: &Quota,
        gqa: usize,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        committed_rows: usize,
        sm_count: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<bool, EngError> {
        let want_pages = committed_rows.saturating_sub(cfg.sink_exact) / cfg.chunk_rows;
        let have_pages = self.sealed_pages();
        if have_pages >= want_pages {
            return Ok(false);
        }
        let row_bytes = self
            .hkv
            .checked_mul(self.hd)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("kv row byte overflow"))?;
        if row_bytes == 0
            || k_cache.bytes() != v_cache.bytes()
            || !k_cache.bytes().is_multiple_of(row_bytes)
        {
            return Err(bad("kv_cache bytes incompatible with slot geometry"));
        }
        let cache_rows = k_cache.bytes() / row_bytes;
        let max_pages = cache_rows.saturating_sub(cfg.sink_exact) / cfg.chunk_rows;
        self.sync_q_gram(stream)?;
        let (hkv, hd) = (self.hkv, self.hd);
        let tri_len = hd * (hd + 1) / 2;
        let metrics: Vec<Vec<f64>> = self.heads.iter().map(|h| h.metric_matrix(hd)).collect();
        let seal = self.ensure_seal(ctx, cfg.chunk_rows, sm_count)?;
        let mut mu_raw = vec![0u8; hkv * hd * 8];
        let mut cov_raw = vec![0u8; hkv * tri_len * 8];
        let mut sq_raw = vec![0u8; hkv * seal.v_splits * hd * 8];
        let mut st_bytes = [0u8; 4];

        for p in have_pages..want_pages {
            let first = cfg.sink_exact + p * cfg.chunk_rows;
            if first
                .checked_add(cfg.chunk_rows)
                .is_none_or(|end| end > committed_rows || end > cache_rows)
            {
                return Err(bad(&format!(
                    "page {p} reaches beyond committed/cache rows"
                )));
            }
            let win = DerivedKvWindowShape {
                first_row: first,
                n_rows: cfg.chunk_rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
            };
            let mut k_tables = Vec::with_capacity(hkv);
            let mut v_tables = Vec::with_capacity(hkv);
            for (is_v, src_cache, avg_bits) in [
                (false, k_cache, f32::from(cfg.key_bits)),
                (true, v_cache, f32::from(cfg.value_bits)),
            ] {
                seal.status.write_at_enqueue(stream, 0, &[0u8; 4])?;
                seal.mu_f64.zero_at(stream, 0, seal.mu_f64.bytes())?;
                ctx.derived_kv_mu(
                    stream,
                    win,
                    src_cache,
                    seal.mu_f64.range(0, seal.mu_f64.bytes())?,
                    seal.status.range(0, 4)?,
                )?;
                ctx.derived_kv_cov(
                    stream,
                    win,
                    src_cache,
                    seal.mu_f64.range(0, seal.mu_f64.bytes())?,
                    seal.cov_f64.range(0, seal.cov_f64.bytes())?,
                    seal.status.range(0, 4)?,
                )?;
                seal.status.read_at(stream, 0, &mut st_bytes)?;
                let st = i32::from_le_bytes(st_bytes);
                if st != 0 {
                    return Err(bad(&format!(
                        "derived_kv moments raised status {st:#x} on page {p}"
                    )));
                }
                seal.mu_f64.read_at(stream, 0, &mut mu_raw)?;
                seal.cov_f64.read_at(stream, 0, &mut cov_raw)?;
                let mu_vals = mu_raw.as_chunks::<8>().0;
                let cov_vals = cov_raw.as_chunks::<8>().0;

                let mut tables = Vec::with_capacity(hkv);
                let mut all_mu = Vec::with_capacity(hkv * hd);
                let mut all_fwd = Vec::with_capacity(hkv * hd * hd);
                let mut all_gden = Vec::with_capacity(hkv);
                for (kvh, metric) in metrics.iter().enumerate() {
                    let mu_f32: Vec<f32> = mu_vals[kvh * hd..(kvh + 1) * hd]
                        .iter()
                        .map(|b| f64::from_le_bytes(*b) as f32)
                        .collect();
                    let tri = &cov_vals[kvh * tri_len..(kvh + 1) * tri_len];
                    let mut cov_mat = vec![0.0f64; hd * hd];
                    let mut off = 0usize;
                    for i in 0..hd {
                        for j in i..hd {
                            let val = f64::from_le_bytes(tri[off]);
                            cov_mat[i * hd + j] = val;
                            cov_mat[j * hd + i] = val;
                            off += 1;
                        }
                    }
                    let mut t = Table::new(hd, is_v);
                    kvq_codec::fit_cov(&mut t, &mu_f32, &cov_mat, cfg.chunk_rows, metric, is_v)
                        .map_err(|e| bad(&format!("fit_cov page {p} head {kvh}: {e}")))?;
                    all_mu.extend_from_slice(&t.mu);
                    all_fwd.extend_from_slice(&t.fwd);
                    all_gden.push(t.gain_den);
                    tables.push(t);
                }
                seal.mu_f32.write_at(stream, 0, &f32_bytes(&all_mu))?;
                seal.fwd_f32.write_at(stream, 0, &f32_bytes(&all_fwd))?;
                if is_v {
                    seal.gden_f32.write_at(stream, 0, &f32_bytes(&all_gden))?;
                    seal.status.write_at_enqueue(stream, 0, &[0u8; 4])?;
                    ctx.derived_v_shape_sigma(
                        stream,
                        win,
                        seal.v_splits,
                        src_cache,
                        seal.mu_f32.range(0, seal.mu_f32.bytes())?,
                        seal.fwd_f32.range(0, seal.fwd_f32.bytes())?,
                        seal.gden_f32.range(0, seal.gden_f32.bytes())?,
                        seal.v_sq_f64.range(0, seal.v_sq_f64.bytes())?,
                        seal.status.range(0, 4)?,
                    )?;
                    seal.status.read_at(stream, 0, &mut st_bytes)?;
                    let st = i32::from_le_bytes(st_bytes);
                    if st != 0 {
                        return Err(bad(&format!(
                            "derived_v_shape_sigma raised status {st:#x} on page {p}"
                        )));
                    }
                    seal.v_sq_f64.read_at(stream, 0, &mut sq_raw)?;
                    let sq_vals = sq_raw.as_chunks::<8>().0;
                    for (kvh, t) in tables.iter_mut().enumerate() {
                        for d in 0..hd {
                            let mut sum = 0.0f64;
                            for s in 0..seal.v_splits {
                                sum +=
                                    f64::from_le_bytes(sq_vals[(kvh * seal.v_splits + s) * hd + d]);
                            }
                            t.sigma[d] = (sum / cfg.chunk_rows as f64).sqrt() as f32;
                        }
                    }
                }
                let mut all_step = Vec::with_capacity(hkv * hd);
                let mut all_bits = Vec::with_capacity(hkv * hd);
                let mut all_perm = Vec::with_capacity(hkv * hd);
                let mut row_words = 0usize;
                for t in &mut tables {
                    kvq_codec::fit_bits(t, avg_bits);
                    let rw = kvq_codec::pack_words(t) + usize::from(is_v);
                    if row_words == 0 {
                        row_words = rw;
                    } else if row_words != rw {
                        return Err(bad("per-head packed row_words mismatch"));
                    }
                    all_step.extend_from_slice(&t.step);
                    all_bits.extend_from_slice(&t.bits);
                    all_perm.extend(kvq_codec::pack_perm(t).into_iter().map(|v| v as u16));
                }
                seal.step_f32.write_at(stream, 0, &f32_bytes(&all_step))?;
                seal.bits_u8.write_at(stream, 0, &all_bits)?;
                let perm_bytes: Vec<u8> = all_perm.iter().flat_map(|v| v.to_le_bytes()).collect();
                seal.perm_u16.write_at(stream, 0, &perm_bytes)?;
                let tmp_slot = if is_v {
                    &mut seal.v_page_tmp
                } else {
                    &mut seal.k_page_tmp
                };
                let tmp = SealScratch::page_tmp(tmp_slot, ctx, hkv, cfg.chunk_rows, row_words)?;
                seal.status.write_at_enqueue(stream, 0, &[0u8; 4])?;
                ctx.derived_kv_encode_pack(
                    stream,
                    win,
                    row_words,
                    is_v,
                    src_cache,
                    seal.mu_f32.range(0, seal.mu_f32.bytes())?,
                    seal.fwd_f32.range(0, seal.fwd_f32.bytes())?,
                    seal.step_f32.range(0, seal.step_f32.bytes())?,
                    seal.bits_u8.range(0, seal.bits_u8.bytes())?,
                    seal.perm_u16.range(0, seal.perm_u16.bytes())?,
                    is_v.then(|| seal.gden_f32.range(0, seal.gden_f32.bytes()))
                        .transpose()?,
                    tmp.range(0, tmp.bytes())?,
                    seal.status.range(0, 4)?,
                )?;
                seal.status.read_at(stream, 0, &mut st_bytes)?;
                let st = i32::from_le_bytes(st_bytes);
                if st != 0 {
                    return Err(bad(&format!(
                        "derived_kv_encode_pack raised status {st:#x} on page {p}"
                    )));
                }
                if is_v {
                    v_tables = tables;
                } else {
                    k_tables = tables;
                }
            }

            let k_rw = kvq_codec::pack_words(&k_tables[0]);
            let v_rw = kvq_codec::pack_words(&v_tables[0]) + 1;
            let exact_k2v1 = cfg.key_bits == 2
                && cfg.value_bits == 1
                && k_tables.iter().all(|t| t.bits.iter().all(|&b| b == 2))
                && v_tables.iter().all(|t| t.bits.iter().all(|&b| b == 1));
            let k_tmp = &seal.k_page_tmp.as_ref().expect("k tmp").1;
            let v_tmp = &seal.v_page_tmp.as_ref().expect("v tmp").1;
            let k_page_bytes = cfg.chunk_rows * k_rw * 4;
            let v_page_bytes = cfg.chunk_rows * v_rw * 4;
            let inv_bytes = hd * hd;
            let aux_bytes = 3 * hd * 4;
            let need_pages = p + 1;

            #[cfg(test)]
            let mut staged_tables = Vec::with_capacity(hkv);
            for kvh in 0..hkv {
                let head = &mut self.heads[kvh];
                if let Some(gpu) = head.gpu.as_mut() {
                    if gpu.k_row_words != k_rw || gpu.v_row_words != v_rw {
                        return Err(bad("derived page layout changed across seal boundaries"));
                    }
                    gpu.exact_k2v1 &= exact_k2v1;
                    gpu.ensure_capacity(
                        ctx, stream, quota, need_pages, max_pages, gqa, hd, sm_count, cfg,
                    )?;
                } else {
                    let n_splits =
                        auto_splits(sm_count, need_pages, gqa, cfg.chunk_rows, cfg.tile_g);
                    let upper = max_pages.max(need_pages);
                    let init_cap = need_pages.max(4).min(upper);
                    let part_cap = tight_part_cap(sm_count, init_cap, gqa, cfg.tile_g);
                    head.gpu = Some(GpuHeadBatch::alloc(
                        ctx,
                        quota,
                        init_cap,
                        cfg.chunk_rows,
                        k_rw,
                        v_rw,
                        hd,
                        n_splits,
                        part_cap,
                        exact_k2v1,
                    )?);
                }
                let gpu = head.gpu.as_ref().expect("gpu batch ready");
                ctx.copy_device(
                    stream,
                    k_tmp.range(kvh * k_page_bytes, k_page_bytes)?,
                    gpu.k_packed.range(p * k_page_bytes, k_page_bytes)?,
                )?;
                ctx.copy_device(
                    stream,
                    v_tmp.range(kvh * v_page_bytes, v_page_bytes)?,
                    gpu.v_packed.range(p * v_page_bytes, v_page_bytes)?,
                )?;
                let mut k_inv8 = vec![0i8; inv_bytes];
                let mut k_aux = vec![0.0f32; 3 * hd];
                kvq_codec::pack_table(&k_tables[kvh], &mut k_inv8, &mut k_aux);
                let mut v_inv8 = vec![0i8; inv_bytes];
                let mut v_aux = vec![0.0f32; 3 * hd];
                kvq_codec::pack_table(&v_tables[kvh], &mut v_inv8, &mut v_aux);
                gpu.k_inv8
                    .write_at(stream, p * inv_bytes, &i8_bytes(&k_inv8))?;
                gpu.k_aux
                    .write_at(stream, p * aux_bytes, &f32_bytes(&k_aux))?;
                gpu.v_inv8
                    .write_at(stream, p * inv_bytes, &i8_bytes(&v_inv8))?;
                gpu.v_aux
                    .write_at(stream, p * aux_bytes, &f32_bytes(&v_aux))?;
                #[cfg(test)]
                staged_tables.push((
                    k_tables[kvh].clone(),
                    v_tables[kvh].clone(),
                    k_inv8,
                    k_aux,
                    v_inv8,
                    v_aux,
                ));
            }
            // Commit page count and test table records atomically after every head copies cleanly.
            #[cfg(test)]
            for (head, tbl) in self.heads.iter_mut().zip(staged_tables) {
                head.test_tables.push(tbl);
            }
            for head in &mut self.heads {
                head.gpu.as_mut().expect("gpu batch").uploaded_pages = need_pages;
            }
        }
        Ok(true)
    }
}

struct RuntimeInner {
    cfg: DerivedRuntimeConfig,
    tenant: [u8; 32],
    quota: Arc<Quota>,
    sm_count: usize,
    slots: BTreeMap<usize, SlotState>,
    generation: u64,
    max_sealed_pages: usize,
}

/// Shared, zero-D2H steady-state decode runtime for `FIFI_KVQ_DERIVED_STATE=1`.
pub(crate) struct DerivedRuntime {
    inner: RefCell<RuntimeInner>,
    /// Latest tenant scope digest announced by the executor (`set_tenant_scope`).
    /// Shared across forked `LoopPart` runtimes so pooled jobs can announce another tenant
    /// without mutating an unrelated live session's bound tenant.
    desired_tenant: Arc<Cell<[u8; 32]>>,
    /// Once `fork_empty` is called (`PooledSessions`), `set_tenant_scope` updates only
    /// `desired_tenant`; each part re-binds its own `inner.tenant` at `fork_empty`/`reset`.
    pooled: Arc<Cell<bool>>,
}

impl DerivedRuntime {
    pub(crate) fn new(
        cfg: DerivedRuntimeConfig,
        tenant_scope: Option<&str>,
        sm_count: usize,
    ) -> Self {
        let tenant = optional_tenant_scope_digest(tenant_scope);
        Self {
            inner: RefCell::new(RuntimeInner {
                cfg,
                tenant,
                quota: Arc::new(Quota::new(0, cfg.quota_bytes)),
                sm_count: sm_count.max(1),
                slots: BTreeMap::new(),
                generation: 0,
                max_sealed_pages: 0,
            }),
            desired_tenant: Arc::new(Cell::new(tenant)),
            pooled: Arc::new(Cell::new(false)),
        }
    }

    /// True when `kv_len` crosses the next `chunk_rows` seal boundary for any linear slot,
    /// telling `LoopStep::exec_decode_step` to skip graph replay for that single seal step.
    pub(crate) fn needs_seal(&self, kv_len: usize) -> bool {
        let inner = self.inner.borrow();
        let next_pages = kv_len.saturating_sub(inner.cfg.sink_exact) / inner.cfg.chunk_rows;
        if inner.slots.is_empty() {
            return next_pages > 0;
        }
        inner.slots.values().any(|s| s.sealed_pages() < next_pages)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.inner.borrow().generation
    }

    pub(crate) fn set_tenant_scope(&self, scope: Option<&str>) {
        let digest = optional_tenant_scope_digest(scope);
        self.desired_tenant.set(digest);
        if self.pooled.get() {
            return;
        }
        let mut inner = self.inner.borrow_mut();
        if inner.tenant == digest {
            return;
        }
        inner.tenant = digest;
        for s in inner.slots.values_mut() {
            s.reset();
        }
        inner.max_sealed_pages = 0;
        inner.generation = inner.generation.wrapping_add(1);
    }

    pub(crate) fn reset(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.tenant = self.desired_tenant.get();
        for s in inner.slots.values_mut() {
            s.reset();
        }
        inner.max_sealed_pages = 0;
        inner.generation = inner.generation.wrapping_add(1);
    }

    #[cfg(test)]
    pub(crate) fn sealed_pages(&self, slot_id: usize) -> usize {
        self.inner
            .borrow()
            .slots
            .get(&slot_id)
            .map_or(0, SlotState::sealed_pages)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn after_prefill_chunk(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot_id: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        p0: usize,
        n: usize,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        query: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if n == 0 || !hq.is_multiple_of(hkv) {
            return Ok(());
        }
        let gqa = hq / hkv;
        if !(1..=16).contains(&gqa) || !hd.is_multiple_of(32) || !(32..=256).contains(&hd) {
            return Ok(());
        }
        let mut inner = self.inner.borrow_mut();
        let (cfg, sm_count) = (inner.cfg, inner.sm_count);
        let quota = Arc::clone(&inner.quota);
        let slot = inner
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotState::new(hkv, hd));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-session"));
        }
        // Accumulate causal Q^T Q entirely on device (zero D2H syncs per prefill chunk).
        let samples = n.min(MAX_Q_SAMPLES_PER_CHUNK);
        let zero_first = slot.q_rows_seen == 0;
        let qg = slot.ensure_q_gram(ctx)?;
        if zero_first {
            qg.status.write_at_enqueue(stream, 0, &[0u8; 4])?;
        }
        let q_bytes = n
            .checked_mul(hq)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("query byte size overflow"))?;
        ctx.derived_q_gram(
            stream,
            DerivedQGramShape {
                n_rows: n,
                sample_cap: MAX_Q_SAMPLES_PER_CHUNK,
                n_kv_head: hkv,
                gqa_group: gqa,
                head_dim: hd,
                zero_first,
            },
            DerivedQGramData {
                q: query.slice(0, q_bytes)?,
                q_gram: qg.buf.range(0, qg.buf.bytes())?,
                status: qg.status.range(0, 4)?,
            },
        )?;
        slot.q_rows_seen = slot.q_rows_seen.saturating_add((samples * gqa) as u64);
        slot.q_gram_dirty = true;
        let sealed = slot.seal_missing_pages(
            ctx,
            stream,
            &quota,
            gqa,
            k_cache,
            v_cache,
            p0 + n,
            sm_count,
            cfg,
        )?;
        if sealed {
            inner.max_sealed_pages = inner.max_sealed_pages.max(slot.sealed_pages());
            inner.generation = inner.generation.wrapping_add(1);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_attend_one(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot_id: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        cache_rows: usize,
        ld: usize,
        scale: f32,
        has_gate: bool,
        allow_seal: bool,
        commit_kv_len: Option<usize>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        query: DeviceRange<'_>,
        proj: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        kv_len: DeviceRange<'_>,
        status: DeviceRange<'_>,
        attended: DeviceRange<'_>,
    ) -> Result<bool, EngError> {
        if !hq.is_multiple_of(hkv) {
            return Ok(false);
        }
        let gqa = hq / hkv;
        if !(1..=16).contains(&gqa) || !hd.is_multiple_of(32) || !(32..=256).contains(&hd) {
            return Ok(false);
        }
        let mut inner = self.inner.borrow_mut();
        let (cfg, sm_count) = (inner.cfg, inner.sm_count);
        let quota = Arc::clone(&inner.quota);
        let slot = inner
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotState::new(hkv, hd));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-session"));
        }
        if allow_seal
            && let Some(len) = commit_kv_len
            && slot.seal_missing_pages(
                ctx, stream, &quota, gqa, k_cache, v_cache, len, sm_count, cfg,
            )?
        {
            inner.max_sealed_pages = inner.max_sealed_pages.max(slot.sealed_pages());
            inner.generation = inner.generation.wrapping_add(1);
        }
        let n_pages = slot.sealed_pages();
        let sealed_rows = n_pages * cfg.chunk_rows;
        let exact = slot.ensure_exact(ctx, gqa, sm_count)?;
        let ex_splits = exact.splits;

        // 1. Evaluate exact sink + tail rows across all KV heads in one device-kv_len launch.
        ctx.derived_exact_tail(
            stream,
            DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: cfg.sink_exact,
                sealed_rows,
                n_splits: ex_splits,
                scale,
            },
            DerivedExactTailData {
                q: query,
                k_cache,
                v_cache,
                kv_len,
                out_m: exact.ex_m.range(0, exact.ex_m.bytes())?,
                out_l: exact.ex_l.range(0, exact.ex_l.bytes())?,
                out_v: exact.ex_v.range(0, exact.ex_v.bytes())?,
                status,
            },
        )?;

        // 2. Evaluate sealed derived pages (when present) and merge entirely on device.
        let ex_ml_bytes = gqa * ex_splits * 4;
        let ex_v_bytes = ex_ml_bytes * hd;
        for kvh in 0..hkv {
            let q_head = query.slice(kvh * gqa * hd * 4, gqa * hd * 4)?;
            let out_head = attended.slice(kvh * gqa * hd * 4, gqa * hd * 4)?;
            let sk_head = match sinks {
                Some(sr) => Some(sr.slice(kvh * gqa * 4, gqa * 4)?),
                None => None,
            };
            let pj_opt = has_gate.then_some(proj).flatten();
            let (drv_m, drv_l, drv_v, n_splits) = if n_pages > 0 {
                let gpu = slot.heads[kvh]
                    .gpu
                    .as_ref()
                    .ok_or_else(|| bad("missing uploaded derived batch"))?;
                let kp_b = n_pages * gpu.rows_per_page * gpu.k_row_words * 4;
                let vp_b = n_pages * gpu.rows_per_page * gpu.v_row_words * 4;
                let inv_b = n_pages * hd * hd;
                let aux_b = n_pages * 3 * hd * 4;
                let ml_b = n_pages * gpu.n_splits * gqa * 4;
                let ov_b = ml_b * hd;
                ctx.derived_k2v1_attn_gqa_pages_with_mode(
                    stream,
                    DerivedK2v1GqaShape {
                        head_dim: hd,
                        rows: gpu.rows_per_page,
                        k_row_words: gpu.k_row_words,
                        v_row_words: gpu.v_row_words,
                        n_splits: gpu.n_splits,
                        gqa_group: gqa,
                        tile_g: cfg.tile_g,
                        scale,
                    },
                    n_pages,
                    false,
                    gpu.exact_k2v1,
                    DerivedK2v1Data {
                        q: q_head,
                        k_packed: gpu.k_packed.range(0, kp_b)?,
                        k_inv8: gpu.k_inv8.range(0, inv_b)?,
                        k_aux: gpu.k_aux.range(0, aux_b)?,
                        v_packed: gpu.v_packed.range(0, vp_b)?,
                        v_inv8: gpu.v_inv8.range(0, inv_b)?,
                        v_aux: gpu.v_aux.range(0, aux_b)?,
                        out_m: gpu.out_m.range(0, ml_b)?,
                        out_l: gpu.out_l.range(0, ml_b)?,
                        out_v: gpu.out_v.range(0, ov_b)?,
                        status,
                    },
                )?;
                (
                    Some(gpu.out_m.range(0, ml_b)?),
                    Some(gpu.out_l.range(0, ml_b)?),
                    Some(gpu.out_v.range(0, ov_b)?),
                    gpu.n_splits,
                )
            } else {
                (None, None, None, 0)
            };
            ctx.derived_k2v1_merge_combine(
                stream,
                DerivedK2v1MergeCombineShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits,
                    exact_splits: ex_splits,
                    head_base: kvh * gqa,
                    ld: if pj_opt.is_some() { ld } else { 0 },
                },
                DerivedK2v1MergeCombineData {
                    drv_m,
                    drv_l,
                    drv_v,
                    ex_m: exact.ex_m.range(kvh * ex_ml_bytes, ex_ml_bytes)?,
                    ex_l: exact.ex_l.range(kvh * ex_ml_bytes, ex_ml_bytes)?,
                    ex_v: exact.ex_v.range(kvh * ex_v_bytes, ex_v_bytes)?,
                    sinks: sk_head,
                    proj: pj_opt,
                    out: out_head,
                    status,
                },
            )?;
        }
        Ok(true)
    }
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("derived cuda_runtime: {what}"))
}

fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

type ActiveDerived = (Arc<DerivedRuntime>, bool, Option<usize>);

thread_local! {
    static ACTIVE_DERIVED: RefCell<Option<ActiveDerived>> = const { RefCell::new(None) };
}

/// Scoped RAII binding attaching a `LoopStep` instance's own `DerivedRuntime` to the current
/// synchronous step on this thread (restores previous binding on drop, even on unwind).
pub(crate) struct DerivedScopeGuard {
    prev: Option<ActiveDerived>,
}

impl DerivedScopeGuard {
    pub(crate) fn enter(
        runtime: Arc<DerivedRuntime>,
        allow_seal: bool,
        commit_kv_len: Option<usize>,
    ) -> Self {
        let prev = ACTIVE_DERIVED
            .with_borrow_mut(|slot| slot.replace((runtime, allow_seal, commit_kv_len)));
        Self { prev }
    }
}

/// Lightweight per-`LoopStep` slot owning an optional `DerivedRuntime` and its last synced
/// graph generation (`None` when `FIFI_KVQ_DERIVED_STATE=0` or ineligible).
pub(crate) struct StepDerived {
    rt: Option<Arc<DerivedRuntime>>,
    generation: u64,
}

impl StepDerived {
    pub(crate) fn open(
        ctx: &CudaContext,
        layers: &[crate::family::step::recipe::Layer],
        attn_slot_window: &[Option<usize>],
        heads_kv: usize,
        head_dim: usize,
        cache_rows: usize,
        eligible: bool,
    ) -> Result<Self, EngError> {
        let (rt, generation) = open_for_step(
            ctx,
            layers,
            attn_slot_window,
            heads_kv,
            head_dim,
            cache_rows,
            eligible,
        )?;
        Ok(Self { rt, generation })
    }

    pub(crate) fn set_tenant_scope(&self, scope: Option<&str>) {
        if let Some(d) = &self.rt {
            d.set_tenant_scope(scope);
        }
    }

    pub(crate) fn scope(
        &self,
        allow_seal: bool,
        commit_kv_len: Option<usize>,
    ) -> Option<DerivedScopeGuard> {
        scope_opt(&self.rt, allow_seal, commit_kv_len)
    }

    pub(crate) fn decode_prepare(
        &self,
        eval_active: bool,
        pos: usize,
    ) -> (bool, bool, Option<DerivedScopeGuard>) {
        decode_prepare(&self.rt, eval_active, pos, self.generation)
    }

    pub(crate) fn fork_empty(&self) -> Self {
        let Some(d) = &self.rt else {
            return Self {
                rt: None,
                generation: 0,
            };
        };
        d.pooled.set(true);
        let inner = d.inner.borrow();
        let rt = Arc::new(DerivedRuntime {
            inner: RefCell::new(RuntimeInner {
                cfg: inner.cfg,
                tenant: d.desired_tenant.get(),
                quota: Arc::clone(&inner.quota),
                sm_count: inner.sm_count,
                slots: BTreeMap::new(),
                generation: 0,
                max_sealed_pages: 0,
            }),
            desired_tenant: Arc::clone(&d.desired_tenant),
            pooled: Arc::clone(&d.pooled),
        });
        Self {
            rt: Some(rt),
            generation: 0,
        }
    }

    pub(crate) fn sync(&mut self) {
        sync_gen(&self.rt, &mut self.generation);
    }

    pub(crate) fn sync_changed(&mut self) -> bool {
        let Some(d) = self.rt.as_ref() else {
            return false;
        };
        let next = d.generation();
        let changed = next != self.generation;
        self.generation = next;
        changed
    }

    pub(crate) fn reset(&mut self) -> bool {
        reset_opt(&self.rt, &mut self.generation)
    }
}

/// Constructs a per-`LoopStep` `DerivedRuntime` when `FIFI_KVQ_DERIVED_STATE=1` on eligible
/// linear FP16 non-dormant non-CoW steps.
fn open_for_step(
    ctx: &CudaContext,
    layers: &[crate::family::step::recipe::Layer],
    attn_slot_window: &[Option<usize>],
    heads_kv: usize,
    head_dim: usize,
    cache_rows: usize,
    eligible: bool,
) -> Result<(Option<Arc<DerivedRuntime>>, u64), EngError> {
    if !eligible || !crate::family::step::derived_state::enabled() {
        return Ok((None, 0));
    }
    let full_slots = layers
        .iter()
        .filter(|l| {
            matches!(
                l.mixer,
                crate::family::step::recipe::Mixer::Attend { slot, .. }
                    if attn_slot_window.get(slot).copied().flatten().is_none()
            )
        })
        .count();
    if full_slots == 0 {
        return Ok((None, 0));
    }
    let quota_bytes = cache_rows
        .saturating_mul(heads_kv)
        .saturating_mul(head_dim)
        .saturating_mul(4)
        .saturating_mul(full_slots);
    let cfg = DerivedRuntimeConfig::default_k4v4_qcov(quota_bytes);
    let rt = Arc::new(DerivedRuntime::new(
        cfg,
        None,
        ctx.device_multiprocessors()?,
    ));
    let generation = rt.generation();
    Ok((Some(rt), generation))
}

pub(crate) fn scope_opt(
    rt: &Option<Arc<DerivedRuntime>>,
    allow_seal: bool,
    commit_kv_len: Option<usize>,
) -> Option<DerivedScopeGuard> {
    rt.as_ref()
        .map(|d| DerivedScopeGuard::enter(Arc::clone(d), allow_seal, commit_kv_len))
}

pub(crate) fn decode_prepare(
    rt: &Option<Arc<DerivedRuntime>>,
    eval_active: bool,
    pos: usize,
    generation: u64,
) -> (bool, bool, Option<DerivedScopeGuard>) {
    if eval_active {
        return (false, false, None);
    }
    let Some(d) = rt.as_ref() else {
        return (false, false, None);
    };
    let need_seal = d.needs_seal(pos + 1);
    let need_forget = need_seal || d.generation() != generation;
    let scope = Some(DerivedScopeGuard::enter(
        Arc::clone(d),
        need_seal,
        Some(pos + 1),
    ));
    (need_seal, need_forget, scope)
}

pub(crate) fn sync_gen(rt: &Option<Arc<DerivedRuntime>>, generation: &mut u64) {
    if let Some(d) = rt.as_ref() {
        *generation = d.generation();
    }
}

pub(crate) fn reset_opt(rt: &Option<Arc<DerivedRuntime>>, generation: &mut u64) -> bool {
    let Some(d) = rt.as_ref() else {
        return false;
    };
    d.reset();
    *generation = d.generation();
    true
}

impl Drop for DerivedScopeGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_DERIVED.with_borrow_mut(|slot| *slot = prev);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn after_prefill_chunk_if_active(
    ctx: &CudaContext,
    stream: &DeviceStream,
    slot_id: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    p0: usize,
    n: usize,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    query: DeviceRange<'_>,
) -> Result<(), EngError> {
    let active = ACTIVE_DERIVED.with_borrow(|slot| slot.as_ref().map(|(r, _, _)| Arc::clone(r)));
    match active {
        Some(rt) => rt.after_prefill_chunk(
            ctx, stream, slot_id, hq, hkv, hd, p0, n, k_cache, v_cache, query,
        ),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_attend_one_if_active(
    ctx: &CudaContext,
    stream: &DeviceStream,
    slot_id: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    cache_rows: usize,
    ld: usize,
    scale: f32,
    has_gate: bool,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    query: DeviceRange<'_>,
    proj: Option<DeviceRange<'_>>,
    sinks: Option<DeviceRange<'_>>,
    kv_len: DeviceRange<'_>,
    status: DeviceRange<'_>,
    attended: DeviceRange<'_>,
) -> Result<bool, EngError> {
    let active = ACTIVE_DERIVED.with_borrow(|slot| {
        slot.as_ref()
            .map(|(r, seal, len)| (Arc::clone(r), *seal, *len))
    });
    match active {
        Some((rt, allow_seal, commit_kv_len)) => rt.decode_attend_one(
            ctx,
            stream,
            slot_id,
            hq,
            hkv,
            hd,
            cache_rows,
            ld,
            scale,
            has_gate,
            allow_seal,
            commit_kv_len,
            k_cache,
            v_cache,
            query,
            proj,
            sinks,
            kv_len,
            status,
            attended,
        ),
        None => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::flint::reference::AttentionPartial;
    use crate::kernels::cuda::device_present;
    use half::f16;

    #[test]
    fn sm_aware_split_planning_scales_with_device_multiprocessors() {
        // RTX 3090 (82 SMs -> target 164 CTAs) vs RTX 4050 (20 SMs -> target 40 CTAs).
        assert_eq!(auto_splits(82, 4, 4, 8192, 4), 41);
        assert_eq!(auto_splits(82, 8, 4, 8192, 4), 21);
        assert_eq!(auto_splits(82, 16, 4, 8192, 4), 11);
        assert_eq!(auto_splits(82, 32, 4, 8192, 4), 6);
        assert_eq!(auto_splits(82, 32, 8, 8192, 4), 3);
        assert_eq!(auto_splits(20, 4, 4, 8192, 4), 10);
        assert_eq!(auto_splits(20, 32, 8, 8192, 4), 1);
        assert_eq!(auto_splits(82, 1, 1, 64, 4), 64);
        assert_eq!(auto_exact_splits(82, 2), 64);
        assert_eq!(auto_exact_splits(20, 4), 10);
        assert_eq!(auto_exact_splits(20, 64), 1);
        for sm in [20usize, 82, 128] {
            for gqa in [1usize, 2, 4, 6, 8, 12, 16] {
                for cap in [1usize, 2, 4, 8, 32] {
                    let bound = tight_part_cap(sm, cap, gqa, 4);
                    for n_pages in 1..=cap {
                        let s = auto_splits(sm, n_pages, gqa, 8192, 4);
                        assert!(n_pages * s * gqa <= bound);
                    }
                }
            }
        }
    }

    #[test]
    fn pooled_tenant_scope_does_not_clobber_active_part() {
        let cfg = DerivedRuntimeConfig::default_k4v4_qcov(1024);
        let mut part_a = StepDerived {
            rt: Some(Arc::new(DerivedRuntime::new(cfg, Some("tenant-a"), 82))),
            generation: 0,
        };
        let digest_a = optional_tenant_scope_digest(Some("tenant-a"));
        let digest_b = optional_tenant_scope_digest(Some("tenant-b"));
        let digest_c = optional_tenant_scope_digest(Some("tenant-c"));

        // Standalone mode updates bound tenant and bumps generation immediately.
        part_a.set_tenant_scope(Some("tenant-c"));
        let rt_a = part_a.rt.as_ref().unwrap();
        assert_eq!(rt_a.inner.borrow().tenant, digest_c);
        assert_eq!(rt_a.generation(), 1);
        part_a.set_tenant_scope(Some("tenant-a"));
        assert_eq!(rt_a.inner.borrow().tenant, digest_a);
        assert_eq!(rt_a.generation(), 2);

        // Once pooled (`fork_empty`), announcing another tenant for an unrelated job does NOT
        // mutate or wipe part_a, while new forks and explicit resets bind the desired tenant.
        let mut part_b = part_a.fork_empty();
        part_a.set_tenant_scope(Some("tenant-b"));
        assert_eq!(part_a.rt.as_ref().unwrap().inner.borrow().tenant, digest_a);
        assert_eq!(part_a.rt.as_ref().unwrap().generation(), 2);
        assert_eq!(part_b.rt.as_ref().unwrap().inner.borrow().tenant, digest_a);
        assert!(part_b.reset());
        assert_eq!(part_b.rt.as_ref().unwrap().inner.borrow().tenant, digest_b);
        assert_eq!(part_a.rt.as_ref().unwrap().inner.borrow().tenant, digest_a);
    }

    #[test]
    fn derived_runtime_lifecycle_and_device_parity() {
        let cfg = DerivedRuntimeConfig {
            chunk_rows: 64,
            key_bits: 4,
            value_bits: 4,
            sink_exact: 4,
            tile_g: 4,
            quota_bytes: 64 << 20,
        };
        let rt = DerivedRuntime::new(cfg, Some("tenant-a"), 82);
        assert!(!rt.needs_seal(67));
        assert!(rt.needs_seal(68));
        let g0 = rt.generation();
        rt.set_tenant_scope(Some("tenant-a"));
        assert_eq!(rt.generation(), g0);
        rt.set_tenant_scope(Some("tenant-b"));
        assert_ne!(rt.generation(), g0);

        if !device_present("derived_runtime_lifecycle_and_device_parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda");
        let stream = ctx.stream().expect("stream");
        let (hkv, gqa, hd, prefill_rows, decode_rows) = (2usize, 4usize, 128usize, 68usize, 7usize);
        let hq = hkv * gqa;
        let kv_len = prefill_rows + decode_rows;
        let cache_rows = kv_len + 8;
        let ld = hq * 2 * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let f16_bytes =
            |v: &[f16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };

        let k_f16: Vec<f16> = (0..cache_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.17).cos()) * 0.5))
            .collect();
        let v_f16: Vec<f16> = (0..cache_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.23).sin()) * 0.5))
            .collect();
        let q_pre: Vec<f32> = (0..prefill_rows * hq * hd)
            .map(|i| ((i as f32 * 0.31).sin()) * 0.25)
            .collect();
        let q_dec: Vec<f32> = (0..hq * hd)
            .map(|i| ((i as f32 * 0.29).cos()) * 0.3)
            .collect();
        let sinks: Vec<f32> = (0..hq).map(|h| 0.1 - 0.05 * h as f32).collect();
        let proj: Vec<f32> = (0..ld).map(|i| ((i as f32 * 0.13).sin()) * 1.5).collect();

        let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k");
        let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v");
        let qp_dev = ctx.upload(&f32_bytes(&q_pre)).expect("qp");
        let qd_dev = ctx.upload(&f32_bytes(&q_dec)).expect("qd");
        let sk_dev = ctx.upload(&f32_bytes(&sinks)).expect("sk");
        let pj_dev = ctx.upload(&f32_bytes(&proj)).expect("pj");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kvl");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
        let out_dev = ctx.allocate(hq * hd * 4).expect("out");

        // Prefill seals page 0 (rows 4..68) and accumulates causal Q^T Q.
        rt.after_prefill_chunk(
            &ctx,
            &stream,
            0,
            hq,
            hkv,
            hd,
            0,
            prefill_rows,
            k_dev.range(0, k_dev.bytes()).expect("kr"),
            v_dev.range(0, v_dev.bytes()).expect("vr"),
            qp_dev.range(0, qp_dev.bytes()).expect("qpr"),
        )
        .expect("prefill chunk");
        assert_eq!(rt.sealed_pages(0), 1);
        assert!(!rt.needs_seal(kv_len));

        // Steady-state decode with allow_seal=false reads page 0 + sink + tail with zero D2H.
        let ran = rt
            .decode_attend_one(
                &ctx,
                &stream,
                0,
                hq,
                hkv,
                hd,
                cache_rows,
                ld,
                scale,
                true,
                false,
                Some(kv_len),
                k_dev.range(0, k_dev.bytes()).expect("kr"),
                v_dev.range(0, v_dev.bytes()).expect("vr"),
                qd_dev.range(0, qd_dev.bytes()).expect("qdr"),
                Some(pj_dev.range(0, pj_dev.bytes()).expect("pjr")),
                Some(sk_dev.range(0, sk_dev.bytes()).expect("skr")),
                kv_len_dev.range(0, 4).expect("kvlr"),
                st_dev.range(0, 4).expect("str"),
                out_dev.range(0, out_dev.bytes()).expect("outr"),
            )
            .expect("decode");
        assert!(ran);
        let mut st_bytes = [0u8; 4];
        st_dev.read_at(&stream, 0, &mut st_bytes).expect("read st");
        assert_eq!(u32::from_le_bytes(st_bytes), 0);
        let mut out_bytes = vec![0u8; hq * hd * 4];
        out_dev
            .read_at(&stream, 0, &mut out_bytes)
            .expect("read out");
        let got = bytes_to_f32(&out_bytes);

        // Compare against independent CPU unpack + decode reference over the GPU-packed pages.
        let inner = rt.inner.borrow();
        let slot = inner.slots.get(&0).expect("slot");
        for kvh in 0..hkv {
            let gpu = slot.heads[kvh].gpu.as_ref().expect("gpu batch");
            let (kt, vt, k_inv8, k_aux, v_inv8, v_aux) = &slot.heads[kvh].test_tables[0];
            let mut k_raw = vec![0u8; cfg.chunk_rows * gpu.k_row_words * 4];
            let mut v_raw = vec![0u8; cfg.chunk_rows * gpu.v_row_words * 4];
            gpu.k_packed.read_at(&stream, 0, &mut k_raw).expect("kp");
            gpu.v_packed.read_at(&stream, 0, &mut v_raw).expect("vp");
            let k_packed: Vec<u32> = k_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let v_packed: Vec<u32> = v_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let mut k_codes = vec![0i8; cfg.chunk_rows * hd];
            let mut v_codes = vec![0i8; cfg.chunk_rows * hd];
            let mut v_gain = vec![0.0f32; cfg.chunk_rows];
            kvq_codec::unpack_rows(kt, &k_packed, &mut k_codes, &mut []);
            kvq_codec::unpack_rows(vt, &v_packed, &mut v_codes, &mut v_gain);
            let k_perm = kvq_codec::pack_perm(kt);
            let v_perm = kvq_codec::pack_perm(vt);
            let mut k_dec = vec![0.0f64; cfg.chunk_rows * hd];
            let mut v_dec = vec![0.0f64; cfg.chunk_rows * hd];
            for r in 0..cfg.chunk_rows {
                let g_v = f64::from(v_gain[r]);
                for i in 0..hd {
                    let mut ks = f64::from(k_aux[hd + i]);
                    let mut vs = f64::from(v_aux[hd + i]);
                    for (c, (&pk, &pv)) in k_perm.iter().zip(&v_perm).enumerate() {
                        ks += (f64::from(k_codes[r * hd + pk]) + 0.5)
                            * f64::from(k_aux[c])
                            * f64::from(k_inv8[i * hd + c]);
                        vs += (f64::from(v_codes[r * hd + pv]) + 0.5)
                            * f64::from(v_aux[c])
                            * g_v
                            * f64::from(v_inv8[c * hd + i]);
                    }
                    k_dec[r * hd + i] = ks;
                    v_dec[r * hd + i] = vs;
                }
            }
            for g in 0..gqa {
                let h = kvh * gqa + g;
                let qh = &q_dec[h * hd..(h + 1) * hd];
                let mut part = AttentionPartial::new(hd).expect("partial");
                for r in (0..cfg.sink_exact).chain((cfg.sink_exact + cfg.chunk_rows)..kv_len) {
                    let off = (r * hkv + kvh) * hd;
                    let mut dot = 0.0f64;
                    let mut vr = Vec::with_capacity(hd);
                    for d in 0..hd {
                        dot += f64::from(qh[d]) * f64::from(k_f16[off + d].to_f32());
                        vr.push(f64::from(v_f16[off + d].to_f32()));
                    }
                    part.push(f64::from(scale) * dot, &vr).expect("push");
                }
                for r in 0..cfg.chunk_rows {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(qh[d]) * k_dec[r * hd + d];
                    }
                    part.push(f64::from(scale) * dot, &v_dec[r * hd..(r + 1) * hd])
                        .expect("push drv");
                }
                let want = part.finish(f64::from(sinks[h])).expect("finish");
                for d in 0..hd {
                    let gate = f64::from(proj[h * 2 * hd + hd + d]);
                    let w = (want[d] * (1.0 / (1.0 + (-gate).exp()))) as f32;
                    let diff = (got[h * hd + d] - w).abs();
                    assert!(diff < 1e-4, "h={h} d={d} got={} want={w}", got[h * hd + d]);
                }
            }
        }
        drop(inner);

        // Tenant change and reset must clear all fitted pages and advance generation.
        let g1 = rt.generation();
        rt.set_tenant_scope(Some("tenant-c"));
        assert_ne!(rt.generation(), g1);
        assert_eq!(rt.sealed_pages(0), 0);
        let g2 = rt.generation();
        rt.reset();
        assert_ne!(rt.generation(), g2);
        assert_eq!(rt.sealed_pages(0), 0);

        // Multi-page ensure_capacity 4 -> 5 D2D growth check (and cap at max_pages = 5).
        let grow_rows = cfg.sink_exact + 5 * cfg.chunk_rows;
        let grow_cache = grow_rows + 8;
        let rt_grow = DerivedRuntime::new(cfg, Some("tenant-g"), 82);
        let kg: Vec<f16> = (0..grow_cache * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.11).cos()) * 0.4))
            .collect();
        let vg: Vec<f16> = (0..grow_cache * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.19).sin()) * 0.4))
            .collect();
        let qg: Vec<f32> = (0..grow_rows * hq * hd)
            .map(|i| ((i as f32 * 0.27).sin()) * 0.2)
            .collect();
        let kg_dev = ctx.upload(&f16_bytes(&kg)).expect("kg");
        let vg_dev = ctx.upload(&f16_bytes(&vg)).expect("vg");
        let qg_dev = ctx.upload(&f32_bytes(&qg)).expect("qg");
        rt_grow
            .after_prefill_chunk(
                &ctx,
                &stream,
                0,
                hq,
                hkv,
                hd,
                0,
                cfg.sink_exact + 4 * cfg.chunk_rows,
                kg_dev.range(0, kg_dev.bytes()).expect("kgr"),
                vg_dev.range(0, vg_dev.bytes()).expect("vgr"),
                qg_dev
                    .range(0, (cfg.sink_exact + 4 * cfg.chunk_rows) * hq * hd * 4)
                    .expect("qgr1"),
            )
            .expect("seal 4 pages");
        assert_eq!(rt_grow.sealed_pages(0), 4);
        rt_grow
            .after_prefill_chunk(
                &ctx,
                &stream,
                0,
                hq,
                hkv,
                hd,
                cfg.sink_exact + 4 * cfg.chunk_rows,
                cfg.chunk_rows,
                kg_dev.range(0, kg_dev.bytes()).expect("kgr"),
                vg_dev.range(0, vg_dev.bytes()).expect("vgr"),
                qg_dev
                    .range(
                        (cfg.sink_exact + 4 * cfg.chunk_rows) * hq * hd * 4,
                        cfg.chunk_rows * hq * hd * 4,
                    )
                    .expect("qgr2"),
            )
            .expect("grow 4 -> 5 pages");
        assert_eq!(rt_grow.sealed_pages(0), 5);
        assert_eq!(
            rt_grow.inner.borrow().slots[&0].heads[0]
                .gpu
                .as_ref()
                .expect("gpu")
                .page_cap,
            5
        );
    }
}
