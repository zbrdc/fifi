//! Test-only CUDA `DerivedStore` end-to-end evaluator hook for `LoopStep` (`lineage_quality_leg`).
//!
//! Runs real `DerivedStore::fit` + `DerivedPageBatch::pack` + CUDA
//! `derived_k2v1_attn_gqa_pages_with_mode` + `derived_k2v1_merge` on sealed pages while keeping
//! `sink_exact` and recent `tail` rows exact, merged in `f64` with optional learned sinks
//! and `sigmoid(gate)`. Non-test binaries never compile this module. It stays strictly opt-in
//! through a scoped guard.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use half::f16;

use super::page_batch::DerivedPageBatch;
use crate::EngError;
use crate::family::mem::quota::Quota;
use crate::family::step::derived_state::{
    CodecConfig, DerivedIdentity, DerivedStore, PageKey, Plane, PlaneView,
};
use crate::kernels::cuda::resident::derived_k2v1_attn::{
    DerivedK2v1Data, DerivedK2v1GqaShape, DerivedK2v1MergeData, DerivedK2v1MergeShape, MAX_SPLITS,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Regularization factor scaled by mean diagonal of causal `Q^T Q` so Cholesky stays SPD.
const QCOV_REG_EPS: f64 = 1e-4;
/// Upper bound per `(slot, kv_head)` derived store quota inside the test evaluator (2 GiB).
const EVAL_QUOTA_BYTES: usize = 2 << 30;
/// Tenant digest reserved for the single-session quality evaluator.
const EVAL_TENANT: [u8; 32] = [0xD3; 32];

thread_local! {
    static ACTIVE_EVAL: RefCell<Option<DerivedKvEval>> = const { RefCell::new(None) };
}

/// Covariance metric used to fit `DerivedStore` pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvalMetric {
    /// Euclidean identity metric (`I_D`). It has zero query dependence.
    Identity,
    /// Strictly causal empirical query Gram matrix (`Q^T Q + eps * (tr/D) * I`).
    QueryCov,
}

/// Configuration for one `DerivedKvEval` run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DerivedEvalConfig {
    /// A `true` value forces 0 derived pages and evaluates exact `F16` rows through the evaluator.
    pub(crate) exact_only: bool,
    pub(crate) key_bits: u8,
    pub(crate) value_bits: u8,
    pub(crate) chunk_rows: usize,
    pub(crate) sink_exact: usize,
    pub(crate) metric: EvalMetric,
    /// A `true` value writes decoded `F16` reconstructions of sealed pages back to the live
    /// `cache.k`/`cache.v` after each prefill chunk. Thus later prefill chunks see quantized KV.
    pub(crate) prefill_quant: bool,
    pub(crate) n_splits: Option<usize>,
    pub(crate) tile_g: usize,
}

impl DerivedEvalConfig {
    /// Parses `KVQ_DERIVED` (`exact_only` or `k=2,v=1,chunk=1024,sink=4,metric=identity,...`).
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        let trimmed = raw.trim();
        if trimmed == "exact_only" {
            return Ok(Self {
                exact_only: true,
                key_bits: 2,
                value_bits: 1,
                chunk_rows: 1024,
                sink_exact: 0,
                metric: EvalMetric::Identity,
                prefill_quant: false,
                n_splits: None,
                tile_g: 4,
            });
        }
        let mut cfg = Self {
            exact_only: false,
            key_bits: 2,
            value_bits: 1,
            chunk_rows: 1024,
            sink_exact: 0,
            metric: EvalMetric::Identity,
            prefill_quant: false,
            n_splits: None,
            tile_g: 4,
        };
        for pair in trimmed.split(',').filter(|s| !s.trim().is_empty()) {
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| bad(&format!("KVQ_DERIVED entry {pair:?} missing '='")))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "k" => cfg.key_bits = parse_u8(k, v, 1, 8)?,
                "v" => cfg.value_bits = parse_u8(k, v, 1, 8)?,
                "chunk" => {
                    let c = parse_usize(k, v)?;
                    if c == 0 {
                        return Err(bad("chunk must be >= 1"));
                    }
                    cfg.chunk_rows = c;
                }
                "sink" => cfg.sink_exact = parse_usize(k, v)?,
                "metric" => {
                    cfg.metric = match v {
                        "identity" | "id" => EvalMetric::Identity,
                        "qcov" | "qtq" => EvalMetric::QueryCov,
                        other => return Err(bad(&format!("unknown metric {other:?}"))),
                    };
                }
                "prefill_quant" => {
                    cfg.prefill_quant = match v {
                        "0" | "false" => false,
                        "1" | "true" => true,
                        other => return Err(bad(&format!("invalid prefill_quant {other:?}"))),
                    };
                }
                "n_splits" => {
                    if v == "auto" {
                        cfg.n_splits = None;
                    } else {
                        let s = parse_usize(k, v)?;
                        if s == 0 || s > MAX_SPLITS {
                            return Err(bad("n_splits must be in 1..=256"));
                        }
                        cfg.n_splits = Some(s);
                    }
                }
                "tile_g" => {
                    let t = parse_usize(k, v)?;
                    if !matches!(t, 2 | 4 | 8) {
                        return Err(bad("tile_g must be 2, 4, or 8"));
                    }
                    cfg.tile_g = t;
                }
                other => return Err(bad(&format!("unknown KVQ_DERIVED key {other:?}"))),
            }
        }
        Ok(cfg)
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.chunk_rows == 0 {
            return Err(bad("chunk_rows must be >= 1"));
        }
        if !(1..=8).contains(&self.key_bits) || !(1..=8).contains(&self.value_bits) {
            return Err(bad("key_bits and value_bits must be in 1..=8"));
        }
        if !matches!(self.tile_g, 2 | 4 | 8) {
            return Err(bad("tile_g must be 2, 4, or 8"));
        }
        if let Some(s) = self.n_splits
            && (s == 0 || s > MAX_SPLITS)
        {
            return Err(bad("n_splits must be in 1..=256"));
        }
        Ok(())
    }
}

/// Summary counters rendered as JSON at the end of a window or run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EvalStats {
    pub(crate) decode_calls: u64,
    pub(crate) prefill_chunks: u64,
    pub(crate) pages_fitted: u64,
    pub(crate) batch_uploads: u64,
    pub(crate) exact_k2v1_launches: u64,
    pub(crate) generic_launches: u64,
    pub(crate) prefill_pages_written: u64,
    pub(crate) qcov_zero_fallbacks: u64,
    pub(crate) derived_bytes_peak: usize,
    pub(crate) fp16_sealed_bytes_peak: usize,
}

impl EvalStats {
    pub(crate) fn to_json_line(self, cfg: DerivedEvalConfig) -> String {
        let ratio = if self.derived_bytes_peak > 0 {
            self.fp16_sealed_bytes_peak as f64 / self.derived_bytes_peak as f64
        } else {
            0.0
        };
        format!(
            "{{\"exact_only\":{},\"k\":{},\"v\":{},\"chunk\":{},\"sink\":{},\"metric\":\"{:?}\",\
             \"prefill_quant\":{},\"decode_calls\":{},\"prefill_chunks\":{},\"pages_fitted\":{},\
             \"batch_uploads\":{},\"exact_k2v1_launches\":{},\"generic_launches\":{},\
             \"prefill_pages_written\":{},\"qcov_zero_fallbacks\":{},\
             \"derived_bytes_peak\":{},\"fp16_sealed_bytes_peak\":{},\"store_ratio_vs_fp16\":{ratio:.4}}}",
            cfg.exact_only,
            cfg.key_bits,
            cfg.value_bits,
            cfg.chunk_rows,
            cfg.sink_exact,
            cfg.metric,
            cfg.prefill_quant,
            self.decode_calls,
            self.prefill_chunks,
            self.pages_fitted,
            self.batch_uploads,
            self.exact_k2v1_launches,
            self.generic_launches,
            self.prefill_pages_written,
            self.qcov_zero_fallbacks,
            self.derived_bytes_peak,
            self.fp16_sealed_bytes_peak,
        )
    }
}

/// Device buffers for one `(slot, kv_head)` derived page batch.
struct GpuHeadCache {
    uploaded_pages: usize,
    n_splits: usize,
    rows_per_page: usize,
    k_row_words: usize,
    v_row_words: usize,
    table_shared: bool,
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
    out: DeviceBuffer,
    status: DeviceBuffer,
}

struct HeadEval {
    store: DerivedStore,
    page_ids: Vec<(DerivedIdentity, DerivedIdentity)>,
    q_gram: Vec<f64>,
    q_rows_seen: u64,
    gpu: Option<GpuHeadCache>,
}

impl HeadEval {
    fn new(hd: usize, cfg: DerivedEvalConfig) -> Self {
        let store = DerivedStore::new(
            Arc::new(Quota::new(0, EVAL_QUOTA_BYTES)),
            EVAL_TENANT,
            CodecConfig {
                chunk_rows: cfg.chunk_rows,
                key_bits: cfg.key_bits,
                value_bits: cfg.value_bits,
            },
        );
        let q_gram = if cfg.metric == EvalMetric::QueryCov {
            vec![0.0; hd * hd]
        } else {
            Vec::new()
        };
        Self {
            store,
            page_ids: Vec::new(),
            q_gram,
            q_rows_seen: 0,
            gpu: None,
        }
    }

    fn reset(&mut self) {
        self.store.clear();
        self.page_ids.clear();
        self.q_gram.fill(0.0);
        self.q_rows_seen = 0;
        self.gpu = None;
    }

    fn accumulate_q(&mut self, q_head: &[f32], hd: usize) {
        if self.q_gram.is_empty() {
            return;
        }
        for i in 0..hd {
            let qi = f64::from(q_head[i]);
            let row = &mut self.q_gram[i * hd..];
            for j in i..hd {
                row[j] += qi * f64::from(q_head[j]);
            }
        }
        self.q_rows_seen += 1;
    }

    fn metric_matrix(&mut self, hd: usize, metric: EvalMetric) -> (Vec<f64>, bool) {
        let mut mat = vec![0.0; hd * hd];
        if metric == EvalMetric::QueryCov && self.q_rows_seen > 0 {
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
                return (mat, false);
            }
            for i in 0..hd {
                mat[i * hd + i] = 1.0;
            }
            return (mat, true);
        }
        for i in 0..hd {
            mat[i * hd + i] = 1.0;
        }
        (mat, metric == EvalMetric::QueryCov)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_missing_pages(
        &mut self,
        slot: usize,
        kv_head: usize,
        stride: usize,
        hd: usize,
        k_exact: &[f32],
        v_exact: &[f32],
        committed_rows: usize,
        cfg: DerivedEvalConfig,
        stats: &mut EvalStats,
    ) -> Result<usize, EngError> {
        if cfg.exact_only {
            return Ok(0);
        }
        let n_pages = committed_rows.saturating_sub(cfg.sink_exact) / cfg.chunk_rows;
        let start_page = self.page_ids.len();
        if start_page >= n_pages {
            return Ok(0);
        }
        let (metric, fell_back) = self.metric_matrix(hd, cfg.metric);
        if fell_back {
            stats.qcov_zero_fallbacks += 1;
        }
        let k_view = PlaneView {
            floats: k_exact,
            stride,
            row_width: hd,
        };
        let v_view = PlaneView {
            floats: v_exact,
            stride,
            row_width: hd,
        };
        let mut fitted = 0usize;
        for p in start_page..n_pages {
            let first = (cfg.sink_exact + p * cfg.chunk_rows) as u64;
            let k_id = self
                .store
                .fit(
                    PageKey {
                        tenant: EVAL_TENANT,
                        slot,
                        visit: slot,
                        kv_head,
                        plane: Plane::Key,
                        first_row: first,
                        rows: cfg.chunk_rows,
                    },
                    k_view,
                    committed_rows,
                    &metric,
                )
                .map_err(|e| bad(&format!("fit key page {p}: {e}")))?;
            let v_id = self
                .store
                .fit(
                    PageKey {
                        tenant: EVAL_TENANT,
                        slot,
                        visit: slot,
                        kv_head,
                        plane: Plane::Value,
                        first_row: first,
                        rows: cfg.chunk_rows,
                    },
                    v_view,
                    committed_rows,
                    &metric,
                )
                .map_err(|e| bad(&format!("fit value page {p}: {e}")))?;
            self.page_ids.push((k_id, v_id));
            fitted += 1;
            stats.pages_fitted += 1;
        }
        Ok(fitted)
    }

    fn ensure_gpu_batch(
        &mut self,
        ctx: &CudaContext,
        gqa: usize,
        hd: usize,
        cfg: DerivedEvalConfig,
        stats: &mut EvalStats,
    ) -> Result<&GpuHeadCache, EngError> {
        let n_pages = self.page_ids.len();
        let needs_upload = self
            .gpu
            .as_ref()
            .is_none_or(|g| g.uploaded_pages != n_pages);
        if needs_upload {
            let refs: Vec<_> = self
                .page_ids
                .iter()
                .map(|(ki, vi)| {
                    let kp = self
                        .store
                        .get(ki)
                        .ok_or_else(|| bad("missing fitted key page"))?;
                    let vp = self
                        .store
                        .get(vi)
                        .ok_or_else(|| bad("missing fitted value page"))?;
                    Ok((kp, vp))
                })
                .collect::<Result<Vec<_>, EngError>>()?;
            let batch = DerivedPageBatch::pack(&refs)?;
            let n_splits = cfg
                .n_splits
                .unwrap_or_else(|| auto_splits(batch.n_pages, gqa, batch.rows_per_page, cfg.tile_g))
                .clamp(1, MAX_SPLITS.min(batch.rows_per_page));
            let total_parts = batch.n_pages * n_splits * gqa;
            let k_packed = ctx.upload(&u32_bytes(&batch.k_packed))?;
            let k_inv8 = ctx.upload(&i8_bytes(&batch.k_inv8))?;
            let k_aux = ctx.upload(&f32_bytes(&batch.k_aux))?;
            let v_packed = ctx.upload(&u32_bytes(&batch.v_packed))?;
            let v_inv8 = ctx.upload(&i8_bytes(&batch.v_inv8))?;
            let v_aux = ctx.upload(&f32_bytes(&batch.v_aux))?;
            let out_m = ctx.allocate(total_parts * 4)?;
            let out_l = ctx.allocate(total_parts * 4)?;
            let out_v = ctx.allocate(total_parts * hd * 4)?;
            let out = ctx.allocate(gqa * hd * 4)?;
            let status = ctx.upload(&0u32.to_le_bytes())?;
            self.gpu = Some(GpuHeadCache {
                uploaded_pages: batch.n_pages,
                n_splits,
                rows_per_page: batch.rows_per_page,
                k_row_words: batch.k_row_words,
                v_row_words: batch.v_row_words,
                table_shared: batch.table_shared,
                exact_k2v1: batch.exact_k2v1,
                k_packed,
                k_inv8,
                k_aux,
                v_packed,
                v_inv8,
                v_aux,
                out_m,
                out_l,
                out_v,
                out,
                status,
            });
            stats.batch_uploads += 1;
        }
        Ok(self.gpu.as_ref().expect("gpu cache uploaded"))
    }
}

struct SlotEval {
    hkv: usize,
    hd: usize,
    heads: Vec<HeadEval>,
    /// Interleaved `[rows][hkv][hd]` canonical `f16`-rounded rows matching `DerivedStore::fit`.
    k_exact: Vec<f32>,
    v_exact: Vec<f32>,
    rows_mirrored: usize,
}

impl SlotEval {
    fn new(hkv: usize, hd: usize, cfg: DerivedEvalConfig) -> Self {
        let heads = (0..hkv).map(|_| HeadEval::new(hd, cfg)).collect();
        Self {
            hkv,
            hd,
            heads,
            k_exact: Vec::new(),
            v_exact: Vec::new(),
            rows_mirrored: 0,
        }
    }

    fn reset(&mut self) {
        for h in &mut self.heads {
            h.reset();
        }
        self.k_exact.clear();
        self.v_exact.clear();
        self.rows_mirrored = 0;
    }

    fn read_kv_rows(
        &mut self,
        stream: &DeviceStream,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        start_row: usize,
        n_rows: usize,
    ) -> Result<(), EngError> {
        if n_rows == 0 {
            return Ok(());
        }
        let row_elems = self.hkv * self.hd;
        let row_bytes = row_elems * 2;
        let byte_off = start_row * row_bytes;
        let read_bytes = n_rows * row_bytes;
        let mut kb = vec![0u8; read_bytes];
        let mut vb = vec![0u8; read_bytes];
        k_cache
            .buffer()
            .read_at(stream, k_cache.offset() + byte_off, &mut kb)?;
        v_cache
            .buffer()
            .read_at(stream, v_cache.offset() + byte_off, &mut vb)?;
        let end_row = start_row + n_rows;
        let need = end_row * row_elems;
        if self.k_exact.len() < need {
            self.k_exact.resize(need, 0.0);
            self.v_exact.resize(need, 0.0);
        }
        let k_words = kb.as_chunks::<2>().0;
        let v_words = vb.as_chunks::<2>().0;
        let dst_off = start_row * row_elems;
        for (idx, (kw, vw)) in k_words.iter().zip(v_words.iter()).enumerate() {
            self.k_exact[dst_off + idx] = f16::from_bits(u16::from_le_bytes(*kw)).to_f32();
            self.v_exact[dst_off + idx] = f16::from_bits(u16::from_le_bytes(*vw)).to_f32();
        }
        self.rows_mirrored = self.rows_mirrored.max(end_row);
        Ok(())
    }

    fn write_decoded_pages(
        &self,
        stream: &DeviceStream,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        first_page: usize,
        n_pages: usize,
        cfg: DerivedEvalConfig,
    ) -> Result<u64, EngError> {
        let mut written = 0u64;
        let row_elems = self.hkv * self.hd;
        let chunk_elems = cfg.chunk_rows * row_elems;
        let mut k_f16 = vec![0u8; chunk_elems * 2];
        let mut v_f16 = vec![0u8; chunk_elems * 2];
        let mut k_dec = vec![0.0f32; cfg.chunk_rows * self.hd];
        let mut v_dec = vec![0.0f32; cfg.chunk_rows * self.hd];
        for p in first_page..n_pages {
            for kvh in 0..self.hkv {
                let (k_id, v_id) = self.heads[kvh].page_ids[p];
                let kp = self.heads[kvh]
                    .store
                    .get(&k_id)
                    .ok_or_else(|| bad("missing key page for prefill_quant"))?;
                let vp = self.heads[kvh]
                    .store
                    .get(&v_id)
                    .ok_or_else(|| bad("missing value page for prefill_quant"))?;
                self.heads[kvh]
                    .store
                    .decode(kp, &mut k_dec)
                    .map_err(|e| bad(&format!("decode key page {p}: {e}")))?;
                self.heads[kvh]
                    .store
                    .decode(vp, &mut v_dec)
                    .map_err(|e| bad(&format!("decode value page {p}: {e}")))?;
                for r in 0..cfg.chunk_rows {
                    let src = r * self.hd;
                    let dst = (r * row_elems + kvh * self.hd) * 2;
                    for d in 0..self.hd {
                        k_f16[dst + 2 * d..dst + 2 * d + 2].copy_from_slice(
                            &f16::from_f32(k_dec[src + d]).to_bits().to_le_bytes(),
                        );
                        v_f16[dst + 2 * d..dst + 2 * d + 2].copy_from_slice(
                            &f16::from_f32(v_dec[src + d]).to_bits().to_le_bytes(),
                        );
                    }
                }
            }
            let first_row = cfg.sink_exact + p * cfg.chunk_rows;
            let byte_off = first_row * row_elems * 2;
            k_cache
                .buffer()
                .write_at(stream, k_cache.offset() + byte_off, &k_f16)?;
            v_cache
                .buffer()
                .write_at(stream, v_cache.offset() + byte_off, &v_f16)?;
            written += 1;
        }
        Ok(written)
    }
}

/// Active evaluator installed for the duration of a test run via [`EvalGuard`].
pub(crate) struct DerivedKvEval {
    cfg: DerivedEvalConfig,
    slots: BTreeMap<usize, SlotEval>,
    stats: EvalStats,
}

impl DerivedKvEval {
    pub(crate) fn new(cfg: DerivedEvalConfig) -> Result<Self, EngError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            slots: BTreeMap::new(),
            stats: EvalStats::default(),
        })
    }

    pub(crate) fn config(&self) -> DerivedEvalConfig {
        self.cfg
    }

    pub(crate) fn stats(&self) -> EvalStats {
        self.stats
    }

    pub(crate) fn reset(&mut self) {
        for s in self.slots.values_mut() {
            s.reset();
        }
        self.stats = EvalStats::default();
    }

    fn record_peak_bytes(&mut self) {
        let mut derived_bytes = 0usize;
        let mut fp16_bytes = 0usize;
        for s in self.slots.values() {
            for h in &s.heads {
                derived_bytes += h.store.bytes();
                fp16_bytes += h.page_ids.len() * self.cfg.chunk_rows * s.hd * 4;
            }
        }
        self.stats.derived_bytes_peak = self.stats.derived_bytes_peak.max(derived_bytes);
        self.stats.fp16_sealed_bytes_peak = self.stats.fp16_sealed_bytes_peak.max(fp16_bytes);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn after_prefill_chunk(
        &mut self,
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
        if n == 0 {
            return Ok(());
        }
        if !hq.is_multiple_of(hkv) {
            return Err(bad("hq must be a multiple of hkv"));
        }
        let gqa = hq / hkv;
        let committed = p0
            .checked_add(n)
            .ok_or_else(|| bad("prefill range overflow"))?;
        let kv_need = committed
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("prefill kv byte size overflow"))?;
        let q_need = n
            .checked_mul(hq)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("prefill query byte size overflow"))?;
        if k_cache.bytes() < kv_need || v_cache.bytes() < kv_need {
            return Err(bad("prefill k_cache/v_cache smaller than (p0 + n) rows"));
        }
        if query.bytes() < q_need {
            return Err(bad("prefill query range smaller than n * hq * hd * 4"));
        }
        let cfg = self.cfg;
        let slot = self
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotEval::new(hkv, hd, cfg));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-eval"));
        }
        if p0 > slot.rows_mirrored {
            return Err(bad(&format!(
                "non-contiguous prefill p0={p0} exceeds rows_mirrored={}",
                slot.rows_mirrored
            )));
        }
        slot.read_kv_rows(stream, k_cache, v_cache, p0, n)?;
        if cfg.metric == EvalMetric::QueryCov {
            let mut qb = vec![0u8; q_need];
            query.buffer().read_at(stream, query.offset(), &mut qb)?;
            let qf = bytes_to_f32(&qb);
            for t in 0..n {
                for kvh in 0..hkv {
                    for g in 0..gqa {
                        let off = (t * hq + kvh * gqa + g) * hd;
                        slot.heads[kvh].accumulate_q(&qf[off..off + hd], hd);
                    }
                }
            }
        }
        let prev_pages = slot.heads[0].page_ids.len();
        let stride = hkv * hd;
        for kvh in 0..hkv {
            slot.heads[kvh].fit_missing_pages(
                slot_id,
                kvh,
                stride,
                hd,
                &slot.k_exact,
                &slot.v_exact,
                committed,
                cfg,
                &mut self.stats,
            )?;
        }
        let new_pages = slot.heads[0].page_ids.len();
        if cfg.prefill_quant && new_pages > prev_pages {
            self.stats.prefill_pages_written +=
                slot.write_decoded_pages(stream, k_cache, v_cache, prev_pages, new_pages, cfg)?;
        }
        self.stats.prefill_chunks += 1;
        self.record_peak_bytes();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_attend(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot_id: usize,
        n: usize,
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
        pos: DeviceRange<'_>,
        kv_len: DeviceRange<'_>,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if n == 0 {
            return Err(bad("decode_attend requires n >= 1"));
        }
        if !hq.is_multiple_of(hkv) {
            return Err(bad("hq must be a multiple of hkv"));
        }
        let gqa = hq / hkv;
        if !(1..=16).contains(&gqa) || !hd.is_multiple_of(32) || !(32..=256).contains(&hd) {
            return Err(bad("unsupported geometry for CUDA derived_k2v1_attn"));
        }
        if pos.bytes() < 4 || kv_len.bytes() < 4 {
            return Err(bad("pos/kv_len range smaller than 4 bytes"));
        }
        let pos_i = read_i32_range(stream, pos)?;
        let kv_len_i = read_i32_range(stream, kv_len)?;
        if pos_i < 0 || kv_len_i < 1 {
            return Err(bad("invalid device pos/kv_len in derived eval"));
        }
        let pos_u = pos_i as usize;
        let kv_len_u = kv_len_i as usize;
        let pos_end = pos_u
            .checked_add(n)
            .ok_or_else(|| bad("decode pos + n overflow"))?;
        let kv_end = kv_len_u
            .checked_add(n - 1)
            .ok_or_else(|| bad("decode kv_len + n overflow"))?;
        if pos_end > cache_rows || kv_end > cache_rows {
            return Err(bad("device pos/kv_len range exceeds cache_rows"));
        }
        let q_need = n
            .checked_mul(hq)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("decode query byte size overflow"))?;
        let kv_need = kv_end
            .max(pos_end)
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("decode kv byte size overflow"))?;
        if query.bytes() < q_need {
            return Err(bad("query range smaller than n * hq * hd * 4"));
        }
        if attended.bytes() < q_need {
            return Err(bad("attended range smaller than n * hq * hd * 4"));
        }
        if k_cache.bytes() < kv_need || v_cache.bytes() < kv_need {
            return Err(bad("k_cache/v_cache smaller than visible rows"));
        }
        let proj_need = if has_gate {
            let need = n
                .checked_mul(ld)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| bad("proj byte size overflow"))?;
            let pr = proj.ok_or_else(|| bad("has_gate requires proj range"))?;
            if ld < hq * 2 * hd || pr.bytes() < need {
                return Err(bad("proj range smaller than n * ld * 4"));
            }
            Some(need)
        } else {
            None
        };
        if let Some(sr) = sinks
            && sr.bytes() < hq * 4
        {
            return Err(bad("sinks range smaller than hq * 4"));
        }

        let cfg = self.cfg;
        let slot = self
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotEval::new(hkv, hd, cfg));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-eval"));
        }
        let mirror_end = kv_end.max(pos_end);
        if slot.rows_mirrored < mirror_end {
            let start = slot.rows_mirrored;
            slot.read_kv_rows(stream, k_cache, v_cache, start, mirror_end - start)?;
        } else if pos_end <= slot.rows_mirrored {
            slot.read_kv_rows(stream, k_cache, v_cache, pos_u, n)?;
        }

        let mut qb = vec![0u8; q_need];
        query.buffer().read_at(stream, query.offset(), &mut qb)?;
        let qf = bytes_to_f32(&qb);

        let proj_f = match (proj_need, proj) {
            (Some(need), Some(pr)) => {
                let mut pb = vec![0u8; need];
                pr.buffer().read_at(stream, pr.offset(), &mut pb)?;
                Some(bytes_to_f32(&pb))
            }
            _ => None,
        };
        let sinks_f = match sinks {
            Some(sr) => {
                let mut sb = vec![0u8; hq * 4];
                sr.buffer().read_at(stream, sr.offset(), &mut sb)?;
                Some(bytes_to_f32(&sb))
            }
            None => None,
        };

        let mut out_host = vec![0.0f32; n * hq * hd];
        let mut exact_acc = vec![0.0f64; hd];
        let scale_d = f64::from(scale);

        for t in 0..n {
            let kv_len_t = kv_len_u + t;
            let q_row = &qf[t * hq * hd..(t + 1) * hq * hd];
            let q_row_byte_off = t * hq * hd * 4;
            let proj_row = proj_f.as_ref().map(|p| &p[t * ld..(t + 1) * ld]);
            let prev_pages = slot.heads[0].page_ids.len();

            for kvh in 0..hkv {
                let stride = hkv * hd;
                let head_eval = &mut slot.heads[kvh];
                head_eval.fit_missing_pages(
                    slot_id,
                    kvh,
                    stride,
                    hd,
                    &slot.k_exact,
                    &slot.v_exact,
                    kv_len_t,
                    cfg,
                    &mut self.stats,
                )?;
                let n_pages = head_eval.page_ids.len();
                let tail_start = if cfg.exact_only {
                    0
                } else {
                    cfg.sink_exact + n_pages * cfg.chunk_rows
                };
                let sink_end = if cfg.exact_only {
                    0
                } else {
                    cfg.sink_exact.min(kv_len_t)
                };

                let (drv_m, drv_l, drv_out) = if n_pages > 0 {
                    let gpu = head_eval.ensure_gpu_batch(ctx, gqa, hd, cfg, &mut self.stats)?;
                    if gpu.exact_k2v1 {
                        self.stats.exact_k2v1_launches += 1;
                    } else {
                        self.stats.generic_launches += 1;
                    }
                    gpu.status
                        .write_at_enqueue(stream, 0, &0u32.to_le_bytes())?;
                    let q_head_range =
                        query.slice(q_row_byte_off + kvh * gqa * hd * 4, gqa * hd * 4)?;
                    let total_parts = n_pages * gpu.n_splits * gqa;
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
                        gpu.table_shared,
                        gpu.exact_k2v1,
                        DerivedK2v1Data {
                            q: q_head_range,
                            k_packed: gpu.k_packed.range(0, gpu.k_packed.bytes())?,
                            k_inv8: gpu.k_inv8.range(0, gpu.k_inv8.bytes())?,
                            k_aux: gpu.k_aux.range(0, gpu.k_aux.bytes())?,
                            v_packed: gpu.v_packed.range(0, gpu.v_packed.bytes())?,
                            v_inv8: gpu.v_inv8.range(0, gpu.v_inv8.bytes())?,
                            v_aux: gpu.v_aux.range(0, gpu.v_aux.bytes())?,
                            out_m: gpu.out_m.range(0, gpu.out_m.bytes())?,
                            out_l: gpu.out_l.range(0, gpu.out_l.bytes())?,
                            out_v: gpu.out_v.range(0, gpu.out_v.bytes())?,
                            status: gpu.status.range(0, 4)?,
                        },
                    )?;
                    ctx.derived_k2v1_merge(
                        stream,
                        DerivedK2v1MergeShape {
                            head_dim: hd,
                            gqa_group: gqa,
                            n_pages,
                            n_splits: gpu.n_splits,
                            sink_logit: f32::NEG_INFINITY,
                        },
                        DerivedK2v1MergeData {
                            in_m: gpu.out_m.range(0, gpu.out_m.bytes())?,
                            in_l: gpu.out_l.range(0, gpu.out_l.bytes())?,
                            in_v: gpu.out_v.range(0, gpu.out_v.bytes())?,
                            out: gpu.out.range(0, gpu.out.bytes())?,
                            status: gpu.status.range(0, 4)?,
                        },
                    )?;
                    let mut sb = [0u8; 4];
                    gpu.status.read_at(stream, 0, &mut sb)?;
                    let st = u32::from_le_bytes(sb);
                    if st != 0 {
                        return Err(bad(&format!(
                            "CUDA derived_k2v1 kernel raised status={st} on slot={slot_id} kvh={kvh}"
                        )));
                    }
                    let mut mb = vec![0u8; total_parts * 4];
                    let mut lb = vec![0u8; total_parts * 4];
                    let mut ob = vec![0u8; gqa * hd * 4];
                    gpu.out_m.read_at(stream, 0, &mut mb)?;
                    gpu.out_l.read_at(stream, 0, &mut lb)?;
                    gpu.out.read_at(stream, 0, &mut ob)?;
                    let ms = bytes_to_f32(&mb);
                    let ls = bytes_to_f32(&lb);
                    let os = bytes_to_f32(&ob);
                    let mut m_vec = vec![f64::NEG_INFINITY; gqa];
                    let mut l_vec = vec![0.0f64; gqa];
                    for g in 0..gqa {
                        let mut mg = f64::NEG_INFINITY;
                        for p in 0..n_pages {
                            for s in 0..gpu.n_splits {
                                let idx = (p * gqa + g) * gpu.n_splits + s;
                                if ls[idx] > 0.0 {
                                    mg = mg.max(f64::from(ms[idx]));
                                }
                            }
                        }
                        let mut lg = 0.0f64;
                        if mg.is_finite() {
                            for p in 0..n_pages {
                                for s in 0..gpu.n_splits {
                                    let idx = (p * gqa + g) * gpu.n_splits + s;
                                    if ls[idx] > 0.0 {
                                        lg += f64::from(ls[idx]) * (f64::from(ms[idx]) - mg).exp();
                                    }
                                }
                            }
                        }
                        m_vec[g] = mg;
                        l_vec[g] = lg;
                    }
                    (Some(m_vec), Some(l_vec), Some(os))
                } else {
                    (None, None, None)
                };

                let k_rows = &slot.k_exact;
                let v_rows = &slot.v_exact;
                for g in 0..gqa {
                    let h = kvh * gqa + g;
                    let qh = &q_row[h * hd..(h + 1) * hd];
                    let mut m_ex = f64::NEG_INFINITY;
                    let mut l_ex = 0.0f64;
                    exact_acc.fill(0.0);
                    for r in (0..sink_end).chain(tail_start..kv_len_t) {
                        let roff = r * stride + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(qh[d]) * f64::from(k_rows[roff + d]);
                        }
                        let sc = scale_d * dot;
                        if sc > m_ex {
                            let c = if l_ex > 0.0 { (m_ex - sc).exp() } else { 0.0 };
                            l_ex = l_ex * c + 1.0;
                            m_ex = sc;
                            for d in 0..hd {
                                exact_acc[d] = exact_acc[d] * c + f64::from(v_rows[roff + d]);
                            }
                        } else {
                            let w = (sc - m_ex).exp();
                            l_ex += w;
                            for d in 0..hd {
                                exact_acc[d] += w * f64::from(v_rows[roff + d]);
                            }
                        }
                    }

                    let m_d = drv_m.as_ref().map_or(f64::NEG_INFINITY, |v| v[g]);
                    let l_d = drv_l.as_ref().map_or(0.0, |v| v[g]);
                    let sink_l = sinks_f
                        .as_ref()
                        .map_or(f64::NEG_INFINITY, |v| f64::from(v[h]));
                    let mut m_all = m_ex;
                    if l_d > 0.0 {
                        m_all = m_all.max(m_d);
                    }
                    if sink_l.is_finite() {
                        m_all = m_all.max(sink_l);
                    }
                    let c_ex = if l_ex > 0.0 {
                        (m_ex - m_all).exp()
                    } else {
                        0.0
                    };
                    let c_d = if l_d > 0.0 { (m_d - m_all).exp() } else { 0.0 };
                    let c_sk = if sink_l.is_finite() {
                        (sink_l - m_all).exp()
                    } else {
                        0.0
                    };
                    let l_all = l_ex * c_ex + l_d * c_d + c_sk;
                    if !(l_all > 0.0 && l_all.is_finite()) {
                        return Err(bad(
                            "non-finite or empty softmax denominator in derived eval",
                        ));
                    }
                    let dst = &mut out_host[(t * hq + h) * hd..(t * hq + h + 1) * hd];
                    let d_scale = l_d * c_d;
                    let d_slice = drv_out.as_ref().map(|os| &os[g * hd..(g + 1) * hd]);
                    for d in 0..hd {
                        let mut num = exact_acc[d] * c_ex;
                        if let Some(ds) = d_slice
                            && d_scale > 0.0
                        {
                            num += f64::from(ds[d]) * d_scale;
                        }
                        let mut val = num / l_all;
                        if let Some(pr) = proj_row {
                            let gate = f64::from(pr[h * 2 * hd + hd + d]);
                            val *= 1.0 / (1.0 + (-gate).exp());
                        }
                        dst[d] = val as f32;
                    }
                }

                if cfg.metric == EvalMetric::QueryCov {
                    for g in 0..gqa {
                        let h = kvh * gqa + g;
                        head_eval.accumulate_q(&q_row[h * hd..(h + 1) * hd], hd);
                    }
                }
            }
            let new_pages = slot.heads[0].page_ids.len();
            if cfg.prefill_quant && new_pages > prev_pages {
                self.stats.prefill_pages_written +=
                    slot.write_decoded_pages(stream, k_cache, v_cache, prev_pages, new_pages, cfg)?;
            }
        }
        attended
            .buffer()
            .write_at_enqueue(stream, attended.offset(), &f32_bytes(&out_host))?;
        self.stats.decode_calls += n as u64;
        self.record_peak_bytes();
        Ok(())
    }
}

/// RAII guard restoring the previous thread-local evaluator on drop.
pub(crate) struct EvalGuard {
    prev: Option<DerivedKvEval>,
}

impl EvalGuard {
    pub(crate) fn install(eval: DerivedKvEval) -> Self {
        let prev = ACTIVE_EVAL.with_borrow_mut(|slot| slot.replace(eval));
        Self { prev }
    }

    pub(crate) fn active_stats() -> Option<(DerivedEvalConfig, EvalStats)> {
        ACTIVE_EVAL.with_borrow(|slot| slot.as_ref().map(|e| (e.config(), e.stats())))
    }
}

impl Drop for EvalGuard {
    fn drop(&mut self) {
        ACTIVE_EVAL.with_borrow_mut(|slot| {
            *slot = self.prev.take();
        });
    }
}

pub(crate) fn is_active() -> bool {
    ACTIVE_EVAL.with_borrow(Option::is_some)
}

pub(crate) fn reset_active() {
    ACTIVE_EVAL.with_borrow_mut(|slot| {
        if let Some(e) = slot.as_mut() {
            e.reset();
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn after_prefill_chunk_if_active(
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
    ACTIVE_EVAL.with_borrow_mut(|slot| match slot.as_mut() {
        Some(e) => {
            e.after_prefill_chunk(stream, slot_id, hq, hkv, hd, p0, n, k_cache, v_cache, query)
        }
        None => Ok(()),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_attend_if_active(
    ctx: &CudaContext,
    stream: &DeviceStream,
    slot_id: usize,
    n: usize,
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
    pos: DeviceRange<'_>,
    kv_len: DeviceRange<'_>,
    attended: DeviceRange<'_>,
) -> Result<bool, EngError> {
    ACTIVE_EVAL.with_borrow_mut(|slot| match slot.as_mut() {
        Some(e) => e
            .decode_attend(
                ctx, stream, slot_id, n, hq, hkv, hd, cache_rows, ld, scale, has_gate, k_cache,
                v_cache, query, proj, sinks, pos, kv_len, attended,
            )
            .map(|()| true),
        None => Ok(false),
    })
}

fn auto_splits(n_pages: usize, gqa: usize, rows_per_page: usize, tile_g: usize) -> usize {
    let g_tiles = gqa.div_ceil(tile_g).max(1);
    let denom = n_pages.saturating_mul(g_tiles).max(1);
    64usize
        .div_ceil(denom)
        .clamp(1, MAX_SPLITS.min(rows_per_page))
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("derived cuda_eval: {what}"))
}

fn parse_u8(k: &str, v: &str, lo: u8, hi: u8) -> Result<u8, EngError> {
    let val: u8 = v.parse().map_err(|_| bad(&format!("invalid {k}={v:?}")))?;
    if val < lo || val > hi {
        return Err(bad(&format!("{k} must be in {lo}..={hi}")));
    }
    Ok(val)
}

fn parse_usize(k: &str, v: &str) -> Result<usize, EngError> {
    v.parse().map_err(|_| bad(&format!("invalid {k}={v:?}")))
}

fn read_i32_range(stream: &DeviceStream, r: DeviceRange<'_>) -> Result<i32, EngError> {
    let mut b = [0u8; 4];
    r.buffer().read_at(stream, r.offset(), &mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::derived_attention::{Bias, Partitions, Query, attend_kernel};
    use crate::kernels::cuda::device_present;

    fn synth(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..count)
            .map(|_| {
                let mut sum = 0.0;
                for _ in 0..3 {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    sum += (s >> 8) as f32 / 16_777_216.0;
                }
                sum - 1.5
            })
            .collect()
    }

    #[test]
    fn parse_config_accepts_expected_arms_and_rejects_bad_inputs() {
        let ex = DerivedEvalConfig::parse("exact_only").expect("exact_only");
        assert!(ex.exact_only);
        let c = DerivedEvalConfig::parse(
            "k=2,v=4,chunk=1024,sink=4,metric=qcov,prefill_quant=1,n_splits=8,tile_g=2",
        )
        .expect("parse full");
        assert!(!c.exact_only);
        assert_eq!(
            (c.key_bits, c.value_bits, c.chunk_rows, c.sink_exact),
            (2, 4, 1024, 4)
        );
        assert_eq!(c.metric, EvalMetric::QueryCov);
        assert!(c.prefill_quant);
        assert_eq!((c.n_splits, c.tile_g), (Some(8), 2));
        for bad_raw in [
            "k=0",
            "v=9",
            "chunk=0",
            "metric=bogus",
            "tile_g=3",
            "n_splits=257",
            "foo=1",
        ] {
            assert!(DerivedEvalConfig::parse(bad_raw).is_err(), "{bad_raw}");
        }
    }

    #[test]
    fn cuda_derived_eval_matches_oracle_with_sink_tail_gate_and_learned_sinks() {
        if !device_present("cuda_derived_eval parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (hkv, gqa, hd, chunk, sink_exact, rows) =
            (2usize, 4usize, 128usize, 64usize, 4usize, 150usize);
        let hq = hkv * gqa;
        let ld = hq * 2 * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        // Store canonical f16-rounded rows so oracle and evaluator read identical K/V bits.
        let k_f16: Vec<u16> = synth(rows * hkv * hd, 0x101)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let v_f16: Vec<u16> = synth(rows * hkv * hd, 0x202)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let q_vec = synth(hq * hd, 0x303);
        let proj = synth(ld, 0x404);
        let sinks: Vec<f32> = (0..hq).map(|h| -0.5 + 0.1 * h as f32).collect();

        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let k_dev = ctx.upload(&k_bytes).expect("k_dev");
        let v_dev = ctx.upload(&v_bytes).expect("v_dev");
        let q_dev = ctx.upload(&f32_bytes(&q_vec)).expect("q_dev");
        let proj_dev = ctx.upload(&f32_bytes(&proj)).expect("proj_dev");
        let sinks_dev = ctx.upload(&f32_bytes(&sinks)).expect("sinks_dev");
        let pos_dev = ctx
            .upload(&((rows - 1) as i32).to_le_bytes())
            .expect("pos_dev");
        let len_dev = ctx.upload(&(rows as i32).to_le_bytes()).expect("len_dev");
        let out_dev = ctx.allocate(hq * hd * 4).expect("out_dev");

        for (kb, vb, metric) in [
            (2u8, 1u8, EvalMetric::Identity),
            (2, 4, EvalMetric::Identity),
        ] {
            let cfg = DerivedEvalConfig {
                exact_only: false,
                key_bits: kb,
                value_bits: vb,
                chunk_rows: chunk,
                sink_exact,
                metric,
                prefill_quant: false,
                n_splits: Some(2),
                tile_g: 4,
            };
            let mut eval = DerivedKvEval::new(cfg).expect("eval");
            eval.decode_attend(
                &ctx,
                &stream,
                0,
                1,
                hq,
                hkv,
                hd,
                rows,
                ld,
                scale,
                true,
                k_dev.range(0, k_dev.bytes()).expect("kr"),
                v_dev.range(0, v_dev.bytes()).expect("vr"),
                q_dev.range(0, q_dev.bytes()).expect("qr"),
                Some(proj_dev.range(0, proj_dev.bytes()).expect("pr")),
                Some(sinks_dev.range(0, sinks_dev.bytes()).expect("sr")),
                pos_dev.range(0, 4).expect("posr"),
                len_dev.range(0, 4).expect("lenr"),
                out_dev.range(0, out_dev.bytes()).expect("outr"),
            )
            .expect("decode_attend");
            let mut ob = vec![0u8; hq * hd * 4];
            out_dev.read_at(&stream, 0, &mut ob).expect("read out");
            let got = bytes_to_f32(&ob);

            let slot = eval.slots.get(&0).expect("slot 0");
            let sink_rows: Vec<u64> = (0..sink_exact as u64).collect();
            let tail_start = (sink_exact + 2 * chunk) as u64;
            let mut worst = 0.0f64;
            let stride = hkv * hd;
            for kvh in 0..hkv {
                let h_eval = &slot.heads[kvh];
                let pages: Vec<_> = h_eval
                    .page_ids
                    .iter()
                    .map(|(ki, vi)| (h_eval.store.get(ki).unwrap(), h_eval.store.get(vi).unwrap()))
                    .collect();
                for &(kp, vp) in &pages {
                    assert_eq!(kp.inputs().key.kv_head, kvh);
                    assert_eq!(vp.inputs().key.kv_head, kvh);
                }
                let exact = |at: u64| {
                    let off = at as usize * stride + kvh * hd;
                    Ok::<_, EngError>((
                        slot.k_exact[off..off + hd].to_vec(),
                        slot.v_exact[off..off + hd].to_vec(),
                    ))
                };
                for g in 0..gqa {
                    let h = kvh * gqa + g;
                    let ref_out = attend_kernel(
                        &Query {
                            vector: &q_vec[h * hd..(h + 1) * hd],
                            scale: f64::from(scale),
                            bias: Bias {
                                table: &[],
                                extent: 0,
                                relative: &[],
                            },
                            position: (rows - 1) as u64,
                        },
                        f64::from(sinks[h]),
                        Partitions {
                            pages: &pages,
                            resident: &sink_rows,
                            tail: tail_start..rows as u64,
                            exact,
                        },
                    )
                    .expect("attend_kernel");
                    for d in 0..hd {
                        let gate = f64::from(proj[h * 2 * hd + hd + d]);
                        let want = ref_out[d] * (1.0 / (1.0 + (-gate).exp()));
                        worst = worst.max((f64::from(got[h * hd + d]) - want).abs());
                    }
                }
            }
            assert!(
                worst < 1e-3,
                "k={kb} v={vb}: CUDA derived eval drifted from oracle: worst={worst:.3e}"
            );
            assert_eq!(eval.stats().pages_fitted, (hkv * 2) as u64);
        }
    }

    #[test]
    fn cuda_derived_eval_prefill_qcov_quant_multirow_and_reset() {
        if !device_present("cuda_derived_eval prefill/qcov/quant/multirow") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (hkv, gqa, hd, chunk, sink_exact, p_rows, n_multi) =
            (2usize, 2usize, 64usize, 32usize, 4usize, 40usize, 3usize);
        let hq = hkv * gqa;
        let total = p_rows + n_multi;
        let ld = hq * 2 * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        let k_f16: Vec<u16> = synth(total * hkv * hd, 0x511)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let v_f16: Vec<u16> = synth(total * hkv * hd, 0x622)
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect();
        let q_pre = synth(p_rows * hq * hd, 0x733);
        let q_dec = synth(n_multi * hq * hd, 0x844);
        let proj = synth(n_multi * ld, 0x955);

        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let k_dev = ctx.upload(&k_bytes).expect("k_dev");
        let v_dev = ctx.upload(&v_bytes).expect("v_dev");
        let qp_dev = ctx.upload(&f32_bytes(&q_pre)).expect("qp_dev");
        let qd_dev = ctx.upload(&f32_bytes(&q_dec)).expect("qd_dev");
        let proj_dev = ctx.upload(&f32_bytes(&proj)).expect("proj_dev");
        let pos_dev = ctx.upload(&(p_rows as i32).to_le_bytes()).expect("pos_dev");
        let len_dev = ctx
            .upload(&((p_rows + 1) as i32).to_le_bytes())
            .expect("len_dev");
        let out_dev = ctx.allocate(n_multi * hq * hd * 4).expect("out_dev");

        let cfg = DerivedEvalConfig {
            exact_only: false,
            key_bits: 2,
            value_bits: 2,
            chunk_rows: chunk,
            sink_exact,
            metric: EvalMetric::QueryCov,
            prefill_quant: true,
            n_splits: Some(2),
            tile_g: 2,
        };
        let mut eval = DerivedKvEval::new(cfg).expect("eval");

        // Negative control: non-contiguous p0 > rows_mirrored must fail closed.
        assert!(
            eval.after_prefill_chunk(
                &stream,
                0,
                hq,
                hkv,
                hd,
                8,
                4,
                k_dev.range(0, k_dev.bytes()).expect("kr"),
                v_dev.range(0, v_dev.bytes()).expect("vr"),
                qp_dev.range(0, qp_dev.bytes()).expect("qpr"),
            )
            .is_err()
        );

        // Prefill [0..40) seals page 0 ([4..36)), leaving sink [0..4) and tail [36..40) exact.
        eval.after_prefill_chunk(
            &stream,
            0,
            hq,
            hkv,
            hd,
            0,
            p_rows,
            k_dev.range(0, k_dev.bytes()).expect("kr"),
            v_dev.range(0, v_dev.bytes()).expect("vr"),
            qp_dev.range(0, qp_dev.bytes()).expect("qpr"),
        )
        .expect("after_prefill_chunk");
        assert_eq!(eval.stats().qcov_zero_fallbacks, 0);
        assert_eq!(eval.stats().pages_fitted, hkv as u64);
        assert_eq!(eval.stats().prefill_pages_written, 1);

        // Confirm sink [0..4) and tail [36..40) stayed exact on device, while sealed [4..36) changed.
        let mut k_after = vec![0u8; k_bytes.len()];
        k_dev.read_at(&stream, 0, &mut k_after).expect("read k");
        let row_b = hkv * hd * 2;
        assert_eq!(
            &k_after[..sink_exact * row_b],
            &k_bytes[..sink_exact * row_b]
        );
        assert_eq!(
            &k_after[(sink_exact + chunk) * row_b..p_rows * row_b],
            &k_bytes[(sink_exact + chunk) * row_b..p_rows * row_b]
        );
        assert_ne!(
            &k_after[sink_exact * row_b..(sink_exact + chunk) * row_b],
            &k_bytes[sink_exact * row_b..(sink_exact + chunk) * row_b]
        );

        // Exercise FEW_ROWS multi-row At::Row path (n=3) and verify finite outputs.
        eval.decode_attend(
            &ctx,
            &stream,
            0,
            n_multi,
            hq,
            hkv,
            hd,
            total,
            ld,
            scale,
            true,
            k_dev.range(0, k_dev.bytes()).expect("kr"),
            v_dev.range(0, v_dev.bytes()).expect("vr"),
            qd_dev.range(0, qd_dev.bytes()).expect("qdr"),
            Some(proj_dev.range(0, proj_dev.bytes()).expect("pr")),
            None,
            pos_dev.range(0, 4).expect("posr"),
            len_dev.range(0, 4).expect("lenr"),
            out_dev.range(0, out_dev.bytes()).expect("outr"),
        )
        .expect("decode_attend n=3");
        let mut ob = vec![0u8; n_multi * hq * hd * 4];
        out_dev.read_at(&stream, 0, &mut ob).expect("read out");
        assert!(bytes_to_f32(&ob).iter().all(|v| v.is_finite()));
        assert_eq!(eval.stats().decode_calls, n_multi as u64);

        // Reset clears mirrored rows, fitted pages, q_gram, GPU cache, and stats.
        eval.reset();
        assert_eq!(eval.stats().decode_calls, 0);
        assert_eq!(eval.stats().pages_fitted, 0);
        let slot = eval.slots.get(&0).expect("slot 0 retained");
        assert_eq!(slot.rows_mirrored, 0);
        assert!(slot.k_exact.is_empty());
        assert!(slot.v_exact.is_empty());
        for h in &slot.heads {
            assert!(h.page_ids.is_empty());
            assert!(h.gpu.is_none());
            assert_eq!(h.q_rows_seen, 0);
            assert!(h.q_gram.iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn cuda_derived_eval_exact_page_boundary_fits_all_kv_heads_without_shift() {
        if !device_present("cuda_derived_eval kv_head boundary") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        // Exact boundary (tail == 0) catches any kv_head stride/offset shift immediately.
        let (hkv, gqa, hd, chunk, sink_exact) = (2usize, 2usize, 64usize, 32usize, 4usize);
        let rows = sink_exact + 2 * chunk;
        let hq = hkv * gqa;
        let scale = 1.0 / (hd as f32).sqrt();
        // Distinct per-head sign/offset so kv_head=1 cannot match kv_head=0 or shifted rows.
        let mut k_f16 = vec![0u16; rows * hkv * hd];
        let mut v_f16 = vec![0u16; rows * hkv * hd];
        for r in 0..rows {
            for kvh in 0..hkv {
                let sign = if kvh == 0 { 1.0f32 } else { -1.0f32 };
                for d in 0..hd {
                    let val = sign * (1.0 + 0.01 * (r as f32) + 0.001 * (d as f32));
                    k_f16[(r * hkv + kvh) * hd + d] = f16::from_f32(val).to_bits();
                    v_f16[(r * hkv + kvh) * hd + d] = f16::from_f32(val * 0.5).to_bits();
                }
            }
        }
        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|x| x.to_le_bytes()).collect();
        let k_dev = ctx.upload(&k_bytes).expect("k_dev");
        let v_dev = ctx.upload(&v_bytes).expect("v_dev");
        let q_dev = ctx
            .upload(&f32_bytes(&synth(hq * hd, 0xaa)))
            .expect("q_dev");
        let pos_dev = ctx
            .upload(&((rows - 1) as i32).to_le_bytes())
            .expect("pos_dev");
        let len_dev = ctx.upload(&(rows as i32).to_le_bytes()).expect("len_dev");
        let out_dev = ctx.allocate(hq * hd * 4).expect("out_dev");
        let cfg = DerivedEvalConfig {
            exact_only: false,
            key_bits: 4,
            value_bits: 4,
            chunk_rows: chunk,
            sink_exact,
            metric: EvalMetric::Identity,
            prefill_quant: false,
            n_splits: Some(2),
            tile_g: 2,
        };
        let mut eval = DerivedKvEval::new(cfg).expect("eval");
        eval.decode_attend(
            &ctx,
            &stream,
            0,
            1,
            hq,
            hkv,
            hd,
            rows,
            hq * hd,
            scale,
            false,
            k_dev.range(0, k_dev.bytes()).expect("kr"),
            v_dev.range(0, v_dev.bytes()).expect("vr"),
            q_dev.range(0, q_dev.bytes()).expect("qr"),
            None,
            None,
            pos_dev.range(0, 4).expect("posr"),
            len_dev.range(0, 4).expect("lenr"),
            out_dev.range(0, out_dev.bytes()).expect("outr"),
        )
        .expect("decode_attend exact boundary");
        let slot = eval.slots.get(&0).expect("slot 0");
        let mut dec = vec![0.0f32; chunk * hd];
        for kvh in 0..hkv {
            let (ki, _) = slot.heads[kvh].page_ids[1];
            let kp = slot.heads[kvh].store.get(&ki).expect("page 1 k");
            slot.heads[kvh].store.decode(kp, &mut dec).expect("decode");
            let want_sign = if kvh == 0 { 1.0f32 } else { -1.0f32 };
            assert!(
                dec.iter().all(|&x| x * want_sign > 0.5),
                "kv_head={kvh} decoded wrong sign/head offset"
            );
        }
    }
}
