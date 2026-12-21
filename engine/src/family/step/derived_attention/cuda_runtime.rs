//! Production CUDA runtime for `FIFI_KVQ_DERIVED_STATE` inside shared [`LoopStep`].
//!
//! Serves every `LoopStep` model family through one shared, zero-thread-local runtime:
//! - Default-off (`FIFI_KVQ_DERIVED_STATE=0`); explicit `=0` rollback is retained.
//! - Uses the cross-family `w5`/`w11` Pareto winner (`K4V4`, `chunk_rows = 8192`, `sink_exact = 4`,
//!   causal `QueryCov` metric) charged through the shared `Quota` and keyed by the caller's real
//!   tenant scope digest (`optional_tenant_scope_digest`).
//! - Reads only newly sealed `chunk_rows` slices from device FP16 KV once per page boundary (no
//!   duplicate host mirror of unsealed KV).
//! - Steady-state decode (`n == 1`) performs zero D2H syncs and zero heap allocations, launching
//!   `derived_exact_tail` (all KV heads in one device-`kv_len` launch),
//!   `derived_k2v1_attn_gqa_pages_with_mode`, and `derived_k2v1_merge_combine` directly into
//!   `attended` (CUDA Graph capturable for `chunk_rows - 1` consecutive tokens between seals).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;

use half::f16;

use super::page_batch::DerivedPageBatch;
use crate::EngError;
use crate::family::mem::quota::Quota;
use crate::family::step::chunk_identity::optional_tenant_scope_digest;
use crate::family::step::derived_state::{
    CodecConfig, DerivedIdentity, DerivedStore, PageKey, Plane, PlaneView,
};
use crate::kernels::cuda::resident::derived_k2v1_attn::{
    DerivedExactTailData, DerivedExactTailShape, DerivedK2v1Data, DerivedK2v1GqaShape,
    DerivedK2v1MergeCombineData, DerivedK2v1MergeCombineShape, DerivedQGramData, DerivedQGramShape,
    MAX_EXACT_SPLITS, MAX_SPLITS,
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
}

struct HeadState {
    store: DerivedStore,
    page_ids: Vec<(DerivedIdentity, DerivedIdentity)>,
    q_gram: Vec<f64>,
    q_rows_seen: u64,
    gpu: Option<GpuHeadBatch>,
}

impl HeadState {
    fn new(hd: usize, tenant: [u8; 32], quota: Arc<Quota>, cfg: DerivedRuntimeConfig) -> Self {
        Self {
            store: DerivedStore::new(
                quota,
                tenant,
                CodecConfig {
                    chunk_rows: cfg.chunk_rows,
                    key_bits: cfg.key_bits,
                    value_bits: cfg.value_bits,
                },
            ),
            page_ids: Vec::new(),
            q_gram: vec![0.0; hd * hd],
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

    fn upload_batch(
        &mut self,
        ctx: &CudaContext,
        gqa: usize,
        hd: usize,
        sm_count: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<(), EngError> {
        let n_pages = self.page_ids.len();
        if n_pages == 0 {
            self.gpu = None;
            return Ok(());
        }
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
        let n_splits = auto_splits(
            sm_count,
            batch.n_pages,
            gqa,
            batch.rows_per_page,
            cfg.tile_g,
        );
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
        self.gpu = Some(GpuHeadBatch {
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
        });
        Ok(())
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
    q_rows_seen: u64,
    q_gram_dirty: bool,
}

impl SlotState {
    fn new(
        hkv: usize,
        hd: usize,
        tenant: [u8; 32],
        quota: &Arc<Quota>,
        cfg: DerivedRuntimeConfig,
    ) -> Self {
        let heads = (0..hkv)
            .map(|_| HeadState::new(hd, tenant, Arc::clone(quota), cfg))
            .collect();
        Self {
            hkv,
            hd,
            heads,
            exact: None,
            q_gram_dev: None,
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
        slot_id: usize,
        gqa: usize,
        tenant: [u8; 32],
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
        self.sync_q_gram(stream)?;
        let row_elems = self.hkv * self.hd;
        let chunk_elems = cfg.chunk_rows * row_elems;
        let chunk_bytes = chunk_elems * 2;
        let mut kb = vec![0u8; chunk_bytes];
        let mut vb = vec![0u8; chunk_bytes];
        let mut k_chunk = vec![0.0f32; chunk_elems];
        let mut v_chunk = vec![0.0f32; chunk_elems];
        let mut fitted = Vec::with_capacity((want_pages - have_pages) * self.hkv);
        for p in have_pages..want_pages {
            let first = cfg.sink_exact + p * cfg.chunk_rows;
            let byte_off = first * row_elems * 2;
            k_cache
                .buffer()
                .read_at(stream, k_cache.offset() + byte_off, &mut kb)?;
            v_cache
                .buffer()
                .read_at(stream, v_cache.offset() + byte_off, &mut vb)?;
            for (idx, (kw, vw)) in kb
                .as_chunks::<2>()
                .0
                .iter()
                .zip(vb.as_chunks::<2>().0.iter())
                .enumerate()
            {
                k_chunk[idx] = f16::from_bits(u16::from_le_bytes(*kw)).to_f32();
                v_chunk[idx] = f16::from_bits(u16::from_le_bytes(*vw)).to_f32();
            }
            for kvh in 0..self.hkv {
                let head = &mut self.heads[kvh];
                let metric = head.metric_matrix(self.hd);
                let k_view = PlaneView {
                    floats: &k_chunk,
                    stride: row_elems,
                    row_width: self.hd,
                };
                let v_view = PlaneView {
                    floats: &v_chunk,
                    stride: row_elems,
                    row_width: self.hd,
                };
                let kid = head
                    .store
                    .fit_window(
                        PageKey {
                            tenant,
                            slot: slot_id,
                            visit: slot_id,
                            kv_head: kvh,
                            plane: Plane::Key,
                            first_row: first as u64,
                            rows: cfg.chunk_rows,
                        },
                        k_view,
                        first as u64,
                        committed_rows,
                        &metric,
                    )
                    .map_err(|e| bad(&format!("fit key page {p}: {e}")))?;
                let vid = head
                    .store
                    .fit_window(
                        PageKey {
                            tenant,
                            slot: slot_id,
                            visit: slot_id,
                            kv_head: kvh,
                            plane: Plane::Value,
                            first_row: first as u64,
                            rows: cfg.chunk_rows,
                        },
                        v_view,
                        first as u64,
                        committed_rows,
                        &metric,
                    )
                    .map_err(|e| bad(&format!("fit value page {p}: {e}")))?;
                fitted.push((kvh, kid, vid));
            }
        }
        // Commit page IDs across all KV heads atomically only after every head fits cleanly.
        for (kvh, kid, vid) in fitted {
            self.heads[kvh].page_ids.push((kid, vid));
        }
        for head in &mut self.heads {
            head.upload_batch(ctx, gqa, self.hd, sm_count, cfg)?;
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
        let (cfg, tenant, sm_count) = (inner.cfg, inner.tenant, inner.sm_count);
        let quota = Arc::clone(&inner.quota);
        let slot = inner
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotState::new(hkv, hd, tenant, &quota, cfg));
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
        let q_bytes = n * hq * hd * 4;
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
            slot_id,
            gqa,
            tenant,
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
        let (cfg, tenant, sm_count) = (inner.cfg, inner.tenant, inner.sm_count);
        let quota = Arc::clone(&inner.quota);
        let slot = inner
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotState::new(hkv, hd, tenant, &quota, cfg));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-session"));
        }
        if allow_seal
            && let Some(len) = commit_kv_len
            && slot.seal_missing_pages(
                ctx, stream, slot_id, gqa, tenant, k_cache, v_cache, len, sm_count, cfg,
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
                        q: q_head,
                        k_packed: gpu.k_packed.range(0, gpu.k_packed.bytes())?,
                        k_inv8: gpu.k_inv8.range(0, gpu.k_inv8.bytes())?,
                        k_aux: gpu.k_aux.range(0, gpu.k_aux.bytes())?,
                        v_packed: gpu.v_packed.range(0, gpu.v_packed.bytes())?,
                        v_inv8: gpu.v_inv8.range(0, gpu.v_inv8.bytes())?,
                        v_aux: gpu.v_aux.range(0, gpu.v_aux.bytes())?,
                        out_m: gpu.out_m.range(0, gpu.out_m.bytes())?,
                        out_l: gpu.out_l.range(0, gpu.out_l.bytes())?,
                        out_v: gpu.out_v.range(0, gpu.out_v.bytes())?,
                        status,
                    },
                )?;
                (
                    Some(gpu.out_m.range(0, gpu.out_m.bytes())?),
                    Some(gpu.out_l.range(0, gpu.out_l.bytes())?),
                    Some(gpu.out_v.range(0, gpu.out_v.bytes())?),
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

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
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
        .saturating_mul(2)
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
    use crate::family::step::derived_attention::fast_linear::linear_page_partial;
    use crate::family::step::derived_attention::{Bias, Query};
    use crate::kernels::cuda::device_present;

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
        let ctx = CudaContext::new(0).expect("cuda");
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

        // Compare against reference linear_page_partial over the exact fitted pages inside rt.
        let inner = rt.inner.borrow();
        let slot = inner.slots.get(&0).expect("slot");
        for kvh in 0..hkv {
            let (kid, vid) = slot.heads[kvh].page_ids[0];
            let kp = slot.heads[kvh].store.get(&kid).expect("kp");
            let vp = slot.heads[kvh].store.get(&vid).expect("vp");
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
                let pp = linear_page_partial(
                    kp,
                    vp,
                    &Query {
                        vector: qh,
                        scale: f64::from(scale),
                        bias: Bias {
                            table: &[],
                            extent: 0,
                            relative: &[],
                        },
                        position: kv_len as u64,
                    },
                    &[],
                )
                .expect("linear");
                part.merge(&pp).expect("merge");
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
    }
}
