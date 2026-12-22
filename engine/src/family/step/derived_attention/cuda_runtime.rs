//! Production CUDA runtime for `FIFI_KVQ_DERIVED_STATE` inside shared [`LoopStep`].
//!
//! Serves every `LoopStep` model family through one shared, zero-thread-local runtime:
//! - Default-off (`FIFI_KVQ_DERIVED_STATE=0`); explicit `=0` rollback is retained.
//! - Uses the cross-family `w5`/`w11` Pareto winner (`K4V4`, `chunk_rows = 8192`, `sink_exact = 4`,
//!   causal `QueryCov` metric) charged through the shared `Quota` and keyed by the caller's real
//!   tenant scope digest (`optional_tenant_scope_digest`).
//! - Accumulates causal `Q^T Q` on device with zero prefill D2H syncs; at each `chunk_rows` seal
//!   boundary computes moments, Cholesky/Jacobi `fit_cov`, `V` shape reduction, `fit_bits`, table
//!   packing, and KV encode/pack directly into `[page_cap][hkv]` device buffers (`0 B` moment/table
//!   PCIe round-trip, `0` D2D seal copies, `1` `4 B` status readback per seal call, `O(1)` D2D
//!   page growth, zero host KV mirror or `Vec` allocs).
//! - Steady-state decode (`n == 1`) performs zero D2H syncs and zero heap allocations, launching
//!   `derived_exact_tail`, `derived_k2v1_attn_gqa_heads_with_mode`, and
//!   `derived_k2v1_merge_combine_heads` once per layer across all KV heads (`3` launches/layer vs
//!   `1 + 2 * hkv`, `5.67x` fewer at `hkv = 8`) directly into `attended` (CUDA Graph capturable for
//!   `chunk_rows - 1` consecutive tokens between seals).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::mem::quota::{Charge, Quota};
use crate::family::step::chunk_identity::optional_tenant_scope_digest;
use crate::family::step::derived_state::CodecConfig;
use crate::kernels::cuda::resident::derived_k2v1_attn::{
    DerivedExactTailShape, DerivedK2v1Data, DerivedK2v1GqaShape, DerivedK2v1MergeCombineData,
    DerivedK2v1MergeCombineShape, DerivedKvWindowShape, DerivedQGramData, DerivedQGramShape,
    MAX_EXACT_SPLITS, MAX_GQA_PAGES, MAX_SPLITS,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Regularization factor scaled by mean diagonal of causal `Q^T Q` so Cholesky stays SPD.
const QCOV_REG_EPS: f32 = 1e-4;

/// Deterministic packed code words per row from target average bits (matches `kvq_codec::alloc_bits`).
fn expected_code_words(avg_bits: u8, hd: usize) -> usize {
    ((f64::from(avg_bits) * hd as f64).round_ties_even() as usize)
        .clamp(0, hd * 8)
        .div_ceil(32)
        .max(1)
}
/// Default derived-page codec selected from cross-family `w5`/`w11` Pareto receipts (`K4V4`).
pub(crate) const DEFAULT_CODEC: CodecConfig = CodecConfig {
    chunk_rows: 8192,
    key_bits: 4,
    value_bits: 4,
};
/// Default exact sink prefix rows retained verbatim beside derived pages.
pub(crate) const DEFAULT_SINK_EXACT: usize = 4;
/// True when `FIFI_KVQ_DERIVED_STATE=1` and the geometry is supported by the native CUDA derived
/// kernels (`gqa in 1..=16`, `head_dim` a multiple of `32` in `32..=256`).
pub(crate) fn eligible_geometry(hq: usize, hkv: usize, hd: usize) -> bool {
    hkv > 0
        && hq.is_multiple_of(hkv)
        && (1..=16).contains(&(hq / hkv))
        && hd.is_multiple_of(32)
        && (32..=256).contains(&hd)
}

/// Physical FP16 ring capacity holding the exact sink prefix, one full unsealed derived chunk,
/// and one worst-case prefill chunk (minimum `16` rows for decode/short chunks).
pub(crate) fn ring_rows_for_prefill(prefill_rows: usize) -> usize {
    DEFAULT_SINK_EXACT
        .saturating_add(DEFAULT_CODEC.chunk_rows)
        .saturating_add(prefill_rows.max(16))
}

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

/// Batched split selector matching `derived_k2v1_attn_gqa_heads_with_mode` (`grid.z = n_pages * hkv`).
pub(crate) fn auto_splits_batched(
    sm_count: usize,
    n_pages: usize,
    hkv: usize,
    gqa: usize,
    rows_per_page: usize,
    tile_g: usize,
) -> usize {
    auto_splits(
        sm_count,
        n_pages.saturating_mul(hkv),
        gqa,
        rows_per_page,
        tile_g,
    )
}

fn tight_part_cap_batched(
    sm_count: usize,
    cap: usize,
    hkv: usize,
    gqa: usize,
    tile_g: usize,
) -> usize {
    tight_part_cap(sm_count, cap.saturating_mul(hkv), gqa, tile_g)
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
    pub(crate) ring_mode: bool,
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
            ring_mode: false,
        }
    }

    pub(crate) fn with_ring_mode(mut self, ring_mode: bool) -> Self {
        self.ring_mode = ring_mode;
        self
    }
}

/// `[page_cap][hkv]` device backing for one `LoopStep` attention slot (`1` `Charge`, `6` D2D
/// copies on capacity growth, `0` D2D copies per page seal).
struct GpuSlotBatch {
    page_cap: usize,
    uploaded_pages: usize,
    n_splits: usize,
    hkv: usize,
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

impl GpuSlotBatch {
    fn total_bytes(
        cap: usize,
        hkv: usize,
        rows: usize,
        kw: usize,
        vw: usize,
        hd: usize,
        part_cap: usize,
    ) -> Result<usize, EngError> {
        let slots = cap
            .checked_mul(hkv)
            .ok_or_else(|| bad("derived GPU slot count overflow"))?;
        let kp = slots
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(kw))
            .and_then(|v| v.checked_mul(4));
        let vp = slots
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(vw))
            .and_then(|v| v.checked_mul(4));
        let inv = slots.checked_mul(hd).and_then(|v| v.checked_mul(hd));
        let aux = slots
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
        quota: &Arc<Quota>,
        cap: usize,
        hkv: usize,
        rows: usize,
        kw: usize,
        vw: usize,
        hd: usize,
        n_splits: usize,
        part_cap: usize,
        exact_k2v1: bool,
    ) -> Result<Self, EngError> {
        let bytes = Self::total_bytes(cap, hkv, rows, kw, vw, hd, part_cap)?;
        let charge = Charge::new(quota, bytes).map_err(|_| {
            bad(&format!(
                "derived GPU page needs {bytes} bytes, quota limit is {}",
                quota.limit()
            ))
        })?;
        let slots = cap * hkv;
        Ok(Self {
            page_cap: cap,
            uploaded_pages: 0,
            n_splits,
            hkv,
            rows_per_page: rows,
            k_row_words: kw,
            v_row_words: vw,
            exact_k2v1,
            k_packed: ctx.allocate(slots * rows * kw * 4)?,
            k_inv8: ctx.allocate(slots * hd * hd)?,
            k_aux: ctx.allocate(slots * 3 * hd * 4)?,
            v_packed: ctx.allocate(slots * rows * vw * 4)?,
            v_inv8: ctx.allocate(slots * hd * hd)?,
            v_aux: ctx.allocate(slots * 3 * hd * 4)?,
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
        quota: &Arc<Quota>,
        need_pages: usize,
        copy_pages: usize,
        max_pages: usize,
        gqa: usize,
        hd: usize,
        sm_count: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<(), EngError> {
        let n_splits = auto_splits_batched(
            sm_count,
            need_pages,
            self.hkv,
            gqa,
            self.rows_per_page,
            cfg.tile_g,
        );
        let need_parts = need_pages
            .checked_mul(self.hkv)
            .and_then(|v| v.checked_mul(n_splits))
            .and_then(|v| v.checked_mul(gqa))
            .ok_or_else(|| bad("derived partial count overflow"))?;
        let have_parts = self.out_m.bytes() / 4;
        if need_pages <= self.page_cap {
            if need_parts > have_parts {
                let new_part_cap = need_parts.max(tight_part_cap_batched(
                    sm_count,
                    self.page_cap,
                    self.hkv,
                    gqa,
                    cfg.tile_g,
                ));
                let per_part = 8usize
                    .checked_add(
                        hd.checked_mul(4)
                            .ok_or_else(|| bad("partial stride overflow"))?,
                    )
                    .ok_or_else(|| bad("partial stride overflow"))?;
                let delta_parts = new_part_cap - have_parts;
                let delta_bytes = delta_parts
                    .checked_mul(per_part)
                    .ok_or_else(|| bad("derived partial delta overflow"))?;
                let new_m = ctx.allocate(new_part_cap * 4)?;
                let new_l = ctx.allocate(new_part_cap * 4)?;
                let new_v = ctx.allocate(new_part_cap * hd * 4)?;
                self._charge.grow(delta_bytes).map_err(|_| {
                    bad(&format!(
                        "derived GPU partials delta {delta_bytes} bytes exceeds quota limit {}",
                        quota.limit()
                    ))
                })?;
                self.out_m = new_m;
                self.out_l = new_l;
                self.out_v = new_v;
            }
            self.n_splits = n_splits;
            return Ok(());
        }
        let upper = max_pages.max(need_pages);
        let new_cap = need_pages.max(self.page_cap.saturating_mul(2)).min(upper);
        let new_part_cap = need_parts.max(have_parts).max(tight_part_cap_batched(
            sm_count, new_cap, self.hkv, gqa, cfg.tile_g,
        ));
        let mut next = Self::alloc(
            ctx,
            quota,
            new_cap,
            self.hkv,
            self.rows_per_page,
            self.k_row_words,
            self.v_row_words,
            hd,
            n_splits,
            new_part_cap,
            self.exact_k2v1,
        )?;
        let old_slots = copy_pages.min(self.page_cap) * self.hkv;
        if old_slots > 0 {
            let kp_b = old_slots * self.rows_per_page * self.k_row_words * 4;
            let vp_b = old_slots * self.rows_per_page * self.v_row_words * 4;
            let inv_b = old_slots * hd * hd;
            let aux_b = old_slots * 3 * hd * 4;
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
        }
        next.uploaded_pages = self.uploaded_pages;
        *self = next;
        Ok(())
    }
}

/// Reusable per-slot transient scratch (intentionally outside per-page `Quota`, sized once per
/// slot rather than scaling with context length). `finish_table` and `encode_pack` write directly
/// into `GpuSlotBatch` at page offset `p * hkv`, so no page/inv8/aux staging buffers are held.
struct SealScratch {
    mu_f64: DeviceBuffer,
    cov_f64: DeviceBuffer,
    ws_f64: DeviceBuffer,
    ws_f32: DeviceBuffer,
    mu_f32: DeviceBuffer,
    fwd_f32: DeviceBuffer,
    inv_f32: DeviceBuffer,
    sigma_f32: DeviceBuffer,
    step_f32: DeviceBuffer,
    bits_u8: DeviceBuffer,
    perm_u16: DeviceBuffer,
    gden_f32: DeviceBuffer,
    v_splits: usize,
    v_sq_f64: DeviceBuffer,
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
        let mat_elems = hkv * hd * hd;
        Ok(Self {
            mu_f64: ctx.allocate(hkv * hd * 8)?,
            cov_f64: ctx.allocate(hkv * tri_len * 8)?,
            ws_f64: ctx.allocate(3 * mat_elems * 8)?,
            ws_f32: ctx.allocate(2 * mat_elems * 4)?,
            mu_f32: ctx.allocate(hkv * hd * 4)?,
            fwd_f32: ctx.allocate(mat_elems * 4)?,
            inv_f32: ctx.allocate(mat_elems * 4)?,
            sigma_f32: ctx.allocate(hkv * hd * 4)?,
            step_f32: ctx.allocate(hkv * hd * 4)?,
            bits_u8: ctx.allocate(hkv * hd)?,
            perm_u16: ctx.allocate(hkv * hd * 2)?,
            gden_f32: ctx.allocate(hkv * 4)?,
            v_splits,
            v_sq_f64: ctx.allocate(hkv * v_splits * hd * 8)?,
        })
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
        })
    }
}

/// Reusable per-slot prefill partial buffers (`O(1)` VRAM in `n_pages` because
/// `derived_k2v1_prefill_gqa` accumulates across all sealed pages inside the kernel).
struct PrefillScratch {
    m_cap: usize,
    gqa: usize,
    drv_splits: usize,
    ex_splits: usize,
    drv_m: DeviceBuffer,
    drv_l: DeviceBuffer,
    drv_v: DeviceBuffer,
    ex_m: DeviceBuffer,
    ex_l: DeviceBuffer,
    ex_v: DeviceBuffer,
}

impl PrefillScratch {
    fn new(
        ctx: &CudaContext,
        m_cap: usize,
        hkv: usize,
        gqa: usize,
        hd: usize,
        drv_splits: usize,
        ex_splits: usize,
    ) -> Result<Self, EngError> {
        let d_ml = m_cap
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(gqa))
            .and_then(|v| v.checked_mul(drv_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("prefill drv_ml overflow"))?;
        let d_v = d_ml
            .checked_mul(hd)
            .ok_or_else(|| bad("prefill drv_v overflow"))?;
        let e_ml = m_cap
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(gqa))
            .and_then(|v| v.checked_mul(ex_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("prefill ex_ml overflow"))?;
        let e_v = e_ml
            .checked_mul(hd)
            .ok_or_else(|| bad("prefill ex_v overflow"))?;
        Ok(Self {
            m_cap,
            gqa,
            drv_splits,
            ex_splits,
            drv_m: ctx.allocate(d_ml)?,
            drv_l: ctx.allocate(d_ml)?,
            drv_v: ctx.allocate(d_v)?,
            ex_m: ctx.allocate(e_ml)?,
            ex_l: ctx.allocate(e_ml)?,
            ex_v: ctx.allocate(e_v)?,
        })
    }
}

struct SlotState {
    hkv: usize,
    hd: usize,
    gpu: Option<GpuSlotBatch>,
    exact: Option<ExactScratch>,
    prefill: Option<PrefillScratch>,
    sink_k: Option<DeviceBuffer>,
    sink_v: Option<DeviceBuffer>,
    sinks_captured: usize,
    q_gram_dev: Option<QGramScratch>,
    seal: Option<SealScratch>,
    status_dev: Option<DeviceBuffer>,
    status_needs_zero: bool,
    q_rows_seen: u64,
}

impl SlotState {
    fn new(hkv: usize, hd: usize) -> Self {
        Self {
            hkv,
            hd,
            gpu: None,
            exact: None,
            prefill: None,
            sink_k: None,
            sink_v: None,
            sinks_captured: 0,
            q_gram_dev: None,
            seal: None,
            status_dev: None,
            status_needs_zero: true,
            q_rows_seen: 0,
        }
    }

    fn reset(&mut self) {
        self.gpu = None;
        self.sinks_captured = 0;
        self.status_needs_zero = true;
        self.q_rows_seen = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_sinks_if_needed(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        p0: usize,
        n: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<(), EngError> {
        if !cfg.ring_mode || cfg.sink_exact == 0 || p0 >= cfg.sink_exact || n == 0 {
            return Ok(());
        }
        let end = (p0 + n).min(cfg.sink_exact);
        if end <= self.sinks_captured {
            return Ok(());
        }
        let row_bytes = self
            .hkv
            .checked_mul(self.hd)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("sink row byte overflow"))?;
        if row_bytes == 0
            || k_cache.bytes() != v_cache.bytes()
            || !k_cache.bytes().is_multiple_of(row_bytes)
        {
            return Err(bad("kv_cache bytes incompatible with sink capture"));
        }
        let cache_rows = k_cache.bytes() / row_bytes;
        let sink_bytes = cfg
            .sink_exact
            .checked_mul(row_bytes)
            .ok_or_else(|| bad("sink buffer overflow"))?;
        if self.sink_k.is_none() {
            self.sink_k = Some(ctx.allocate(sink_bytes)?);
            self.sink_v = Some(ctx.allocate(sink_bytes)?);
        }
        let sk = self.sink_k.as_ref().expect("sink_k");
        let sv = self.sink_v.as_ref().expect("sink_v");
        let start = p0.max(self.sinks_captured);
        for r in start..end {
            let src_row = r % cache_rows;
            ctx.copy_device(
                stream,
                k_cache.slice(src_row * row_bytes, row_bytes)?,
                sk.range(r * row_bytes, row_bytes)?,
            )?;
            ctx.copy_device(
                stream,
                v_cache.slice(src_row * row_bytes, row_bytes)?,
                sv.range(r * row_bytes, row_bytes)?,
            )?;
        }
        self.sinks_captured = end;
        Ok(())
    }

    fn ensure_prefill(
        &mut self,
        ctx: &CudaContext,
        m_rows: usize,
        gqa: usize,
        sm_count: usize,
        cfg: DerivedRuntimeConfig,
    ) -> Result<&PrefillScratch, EngError> {
        let g_tiles = gqa.div_ceil(cfg.tile_g.max(1)).max(1);
        let drv_splits = auto_splits(
            sm_count,
            m_rows.saturating_mul(self.hkv).saturating_mul(g_tiles),
            1,
            cfg.chunk_rows,
            1,
        );
        let ex_splits = auto_exact_splits(sm_count, m_rows.saturating_mul(self.hkv));
        let stale = self.prefill.as_ref().is_none_or(|p| {
            p.m_cap < m_rows
                || p.gqa != gqa
                || p.drv_splits != drv_splits
                || p.ex_splits != ex_splits
        });
        if stale {
            let m_cap = self
                .prefill
                .as_ref()
                .map_or(m_rows, |p| p.m_cap.max(m_rows));
            self.prefill = Some(PrefillScratch::new(
                ctx, m_cap, self.hkv, gqa, self.hd, drv_splits, ex_splits,
            )?);
        }
        Ok(self.prefill.as_ref().expect("prefill scratch initialized"))
    }

    fn sealed_pages(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.uploaded_pages)
    }

    fn ensure_status(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<&DeviceBuffer, EngError> {
        if self.status_dev.is_none() {
            self.status_dev = Some(ctx.allocate(4)?);
            self.status_needs_zero = true;
        }
        let st = self.status_dev.as_ref().expect("status initialized");
        if self.status_needs_zero {
            st.write_at_enqueue(stream, 0, &[0u8; 4])?;
            self.status_needs_zero = false;
        }
        Ok(st)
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
        quota: &Arc<Quota>,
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
        if cfg.ring_mode && cfg.chunk_rows > cache_rows {
            return Err(bad("ring cache_rows smaller than chunk_rows"));
        }
        let max_pages = if cfg.ring_mode {
            (MAX_GQA_PAGES / self.hkv.max(1)).max(want_pages)
        } else {
            cache_rows.saturating_sub(cfg.sink_exact) / cfg.chunk_rows
        };
        let (hkv, hd) = (self.hkv, self.hd);
        let k_rw = expected_code_words(cfg.key_bits, hd);
        let v_rw = expected_code_words(cfg.value_bits, hd) + 1;
        let has_q = self.q_rows_seen > 0;
        let _ = self.ensure_status(ctx, stream)?;
        if self.seal.is_none() {
            self.seal = Some(SealScratch::new(ctx, hkv, hd, cfg.chunk_rows, sm_count)?);
        }
        let status_buf = self.status_dev.as_ref().expect("status ready");
        let q_gram_buf = if has_q {
            self.q_gram_dev.as_ref().map(|q| &q.buf)
        } else {
            None
        };
        let seal = self.seal.as_mut().expect("seal ready");
        let inv_bytes = hkv * hd * hd;
        let aux_bytes = hkv * 3 * hd * 4;
        let k_page_bytes = hkv * cfg.chunk_rows * k_rw * 4;
        let v_page_bytes = hkv * cfg.chunk_rows * v_rw * 4;

        for p in have_pages..want_pages {
            let first = cfg.sink_exact + p * cfg.chunk_rows;
            let end_bad = if cfg.ring_mode {
                first
                    .checked_add(cfg.chunk_rows)
                    .is_none_or(|end| end > committed_rows)
            } else {
                first
                    .checked_add(cfg.chunk_rows)
                    .is_none_or(|end| end > committed_rows || end > cache_rows)
            };
            if end_bad {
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
                ring_mode: cfg.ring_mode,
            };
            let need_pages = p + 1;
            if let Some(gpu) = self.gpu.as_mut() {
                if gpu.k_row_words != k_rw || gpu.v_row_words != v_rw {
                    return Err(bad("derived page layout changed across seal boundaries"));
                }
                gpu.exact_k2v1 = false;
                gpu.ensure_capacity(
                    ctx, stream, quota, need_pages, p, max_pages, gqa, hd, sm_count, cfg,
                )?;
            } else {
                let n_splits =
                    auto_splits_batched(sm_count, need_pages, hkv, gqa, cfg.chunk_rows, cfg.tile_g);
                let upper = max_pages.max(need_pages);
                let init_cap = need_pages.max(4).min(upper);
                let part_cap = tight_part_cap_batched(sm_count, init_cap, hkv, gqa, cfg.tile_g);
                self.gpu = Some(GpuSlotBatch::alloc(
                    ctx,
                    quota,
                    init_cap,
                    hkv,
                    cfg.chunk_rows,
                    k_rw,
                    v_rw,
                    hd,
                    n_splits,
                    part_cap,
                    false,
                )?);
            }
            let gpu = self.gpu.as_ref().expect("gpu batch ready");
            for (is_v, src_cache, avg_bits, row_words) in [
                (false, k_cache, f32::from(cfg.key_bits), k_rw),
                (true, v_cache, f32::from(cfg.value_bits), v_rw),
            ] {
                seal.mu_f64.zero_at(stream, 0, seal.mu_f64.bytes())?;
                ctx.derived_kv_mu(
                    stream,
                    win,
                    src_cache,
                    seal.mu_f64.range(0, seal.mu_f64.bytes())?,
                    status_buf.range(0, 4)?,
                )?;
                ctx.derived_kv_cov(
                    stream,
                    win,
                    src_cache,
                    seal.mu_f64.range(0, seal.mu_f64.bytes())?,
                    seal.cov_f64.range(0, seal.cov_f64.bytes())?,
                    status_buf.range(0, 4)?,
                )?;
                let q_range = q_gram_buf.map(|qb| qb.range(0, qb.bytes())).transpose()?;
                ctx.derived_kv_fit_cov(
                    stream,
                    cfg.chunk_rows,
                    hkv,
                    hd,
                    is_v,
                    QCOV_REG_EPS,
                    q_range,
                    seal.mu_f64.range(0, seal.mu_f64.bytes())?,
                    seal.cov_f64.range(0, seal.cov_f64.bytes())?,
                    seal.ws_f64.range(0, seal.ws_f64.bytes())?,
                    seal.ws_f32.range(0, seal.ws_f32.bytes())?,
                    seal.mu_f32.range(0, seal.mu_f32.bytes())?,
                    seal.fwd_f32.range(0, seal.fwd_f32.bytes())?,
                    seal.inv_f32.range(0, seal.inv_f32.bytes())?,
                    seal.sigma_f32.range(0, seal.sigma_f32.bytes())?,
                    is_v.then(|| seal.gden_f32.range(0, seal.gden_f32.bytes()))
                        .transpose()?,
                    status_buf.range(0, 4)?,
                )?;
                if is_v {
                    ctx.derived_v_shape_sigma(
                        stream,
                        win,
                        seal.v_splits,
                        src_cache,
                        seal.mu_f32.range(0, seal.mu_f32.bytes())?,
                        seal.fwd_f32.range(0, seal.fwd_f32.bytes())?,
                        seal.gden_f32.range(0, seal.gden_f32.bytes())?,
                        seal.v_sq_f64.range(0, seal.v_sq_f64.bytes())?,
                        status_buf.range(0, 4)?,
                    )?;
                }
                let (dst_packed, dst_inv8, dst_aux, page_bytes) = if is_v {
                    (&gpu.v_packed, &gpu.v_inv8, &gpu.v_aux, v_page_bytes)
                } else {
                    (&gpu.k_packed, &gpu.k_inv8, &gpu.k_aux, k_page_bytes)
                };
                // Write directly into uncommitted page `p >= uploaded_pages` (zero D2D copies);
                // `uploaded_pages` advances only after `status_buf == 0` below.
                ctx.derived_kv_finish_table(
                    stream,
                    cfg.chunk_rows,
                    hkv,
                    hd,
                    if is_v { seal.v_splits } else { 0 },
                    is_v,
                    avg_bits,
                    seal.mu_f32.range(0, seal.mu_f32.bytes())?,
                    seal.inv_f32.range(0, seal.inv_f32.bytes())?,
                    seal.sigma_f32.range(0, seal.sigma_f32.bytes())?,
                    is_v.then(|| seal.v_sq_f64.range(0, seal.v_sq_f64.bytes()))
                        .transpose()?,
                    seal.step_f32.range(0, seal.step_f32.bytes())?,
                    seal.bits_u8.range(0, seal.bits_u8.bytes())?,
                    seal.perm_u16.range(0, seal.perm_u16.bytes())?,
                    dst_inv8.range(p * inv_bytes, inv_bytes)?,
                    dst_aux.range(p * aux_bytes, aux_bytes)?,
                    status_buf.range(0, 4)?,
                )?;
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
                    dst_packed.range(p * page_bytes, page_bytes)?,
                    status_buf.range(0, 4)?,
                )?;
            }
        }
        // Single 4-byte fail-closed status check BEFORE committing `uploaded_pages`
        // (0 B moment D2H; leaves sealed page count unchanged and resets status on error).
        let mut st_bytes = [0u8; 4];
        status_buf.read_at(stream, 0, &mut st_bytes)?;
        let st = i32::from_le_bytes(st_bytes);
        if st != 0 {
            self.status_needs_zero = true;
            return Err(bad(&format!(
                "derived GPU seal raised non-finite/invalid status {st:#x}"
            )));
        }
        self.gpu.as_mut().expect("gpu batch").uploaded_pages = want_pages;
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
    desired_tenant: Rc<Cell<[u8; 32]>>,
    /// Once `fork_empty` is called (`PooledSessions`), `set_tenant_scope` updates only
    /// `desired_tenant`; each part re-binds its own `inner.tenant` at `fork_empty`/`reset`.
    pooled: Rc<Cell<bool>>,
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
            desired_tenant: Rc::new(Cell::new(tenant)),
            pooled: Rc::new(Cell::new(false)),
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
        slot.capture_sinks_if_needed(ctx, stream, k_cache, v_cache, p0, n, cfg)?;
        // Accumulate causal Q^T Q entirely on device (zero D2H syncs per prefill chunk).
        let samples = n.min(MAX_Q_SAMPLES_PER_CHUNK);
        let zero_first = slot.q_rows_seen == 0;
        let q_bytes = n
            .checked_mul(hq)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("query byte size overflow"))?;
        if zero_first {
            slot.status_needs_zero = true;
        }
        let _ = slot.ensure_status(ctx, stream)?;
        let qg_buf_bytes = {
            let qg = slot.ensure_q_gram(ctx)?;
            qg.buf.bytes()
        };
        let st_buf = slot.status_dev.as_ref().expect("status initialized");
        let qg = slot.q_gram_dev.as_ref().expect("q_gram initialized");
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
                q_gram: qg.buf.range(0, qg_buf_bytes)?,
                status: st_buf.range(0, 4)?,
            },
        )?;
        slot.q_rows_seen = slot.q_rows_seen.saturating_add((samples * gqa) as u64);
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
        let sealed_pages = slot.sealed_pages();
        if sealed {
            inner.max_sealed_pages = inner.max_sealed_pages.max(sealed_pages);
            inner.generation = inner.generation.wrapping_add(1);
        }
        Ok(())
    }

    /// Evaluates prefill chunk `[p0..p0+n)` against sealed derived pages (when `sealed_pages > 0`)
    /// plus exact `sink` and causal wrapped in-ring tail. Returns `Ok(false)` while `sealed_pages == 0`
    /// so the caller keeps exact `attn_prefill`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_attend(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot_id: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        cache_rows: usize,
        p0: usize,
        n: usize,
        ld: usize,
        scale: f32,
        has_gate: bool,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        query: DeviceRange<'_>,
        proj: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        attended: DeviceRange<'_>,
    ) -> Result<bool, EngError> {
        if n == 0 || !hq.is_multiple_of(hkv) {
            return Ok(false);
        }
        let gqa = hq / hkv;
        if !(1..=16).contains(&gqa) || !hd.is_multiple_of(32) || !(32..=256).contains(&hd) {
            return Ok(false);
        }
        let mut inner = self.inner.borrow_mut();
        let (cfg, sm_count) = (inner.cfg, inner.sm_count);
        let slot = inner
            .slots
            .entry(slot_id)
            .or_insert_with(|| SlotState::new(hkv, hd));
        if slot.hkv != hkv || slot.hd != hd {
            return Err(bad("slot geometry changed mid-session"));
        }
        slot.capture_sinks_if_needed(ctx, stream, k_cache, v_cache, p0, n, cfg)?;
        let n_pages = slot.sealed_pages();
        if n_pages == 0 {
            if cfg.ring_mode && p0.checked_add(n).is_none_or(|end| end > cache_rows) {
                return Err(bad(
                    "ring prefill chunk exceeds cache_rows before first seal",
                ));
            }
            return Ok(false);
        }
        let sealed_rows = n_pages * cfg.chunk_rows;
        let _ = slot.ensure_status(ctx, stream)?;
        let _ = slot.ensure_prefill(ctx, n, gqa, sm_count, cfg)?;
        // Reuses `slot.status_dev` to keep prefill zero-sync; any fault in the final prefill
        // chunk surfaces at the next `seal_missing_pages` check (up to `chunk_rows - 1` tokens
        // later; `decode_attend_one` passes the step's own status buffer).
        let pf = slot.prefill.as_ref().expect("prefill scratch ready");
        let st_buf = slot.status_dev.as_ref().expect("status ready");
        let status = st_buf.range(0, 4)?;
        let gpu = slot
            .gpu
            .as_ref()
            .ok_or_else(|| bad("missing uploaded derived batch"))?;
        let d_ml = n * hkv * gqa * pf.drv_splits * 4;
        let d_v = d_ml * hd;
        let e_ml = n * hkv * gqa * pf.ex_splits * 4;
        let e_v = e_ml * hd;
        let slots = n_pages * hkv;
        let kp_b = slots * gpu.rows_per_page * gpu.k_row_words * 4;
        let vp_b = slots * gpu.rows_per_page * gpu.v_row_words * 4;
        let inv_b = slots * hd * hd;
        let aux_b = slots * 3 * hd * 4;

        ctx.derived_k2v1_prefill_gqa(
            stream,
            DerivedK2v1GqaShape {
                head_dim: hd,
                rows: gpu.rows_per_page,
                k_row_words: gpu.k_row_words,
                v_row_words: gpu.v_row_words,
                n_splits: pf.drv_splits,
                gqa_group: gqa,
                tile_g: cfg.tile_g,
                scale,
            },
            n_pages,
            hkv,
            n,
            gpu.exact_k2v1,
            DerivedK2v1Data {
                q: query,
                k_packed: gpu.k_packed.range(0, kp_b)?,
                k_inv8: gpu.k_inv8.range(0, inv_b)?,
                k_aux: gpu.k_aux.range(0, aux_b)?,
                v_packed: gpu.v_packed.range(0, vp_b)?,
                v_inv8: gpu.v_inv8.range(0, inv_b)?,
                v_aux: gpu.v_aux.range(0, aux_b)?,
                out_m: pf.drv_m.range(0, d_ml)?,
                out_l: pf.drv_l.range(0, d_ml)?,
                out_v: pf.drv_v.range(0, d_v)?,
                status,
            },
        )?;
        let (sk_r, sv_r) = if cfg.ring_mode && cfg.sink_exact > 0 {
            let sk = slot
                .sink_k
                .as_ref()
                .ok_or_else(|| bad("ring sink_k missing"))?;
            let sv = slot
                .sink_v
                .as_ref()
                .ok_or_else(|| bad("ring sink_v missing"))?;
            (
                Some(sk.range(0, sk.bytes())?),
                Some(sv.range(0, sv.bytes())?),
            )
        } else {
            (None, None)
        };
        ctx.derived_exact_tail_ring(
            stream,
            DerivedExactTailShape {
                head_dim: hd,
                gqa_group: gqa,
                n_kv_head: hkv,
                cache_rows,
                sink_exact: cfg.sink_exact,
                sealed_rows,
                n_splits: pf.ex_splits,
                scale,
            },
            cfg.ring_mode,
            Some(p0),
            n,
            query,
            k_cache,
            v_cache,
            sk_r,
            sv_r,
            None,
            pf.ex_m.range(0, e_ml)?,
            pf.ex_l.range(0, e_ml)?,
            pf.ex_v.range(0, e_v)?,
            status,
        )?;
        let pj_opt = has_gate.then_some(proj).flatten();
        ctx.derived_k2v1_merge_combine_rows(
            stream,
            DerivedK2v1MergeCombineShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages: 1,
                n_splits: pf.drv_splits,
                exact_splits: pf.ex_splits,
                head_base: 0,
                ld: if pj_opt.is_some() { ld } else { 0 },
            },
            hkv,
            n,
            DerivedK2v1MergeCombineData {
                drv_m: Some(pf.drv_m.range(0, d_ml)?),
                drv_l: Some(pf.drv_l.range(0, d_ml)?),
                drv_v: Some(pf.drv_v.range(0, d_v)?),
                ex_m: pf.ex_m.range(0, e_ml)?,
                ex_l: pf.ex_l.range(0, e_ml)?,
                ex_v: pf.ex_v.range(0, e_v)?,
                sinks,
                proj: pj_opt,
                out: attended,
                status,
            },
        )?;
        Ok(true)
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
        if cfg.ring_mode
            && cfg.sink_exact > 0
            && slot.sinks_captured < cfg.sink_exact
            && let Some(len) = commit_kv_len
            && len > 0
            && len <= cache_rows
        {
            let target = len.min(cfg.sink_exact);
            if target > slot.sinks_captured {
                slot.capture_sinks_if_needed(
                    ctx,
                    stream,
                    k_cache,
                    v_cache,
                    slot.sinks_captured,
                    target - slot.sinks_captured,
                    cfg,
                )?;
            }
        }
        let sealed = if allow_seal && let Some(len) = commit_kv_len {
            slot.seal_missing_pages(
                ctx, stream, &quota, gqa, k_cache, v_cache, len, sm_count, cfg,
            )?
        } else {
            false
        };
        let n_pages = slot.sealed_pages();
        if sealed {
            inner.max_sealed_pages = inner.max_sealed_pages.max(n_pages);
            inner.generation = inner.generation.wrapping_add(1);
        }
        let slot = inner.slots.get_mut(&slot_id).expect("slot present");
        let sealed_rows = n_pages * cfg.chunk_rows;
        let _ = slot.ensure_exact(ctx, gqa, sm_count)?;
        let exact = slot.exact.as_ref().expect("exact scratch initialized");
        let ex_splits = exact.splits;

        // 1. Evaluate exact sink + tail rows across all KV heads in one device-kv_len launch.
        let (sk_r, sv_r) = if cfg.ring_mode && cfg.sink_exact > 0 && n_pages > 0 {
            let sk = slot
                .sink_k
                .as_ref()
                .ok_or_else(|| bad("ring sink_k missing"))?;
            let sv = slot
                .sink_v
                .as_ref()
                .ok_or_else(|| bad("ring sink_v missing"))?;
            (
                Some(sk.range(0, sk.bytes())?),
                Some(sv.range(0, sv.bytes())?),
            )
        } else {
            (None, None)
        };
        ctx.derived_exact_tail_ring(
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
            cfg.ring_mode,
            None,
            1,
            query,
            k_cache,
            v_cache,
            sk_r,
            sv_r,
            Some(kv_len),
            exact.ex_m.range(0, exact.ex_m.bytes())?,
            exact.ex_l.range(0, exact.ex_l.bytes())?,
            exact.ex_v.range(0, exact.ex_v.bytes())?,
            status,
        )?;

        // 2. Evaluate sealed derived pages and merge all KV heads in 2 batched launches/layer
        //    (3 launches/layer total vs 1 + 2 * hkv).
        let pj_opt = has_gate.then_some(proj).flatten();
        let (drv_m, drv_l, drv_v, n_splits) = if n_pages > 0 {
            let gpu = slot
                .gpu
                .as_ref()
                .ok_or_else(|| bad("missing uploaded derived batch"))?;
            let slots = n_pages * hkv;
            let kp_b = slots * gpu.rows_per_page * gpu.k_row_words * 4;
            let vp_b = slots * gpu.rows_per_page * gpu.v_row_words * 4;
            let inv_b = slots * hd * hd;
            let aux_b = slots * 3 * hd * 4;
            let ml_b = slots * gpu.n_splits * gqa * 4;
            let ov_b = ml_b * hd;
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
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
                hkv,
                false,
                gpu.exact_k2v1,
                DerivedK2v1Data {
                    q: query,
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
        ctx.derived_k2v1_merge_combine_heads(
            stream,
            DerivedK2v1MergeCombineShape {
                head_dim: hd,
                gqa_group: gqa,
                n_pages,
                n_splits,
                exact_splits: ex_splits,
                head_base: 0,
                ld: if pj_opt.is_some() { ld } else { 0 },
            },
            hkv,
            DerivedK2v1MergeCombineData {
                drv_m,
                drv_l,
                drv_v,
                ex_m: exact.ex_m.range(0, exact.ex_m.bytes())?,
                ex_l: exact.ex_l.range(0, exact.ex_l.bytes())?,
                ex_v: exact.ex_v.range(0, exact.ex_v.bytes())?,
                sinks,
                proj: pj_opt,
                out: attended,
                status,
            },
        )?;
        Ok(true)
    }
}

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("derived cuda_runtime: {what}"))
}

#[cfg(test)]
fn f16_bytes(v: &[half::f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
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

type ActiveDerived = (Rc<DerivedRuntime>, bool, Option<usize>);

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
        runtime: Rc<DerivedRuntime>,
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
    rt: Option<Rc<DerivedRuntime>>,
    generation: u64,
    ring_rows: Option<usize>,
}

impl StepDerived {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        ctx: &CudaContext,
        layers: &[crate::family::step::recipe::Layer],
        attn_slot_window: &[Option<usize>],
        heads_kv: usize,
        head_dim: usize,
        cache_rows: usize,
        eligible: bool,
        ring_rows: Option<usize>,
    ) -> Result<Self, EngError> {
        let (rt, generation) = open_for_step(
            ctx,
            layers,
            attn_slot_window,
            heads_kv,
            head_dim,
            cache_rows,
            eligible,
            ring_rows.is_some(),
        )?;
        let ring_rows = rt.is_some().then_some(ring_rows).flatten();
        Ok(Self {
            rt,
            generation,
            ring_rows,
        })
    }

    pub(crate) fn ring_rows(&self) -> Option<usize> {
        self.ring_rows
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
        self.fork_empty_with_ring(self.ring_rows.is_some())
    }

    pub(crate) fn fork_empty_with_ring(&self, ring_mode: bool) -> Self {
        let Some(d) = &self.rt else {
            return Self {
                rt: None,
                generation: 0,
                ring_rows: None,
            };
        };
        d.pooled.set(true);
        let inner = d.inner.borrow();
        let rt = Rc::new(DerivedRuntime {
            inner: RefCell::new(RuntimeInner {
                cfg: inner.cfg.with_ring_mode(ring_mode),
                tenant: d.desired_tenant.get(),
                quota: Arc::clone(&inner.quota),
                sm_count: inner.sm_count,
                slots: BTreeMap::new(),
                generation: 0,
                max_sealed_pages: 0,
            }),
            desired_tenant: Rc::clone(&d.desired_tenant),
            pooled: Rc::clone(&d.pooled),
        });
        Self {
            rt: Some(rt),
            generation: 0,
            ring_rows: ring_mode.then_some(self.ring_rows).flatten(),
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
#[allow(clippy::too_many_arguments)]
fn open_for_step(
    ctx: &CudaContext,
    layers: &[crate::family::step::recipe::Layer],
    attn_slot_window: &[Option<usize>],
    heads_kv: usize,
    head_dim: usize,
    cache_rows: usize,
    eligible: bool,
    ring_mode: bool,
) -> Result<(Option<Rc<DerivedRuntime>>, u64), EngError> {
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
    let cfg = DerivedRuntimeConfig::default_k4v4_qcov(quota_bytes).with_ring_mode(ring_mode);
    let rt = Rc::new(DerivedRuntime::new(
        cfg,
        None,
        ctx.device_multiprocessors()?,
    ));
    let generation = rt.generation();
    Ok((Some(rt), generation))
}

pub(crate) fn scope_opt(
    rt: &Option<Rc<DerivedRuntime>>,
    allow_seal: bool,
    commit_kv_len: Option<usize>,
) -> Option<DerivedScopeGuard> {
    rt.as_ref()
        .map(|d| DerivedScopeGuard::enter(Rc::clone(d), allow_seal, commit_kv_len))
}

pub(crate) fn decode_prepare(
    rt: &Option<Rc<DerivedRuntime>>,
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
        Rc::clone(d),
        need_seal,
        Some(pos + 1),
    ));
    (need_seal, need_forget, scope)
}

pub(crate) fn sync_gen(rt: &Option<Rc<DerivedRuntime>>, generation: &mut u64) {
    if let Some(d) = rt.as_ref() {
        *generation = d.generation();
    }
}

pub(crate) fn reset_opt(rt: &Option<Rc<DerivedRuntime>>, generation: &mut u64) -> bool {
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
pub(crate) fn prefill_attend_if_active(
    ctx: &CudaContext,
    stream: &DeviceStream,
    slot_id: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    cache_rows: usize,
    p0: usize,
    n: usize,
    ld: usize,
    scale: f32,
    has_gate: bool,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    query: DeviceRange<'_>,
    proj: Option<DeviceRange<'_>>,
    sinks: Option<DeviceRange<'_>>,
    attended: DeviceRange<'_>,
) -> Result<bool, EngError> {
    let active = ACTIVE_DERIVED.with_borrow(|slot| slot.as_ref().map(|(r, _, _)| Rc::clone(r)));
    match active {
        Some(rt) => rt.prefill_attend(
            ctx, stream, slot_id, hq, hkv, hd, cache_rows, p0, n, ld, scale, has_gate, k_cache,
            v_cache, query, proj, sinks, attended,
        ),
        None => Ok(false),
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
    let active = ACTIVE_DERIVED.with_borrow(|slot| slot.as_ref().map(|(r, _, _)| Rc::clone(r)));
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
            .map(|(r, seal, len)| (Rc::clone(r), *seal, *len))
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
                    for hkv in [1usize, 3, 8] {
                        let b_bound = tight_part_cap_batched(sm, cap, hkv, gqa, 4);
                        for n_pages in 1..=cap {
                            let s = auto_splits_batched(sm, n_pages, hkv, gqa, 8192, 4);
                            assert!(n_pages * hkv * s * gqa <= b_bound);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hkv_batched_matches_per_head_and_refuses_bad_shapes() {
        if !device_present("hkv_batched_matches_per_head_and_refuses_bad_shapes") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (hkv, gqa, hd, chunk_rows, sink_exact, n_pages) =
            (3usize, 4usize, 64usize, 64usize, 4usize, 2usize);
        let hq = hkv * gqa;
        let prefill_rows = sink_exact + n_pages * chunk_rows;
        let kv_len = prefill_rows + 5;
        let cache_rows = kv_len + 8;
        let ld = hq * 2 * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let cfg = DerivedRuntimeConfig {
            chunk_rows,
            key_bits: 4,
            value_bits: 4,
            sink_exact,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let rt = DerivedRuntime::new(cfg, Some("tenant-batched"), 82);
        let k_f16: Vec<f16> = (0..cache_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.13).sin()) * 0.5))
            .collect();
        let v_f16: Vec<f16> = (0..cache_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.17).cos()) * 0.5))
            .collect();
        let q_pre: Vec<f32> = (0..prefill_rows * hq * hd)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.3)
            .collect();
        let q_dec: Vec<f32> = (0..hq * hd)
            .map(|i| ((i as f32 * 0.31).cos()) * 0.4)
            .collect();
        let sinks: Vec<f32> = (0..hq).map(|i| -0.5 + (i as f32) * 0.1).collect();
        let proj: Vec<f32> = (0..ld).map(|i| ((i as f32 * 0.07).sin()) * 0.8).collect();
        let k_dev = ctx.upload(&f16_bytes(&k_f16)).expect("k");
        let v_dev = ctx.upload(&f16_bytes(&v_f16)).expect("v");
        let qp_dev = ctx.upload(&f32_bytes(&q_pre)).expect("qp");
        let qd_dev = ctx.upload(&f32_bytes(&q_dec)).expect("qd");
        let sk_dev = ctx.upload(&f32_bytes(&sinks)).expect("sk");
        let pj_dev = ctx.upload(&f32_bytes(&proj)).expect("pj");
        let kv_len_dev = ctx.upload(&(kv_len as i32).to_le_bytes()).expect("kvl");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
        let out_batched = ctx.allocate(hq * hd * 4).expect("out_b");
        let out_per_head = ctx.allocate(hq * hd * 4).expect("out_p");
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
        .expect("seal");
        assert!(
            rt.decode_attend_one(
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
                out_batched.range(0, out_batched.bytes()).expect("obr"),
            )
            .expect("batched decode")
        );
        let mut st_b = [0u8; 4];
        st_dev.read_at(&stream, 0, &mut st_b).expect("st_b");
        assert_eq!(u32::from_le_bytes(st_b), 0);

        let inner = rt.inner.borrow();
        let slot = &inner.slots[&0];
        let gpu = slot.gpu.as_ref().expect("gpu");
        let exact = slot.exact.as_ref().expect("exact");
        let kp_one = chunk_rows * gpu.k_row_words * 4;
        let vp_one = chunk_rows * gpu.v_row_words * 4;
        let inv_one = hd * hd;
        let aux_one = 3 * hd * 4;
        let ml_one = gpu.n_splits * gqa * 4;
        let ov_one = ml_one * hd;
        let ex_ml_one = exact.splits * gqa * 4;
        let ex_v_one = ex_ml_one * hd;
        let kp_h = ctx.allocate(n_pages * kp_one).expect("kph");
        let vp_h = ctx.allocate(n_pages * vp_one).expect("vph");
        let ki_h = ctx.allocate(n_pages * inv_one).expect("kih");
        let vi_h = ctx.allocate(n_pages * inv_one).expect("vih");
        let ka_h = ctx.allocate(n_pages * aux_one).expect("kah");
        let va_h = ctx.allocate(n_pages * aux_one).expect("vah");
        let om_h = ctx.allocate(n_pages * ml_one).expect("omh");
        let ol_h = ctx.allocate(n_pages * ml_one).expect("olh");
        let ov_h = ctx.allocate(n_pages * ov_one).expect("ovh");
        let gqa_shape = DerivedK2v1GqaShape {
            head_dim: hd,
            rows: chunk_rows,
            k_row_words: gpu.k_row_words,
            v_row_words: gpu.v_row_words,
            n_splits: gpu.n_splits,
            gqa_group: gqa,
            tile_g: cfg.tile_g,
            scale,
        };
        for kvh in 0..hkv {
            for p in 0..n_pages {
                let s_idx = p * hkv + kvh;
                ctx.copy_device(
                    &stream,
                    gpu.k_packed.range(s_idx * kp_one, kp_one).expect("s"),
                    kp_h.range(p * kp_one, kp_one).expect("d"),
                )
                .expect("ckp");
                ctx.copy_device(
                    &stream,
                    gpu.v_packed.range(s_idx * vp_one, vp_one).expect("s"),
                    vp_h.range(p * vp_one, vp_one).expect("d"),
                )
                .expect("cvp");
                ctx.copy_device(
                    &stream,
                    gpu.k_inv8.range(s_idx * inv_one, inv_one).expect("s"),
                    ki_h.range(p * inv_one, inv_one).expect("d"),
                )
                .expect("cki");
                ctx.copy_device(
                    &stream,
                    gpu.v_inv8.range(s_idx * inv_one, inv_one).expect("s"),
                    vi_h.range(p * inv_one, inv_one).expect("d"),
                )
                .expect("cvi");
                ctx.copy_device(
                    &stream,
                    gpu.k_aux.range(s_idx * aux_one, aux_one).expect("s"),
                    ka_h.range(p * aux_one, aux_one).expect("d"),
                )
                .expect("cka");
                ctx.copy_device(
                    &stream,
                    gpu.v_aux.range(s_idx * aux_one, aux_one).expect("s"),
                    va_h.range(p * aux_one, aux_one).expect("d"),
                )
                .expect("cva");
            }
            ctx.derived_k2v1_attn_gqa_pages_with_mode(
                &stream,
                gqa_shape,
                n_pages,
                false,
                false,
                DerivedK2v1Data {
                    q: qd_dev.range(kvh * gqa * hd * 4, gqa * hd * 4).expect("q"),
                    k_packed: kp_h.range(0, n_pages * kp_one).expect("kp"),
                    k_inv8: ki_h.range(0, n_pages * inv_one).expect("ki"),
                    k_aux: ka_h.range(0, n_pages * aux_one).expect("ka"),
                    v_packed: vp_h.range(0, n_pages * vp_one).expect("vp"),
                    v_inv8: vi_h.range(0, n_pages * inv_one).expect("vi"),
                    v_aux: va_h.range(0, n_pages * aux_one).expect("va"),
                    out_m: om_h.range(0, n_pages * ml_one).expect("om"),
                    out_l: ol_h.range(0, n_pages * ml_one).expect("ol"),
                    out_v: ov_h.range(0, n_pages * ov_one).expect("ov"),
                    status: st_dev.range(0, 4).expect("st"),
                },
            )
            .expect("per-head gqa");
            ctx.derived_k2v1_merge_combine(
                &stream,
                DerivedK2v1MergeCombineShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages,
                    n_splits: gpu.n_splits,
                    exact_splits: exact.splits,
                    head_base: kvh * gqa,
                    ld,
                },
                DerivedK2v1MergeCombineData {
                    drv_m: Some(om_h.range(0, n_pages * ml_one).expect("dm")),
                    drv_l: Some(ol_h.range(0, n_pages * ml_one).expect("dl")),
                    drv_v: Some(ov_h.range(0, n_pages * ov_one).expect("dv")),
                    ex_m: exact.ex_m.range(kvh * ex_ml_one, ex_ml_one).expect("em"),
                    ex_l: exact.ex_l.range(kvh * ex_ml_one, ex_ml_one).expect("el"),
                    ex_v: exact.ex_v.range(kvh * ex_v_one, ex_v_one).expect("ev"),
                    sinks: Some(sk_dev.range(kvh * gqa * 4, gqa * 4).expect("sk")),
                    proj: Some(pj_dev.range(0, pj_dev.bytes()).expect("pj")),
                    out: out_per_head
                        .range(kvh * gqa * hd * 4, gqa * hd * 4)
                        .expect("op"),
                    status: st_dev.range(0, 4).expect("st"),
                },
            )
            .expect("per-head merge");
        }
        let mut b_bytes = vec![0u8; hq * hd * 4];
        let mut p_bytes = vec![0u8; hq * hd * 4];
        out_batched.read_at(&stream, 0, &mut b_bytes).expect("rb");
        out_per_head.read_at(&stream, 0, &mut p_bytes).expect("rp");
        assert_eq!(
            b_bytes, p_bytes,
            "batched hkv={hkv} must match per-head bit-exact"
        );

        // Refusal checks (returned as host Err before launch; status remains 0).
        let dummy_data = || DerivedK2v1Data {
            q: qd_dev.range(0, qd_dev.bytes()).expect("q"),
            k_packed: gpu.k_packed.range(0, kp_one).expect("kp"),
            k_inv8: gpu.k_inv8.range(0, inv_one).expect("ki"),
            k_aux: gpu.k_aux.range(0, aux_one).expect("ka"),
            v_packed: gpu.v_packed.range(0, vp_one).expect("vp"),
            v_inv8: gpu.v_inv8.range(0, inv_one).expect("vi"),
            v_aux: gpu.v_aux.range(0, aux_one).expect("va"),
            out_m: gpu.out_m.range(0, ml_one).expect("om"),
            out_l: gpu.out_l.range(0, ml_one).expect("ol"),
            out_v: gpu.out_v.range(0, ov_one).expect("ov"),
            status: st_dev.range(0, 4).expect("st"),
        };
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
                &stream,
                gqa_shape,
                1,
                2,
                true,
                false,
                dummy_data()
            )
            .is_err()
        );
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
                &stream,
                gqa_shape,
                21_846,
                3,
                false,
                false,
                dummy_data()
            )
            .is_err()
        );
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
                &stream,
                DerivedK2v1GqaShape {
                    k_row_words: 33,
                    ..gqa_shape
                },
                1,
                1,
                false,
                true,
                dummy_data()
            )
            .is_err()
        );
        assert!(
            ctx.derived_k2v1_attn_gqa_heads_with_mode(
                &stream,
                DerivedK2v1GqaShape {
                    v_row_words: 33,
                    ..gqa_shape
                },
                1,
                1,
                false,
                true,
                dummy_data()
            )
            .is_err()
        );
        assert!(
            ctx.derived_k2v1_merge_combine_heads(
                &stream,
                DerivedK2v1MergeCombineShape {
                    head_dim: hd,
                    gqa_group: gqa,
                    n_pages: 0,
                    n_splits: 0,
                    exact_splits: exact.splits,
                    head_base: 0,
                    ld: ld - 1
                },
                hkv,
                DerivedK2v1MergeCombineData {
                    drv_m: None,
                    drv_l: None,
                    drv_v: None,
                    ex_m: exact.ex_m.range(0, exact.ex_m.bytes()).expect("em"),
                    ex_l: exact.ex_l.range(0, exact.ex_l.bytes()).expect("el"),
                    ex_v: exact.ex_v.range(0, exact.ex_v.bytes()).expect("ev"),
                    sinks: None,
                    proj: Some(pj_dev.range(0, ld * 4).expect("pj")),
                    out: out_batched.range(0, out_batched.bytes()).expect("ob"),
                    status: st_dev.range(0, 4).expect("st"),
                },
            )
            .is_err()
        );
    }

    #[test]
    fn pooled_tenant_scope_does_not_clobber_active_part() {
        let cfg = DerivedRuntimeConfig::default_k4v4_qcov(1024);
        let part_a = StepDerived {
            rt: Some(Rc::new(DerivedRuntime::new(cfg, Some("tenant-a"), 82))),
            generation: 0,
            ring_rows: None,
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
            ring_mode: false,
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

        // Compare against independent CPU unpack + decode reference over the GPU-fitted/packed pages.
        let inner = rt.inner.borrow();
        let slot = inner.slots.get(&0).expect("slot");
        let unpack_bits = |packed: &[u32], row_words: usize, bits: &[u8], is_v: bool| {
            let mut codes = vec![0i8; cfg.chunk_rows * hd];
            let mut gain = vec![0.0f32; if is_v { cfg.chunk_rows } else { 0 }];
            for r in 0..cfg.chunk_rows {
                let row = &packed[r * row_words..(r + 1) * row_words];
                let mut o = 0usize;
                for (c, &b) in bits.iter().enumerate() {
                    let b = usize::from(b);
                    if b == 0 {
                        codes[r * hd + c] = 0;
                        continue;
                    }
                    let shift = o % 32;
                    let mut u = row[o / 32] >> shift;
                    if shift + b > 32 {
                        u |= row[o / 32 + 1] << (32 - shift);
                    }
                    u &= (1u32 << b) - 1;
                    codes[r * hd + c] = (u as i32 - (1 << (b - 1))) as i8;
                    o += b;
                }
                if is_v {
                    gain[r] = f16::from_bits(row[row_words - 1] as u16).to_f32();
                }
            }
            (codes, gain)
        };
        let gpu = slot.gpu.as_ref().expect("gpu batch");
        for kvh in 0..hkv {
            let mut k_raw = vec![0u8; cfg.chunk_rows * gpu.k_row_words * 4];
            let mut v_raw = vec![0u8; cfg.chunk_rows * gpu.v_row_words * 4];
            let mut k_inv_raw = vec![0u8; hd * hd];
            let mut v_inv_raw = vec![0u8; hd * hd];
            let mut k_aux_raw = vec![0u8; 3 * hd * 4];
            let mut v_aux_raw = vec![0u8; 3 * hd * 4];
            gpu.k_packed
                .read_at(&stream, kvh * k_raw.len(), &mut k_raw)
                .expect("kp");
            gpu.v_packed
                .read_at(&stream, kvh * v_raw.len(), &mut v_raw)
                .expect("vp");
            gpu.k_inv8
                .read_at(&stream, kvh * k_inv_raw.len(), &mut k_inv_raw)
                .expect("ki");
            gpu.v_inv8
                .read_at(&stream, kvh * v_inv_raw.len(), &mut v_inv_raw)
                .expect("vi");
            gpu.k_aux
                .read_at(&stream, kvh * k_aux_raw.len(), &mut k_aux_raw)
                .expect("ka");
            gpu.v_aux
                .read_at(&stream, kvh * v_aux_raw.len(), &mut v_aux_raw)
                .expect("va");
            let k_inv8: Vec<i8> = k_inv_raw.into_iter().map(|b| b as i8).collect();
            let v_inv8: Vec<i8> = v_inv_raw.into_iter().map(|b| b as i8).collect();
            let k_aux = bytes_to_f32(&k_aux_raw);
            let v_aux = bytes_to_f32(&v_aux_raw);
            let k_bits: Vec<u8> = k_aux[2 * hd..].iter().map(|&b| b as u8).collect();
            let v_bits: Vec<u8> = v_aux[2 * hd..].iter().map(|&b| b as u8).collect();
            assert_eq!(
                k_bits.iter().map(|&b| usize::from(b)).sum::<usize>(),
                usize::from(cfg.key_bits) * hd
            );
            assert_eq!(
                v_bits.iter().map(|&b| usize::from(b)).sum::<usize>(),
                usize::from(cfg.value_bits) * hd
            );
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
            let (k_codes, _) = unpack_bits(&k_packed, gpu.k_row_words, &k_bits, false);
            let (v_codes, v_gain) = unpack_bits(&v_packed, gpu.v_row_words, &v_bits, true);
            let mut k_dec = vec![0.0f64; cfg.chunk_rows * hd];
            let mut v_dec = vec![0.0f64; cfg.chunk_rows * hd];
            for r in 0..cfg.chunk_rows {
                let g_v = f64::from(v_gain[r]);
                for i in 0..hd {
                    let mut ks = f64::from(k_aux[hd + i]);
                    let mut vs = f64::from(v_aux[hd + i]);
                    for c in 0..hd {
                        ks += (f64::from(k_codes[r * hd + c]) + 0.5)
                            * f64::from(k_aux[c])
                            * f64::from(k_inv8[i * hd + c]);
                        vs += (f64::from(v_codes[r * hd + c]) + 0.5)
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
            rt_grow.inner.borrow().slots[&0]
                .gpu
                .as_ref()
                .expect("gpu")
                .page_cap,
            5
        );

        // Single-call 0 -> 5 page burst crossing init_cap=4 must preserve pages 0..4 on D2D growth.
        let rt_burst = DerivedRuntime::new(cfg, Some("tenant-g"), 82);
        rt_burst
            .after_prefill_chunk(
                &ctx,
                &stream,
                0,
                hq,
                hkv,
                hd,
                0,
                grow_rows,
                kg_dev.range(0, kg_dev.bytes()).expect("kgb"),
                vg_dev.range(0, vg_dev.bytes()).expect("vgb"),
                qg_dev.range(0, grow_rows * hq * hd * 4).expect("qgb"),
            )
            .expect("burst seal 0 -> 5 pages");
        assert_eq!(rt_burst.sealed_pages(0), 5);
        let aux_bytes_all = 5 * hkv * 3 * hd * 4;
        let mut grow_aux = vec![0u8; aux_bytes_all];
        let mut burst_aux = vec![0u8; aux_bytes_all];
        rt_grow.inner.borrow().slots[&0]
            .gpu
            .as_ref()
            .expect("grow gpu")
            .k_aux
            .read_at(&stream, 0, &mut grow_aux)
            .expect("read grow aux");
        rt_burst.inner.borrow().slots[&0]
            .gpu
            .as_ref()
            .expect("burst gpu")
            .k_aux
            .read_at(&stream, 0, &mut burst_aux)
            .expect("read burst aux");
        let g_f = bytes_to_f32(&grow_aux);
        let b_f = bytes_to_f32(&burst_aux);
        for p_idx in 0..4 {
            for kvh in 0..hkv {
                let off = (p_idx * hkv + kvh) * 3 * hd;
                let mu_slice = &b_f[off + hd..off + 2 * hd];
                let g_mu = &g_f[off + hd..off + 2 * hd];
                assert!(
                    mu_slice.iter().any(|&v| v != 0.0) && mu_slice.iter().all(|v| v.is_finite()),
                    "burst page {p_idx} kvh {kvh} lost mu on growth"
                );
                assert_eq!(
                    mu_slice, g_mu,
                    "burst page {p_idx} kvh {kvh} mu mismatch vs grow"
                );
            }
        }
    }

    #[test]
    fn derived_ring_wraps_and_matches_linear_reference() {
        if !device_present("derived_ring_wraps_and_matches_linear_reference") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (hkv, gqa, hd, chunk_rows, sink_exact, ring_rows) =
            (2usize, 4usize, 64usize, 64usize, 4usize, 72usize);
        let hq = hkv * gqa;
        // 200 prefill rows = 2.78x wrap over 72-row ring; 210 total rows = 2.92x wrap.
        let prefill_total = 200usize;
        let decode_steps = 10usize;
        let total_rows = prefill_total + decode_steps;
        let ld = hq * 2 * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let cfg_lin = DerivedRuntimeConfig {
            chunk_rows,
            key_bits: 4,
            value_bits: 4,
            sink_exact,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let cfg_ring = cfg_lin.with_ring_mode(true);
        let rt_lin = DerivedRuntime::new(cfg_lin, Some("tenant-ring"), 82);
        let rt_ring = DerivedRuntime::new(cfg_ring, Some("tenant-ring"), 82);

        let k_all: Vec<f16> = (0..total_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.13).sin()) * 0.45))
            .collect();
        let v_all: Vec<f16> = (0..total_rows * hkv * hd)
            .map(|i| f16::from_f32(((i as f32 * 0.19).cos()) * 0.45))
            .collect();
        let q_all: Vec<f32> = (0..total_rows * hq * hd)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.25)
            .collect();
        let sinks: Vec<f32> = (0..hq).map(|i| -0.4 + (i as f32) * 0.08).collect();
        let proj_all: Vec<f32> = (0..total_rows * ld)
            .map(|i| ((i as f32 * 0.05).cos()) * 0.7)
            .collect();

        let k_lin_dev = ctx.upload(&f16_bytes(&k_all)).expect("k_lin");
        let v_lin_dev = ctx.upload(&f16_bytes(&v_all)).expect("v_lin");
        let k_ring_dev = ctx.allocate(ring_rows * hkv * hd * 2).expect("k_ring");
        let v_ring_dev = ctx.allocate(ring_rows * hkv * hd * 2).expect("v_ring");
        let sk_dev = ctx.upload(&f32_bytes(&sinks)).expect("sk");
        let pj_dev = ctx.upload(&f32_bytes(&proj_all)).expect("pj");
        let q_dev = ctx.upload(&f32_bytes(&q_all)).expect("q");
        let st_dev = ctx.upload(&0u32.to_le_bytes()).expect("st");
        let row_bytes = hkv * hd * 2;
        let write_ring = |p0: usize, n: usize| {
            for r in p0..p0 + n {
                let dst_r = r % ring_rows;
                k_ring_dev
                    .write_at_enqueue(
                        &stream,
                        dst_r * row_bytes,
                        &f16_bytes(&k_all[r * hkv * hd..(r + 1) * hkv * hd]),
                    )
                    .expect("wk");
                v_ring_dev
                    .write_at_enqueue(
                        &stream,
                        dst_r * row_bytes,
                        &f16_bytes(&v_all[r * hkv * hd..(r + 1) * hkv * hd]),
                    )
                    .expect("wv");
            }
        };

        let mut p0 = 0usize;
        while p0 < prefill_total {
            let n = (prefill_total - p0).min(8);
            write_ring(p0, n);
            let q_r = q_dev.range(p0 * hq * hd * 4, n * hq * hd * 4).expect("qr");
            let pj_r = pj_dev.range(p0 * ld * 4, n * ld * 4).expect("pjr");
            if rt_lin.sealed_pages(0) > 0 {
                let out_lin = ctx.allocate(n * hq * hd * 4).expect("ol");
                let out_ring = ctx.allocate(n * hq * hd * 4).expect("or");
                assert!(
                    rt_lin
                        .prefill_attend(
                            &ctx,
                            &stream,
                            0,
                            hq,
                            hkv,
                            hd,
                            total_rows,
                            p0,
                            n,
                            ld,
                            scale,
                            true,
                            k_lin_dev.range(0, k_lin_dev.bytes()).expect("kl"),
                            v_lin_dev.range(0, v_lin_dev.bytes()).expect("vl"),
                            q_r,
                            Some(pj_r),
                            Some(sk_dev.range(0, sk_dev.bytes()).expect("sk")),
                            out_lin.range(0, out_lin.bytes()).expect("olr"),
                        )
                        .expect("lin prefill")
                );
                assert!(
                    rt_ring
                        .prefill_attend(
                            &ctx,
                            &stream,
                            0,
                            hq,
                            hkv,
                            hd,
                            ring_rows,
                            p0,
                            n,
                            ld,
                            scale,
                            true,
                            k_ring_dev.range(0, k_ring_dev.bytes()).expect("kr"),
                            v_ring_dev.range(0, v_ring_dev.bytes()).expect("vr"),
                            q_r,
                            Some(pj_r),
                            Some(sk_dev.range(0, sk_dev.bytes()).expect("sk")),
                            out_ring.range(0, out_ring.bytes()).expect("orr"),
                        )
                        .expect("ring prefill")
                );
                let mut lb = vec![0u8; n * hq * hd * 4];
                let mut rb = vec![0u8; n * hq * hd * 4];
                out_lin.read_at(&stream, 0, &mut lb).expect("rlb");
                out_ring.read_at(&stream, 0, &mut rb).expect("rrb");
                assert_eq!(lb, rb, "prefill ring mismatch at p0={p0} n={n}");
            }
            rt_lin
                .after_prefill_chunk(
                    &ctx,
                    &stream,
                    0,
                    hq,
                    hkv,
                    hd,
                    p0,
                    n,
                    k_lin_dev.range(0, k_lin_dev.bytes()).expect("kl"),
                    v_lin_dev.range(0, v_lin_dev.bytes()).expect("vl"),
                    q_r,
                )
                .expect("lin seal");
            rt_ring
                .after_prefill_chunk(
                    &ctx,
                    &stream,
                    0,
                    hq,
                    hkv,
                    hd,
                    p0,
                    n,
                    k_ring_dev.range(0, k_ring_dev.bytes()).expect("kr"),
                    v_ring_dev.range(0, v_ring_dev.bytes()).expect("vr"),
                    q_r,
                )
                .expect("ring seal");
            assert_eq!(rt_lin.sealed_pages(0), rt_ring.sealed_pages(0));
            p0 += n;
        }
        assert_eq!(rt_ring.sealed_pages(0), 3);

        let out_lin = ctx.allocate(hq * hd * 4).expect("odl");
        let out_ring = ctx.allocate(hq * hd * 4).expect("odr");
        for pos in prefill_total..total_rows {
            write_ring(pos, 1);
            let kvl_dev = ctx.upload(&((pos + 1) as i32).to_le_bytes()).expect("kvl");
            let q_r = q_dev.range(pos * hq * hd * 4, hq * hd * 4).expect("qd");
            let pj_r = pj_dev.range(pos * ld * 4, ld * 4).expect("pd");
            assert!(
                rt_lin
                    .decode_attend_one(
                        &ctx,
                        &stream,
                        0,
                        hq,
                        hkv,
                        hd,
                        total_rows,
                        ld,
                        scale,
                        true,
                        true,
                        Some(pos + 1),
                        k_lin_dev.range(0, k_lin_dev.bytes()).expect("kl"),
                        v_lin_dev.range(0, v_lin_dev.bytes()).expect("vl"),
                        q_r,
                        Some(pj_r),
                        Some(sk_dev.range(0, sk_dev.bytes()).expect("sk")),
                        kvl_dev.range(0, 4).expect("kvl"),
                        st_dev.range(0, 4).expect("st"),
                        out_lin.range(0, out_lin.bytes()).expect("olr"),
                    )
                    .expect("lin dec")
            );
            assert!(
                rt_ring
                    .decode_attend_one(
                        &ctx,
                        &stream,
                        0,
                        hq,
                        hkv,
                        hd,
                        ring_rows,
                        ld,
                        scale,
                        true,
                        true,
                        Some(pos + 1),
                        k_ring_dev.range(0, k_ring_dev.bytes()).expect("kr"),
                        v_ring_dev.range(0, v_ring_dev.bytes()).expect("vr"),
                        q_r,
                        Some(pj_r),
                        Some(sk_dev.range(0, sk_dev.bytes()).expect("sk")),
                        kvl_dev.range(0, 4).expect("kvl"),
                        st_dev.range(0, 4).expect("st"),
                        out_ring.range(0, out_ring.bytes()).expect("orr"),
                    )
                    .expect("ring dec")
            );
            let mut lb = vec![0u8; hq * hd * 4];
            let mut rb = vec![0u8; hq * hd * 4];
            out_lin.read_at(&stream, 0, &mut lb).expect("rlb");
            out_ring.read_at(&stream, 0, &mut rb).expect("rrb");
            assert_eq!(lb, rb, "decode ring mismatch at pos={pos}");
        }
        let mut st_b = [0u8; 4];
        st_dev.read_at(&stream, 0, &mut st_b).expect("st");
        assert_eq!(u32::from_le_bytes(st_b), 0);
    }

    #[test]
    fn ring_rows_and_eligible_geometry_invariants() {
        assert_eq!(ring_rows_for_prefill(1), 4 + 8192 + 16);
        assert_eq!(ring_rows_for_prefill(512), 4 + 8192 + 512);
        assert_eq!(ring_rows_for_prefill(2048), 4 + 8192 + 2048);
        assert!(eligible_geometry(32, 8, 256));
        assert!(eligible_geometry(64, 4, 128));
        assert!(!eligible_geometry(32, 0, 256));
        assert!(!eligible_geometry(33, 8, 256));
        assert!(!eligible_geometry(17, 1, 256));
        assert!(eligible_geometry(8, 8, 96));
        assert!(!eligible_geometry(8, 8, 95));
        assert!(!eligible_geometry(8, 8, 512));
    }
}
