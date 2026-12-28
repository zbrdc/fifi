//! Metal runtime for `FIFI_KVQ_DERIVED_STATE` built over shared [`runtime_policy`],
//! [`kvq_codec`], [`Quota`]/[`Charge`], [`optional_tenant_scope_digest`], and the landed Metal
//! derived-KV kernels (`derived_kv_encode_pack`, `derived_exact_tail`,
//! `derived_k2v1_attn_gqa_heads_with_mode`, `derived_k2v1_merge_combine`).
//!
//! Apple Silicon uses unified memory (`MTLResourceStorageModeShared`, `0 B` PCIe transfer), so
//! `pack_plane_gpu` copies only the sealed row slice(s) into host DRAM for exact IEEE `f64`
//! `kvq_codec::fit`, `derived_kv_encode_pack` encodes and packs directly into `[page_cap][hkv]`
//! GPU buffers with zero host code mirror, and steady-state decode issues at most `3` Metal
//! dispatches per layer across all KV heads (`2` when `sealed_pages == 0`).

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged Metal derived runtime pending MetalStepRunner + rows.rs wiring slice"
    )
)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use half::f16;

use super::runtime_policy::{
    DerivedRuntimeConfig, MAX_Q_SAMPLES_PER_CHUNK, QCOV_REG_EPS, auto_exact_splits,
    auto_splits_batched, eligible_geometry, expected_code_words, tight_part_cap_batched,
};
use crate::EngError;
use crate::family::kvq_codec::{self, Table};
use crate::family::mem::quota::{Charge, Quota};
use crate::family::step::chunk_identity::optional_tenant_scope_digest;
use crate::kernels::metal::resident::derived_k2v1_attn::{
    DerivedExactTailCall, DerivedExactTailShape, DerivedK2v1GqaCall, DerivedK2v1GqaShape,
    DerivedK2v1MergeCombineCall, DerivedK2v1MergeCombineShape, DerivedKvPackCall,
    DerivedKvPackShape, MAX_EXACT_SPLITS, MAX_SPLITS, recommended_multipage_tile_g,
};
use crate::kernels::metal::{DeviceBuffer, DeviceRange, Frame, MetalContext};

fn bad(what: &str) -> EngError {
    EngError::BadRequest(format!("metal derived runtime: {what}"))
}

fn identity_metric(hd: usize) -> Vec<f64> {
    let mut m = vec![0.0f64; hd * hd];
    for i in 0..hd {
        m[i * hd + i] = 1.0;
    }
    m
}

/// Adds `QCOV_REG_EPS * (trace / D) * I` to a square `f64` query Gram matrix so Cholesky stays SPD.
pub(crate) fn regularized_qcov(q_gram: &[f64], hd: usize) -> Result<Vec<f64>, EngError> {
    let need = hd
        .checked_mul(hd)
        .ok_or_else(|| bad("metric size overflow"))?;
    if hd == 0 || q_gram.len() != need || q_gram.iter().any(|v| !v.is_finite()) {
        return Err(bad("invalid query Gram matrix"));
    }
    let trace: f64 = (0..hd).map(|i| q_gram[i * hd + i]).sum();
    let reg = f64::from(QCOV_REG_EPS) * (trace / hd as f64).max(1e-12);
    let mut out = q_gram.to_vec();
    for i in 0..hd {
        out[i * hd + i] += reg;
    }
    Ok(out)
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn i8_to_u8(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn u16_to_le_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f16_bytes_to_f32_head(raw: &[u8], rows: usize, hkv: usize, hd: usize, kvh: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * hd);
    let row_bytes = hkv * hd * 2;
    let head_off = kvh * hd * 2;
    for r in 0..rows {
        let base = r * row_bytes + head_off;
        for d in 0..hd {
            let lo = raw[base + d * 2];
            let hi = raw[base + d * 2 + 1];
            out.push(f16::from_le_bytes([lo, hi]).to_f32());
        }
    }
    out
}

fn grow_and_copy(
    ctx: &MetalContext,
    old: &DeviceBuffer,
    new_bytes: usize,
) -> Result<DeviceBuffer, EngError> {
    let next = ctx.allocate(new_bytes)?;
    let used = old.bytes().min(new_bytes);
    if used > 0 {
        let existing = old.read(0, used)?;
        next.write(0, &existing)?;
    }
    Ok(next)
}

fn check_table_exact_bits(table: &Table, expected: u8) -> bool {
    table.bits.iter().all(|&b| b == expected)
}

struct FittedHead {
    mu: Vec<f32>,
    fwd: Vec<f32>,
    step: Vec<f32>,
    bits: Vec<u8>,
    perm: Vec<u16>,
    gain_den: f32,
    inv: Vec<i8>,
    aux: Vec<f32>,
    exact: bool,
}

/// `[page_cap][hkv]` Metal backing for one attention slot, charged through shared [`Quota`].
pub(crate) struct MetalDerivedSlot {
    quota: Arc<Quota>,
    cfg: DerivedRuntimeConfig,
    gpu_units: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
    k_row_words: usize,
    v_row_words: usize,
    page_cap: usize,
    sealed_pages: usize,
    all_exact_k2v1: bool,
    k_packed: DeviceBuffer,
    k_inv8: DeviceBuffer,
    k_aux: DeviceBuffer,
    v_packed: DeviceBuffer,
    v_inv8: DeviceBuffer,
    v_aux: DeviceBuffer,
    drv_m: DeviceBuffer,
    drv_l: DeviceBuffer,
    drv_v: DeviceBuffer,
    ex_m: DeviceBuffer,
    ex_l: DeviceBuffer,
    ex_v: DeviceBuffer,
    exact_splits: usize,
    // Reusable per-seal parameter upload buffers (zero allocation churn across seals).
    seal_mu: DeviceBuffer,
    seal_fwd: DeviceBuffer,
    seal_step: DeviceBuffer,
    seal_bits: DeviceBuffer,
    seal_perm: DeviceBuffer,
    seal_gain_den: DeviceBuffer,
    prefill_drv_m: Option<DeviceBuffer>,
    prefill_drv_l: Option<DeviceBuffer>,
    prefill_drv_v: Option<DeviceBuffer>,
    prefill_ex_m: Option<DeviceBuffer>,
    prefill_ex_l: Option<DeviceBuffer>,
    prefill_ex_v: Option<DeviceBuffer>,
    prefill_cap_rows: usize,
    prefill_drv_splits: usize,
    prefill_ex_splits: usize,
    status: DeviceBuffer,
    charged_bytes: usize,
    _charge: Charge,
}

impl MetalDerivedSlot {
    #[allow(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "internal byte-layout tuple returning 9 buffer sizes"
    )]
    fn alloc_backing(
        page_cap: usize,
        gpu_units: usize,
        hkv: usize,
        gqa: usize,
        hd: usize,
        chunk_rows: usize,
        k_row_words: usize,
        v_row_words: usize,
        tile_g: usize,
    ) -> Result<
        (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        EngError,
    > {
        let ph = page_cap
            .checked_mul(hkv)
            .ok_or_else(|| bad("page_cap * hkv overflow"))?;
        let kp = ph
            .checked_mul(chunk_rows)
            .and_then(|v| v.checked_mul(k_row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("k_packed bytes overflow"))?;
        let vp = ph
            .checked_mul(chunk_rows)
            .and_then(|v| v.checked_mul(v_row_words))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("v_packed bytes overflow"))?;
        let inv = ph
            .checked_mul(hd)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| bad("inv8 bytes overflow"))?;
        let aux = ph
            .checked_mul(3 * hd)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("aux bytes overflow"))?;
        let part_slots = tight_part_cap_batched(gpu_units, page_cap, hkv, gqa, tile_g);
        let ml = part_slots
            .checked_mul(4)
            .ok_or_else(|| bad("drv ml bytes overflow"))?;
        let dv = ml
            .checked_mul(hd)
            .ok_or_else(|| bad("drv out_v bytes overflow"))?;
        let exact_splits = auto_exact_splits(gpu_units, hkv, MAX_EXACT_SPLITS);
        let ex_ml = hkv
            .checked_mul(gqa)
            .and_then(|v| v.checked_mul(exact_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("ex ml bytes overflow"))?;
        let ex_v = ex_ml
            .checked_mul(hd)
            .ok_or_else(|| bad("ex out_v bytes overflow"))?;
        let total = kp
            .checked_add(vp)
            .and_then(|v| v.checked_add(inv))
            .and_then(|v| v.checked_add(inv))
            .and_then(|v| v.checked_add(aux))
            .and_then(|v| v.checked_add(aux))
            .and_then(|v| v.checked_add(ml))
            .and_then(|v| v.checked_add(ml))
            .and_then(|v| v.checked_add(dv))
            .and_then(|v| v.checked_add(ex_ml))
            .and_then(|v| v.checked_add(ex_ml))
            .and_then(|v| v.checked_add(ex_v))
            .ok_or_else(|| bad("slot byte total overflow"))?;
        Ok((kp, vp, inv, aux, ml, dv, ex_ml, ex_v, total))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "runtime slot constructor matching MetalDerivedSlot geometry"
    )]
    pub(crate) fn new(
        ctx: &MetalContext,
        quota: Arc<Quota>,
        cfg: DerivedRuntimeConfig,
        gpu_units: usize,
        hkv: usize,
        gqa: usize,
        hd: usize,
        initial_page_cap: usize,
    ) -> Result<Self, EngError> {
        let hq = hkv
            .checked_mul(gqa)
            .ok_or_else(|| bad("hkv * gqa overflow"))?;
        if !eligible_geometry(hq, hkv, hd) {
            return Err(bad("ineligible attention geometry for Metal derived KV"));
        }
        if cfg.chunk_rows == 0
            || !(1..=8).contains(&cfg.key_bits)
            || !(1..=8).contains(&cfg.value_bits)
        {
            return Err(bad("invalid DerivedRuntimeConfig codec settings"));
        }
        let tile_g = recommended_multipage_tile_g(hd);
        let page_cap = initial_page_cap.max(1);
        const MAX_GRID_DIM: usize = 65_535;
        if page_cap.checked_mul(hkv).is_none_or(|ph| ph > MAX_GRID_DIM) {
            return Err(bad("page_cap * hkv exceeds Metal grid.z limit"));
        }
        let k_row_words = expected_code_words(cfg.key_bits, hd);
        let v_row_words = expected_code_words(cfg.value_bits, hd)
            .checked_add(1)
            .ok_or_else(|| bad("v_row_words overflow"))?;
        let (kp, vp, inv, aux, ml, dv, ex_ml, ex_v, total) = Self::alloc_backing(
            page_cap,
            gpu_units.max(1),
            hkv,
            gqa,
            hd,
            cfg.chunk_rows,
            k_row_words,
            v_row_words,
            tile_g,
        )?;
        let seal_bits_bytes = hkv
            .checked_mul(hd)
            .ok_or_else(|| bad("seal bits bytes overflow"))?;
        let seal_vec = seal_bits_bytes
            .checked_mul(4)
            .ok_or_else(|| bad("seal vec bytes overflow"))?;
        let seal_fwd_bytes = seal_vec
            .checked_mul(hd)
            .ok_or_else(|| bad("seal fwd bytes overflow"))?;
        let seal_perm_bytes = seal_bits_bytes
            .checked_mul(2)
            .ok_or_else(|| bad("seal perm bytes overflow"))?;
        let seal_gd_bytes = hkv
            .checked_mul(4)
            .ok_or_else(|| bad("seal gain_den bytes overflow"))?;
        let seal_total = seal_vec
            .checked_mul(2)
            .and_then(|v| v.checked_add(seal_fwd_bytes))
            .and_then(|v| v.checked_add(seal_bits_bytes))
            .and_then(|v| v.checked_add(seal_perm_bytes))
            .and_then(|v| v.checked_add(seal_gd_bytes))
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| bad("seal total bytes overflow"))?;
        let charge_bytes = total
            .checked_add(seal_total)
            .ok_or_else(|| bad("slot charge overflow"))?;
        let charge = Charge::new(&quota, charge_bytes)?;
        let exact_splits = auto_exact_splits(gpu_units.max(1), hkv, MAX_EXACT_SPLITS);
        let mut cfg_eff = cfg;
        cfg_eff.tile_g = tile_g;
        Ok(Self {
            quota,
            cfg: cfg_eff,
            gpu_units: gpu_units.max(1),
            hkv,
            gqa,
            hd,
            k_row_words,
            v_row_words,
            page_cap,
            sealed_pages: 0,
            all_exact_k2v1: cfg.key_bits == 2 && cfg.value_bits == 1,
            k_packed: ctx.allocate(kp)?,
            k_inv8: ctx.allocate(inv)?,
            k_aux: ctx.allocate(aux)?,
            v_packed: ctx.allocate(vp)?,
            v_inv8: ctx.allocate(inv)?,
            v_aux: ctx.allocate(aux)?,
            drv_m: ctx.allocate(ml)?,
            drv_l: ctx.allocate(ml)?,
            drv_v: ctx.allocate(dv)?,
            ex_m: ctx.allocate(ex_ml)?,
            ex_l: ctx.allocate(ex_ml)?,
            ex_v: ctx.allocate(ex_v)?,
            exact_splits,
            seal_mu: ctx.allocate(seal_vec)?,
            seal_fwd: ctx.allocate(seal_fwd_bytes)?,
            seal_step: ctx.allocate(seal_vec)?,
            seal_bits: ctx.allocate(seal_bits_bytes)?,
            seal_perm: ctx.allocate(seal_perm_bytes)?,
            seal_gain_den: ctx.allocate(seal_gd_bytes)?,
            prefill_drv_m: None,
            prefill_drv_l: None,
            prefill_drv_v: None,
            prefill_ex_m: None,
            prefill_ex_l: None,
            prefill_ex_v: None,
            prefill_cap_rows: 0,
            prefill_drv_splits: 0,
            prefill_ex_splits: 0,
            status: ctx.upload(&0u32.to_le_bytes())?,
            charged_bytes: charge_bytes,
            _charge: charge,
        })
    }

    pub(crate) fn ensure_prefill_scratch(
        &mut self,
        ctx: &MetalContext,
        m_rows: usize,
    ) -> Result<(), EngError> {
        if m_rows == 0 {
            return Ok(());
        }
        let drv_splits = auto_splits_batched(
            self.gpu_units,
            m_rows,
            self.hkv,
            self.gqa,
            self.cfg.chunk_rows,
            self.cfg.tile_g,
            MAX_SPLITS,
        );
        let ex_splits = auto_exact_splits(
            self.gpu_units,
            m_rows.saturating_mul(self.hkv),
            MAX_EXACT_SPLITS,
        );
        if m_rows <= self.prefill_cap_rows
            && drv_splits <= self.prefill_drv_splits
            && ex_splits <= self.prefill_ex_splits
        {
            return Ok(());
        }
        let cap = self.prefill_cap_rows.max(m_rows);
        let ds = self.prefill_drv_splits.max(drv_splits);
        let es = self.prefill_ex_splits.max(ex_splits);
        let d_ml = cap
            .checked_mul(self.hkv)
            .and_then(|v| v.checked_mul(self.gqa))
            .and_then(|v| v.checked_mul(ds))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("prefill drv ml bytes overflow"))?;
        let d_v = d_ml
            .checked_mul(self.hd)
            .ok_or_else(|| bad("prefill drv v bytes overflow"))?;
        let e_ml = cap
            .checked_mul(self.hkv)
            .and_then(|v| v.checked_mul(self.gqa))
            .and_then(|v| v.checked_mul(es))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("prefill ex ml bytes overflow"))?;
        let e_v = e_ml
            .checked_mul(self.hd)
            .ok_or_else(|| bad("prefill ex v bytes overflow"))?;
        let need_pf = d_ml
            .checked_mul(2)
            .and_then(|v| v.checked_add(d_v))
            .and_then(|v| e_ml.checked_mul(2).and_then(|e2| v.checked_add(e2)))
            .and_then(|v| v.checked_add(e_v))
            .ok_or_else(|| bad("prefill scratch total overflow"))?;
        let base_bytes = [
            self.k_packed.bytes(),
            self.v_packed.bytes(),
            self.k_inv8.bytes(),
            self.v_inv8.bytes(),
            self.k_aux.bytes(),
            self.v_aux.bytes(),
            self.drv_m.bytes(),
            self.drv_l.bytes(),
            self.drv_v.bytes(),
            self.ex_m.bytes(),
            self.ex_l.bytes(),
            self.ex_v.bytes(),
            self.seal_mu.bytes(),
            self.seal_fwd.bytes(),
            self.seal_step.bytes(),
            self.seal_bits.bytes(),
            self.seal_perm.bytes(),
            self.seal_gain_den.bytes(),
            4usize,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or_else(|| bad("slot base bytes overflow"))?;
        let next_total = base_bytes
            .checked_add(need_pf)
            .ok_or_else(|| bad("slot prefill charge overflow"))?;
        let next_charge = Charge::new(&self.quota, next_total)?;
        let prefill_drv_m = ctx.allocate(d_ml)?;
        let prefill_drv_l = ctx.allocate(d_ml)?;
        let prefill_drv_v = ctx.allocate(d_v)?;
        let prefill_ex_m = ctx.allocate(e_ml)?;
        let prefill_ex_l = ctx.allocate(e_ml)?;
        let prefill_ex_v = ctx.allocate(e_v)?;
        self.prefill_drv_m = Some(prefill_drv_m);
        self.prefill_drv_l = Some(prefill_drv_l);
        self.prefill_drv_v = Some(prefill_drv_v);
        self.prefill_ex_m = Some(prefill_ex_m);
        self.prefill_ex_l = Some(prefill_ex_l);
        self.prefill_ex_v = Some(prefill_ex_v);
        self.prefill_cap_rows = cap;
        self.prefill_drv_splits = ds;
        self.prefill_ex_splits = es;
        self.charged_bytes = next_total;
        self._charge = next_charge;
        Ok(())
    }

    pub(crate) fn sealed_pages(&self) -> usize {
        self.sealed_pages
    }

    pub(crate) fn sealed_rows(&self) -> usize {
        self.sealed_pages.saturating_mul(self.cfg.chunk_rows)
    }

    pub(crate) fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }

    pub(crate) fn is_exact_k2v1(&self) -> bool {
        self.all_exact_k2v1
    }

    pub(crate) fn truncate_to_sealed_pages(&mut self, pages: usize) {
        if pages < self.sealed_pages {
            self.sealed_pages = pages;
            if pages == 0 {
                self.all_exact_k2v1 = self.cfg.key_bits == 2 && self.cfg.value_bits == 1;
            }
        }
    }

    fn ensure_page_cap(&mut self, ctx: &MetalContext, need_pages: usize) -> Result<(), EngError> {
        if need_pages <= self.page_cap {
            return Ok(());
        }
        const MAX_GRID_DIM: usize = 65_535;
        let max_cap = MAX_GRID_DIM / self.hkv;
        if need_pages > max_cap {
            return Err(bad("need_pages * hkv exceeds Metal grid.z limit"));
        }
        let next_cap = self.page_cap.saturating_mul(2).max(need_pages).min(max_cap);
        let (kp, vp, inv, aux, ml, dv, ex_ml, ex_v, total) = Self::alloc_backing(
            next_cap,
            self.gpu_units,
            self.hkv,
            self.gqa,
            self.hd,
            self.cfg.chunk_rows,
            self.k_row_words,
            self.v_row_words,
            self.cfg.tile_g,
        )?;
        let seal_extra = self.seal_mu.bytes()
            + self.seal_fwd.bytes()
            + self.seal_step.bytes()
            + self.seal_bits.bytes()
            + self.seal_perm.bytes()
            + self.seal_gain_den.bytes()
            + 4;
        let pf_extra = self.prefill_drv_m.as_ref().map_or(0, DeviceBuffer::bytes)
            + self.prefill_drv_l.as_ref().map_or(0, DeviceBuffer::bytes)
            + self.prefill_drv_v.as_ref().map_or(0, DeviceBuffer::bytes)
            + self.prefill_ex_m.as_ref().map_or(0, DeviceBuffer::bytes)
            + self.prefill_ex_l.as_ref().map_or(0, DeviceBuffer::bytes)
            + self.prefill_ex_v.as_ref().map_or(0, DeviceBuffer::bytes);
        let next_charge_bytes = total
            .checked_add(seal_extra)
            .and_then(|v| v.checked_add(pf_extra))
            .ok_or_else(|| bad("grown slot charge overflow"))?;
        let next_charge = Charge::new(&self.quota, next_charge_bytes)?;
        let k_packed = grow_and_copy(ctx, &self.k_packed, kp)?;
        let k_inv8 = grow_and_copy(ctx, &self.k_inv8, inv)?;
        let k_aux = grow_and_copy(ctx, &self.k_aux, aux)?;
        let v_packed = grow_and_copy(ctx, &self.v_packed, vp)?;
        let v_inv8 = grow_and_copy(ctx, &self.v_inv8, inv)?;
        let v_aux = grow_and_copy(ctx, &self.v_aux, aux)?;
        let drv_m = ctx.allocate(ml)?;
        let drv_l = ctx.allocate(ml)?;
        let drv_v = ctx.allocate(dv)?;
        let _ = (ex_ml, ex_v);
        self.k_packed = k_packed;
        self.k_inv8 = k_inv8;
        self.k_aux = k_aux;
        self.v_packed = v_packed;
        self.v_inv8 = v_inv8;
        self.v_aux = v_aux;
        self.drv_m = drv_m;
        self.drv_l = drv_l;
        self.drv_v = drv_v;
        self.page_cap = next_cap;
        self.charged_bytes = next_charge_bytes;
        self._charge = next_charge;
        Ok(())
    }

    fn read_plane_bytes(
        &self,
        kv_cache: DeviceRange<'_>,
        cache_rows: usize,
        first_row: usize,
    ) -> Result<Vec<u8>, EngError> {
        let rows = self.cfg.chunk_rows;
        let row_bytes = self
            .hkv
            .checked_mul(self.hd)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("kv row byte overflow"))?;
        let chunk_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| bad("kv chunk byte overflow"))?;
        if self.cfg.ring_mode {
            let start_row = first_row % cache_rows;
            let first_len_rows = rows.min(cache_rows - start_row);
            let first_off = start_row
                .checked_mul(row_bytes)
                .ok_or_else(|| bad("kv ring offset overflow"))?;
            let first_bytes = first_len_rows
                .checked_mul(row_bytes)
                .ok_or_else(|| bad("kv ring first span overflow"))?;
            let mut linear = kv_cache.slice(first_off, first_bytes)?.read()?;
            if first_len_rows < rows {
                let rem_bytes = (rows - first_len_rows)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| bad("kv ring wrap span overflow"))?;
                let tail = kv_cache.slice(0, rem_bytes)?.read()?;
                linear.extend_from_slice(&tail);
            }
            Ok(linear)
        } else {
            let kv_slice_off = first_row
                .checked_mul(row_bytes)
                .ok_or_else(|| bad("kv_cache offset overflow"))?;
            kv_cache.slice(kv_slice_off, chunk_bytes)?.read()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_one_head(
        raw_kv: &[u8],
        rows: usize,
        hkv: usize,
        hd: usize,
        kvh: usize,
        row_words: usize,
        avg_bits: f32,
        is_v: bool,
        metric: &[f64],
    ) -> Result<FittedHead, EngError> {
        let head_f32 = f16_bytes_to_f32_head(raw_kv, rows, hkv, hd, kvh);
        let mut table = Table::new(hd, is_v);
        let uniform_bits = crate::family::step::derived_state::uniform_bits_enabled();
        kvq_codec::fit_with_uniform(&mut table, &head_f32, metric, avg_bits, is_v, uniform_bits)
            .map_err(|e| bad(&format!("kvq_codec::fit failed: {e}")))?;
        if kvq_codec::pack_words(&table) > row_words {
            return Err(bad(
                "fitted table requires more packed words than slot stride",
            ));
        }
        let expect_bits = if is_v { 1u8 } else { 2u8 };
        let exact = check_table_exact_bits(&table, expect_bits);
        let perm_raw = kvq_codec::pack_perm(&table);
        let mut perm = Vec::with_capacity(perm_raw.len());
        for p in perm_raw {
            perm.push(u16::try_from(p).map_err(|_| bad("perm index exceeds u16"))?);
        }
        let mut inv = vec![0i8; hd * hd];
        let mut aux = vec![0.0f32; 3 * hd];
        kvq_codec::pack_table(&table, &mut inv, &mut aux);
        Ok(FittedHead {
            mu: table.mu,
            fwd: table.fwd,
            step: table.step,
            bits: table.bits,
            perm,
            gain_den: table.gain_den,
            inv,
            aux,
            exact,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_and_pack_plane(
        &self,
        ctx: &MetalContext,
        kv_cache: DeviceRange<'_>,
        cache_rows: usize,
        first_row: usize,
        page_idx: usize,
        is_v: bool,
        heads: Vec<FittedHead>,
    ) -> Result<bool, EngError> {
        let rows = self.cfg.chunk_rows;
        let hkv = self.hkv;
        let hd = self.hd;
        let row_words = if is_v {
            self.v_row_words
        } else {
            self.k_row_words
        };
        let mut mu_all = Vec::with_capacity(hkv * hd);
        let mut fwd_all = Vec::with_capacity(hkv * hd * hd);
        let mut step_all = Vec::with_capacity(hkv * hd);
        let mut bits_all = Vec::with_capacity(hkv * hd);
        let mut perm_all = Vec::with_capacity(hkv * hd);
        let mut gd_all = Vec::with_capacity(hkv);
        let mut inv_all = Vec::with_capacity(hkv * hd * hd);
        let mut aux_all = Vec::with_capacity(hkv * 3 * hd);
        let mut exact_plane = true;
        for h in heads {
            exact_plane &= h.exact;
            mu_all.extend_from_slice(&h.mu);
            fwd_all.extend_from_slice(&h.fwd);
            step_all.extend_from_slice(&h.step);
            bits_all.extend_from_slice(&h.bits);
            perm_all.extend_from_slice(&h.perm);
            gd_all.push(h.gain_den);
            inv_all.extend_from_slice(&h.inv);
            aux_all.extend_from_slice(&h.aux);
        }

        let tbl_off_inv = page_idx * hkv * hd * hd;
        let tbl_off_aux = page_idx * hkv * 3 * hd * 4;
        if is_v {
            self.v_inv8.write(tbl_off_inv, &i8_to_u8(&inv_all))?;
            self.v_aux.write(tbl_off_aux, &f32_to_le_bytes(&aux_all))?;
        } else {
            self.k_inv8.write(tbl_off_inv, &i8_to_u8(&inv_all))?;
            self.k_aux.write(tbl_off_aux, &f32_to_le_bytes(&aux_all))?;
        }
        self.seal_mu.write(0, &f32_to_le_bytes(&mu_all))?;
        self.seal_fwd.write(0, &f32_to_le_bytes(&fwd_all))?;
        self.seal_step.write(0, &f32_to_le_bytes(&step_all))?;
        self.seal_bits.write(0, &bits_all)?;
        self.seal_perm.write(0, &u16_to_le_bytes(&perm_all))?;
        if is_v {
            self.seal_gain_den.write(0, &f32_to_le_bytes(&gd_all))?;
        }
        self.status.write(0, &0u32.to_le_bytes())?;

        let out_bytes = hkv * rows * row_words * 4;
        let out_off = page_idx * out_bytes;
        let out_buf = if is_v { &self.v_packed } else { &self.k_packed };
        ctx.derived_kv_encode_pack(DerivedKvPackCall {
            kv_cache,
            mu: self.seal_mu.range(0, hkv * hd * 4)?,
            fwd: self.seal_fwd.range(0, hkv * hd * hd * 4)?,
            step: self.seal_step.range(0, hkv * hd * 4)?,
            bits: self.seal_bits.range(0, hkv * hd)?,
            perm: self.seal_perm.range(0, hkv * hd * 2)?,
            gain_den: if is_v {
                Some(self.seal_gain_den.range(0, hkv * 4)?)
            } else {
                None
            },
            out_packed: out_buf.range(out_off, out_bytes)?,
            status: self.status.range(0, 4)?,
            shape: DerivedKvPackShape {
                first_row,
                n_rows: rows,
                cache_rows,
                n_kv_head: hkv,
                head_dim: hd,
                row_words,
                ring_mode: self.cfg.ring_mode,
                is_v,
            },
        })?;
        let st = u32::from_le_bytes(self.status.read(0, 4)?.try_into().unwrap());
        if st != 0 {
            return Err(bad(&format!(
                "derived_kv_encode_pack raised status={st} (is_v={is_v})"
            )));
        }
        Ok(exact_plane)
    }

    /// Seals one `chunk_rows` page starting at `first_row = sink_exact + sealed_pages * chunk_rows`
    /// directly from `k_cache`/`v_cache` into `[page_idx][hkv]` device buffers.
    ///
    /// Fits all `2 * hkv` `(K, V) x head` tables concurrently via `std::thread::scope` when
    /// `chunk_rows >= 512`, preserving bitwise-identical `kvq_codec::fit` results.
    pub(crate) fn seal_next_page(
        &mut self,
        ctx: &MetalContext,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        cache_rows: usize,
        metric_per_head: Option<&[Vec<f64>]>,
    ) -> Result<(), EngError> {
        let first_row = self
            .cfg
            .sink_exact
            .checked_add(
                self.sealed_pages
                    .checked_mul(self.cfg.chunk_rows)
                    .ok_or_else(|| bad("sealed row overflow"))?,
            )
            .ok_or_else(|| bad("first_row overflow"))?;
        if !self.cfg.ring_mode
            && first_row
                .checked_add(self.cfg.chunk_rows)
                .is_none_or(|end| end > cache_rows)
        {
            return Err(bad("linear seal exceeds cache_rows"));
        }
        if self.cfg.ring_mode && (cache_rows == 0 || self.cfg.chunk_rows > cache_rows) {
            return Err(bad("ring seal requires 0 < chunk_rows <= cache_rows"));
        }
        let page_idx = self.sealed_pages;
        self.ensure_page_cap(ctx, page_idx + 1)?;
        let rows = self.cfg.chunk_rows;
        let hkv = self.hkv;
        let hd = self.hd;
        let k_row_words = self.k_row_words;
        let v_row_words = self.v_row_words;
        let k_bits = f32::from(self.cfg.key_bits);
        let v_bits = f32::from(self.cfg.value_bits);
        let raw_k = self.read_plane_bytes(k_cache, cache_rows, first_row)?;
        let raw_v = self.read_plane_bytes(v_cache, cache_rows, first_row)?;
        let id_metric = identity_metric(hd);
        let mut k_metrics: Vec<&[f64]> = Vec::with_capacity(hkv);
        for kvh in 0..hkv {
            let m = match metric_per_head {
                Some(ms) => {
                    let m = ms.get(kvh).ok_or_else(|| bad("missing per-head metric"))?;
                    if m.len() != hd * hd {
                        return Err(bad("per-head metric dimension mismatch"));
                    }
                    m.as_slice()
                }
                None => id_metric.as_slice(),
            };
            k_metrics.push(m);
        }

        let (k_heads, v_heads): (Vec<FittedHead>, Vec<FittedHead>) = if rows >= 512 && hkv > 0 {
            let k_ref = raw_k.as_slice();
            let v_ref = raw_v.as_slice();
            let id_ref = id_metric.as_slice();
            let (kr, vr) = std::thread::scope(|s| {
                let k_handles: Vec<_> = (0..hkv)
                    .map(|kvh| {
                        let m = k_metrics[kvh];
                        s.spawn(move || {
                            Self::fit_one_head(
                                k_ref,
                                rows,
                                hkv,
                                hd,
                                kvh,
                                k_row_words,
                                k_bits,
                                false,
                                m,
                            )
                        })
                    })
                    .collect();
                let v_handles: Vec<_> = (0..hkv)
                    .map(|kvh| {
                        s.spawn(move || {
                            Self::fit_one_head(
                                v_ref,
                                rows,
                                hkv,
                                hd,
                                kvh,
                                v_row_words,
                                v_bits,
                                true,
                                id_ref,
                            )
                        })
                    })
                    .collect();
                let kr: Result<Vec<_>, EngError> = k_handles
                    .into_iter()
                    .map(|h| h.join().map_err(|_| bad("K fit worker panicked"))?)
                    .collect();
                let vr: Result<Vec<_>, EngError> = v_handles
                    .into_iter()
                    .map(|h| h.join().map_err(|_| bad("V fit worker panicked"))?)
                    .collect();
                (kr, vr)
            });
            (kr?, vr?)
        } else {
            let mut kh = Vec::with_capacity(hkv);
            let mut vh = Vec::with_capacity(hkv);
            for (kvh, k_metric) in k_metrics.iter().enumerate().take(hkv) {
                kh.push(Self::fit_one_head(
                    &raw_k,
                    rows,
                    hkv,
                    hd,
                    kvh,
                    k_row_words,
                    k_bits,
                    false,
                    k_metric,
                )?);
                vh.push(Self::fit_one_head(
                    &raw_v,
                    rows,
                    hkv,
                    hd,
                    kvh,
                    v_row_words,
                    v_bits,
                    true,
                    &id_metric,
                )?);
            }
            (kh, vh)
        };

        let exact_k = self.upload_and_pack_plane(
            ctx, k_cache, cache_rows, first_row, page_idx, false, k_heads,
        )?;
        let exact_v = self
            .upload_and_pack_plane(ctx, v_cache, cache_rows, first_row, page_idx, true, v_heads)?;
        self.sealed_pages += 1;
        self.all_exact_k2v1 &= exact_k && exact_v;
        Ok(())
    }

    /// Decodes one step (`m_rows == 1` with device `kv_len`, or causal prefill with `p0 >= 0`)
    /// using at most `3` Metal dispatches (`exact_tail` + optional `gqa_heads` + `merge_combine`).
    ///
    /// Stays zero-sync on steady state; callers inspecting fail-closed `status |= 4` must call
    /// [`Self::read_status`] after `decode_attend`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_attend(
        &self,
        ctx: &MetalContext,
        q: DeviceRange<'_>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        sink_k: Option<DeviceRange<'_>>,
        sink_v: Option<DeviceRange<'_>>,
        kv_len: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        proj: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
        cache_rows: usize,
        p0: i32,
        scale: f32,
        head_base: usize,
        ld: usize,
    ) -> Result<(), EngError> {
        let mut frame = ctx.frame();
        let st_range = self.status.range(0, 4)?;
        frame.zero(&st_range)?;
        self.encode_decode_attend(
            &mut frame, q, k_cache, v_cache, sink_k, sink_v, kv_len, sinks, proj, out, st_range,
            cache_rows, p0, scale, head_base, ld,
        )?;
        frame.drain()?;
        Ok(())
    }

    /// Encodes one step into the caller's existing [`Frame`] using caller-owned sticky `status`
    /// (zero extra `drain()` and zero `status` wipe so earlier layers' error bits stay preserved).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_decode_attend(
        &self,
        frame: &mut Frame,
        q: DeviceRange<'_>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        sink_k: Option<DeviceRange<'_>>,
        sink_v: Option<DeviceRange<'_>>,
        kv_len: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        proj: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
        status: DeviceRange<'_>,
        cache_rows: usize,
        p0: i32,
        scale: f32,
        head_base: usize,
        ld: usize,
    ) -> Result<(), EngError> {
        let ex_ml_bytes = self.hkv * self.gqa * self.exact_splits * 4;
        let ex_v_bytes = ex_ml_bytes * self.hd;
        frame.derived_exact_tail(DerivedExactTailCall {
            q,
            k_cache,
            v_cache,
            sink_k,
            sink_v,
            kv_len,
            out_m: self.ex_m.range(0, ex_ml_bytes)?,
            out_l: self.ex_l.range(0, ex_ml_bytes)?,
            out_v: self.ex_v.range(0, ex_v_bytes)?,
            status,
            shape: DerivedExactTailShape {
                head_dim: self.hd,
                gqa_group: self.gqa,
                n_kv_head: self.hkv,
                cache_rows,
                sink_exact: self.cfg.sink_exact,
                sealed_rows: self.sealed_rows(),
                n_splits: self.exact_splits,
                ring_mode: self.cfg.ring_mode,
                p0,
                m_rows: 1,
                scale,
            },
        })?;
        let (drv_m, drv_l, drv_v, drv_splits) = if self.sealed_pages > 0 {
            let page_heads = self.sealed_pages * self.hkv;
            let n_splits = auto_splits_batched(
                self.gpu_units,
                self.sealed_pages,
                self.hkv,
                self.gqa,
                self.cfg.chunk_rows,
                self.cfg.tile_g,
                MAX_SPLITS,
            );
            let ml_bytes = page_heads * self.gqa * n_splits * 4;
            let dv_bytes = ml_bytes * self.hd;
            let kp_bytes = page_heads * self.cfg.chunk_rows * self.k_row_words * 4;
            let vp_bytes = page_heads * self.cfg.chunk_rows * self.v_row_words * 4;
            let inv_bytes = page_heads * self.hd * self.hd;
            let aux_bytes = page_heads * 3 * self.hd * 4;
            let dm = self.drv_m.range(0, ml_bytes)?;
            let dl = self.drv_l.range(0, ml_bytes)?;
            let dv = self.drv_v.range(0, dv_bytes)?;
            frame.derived_k2v1_attn_gqa_heads_with_mode(
                DerivedK2v1GqaCall {
                    q,
                    k_packed: self.k_packed.range(0, kp_bytes)?,
                    k_inv8: self.k_inv8.range(0, inv_bytes)?,
                    k_aux: self.k_aux.range(0, aux_bytes)?,
                    v_packed: self.v_packed.range(0, vp_bytes)?,
                    v_inv8: self.v_inv8.range(0, inv_bytes)?,
                    v_aux: self.v_aux.range(0, aux_bytes)?,
                    out_m: dm,
                    out_l: dl,
                    out_v: dv,
                    status,
                    shape: DerivedK2v1GqaShape {
                        head_dim: self.hd,
                        rows: self.cfg.chunk_rows,
                        k_row_words: self.k_row_words,
                        v_row_words: self.v_row_words,
                        n_splits,
                        gqa_group: self.gqa,
                        scale,
                    },
                },
                self.cfg.tile_g,
                self.sealed_pages,
                self.hkv,
                false,
                self.all_exact_k2v1,
            )?;
            (Some(dm), Some(dl), Some(dv), n_splits)
        } else {
            (None, None, None, 0)
        };
        frame.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m,
            drv_l,
            drv_v,
            ex_m: self.ex_m.range(0, ex_ml_bytes)?,
            ex_l: self.ex_l.range(0, ex_ml_bytes)?,
            ex_v: self.ex_v.range(0, ex_v_bytes)?,
            sinks,
            proj,
            out,
            status,
            shape: DerivedK2v1MergeCombineShape {
                head_dim: self.hd,
                gqa_group: self.gqa,
                n_pages: self.sealed_pages,
                n_splits: drv_splits,
                exact_splits: self.exact_splits,
                head_base,
                ld,
                n_kv_head: self.hkv,
                m_rows: 1,
            },
        })
    }

    pub(crate) fn read_status(&self) -> Result<u32, EngError> {
        Ok(u32::from_le_bytes(
            self.status.read(0, 4)?.try_into().unwrap(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_prefill_attend(
        &self,
        frame: &mut Frame,
        q: DeviceRange<'_>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
        sink_k: Option<DeviceRange<'_>>,
        sink_v: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        proj: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
        cache_rows: usize,
        p0: usize,
        m_rows: usize,
        scale: f32,
        ld: usize,
    ) -> Result<(), EngError> {
        if self.sealed_pages == 0 || m_rows == 0 || m_rows > self.prefill_cap_rows {
            return Err(bad("prefill scratch not ready for derived prefill"));
        }
        let drv_splits = auto_splits_batched(
            self.gpu_units,
            m_rows,
            self.hkv,
            self.gqa,
            self.cfg.chunk_rows,
            self.cfg.tile_g,
            MAX_SPLITS,
        )
        .min(self.prefill_drv_splits);
        let ex_splits = auto_exact_splits(
            self.gpu_units,
            m_rows.saturating_mul(self.hkv),
            MAX_EXACT_SPLITS,
        )
        .min(self.prefill_ex_splits);
        if drv_splits == 0 || ex_splits == 0 {
            return Err(bad("prefill scratch splits not initialized"));
        }
        let d_ml = m_rows * self.hkv * self.gqa * drv_splits * 4;
        let d_v = d_ml * self.hd;
        let e_ml = m_rows * self.hkv * self.gqa * ex_splits * 4;
        let e_v = e_ml * self.hd;
        let dm = self
            .prefill_drv_m
            .as_ref()
            .ok_or_else(|| bad("missing prefill_drv_m"))?
            .range(0, d_ml)?;
        let dl = self
            .prefill_drv_l
            .as_ref()
            .ok_or_else(|| bad("missing prefill_drv_l"))?
            .range(0, d_ml)?;
        let dv = self
            .prefill_drv_v
            .as_ref()
            .ok_or_else(|| bad("missing prefill_drv_v"))?
            .range(0, d_v)?;
        let em = self
            .prefill_ex_m
            .as_ref()
            .ok_or_else(|| bad("missing prefill_ex_m"))?
            .range(0, e_ml)?;
        let el = self
            .prefill_ex_l
            .as_ref()
            .ok_or_else(|| bad("missing prefill_ex_l"))?
            .range(0, e_ml)?;
        let ev = self
            .prefill_ex_v
            .as_ref()
            .ok_or_else(|| bad("missing prefill_ex_v"))?
            .range(0, e_v)?;
        let st = self.status.range(0, 4)?;
        let page_heads = self.sealed_pages * self.hkv;
        let kp_bytes = page_heads * self.cfg.chunk_rows * self.k_row_words * 4;
        let vp_bytes = page_heads * self.cfg.chunk_rows * self.v_row_words * 4;
        let inv_bytes = page_heads * self.hd * self.hd;
        let aux_bytes = page_heads * 3 * self.hd * 4;
        frame.derived_k2v1_prefill_gqa(
            DerivedK2v1GqaCall {
                q,
                k_packed: self.k_packed.range(0, kp_bytes)?,
                k_inv8: self.k_inv8.range(0, inv_bytes)?,
                k_aux: self.k_aux.range(0, aux_bytes)?,
                v_packed: self.v_packed.range(0, vp_bytes)?,
                v_inv8: self.v_inv8.range(0, inv_bytes)?,
                v_aux: self.v_aux.range(0, aux_bytes)?,
                out_m: dm,
                out_l: dl,
                out_v: dv,
                status: st,
                shape: DerivedK2v1GqaShape {
                    head_dim: self.hd,
                    rows: self.cfg.chunk_rows,
                    k_row_words: self.k_row_words,
                    v_row_words: self.v_row_words,
                    n_splits: drv_splits,
                    gqa_group: self.gqa,
                    scale,
                },
            },
            self.cfg.tile_g,
            self.sealed_pages,
            self.hkv,
            m_rows,
            self.all_exact_k2v1,
        )?;
        let p0_i32 = i32::try_from(p0).map_err(|_| bad("prefill p0 exceeds i32::MAX"))?;
        frame.derived_exact_tail(DerivedExactTailCall {
            q,
            k_cache,
            v_cache,
            sink_k,
            sink_v,
            kv_len: None,
            out_m: em,
            out_l: el,
            out_v: ev,
            status: st,
            shape: DerivedExactTailShape {
                head_dim: self.hd,
                gqa_group: self.gqa,
                n_kv_head: self.hkv,
                cache_rows,
                sink_exact: self.cfg.sink_exact,
                sealed_rows: self.sealed_rows(),
                n_splits: ex_splits,
                ring_mode: self.cfg.ring_mode,
                p0: p0_i32,
                m_rows,
                scale,
            },
        })?;
        frame.derived_k2v1_merge_combine(DerivedK2v1MergeCombineCall {
            drv_m: Some(dm),
            drv_l: Some(dl),
            drv_v: Some(dv),
            ex_m: em,
            ex_l: el,
            ex_v: ev,
            sinks,
            proj,
            out,
            status: st,
            shape: DerivedK2v1MergeCombineShape {
                head_dim: self.hd,
                gqa_group: self.gqa,
                n_pages: 1,
                n_splits: drv_splits,
                exact_splits: ex_splits,
                head_base: 0,
                ld,
                n_kv_head: self.hkv,
                m_rows,
            },
        })
    }
}

/// Maximum query rows sampled per `<= 256`-row prefill chunk when accumulating causal `Q^T Q`.
/// At `max_chunk = 128`, an `8,256`-token prefill (`65` chunks) samples `520` rows (`16x` fewer
/// multiply-adds than folding every row) while keeping `Q^T Q` well-conditioned.
const Q_SAMPLES_PER_SMALL_CHUNK: usize = 8;

/// Single-tenant (`MetalStepDerived`) causal `f64` upper-triangle `Q^T Q` accumulator backed by a
/// bounded `Frame::copy` capture buffer charged through the shared `Quota`.
struct QGramSlot {
    hkv: usize,
    gqa: usize,
    hd: usize,
    cap_rows: usize,
    row_bytes: usize,
    pending_rows: usize,
    rows_seen: usize,
    cap_buf: DeviceBuffer,
    _charge: Charge,
    tri: Vec<Vec<f64>>,
    part: Vec<f32>,
    vals: Vec<f32>,
}

impl QGramSlot {
    fn new(
        ctx: &MetalContext,
        quota: &Arc<Quota>,
        hkv: usize,
        gqa: usize,
        hd: usize,
        max_chunk: usize,
    ) -> Result<Self, EngError> {
        let cap_rows = max_chunk.clamp(1, MAX_Q_SAMPLES_PER_CHUNK);
        let row_bytes = hkv
            .checked_mul(gqa)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("q capture row bytes overflow"))?;
        let bytes = cap_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| bad("q capture buffer bytes overflow"))?;
        let charge = Charge::new(quota, bytes)?;
        let cap_buf = ctx.allocate(bytes)?;
        Ok(Self {
            hkv,
            gqa,
            hd,
            cap_rows,
            row_bytes,
            pending_rows: 0,
            rows_seen: 0,
            cap_buf,
            _charge: charge,
            tri: Vec::new(),
            part: Vec::new(),
            vals: Vec::new(),
        })
    }

    fn reset(&mut self) {
        self.pending_rows = 0;
        self.rows_seen = 0;
        self.tri.clear();
        self.part.clear();
        self.vals.clear();
    }

    fn fold_pending(&mut self) -> Result<(), EngError> {
        let n = self.pending_rows;
        if n == 0 {
            return Ok(());
        }
        self.pending_rows = 0;
        let bytes = n
            .checked_mul(self.row_bytes)
            .ok_or_else(|| bad("q capture read overflow"))?;
        let raw = self.cap_buf.read(0, bytes)?;
        let samples = n.min(Q_SAMPLES_PER_SMALL_CHUNK);
        let tri_len = self.hd * (self.hd + 1) / 2;
        if self.tri.is_empty() {
            self.tri = (0..self.hkv).map(|_| vec![0.0f64; tri_len]).collect();
        }
        if self.part.len() != tri_len {
            self.part.resize(tri_len, 0.0);
        }
        let hq = self.hkv * self.gqa;
        let row_f32 = hq * self.hd;
        self.vals.clear();
        self.vals.reserve(n * row_f32);
        for c in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*c);
            if !v.is_finite() {
                return Err(bad("non-finite query encountered during Q^T Q capture"));
            }
            self.vals.push(v);
        }
        let hd = self.hd;
        for kvh in 0..self.hkv {
            self.part.fill(0.0);
            for s in 0..samples {
                let r = if samples == 1 {
                    n - 1
                } else {
                    s.checked_mul(n - 1)
                        .ok_or_else(|| bad("q sample index overflow"))?
                        / (samples - 1)
                };
                let row = &self.vals[r * row_f32..(r + 1) * row_f32];
                for g in 0..self.gqa {
                    let q = &row[(kvh * self.gqa + g) * hd..(kvh * self.gqa + g + 1) * hd];
                    let mut idx = 0usize;
                    for i in 0..hd {
                        let qi = q[i];
                        let dst = &mut self.part[idx..idx + (hd - i)];
                        let src = &q[i..hd];
                        for (acc, &qj) in dst.iter_mut().zip(src) {
                            *acc += qi * qj;
                        }
                        idx += hd - i;
                    }
                }
            }
            if self.part.iter().any(|v| !v.is_finite()) {
                return Err(bad("overflow in f32 Q^T Q partial accumulator"));
            }
            for (dst, &src) in self.tri[kvh].iter_mut().zip(&self.part) {
                *dst += f64::from(src);
            }
        }
        self.rows_seen = self.rows_seen.saturating_add(samples * self.gqa);
        Ok(())
    }

    fn regularized_metrics(&self) -> Result<Option<Vec<Vec<f64>>>, EngError> {
        if self.rows_seen == 0 || self.tri.is_empty() {
            return Ok(None);
        }
        let hd = self.hd;
        let mut metrics = Vec::with_capacity(self.hkv);
        let mut full = vec![0.0f64; hd * hd];
        for kvh in 0..self.hkv {
            let tri = &self.tri[kvh];
            let mut idx = 0usize;
            for i in 0..hd {
                for j in i..hd {
                    let v = tri[idx];
                    full[i * hd + j] = v;
                    full[j * hd + i] = v;
                    idx += 1;
                }
            }
            metrics.push(regularized_qcov(&full, hd)?);
        }
        Ok(Some(metrics))
    }
}

struct SinkSlot {
    hkv: usize,
    hd: usize,
    rows_captured: usize,
    sink_k: DeviceBuffer,
    sink_v: DeviceBuffer,
    _charge: Charge,
}

/// Multi-tenant, multi-slot registry over [`MetalDerivedSlot`] keyed by
/// `(optional_tenant_scope_digest, slot)`.
pub(crate) struct MetalDerivedRuntime {
    quota: Arc<Quota>,
    cfg: DerivedRuntimeConfig,
    gpu_units: usize,
    slots: BTreeMap<([u8; 32], usize), MetalDerivedSlot>,
    q_slots: BTreeMap<usize, QGramSlot>,
    sink_slots: BTreeMap<usize, SinkSlot>,
}

impl MetalDerivedRuntime {
    pub(crate) fn new(quota: Arc<Quota>, cfg: DerivedRuntimeConfig, gpu_units: usize) -> Self {
        Self {
            quota,
            cfg,
            gpu_units: gpu_units.max(1),
            slots: BTreeMap::new(),
            q_slots: BTreeMap::new(),
            sink_slots: BTreeMap::new(),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "lazy slot lookup forwards tenant, slot index, and geometry"
    )]
    pub(crate) fn get_or_create_slot(
        &mut self,
        ctx: &MetalContext,
        tenant_scope: Option<&str>,
        slot: usize,
        hkv: usize,
        gqa: usize,
        hd: usize,
        initial_page_cap: usize,
    ) -> Result<&mut MetalDerivedSlot, EngError> {
        let key = (optional_tenant_scope_digest(tenant_scope), slot);
        if !self.slots.contains_key(&key) {
            let s = MetalDerivedSlot::new(
                ctx,
                Arc::clone(&self.quota),
                self.cfg,
                self.gpu_units,
                hkv,
                gqa,
                hd,
                initial_page_cap,
            )?;
            self.slots.insert(key, s);
        }
        let slot_ref = self.slots.get_mut(&key).unwrap();
        if (slot_ref.hkv, slot_ref.gqa, slot_ref.hd) != (hkv, gqa, hd) {
            return Err(bad("existing slot geometry does not match request"));
        }
        Ok(slot_ref)
    }

    pub(crate) fn clear_tenant(&mut self, tenant_scope: Option<&str>) {
        let digest = optional_tenant_scope_digest(tenant_scope);
        self.slots.retain(|(t, _), _| *t != digest);
    }

    pub(crate) fn active_slots(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn quota_used(&self) -> usize {
        self.quota.used()
    }
}

thread_local! {
    static ACTIVE_METAL_DERIVED: RefCell<Option<Rc<RefCell<MetalDerivedRuntime>>>> =
        const { RefCell::new(None) };
}

/// Restores the prior [`ACTIVE_METAL_DERIVED`] binding when dropped.
pub(crate) struct MetalDerivedScope {
    prev: Option<Rc<RefCell<MetalDerivedRuntime>>>,
}

impl Drop for MetalDerivedScope {
    fn drop(&mut self) {
        ACTIVE_METAL_DERIVED.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

#[derive(Clone, Copy, Debug)]
struct EligibleMetalSlot {
    slot: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
}

/// Per-`MetalStepRunner` owner for opt-in `FIFI_KVQ_DERIVED_STATE=1` execution across every
/// linear full-attention slot of `Qwen3.6`, `Flint`, `Muse Glimmer 1.5`, and `Mellum 2.1`.
pub(crate) struct MetalStepDerived {
    rt: Option<Rc<RefCell<MetalDerivedRuntime>>>,
    slots: Vec<EligibleMetalSlot>,
    phys_rows: usize,
    max_chunk: usize,
    ring_mode: bool,
}

impl MetalStepDerived {
    pub(crate) fn disabled() -> Self {
        Self {
            rt: None,
            slots: Vec::new(),
            phys_rows: 0,
            max_chunk: 0,
            ring_mode: false,
        }
    }

    /// Returns whether the shared Metal derived runtime is active.
    pub(crate) fn is_enabled(&self) -> bool {
        self.rt.is_some()
    }

    /// Opens the shared Metal derived runtime when `FIFI_KVQ_DERIVED_STATE=1` and at least one
    /// non-sliding linear attention slot satisfies `eligible_geometry`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        ctx: &MetalContext,
        layers: &[crate::family::step::recipe::Layer],
        attn_slot_window: &[Option<usize>],
        attn_slot_dims: &[crate::family::step::attend::Dims],
        default_dims: Option<crate::family::step::attend::Dims>,
        phys_rows: usize,
        max_chunk: usize,
        ring_mode: bool,
    ) -> Result<Self, EngError> {
        if !crate::family::step::derived_state::enabled() {
            return Ok(Self::disabled());
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut slots = Vec::new();
        for layer in layers {
            if let crate::family::step::recipe::Mixer::Attend { slot, .. } = layer.mixer {
                if !seen.insert(slot) {
                    continue;
                }
                if attn_slot_window.get(slot).copied().flatten().is_some() {
                    continue;
                }
                let Some(dims) = attn_slot_dims.get(slot).copied().or(default_dims) else {
                    continue;
                };
                if eligible_geometry(dims.heads, dims.kv_heads, dims.head_dim) {
                    slots.push(EligibleMetalSlot {
                        slot,
                        hkv: dims.kv_heads,
                        gqa: dims.heads / dims.kv_heads,
                        hd: dims.head_dim,
                    });
                }
            }
        }
        if slots.is_empty() {
            return Ok(Self::disabled());
        }
        let max_ws = ctx.recommended_max_working_set_size().unwrap_or(2 << 30);
        let quota_bytes = (max_ws / 2).min(2 << 30);
        if quota_bytes == 0 {
            return Ok(Self::disabled());
        }
        let quota = Arc::new(Quota::new(0, quota_bytes));
        let cfg = DerivedRuntimeConfig::default_k4v4_qcov(quota_bytes).with_ring_mode(ring_mode);
        let mut rt = MetalDerivedRuntime::new(quota, cfg, 32);
        if max_chunk > 0 {
            for info in &slots {
                match QGramSlot::new(ctx, &rt.quota, info.hkv, info.gqa, info.hd, max_chunk) {
                    Ok(qs) => {
                        rt.q_slots.insert(info.slot, qs);
                    }
                    Err(err) => {
                        eprintln!(
                            "inference: metal derived Q^T Q capture skipped for slot {}: {err:?}",
                            info.slot
                        );
                    }
                }
            }
        }
        if ring_mode && cfg.sink_exact > 0 {
            for info in &slots {
                let bytes = cfg
                    .sink_exact
                    .checked_mul(info.hkv)
                    .and_then(|v| v.checked_mul(info.hd))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| bad("sink buffer bytes overflow"))?;
                let charge = Charge::new(&rt.quota, bytes.saturating_mul(2))?;
                rt.sink_slots.insert(
                    info.slot,
                    SinkSlot {
                        hkv: info.hkv,
                        hd: info.hd,
                        rows_captured: 0,
                        sink_k: ctx.allocate(bytes)?,
                        sink_v: ctx.allocate(bytes)?,
                        _charge: charge,
                    },
                );
            }
        }
        Ok(Self {
            rt: Some(Rc::new(RefCell::new(rt))),
            slots,
            phys_rows,
            max_chunk,
            ring_mode,
        })
    }

    pub(crate) fn scope(&self) -> Option<MetalDerivedScope> {
        let rt = self.rt.as_ref().map(Rc::clone)?;
        let prev = ACTIVE_METAL_DERIVED.with(|cell| cell.borrow_mut().replace(rt));
        Some(MetalDerivedScope { prev })
    }

    pub(crate) fn reset(&mut self) {
        if let Some(rt) = &self.rt {
            let mut rt_m = rt.borrow_mut();
            rt_m.clear_tenant(None);
            for qs in rt_m.q_slots.values_mut() {
                qs.reset();
            }
            for ss in rt_m.sink_slots.values_mut() {
                ss.rows_captured = 0;
            }
        }
    }

    /// Drops sealed derived pages whose end row exceeds `committed_rows` (preserving valid prefix
    /// pages across rewind or prefix overwrite). `q_slots` is keyed per slot for single-tenant
    /// `MetalStepDerived`; non-zero branch rewinds keep accumulated `tri` (still SPD) while
    /// clearing `pending_rows`, and `committed_rows == 0` wipes `tri` completely.
    pub(crate) fn truncate_to_committed(&mut self, committed_rows: usize) {
        let Some(rt_rc) = &self.rt else {
            return;
        };
        let mut rt = rt_rc.borrow_mut();
        for qs in rt.q_slots.values_mut() {
            qs.pending_rows = 0;
            if committed_rows == 0 {
                qs.reset();
            }
        }
        for ss in rt.sink_slots.values_mut() {
            if committed_rows < ss.rows_captured {
                ss.rows_captured = committed_rows;
            }
        }
        let (sink_exact, chunk_rows) = (rt.cfg.sink_exact, rt.cfg.chunk_rows);
        if chunk_rows == 0 || committed_rows < sink_exact.saturating_add(chunk_rows) {
            rt.clear_tenant(None);
            return;
        }
        let keep_pages = (committed_rows - sink_exact) / chunk_rows;
        for slot in rt.slots.values_mut() {
            slot.truncate_to_sealed_pages(keep_pages);
        }
    }

    /// Captures exact `sink_k`/`sink_v` prefix rows `[0..sink_exact)` into per-slot buffers
    /// before ring wrap can overwrite physical rows `0..sink_exact`.
    pub(crate) fn capture_sinks_if_needed(
        &self,
        state: &crate::family::step::state::State<DeviceBuffer>,
        p0: usize,
        n_rows: usize,
    ) -> Result<(), EngError> {
        if !self.ring_mode || n_rows == 0 {
            return Ok(());
        }
        let Some(rt_rc) = &self.rt else {
            return Ok(());
        };
        let mut rt = rt_rc.borrow_mut();
        let sink_exact = rt.cfg.sink_exact;
        if sink_exact == 0 || p0 >= sink_exact {
            return Ok(());
        }
        let end = p0.saturating_add(n_rows).min(sink_exact);
        for info in &self.slots {
            let Some(ss) = rt.sink_slots.get_mut(&info.slot) else {
                continue;
            };
            if p0 > ss.rows_captured {
                return Err(bad(&format!(
                    "non-contiguous sink capture for slot {}: p0={p0} > rows_captured={}",
                    info.slot, ss.rows_captured
                )));
            }
            if end <= ss.rows_captured {
                continue;
            }
            let copy_start = ss.rows_captured;
            let row_bytes = ss.hkv * ss.hd * 2;
            let off = copy_start * row_bytes;
            let len = (end - copy_start) * row_bytes;
            let k_buf = state.key_buffer(info.slot)?;
            let Some(v_buf) = state.value_buffer(info.slot)? else {
                continue;
            };
            let kb = k_buf.read(off, len)?;
            let vb = v_buf.read(off, len)?;
            ss.sink_k.write(off, &kb)?;
            ss.sink_v.write(off, &vb)?;
            ss.rows_captured = end;
        }
        Ok(())
    }

    /// Checks sticky `status` words on every active derived slot after a command buffer drains.
    pub(crate) fn check_status(&self) -> Result<(), EngError> {
        let Some(rt_rc) = &self.rt else {
            return Ok(());
        };
        let rt = rt_rc.borrow();
        for (&(_, slot_id), slot) in &rt.slots {
            let st = slot.read_status()?;
            if st != 0 {
                return Err(bad(&format!(
                    "derived attention slot {slot_id} reported status={st}"
                )));
            }
        }
        Ok(())
    }

    /// Folds every chunk-prefill query capture blitted during the preceding `Frame` into its
    /// slot's causal `f64` upper-triangle `Q^T Q` accumulator.
    pub(crate) fn fold_captured_q_grams(&self) -> Result<(), EngError> {
        let Some(rt_rc) = &self.rt else {
            return Ok(());
        };
        let mut rt = rt_rc.borrow_mut();
        for qs in rt.q_slots.values_mut() {
            qs.fold_pending()?;
        }
        Ok(())
    }

    /// Seals every complete `chunk_rows` page across eligible linear slots once `committed_rows`
    /// positions have drained into `state`. Early-returns before allocating any slot backing when
    /// `committed_rows < sink_exact + chunk_rows`.
    pub(crate) fn seal_available(
        &self,
        ctx: &MetalContext,
        state: &crate::family::step::state::State<DeviceBuffer>,
        committed_rows: usize,
    ) -> Result<(), EngError> {
        let Some(rt_rc) = &self.rt else {
            return Ok(());
        };
        let mut rt = rt_rc.borrow_mut();
        let (sink_exact, chunk_rows) = (rt.cfg.sink_exact, rt.cfg.chunk_rows);
        if committed_rows < sink_exact.saturating_add(chunk_rows) {
            return Ok(());
        }
        for info in &self.slots {
            let k_buf = state.key_buffer(info.slot)?;
            let Some(v_buf) = state.value_buffer(info.slot)? else {
                continue;
            };
            let metrics = rt
                .q_slots
                .get(&info.slot)
                .map(QGramSlot::regularized_metrics)
                .transpose()?
                .flatten();
            let slot =
                rt.get_or_create_slot(ctx, None, info.slot, info.hkv, info.gqa, info.hd, 1)?;
            while sink_exact.saturating_add(
                slot.sealed_pages()
                    .saturating_add(1)
                    .saturating_mul(chunk_rows),
            ) <= committed_rows
            {
                slot.seal_next_page(
                    ctx,
                    k_buf.range(0, k_buf.bytes())?,
                    v_buf.range(0, v_buf.bytes())?,
                    self.phys_rows,
                    metrics.as_deref(),
                )?;
            }
            if self.ring_mode && self.max_chunk > 0 && slot.sealed_pages() > 0 {
                slot.ensure_prefill_scratch(ctx, self.max_chunk)?;
            }
        }
        Ok(())
    }
}

/// Blits up to `cap_rows` post-RoPE query rows from `query` into the active slot's capture buffer
/// inside the caller's existing prefill `Frame` (zero extra `drain()`, zero decode cost).
pub(crate) fn encode_capture_q_if_active(
    frame: &mut Frame,
    slot: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
    n_rows: usize,
    query: &DeviceRange<'_>,
) -> Result<(), EngError> {
    if n_rows == 0 {
        return Ok(());
    }
    let maybe_rt = ACTIVE_METAL_DERIVED.with(|cell| cell.borrow().as_ref().map(Rc::clone));
    let Some(rt_rc) = maybe_rt else {
        return Ok(());
    };
    let mut rt = rt_rc.borrow_mut();
    let Some(qs) = rt.q_slots.get_mut(&slot) else {
        return Ok(());
    };
    if (qs.hkv, qs.gqa, qs.hd) != (hkv, gqa, hd) {
        return Ok(());
    }
    let row_bytes = qs.row_bytes;
    let total_bytes = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| bad("q capture source size overflow"))?;
    if query.bytes() < total_bytes {
        return Err(bad("query range shorter than n_rows * hq * hd * 4"));
    }
    if n_rows <= qs.cap_rows {
        let src = query.slice(0, total_bytes)?;
        let dst = qs.cap_buf.range(0, total_bytes)?;
        frame.copy(&src, &dst)?;
        qs.pending_rows = n_rows;
    } else {
        let cap = qs.cap_rows;
        for s in 0..cap {
            let r = if cap == 1 {
                n_rows - 1
            } else {
                s.checked_mul(n_rows - 1)
                    .ok_or_else(|| bad("q capture row index overflow"))?
                    / (cap - 1)
            };
            let src = query.slice(r * row_bytes, row_bytes)?;
            let dst = qs.cap_buf.range(s * row_bytes, row_bytes)?;
            frame.copy(&src, &dst)?;
        }
        qs.pending_rows = cap;
    }
    Ok(())
}

/// Encodes derived `exact_tail + gqa_heads + merge_combine` into `frame` when an active
/// [`MetalDerivedScope`] holds at least one sealed page for `slot`; otherwise returns `Ok(false)`
/// so callers fall through to the exact native Metal attention path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_active_decode_if_ready(
    frame: &mut Frame,
    slot: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
    cache_rows: usize,
    scale: f32,
    ld: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    kv_len: DeviceRange<'_>,
    sinks: Option<DeviceRange<'_>>,
    proj: Option<DeviceRange<'_>>,
    out: DeviceRange<'_>,
    status: DeviceRange<'_>,
) -> Result<bool, EngError> {
    let maybe_rt = ACTIVE_METAL_DERIVED.with(|cell| cell.borrow().as_ref().map(Rc::clone));
    let Some(rt_rc) = maybe_rt else {
        return Ok(false);
    };
    let rt = rt_rc.borrow();
    let key = (optional_tenant_scope_digest(None), slot);
    let Some(slot_ref) = rt.slots.get(&key) else {
        return Ok(false);
    };
    if slot_ref.sealed_pages() == 0 || (slot_ref.hkv, slot_ref.gqa, slot_ref.hd) != (hkv, gqa, hd) {
        return Ok(false);
    }
    let (sink_k, sink_v) = if slot_ref.cfg.ring_mode && slot_ref.cfg.sink_exact > 0 {
        let ss = rt
            .sink_slots
            .get(&slot)
            .ok_or_else(|| bad("missing ring sink slot"))?;
        if ss.rows_captured < slot_ref.cfg.sink_exact {
            return Err(bad("ring sink prefix incomplete before derived decode"));
        }
        (
            Some(ss.sink_k.range(0, ss.sink_k.bytes())?),
            Some(ss.sink_v.range(0, ss.sink_v.bytes())?),
        )
    } else {
        (None, None)
    };
    slot_ref.encode_decode_attend(
        frame,
        q,
        k_cache,
        v_cache,
        sink_k,
        sink_v,
        Some(kv_len),
        sinks,
        proj,
        out,
        status,
        cache_rows,
        -1,
        scale,
        0,
        ld,
    )?;
    Ok(true)
}

/// Encodes derived `prefill_gqa + exact_tail + merge_combine` for `At::Chunk` when an active
/// [`MetalDerivedScope`] holds at least one sealed page for `slot`; otherwise returns `Ok(false)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_active_prefill_if_ready(
    frame: &mut Frame,
    slot: usize,
    hkv: usize,
    gqa: usize,
    hd: usize,
    cache_rows: usize,
    p0: usize,
    m_rows: usize,
    scale: f32,
    ld: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    sinks: Option<DeviceRange<'_>>,
    proj: Option<DeviceRange<'_>>,
    out: DeviceRange<'_>,
) -> Result<bool, EngError> {
    let maybe_rt = ACTIVE_METAL_DERIVED.with(|cell| cell.borrow().as_ref().map(Rc::clone));
    let Some(rt_rc) = maybe_rt else {
        return Ok(false);
    };
    let rt = rt_rc.borrow();
    let key = (optional_tenant_scope_digest(None), slot);
    let Some(slot_ref) = rt.slots.get(&key) else {
        return Ok(false);
    };
    if !slot_ref.cfg.ring_mode
        || slot_ref.sealed_pages() == 0
        || (slot_ref.hkv, slot_ref.gqa, slot_ref.hd) != (hkv, gqa, hd)
    {
        return Ok(false);
    }
    let (sink_k, sink_v) = if slot_ref.cfg.ring_mode && slot_ref.cfg.sink_exact > 0 {
        let ss = rt
            .sink_slots
            .get(&slot)
            .ok_or_else(|| bad("missing ring sink slot"))?;
        if ss.rows_captured < slot_ref.cfg.sink_exact {
            return Err(bad("ring sink prefix incomplete before derived prefill"));
        }
        (
            Some(ss.sink_k.range(0, ss.sink_k.bytes())?),
            Some(ss.sink_v.range(0, ss.sink_v.bytes())?),
        )
    } else {
        (None, None)
    };
    slot_ref.encode_prefill_attend(
        frame, q, k_cache, v_cache, sink_k, sink_v, sinks, proj, out, cache_rows, p0, m_rows,
        scale, ld,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::derived_attention::runtime_policy::ring_rows_for_prefill;

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn synth_f32(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32) / (u32::MAX as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    fn f32_to_f16_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
        }
        out
    }

    #[test]
    fn metal_derived_runtime_seals_decodes_isolates_tenants_and_releases_quota() {
        let ctx = MetalContext::new().expect("metal context");
        let quota = Arc::new(Quota::new(0, 64 << 20));
        let cfg = DerivedRuntimeConfig {
            chunk_rows: 16,
            key_bits: 4,
            value_bits: 4,
            sink_exact: 4,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let mut rt = MetalDerivedRuntime::new(Arc::clone(&quota), cfg, 32);
        assert_eq!(ring_rows_for_prefill(1), 8212);

        for &hd in &[128usize, 256usize] {
            let (hkv, gqa, total_rows) = (2usize, 4usize, 40usize);
            let scale = (hd as f32).sqrt().recip();
            let k_data = synth_f32(total_rows * hkv * hd, 0x101 + hd as u32);
            let v_data = synth_f32(total_rows * hkv * hd, 0x202 + hd as u32);
            let q_data = synth_f32(hkv * gqa * hd, 0x303 + hd as u32);
            let k_buf = ctx.upload(&f32_to_f16_bytes(&k_data)).expect("k");
            let v_buf = ctx.upload(&f32_to_f16_bytes(&v_data)).expect("v");
            let q_buf = ctx.upload(&f32_to_le_bytes(&q_data)).expect("q");
            let kv_len_buf = ctx
                .upload(&(total_rows as i32).to_le_bytes())
                .expect("kv_len");
            let out_buf = ctx.allocate(hkv * gqa * hd * 4).expect("out");

            // Tenant A: 0-page exact path first, then seal 2 pages (forces page_cap 1 -> 2 growth).
            let slot_a = rt
                .get_or_create_slot(&ctx, Some("tenant-a"), 0, hkv, gqa, hd, 1)
                .expect("slot_a");
            slot_a
                .decode_attend(
                    &ctx,
                    q_buf.range(0, q_buf.bytes()).unwrap(),
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    None,
                    None,
                    Some(kv_len_buf.range(0, 4).unwrap()),
                    None,
                    None,
                    out_buf.range(0, out_buf.bytes()).unwrap(),
                    total_rows,
                    -1,
                    scale,
                    0,
                    hkv * gqa * hd,
                )
                .expect("0-page decode");
            assert_eq!(slot_a.read_status().unwrap(), 0);
            let exact_out = bytes_to_f32(&out_buf.read(0, out_buf.bytes()).unwrap());
            assert!(exact_out.iter().all(|v| v.is_finite()));

            slot_a
                .seal_next_page(
                    &ctx,
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    total_rows,
                    None,
                )
                .expect("seal page 0");
            slot_a
                .seal_next_page(
                    &ctx,
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    total_rows,
                    None,
                )
                .expect("seal page 1 (grows cap)");
            assert_eq!(slot_a.sealed_pages(), 2);
            assert_eq!(slot_a.sealed_rows(), 32);
            assert!(slot_a.charged_bytes() > 0);
            assert!(!slot_a.is_exact_k2v1());
            let qcov = regularized_qcov(&identity_metric(hd), hd).expect("qcov");
            assert_eq!(qcov.len(), hd * hd);
            assert!(qcov[0] > 1.0);

            slot_a
                .decode_attend(
                    &ctx,
                    q_buf.range(0, q_buf.bytes()).unwrap(),
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    None,
                    None,
                    Some(kv_len_buf.range(0, 4).unwrap()),
                    None,
                    None,
                    out_buf.range(0, out_buf.bytes()).unwrap(),
                    total_rows,
                    -1,
                    scale,
                    0,
                    hkv * gqa * hd,
                )
                .expect("2-page decode");
            assert_eq!(slot_a.read_status().unwrap(), 0);
            let drv_out = bytes_to_f32(&out_buf.read(0, out_buf.bytes()).unwrap());
            assert!(drv_out.iter().all(|v| v.is_finite()));
            // Check K4V4 derived output stays closely correlated with exact FP16 attention.
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in exact_out.iter().zip(&drv_out) {
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.99, "hd={hd}: K4V4 cosine {cos:.6} below 0.99");

            // Tenant B stays isolated with 0 sealed pages while Tenant A holds 2.
            let slot_b = rt
                .get_or_create_slot(&ctx, Some("tenant-b"), 0, hkv, gqa, hd, 1)
                .expect("slot_b");
            assert_eq!(slot_b.sealed_pages(), 0);
            assert_eq!(rt.active_slots(), 2);
            let used_both = rt.quota_used();
            assert!(used_both > 0);
            rt.get_or_create_slot(&ctx, Some("tenant-a"), 0, hkv, gqa, hd, 1)
                .expect("slot_a truncate")
                .truncate_to_sealed_pages(1);
            assert_eq!(
                rt.get_or_create_slot(&ctx, Some("tenant-a"), 0, hkv, gqa, hd, 1)
                    .expect("slot_a check")
                    .sealed_pages(),
                1
            );
            rt.clear_tenant(Some("tenant-a"));
            assert_eq!(rt.active_slots(), 1);
            assert!(rt.quota_used() < used_both);
            rt.clear_tenant(Some("tenant-b"));
            assert_eq!(rt.quota_used(), 0);
        }
    }

    #[test]
    fn metal_derived_runtime_refuses_bad_geometry_and_quota() {
        let ctx = MetalContext::new().expect("metal context");
        let tiny_quota = Arc::new(Quota::new(0, 1024));
        let cfg = DerivedRuntimeConfig {
            chunk_rows: 16,
            key_bits: 4,
            value_bits: 4,
            sink_exact: 4,
            tile_g: 4,
            quota_bytes: 1024,
            ring_mode: false,
        };
        assert!(
            MetalDerivedSlot::new(&ctx, Arc::clone(&tiny_quota), cfg, 32, 2, 4, 128, 1).is_err()
        );
        assert_eq!(tiny_quota.used(), 0);
        let ok_quota = Arc::new(Quota::new(0, 64 << 20));
        assert!(
            MetalDerivedSlot::new(&ctx, Arc::clone(&ok_quota), cfg, 32, 1, 17, 128, 1).is_err()
        );

        // Short subrange inside a larger slab buffer must fail before reading past the slice.
        let mut rt = MetalDerivedRuntime::new(Arc::clone(&ok_quota), cfg, 32);
        let slab = ctx.allocate(64 * 2 * 128 * 2).expect("slab");
        let short_k = slab.range(0, 8 * 2 * 128 * 2).expect("short_k");
        let ok_v = slab.range(0, slab.bytes()).expect("ok_v");
        let slot = rt
            .get_or_create_slot(&ctx, Some("tenant-s"), 0, 2, 4, 128, 1)
            .expect("slot");
        assert!(slot.seal_next_page(&ctx, short_k, ok_v, 64, None).is_err());
        assert_eq!(slot.sealed_pages(), 0);

        // Requesting an existing slot with mismatched (hkv, gqa, hd) must fail closed.
        assert!(
            rt.get_or_create_slot(&ctx, Some("tenant-s"), 0, 4, 2, 128, 1)
                .is_err()
        );
    }

    #[test]
    fn metal_step_derived_scope_handles_unsealed_gated_sinks_sticky_status_and_reset() {
        let ctx = MetalContext::new().expect("metal context");
        let (hkv, gqa, hd, chunk_rows, sink_exact, total_rows) =
            (2usize, 4usize, 128usize, 16usize, 4usize, 28usize);
        let hq = hkv * gqa;
        let ld = hq * 2 * hd;
        let scale = (hd as f32).sqrt().recip();
        let cfg = DerivedRuntimeConfig {
            chunk_rows,
            key_bits: 4,
            value_bits: 4,
            sink_exact,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let quota = Arc::new(Quota::new(0, 64 << 20));
        let rt = MetalDerivedRuntime::new(Arc::clone(&quota), cfg, 32);
        let mut step = MetalStepDerived {
            rt: Some(Rc::new(RefCell::new(rt))),
            slots: vec![EligibleMetalSlot {
                slot: 0,
                hkv,
                gqa,
                hd,
            }],
            phys_rows: total_rows,
            max_chunk: 0,
            ring_mode: false,
        };

        let k_data = synth_f32(total_rows * hkv * hd, 0x501);
        let v_data = synth_f32(total_rows * hkv * hd, 0x602);
        let q_data = synth_f32(hq * hd, 0x703);
        let sinks = synth_f32(hq, 0x804);
        let proj = synth_f32(ld, 0x905);
        let k_buf = ctx.upload(&f32_to_f16_bytes(&k_data)).expect("k");
        let v_buf = ctx.upload(&f32_to_f16_bytes(&v_data)).expect("v");
        let q_buf = ctx.upload(&f32_to_le_bytes(&q_data)).expect("q");
        let sinks_buf = ctx.upload(&f32_to_le_bytes(&sinks)).expect("sinks");
        let proj_buf = ctx.upload(&f32_to_le_bytes(&proj)).expect("proj");
        let kv_len_buf = ctx.upload(&(total_rows as i32).to_le_bytes()).expect("kvl");
        let out_buf = ctx.allocate(hq * hd * 4).expect("out");
        let sticky_status = ctx.upload(&2u32.to_le_bytes()).expect("status");

        // No scope active -> Ok(false).
        {
            let mut frame = ctx.frame();
            assert!(
                !encode_active_decode_if_ready(
                    &mut frame,
                    0,
                    hkv,
                    gqa,
                    hd,
                    total_rows,
                    scale,
                    ld,
                    q_buf.range(0, q_buf.bytes()).unwrap(),
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    kv_len_buf.range(0, 4).unwrap(),
                    Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                    Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                    out_buf.range(0, out_buf.bytes()).unwrap(),
                    sticky_status.range(0, 4).unwrap(),
                )
                .expect("inactive")
            );
        }

        // Scope active with 0 sealed pages -> Ok(false).
        {
            let _scope = step.scope();
            let mut frame = ctx.frame();
            assert!(
                !encode_active_decode_if_ready(
                    &mut frame,
                    0,
                    hkv,
                    gqa,
                    hd,
                    total_rows,
                    scale,
                    ld,
                    q_buf.range(0, q_buf.bytes()).unwrap(),
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    kv_len_buf.range(0, 4).unwrap(),
                    Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                    Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                    out_buf.range(0, out_buf.bytes()).unwrap(),
                    sticky_status.range(0, 4).unwrap(),
                )
                .expect("unsealed")
            );
        }

        // Seal 1 page directly into the scoped runtime.
        {
            let rt_rc = step.rt.as_ref().unwrap();
            let mut rt_m = rt_rc.borrow_mut();
            let slot = rt_m
                .get_or_create_slot(&ctx, None, 0, hkv, gqa, hd, 1)
                .expect("slot");
            slot.seal_next_page(
                &ctx,
                k_buf.range(0, k_buf.bytes()).unwrap(),
                v_buf.range(0, v_buf.bytes()).unwrap(),
                total_rows,
                None,
            )
            .expect("seal 1 page");
        }
        assert!(quota.used() > 0);

        // Scope active with 1 sealed page, sinks + gated proj, and pre-set status bit 2 must
        // preserve bit 2 (never zero caller's sticky status) and produce finite gated output.
        {
            let _scope = step.scope();
            let mut frame = ctx.frame();
            assert!(
                encode_active_decode_if_ready(
                    &mut frame,
                    0,
                    hkv,
                    gqa,
                    hd,
                    total_rows,
                    scale,
                    ld,
                    q_buf.range(0, q_buf.bytes()).unwrap(),
                    k_buf.range(0, k_buf.bytes()).unwrap(),
                    v_buf.range(0, v_buf.bytes()).unwrap(),
                    kv_len_buf.range(0, 4).unwrap(),
                    Some(sinks_buf.range(0, sinks_buf.bytes()).unwrap()),
                    Some(proj_buf.range(0, proj_buf.bytes()).unwrap()),
                    out_buf.range(0, out_buf.bytes()).unwrap(),
                    sticky_status.range(0, 4).unwrap(),
                )
                .expect("active derived")
            );
            frame.drain().expect("drain");
        }
        let st = u32::from_le_bytes(sticky_status.read(0, 4).unwrap().try_into().unwrap());
        assert_eq!(st, 2, "sticky status bit 2 must not be cleared or raised");
        let out = bytes_to_f32(&out_buf.read(0, out_buf.bytes()).unwrap());
        assert!(out.iter().all(|v| v.is_finite()));

        // Reset releases all derived backing charged to shared Quota.
        step.truncate_to_committed(sink_exact + chunk_rows);
        assert!(quota.used() > 0);
        step.truncate_to_committed(sink_exact + chunk_rows - 1);
        assert_eq!(quota.used(), 0);
        step.reset();
        assert_eq!(quota.used(), 0);
    }

    #[test]
    fn metal_q_gram_captures_folds_samples_and_resets() {
        let ctx = MetalContext::new().expect("metal context");
        let (hkv, gqa, hd, n_rows, cap_rows) = (2usize, 2usize, 32usize, 5usize, 3usize);
        let hq = hkv * gqa;
        let quota = Arc::new(Quota::new(0, 64 << 20));
        let cfg = DerivedRuntimeConfig {
            chunk_rows: 16,
            key_bits: 4,
            value_bits: 4,
            sink_exact: 4,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let mut rt = MetalDerivedRuntime::new(Arc::clone(&quota), cfg, 32);
        let qs = QGramSlot::new(&ctx, &quota, hkv, gqa, hd, cap_rows).expect("qgram slot");
        rt.q_slots.insert(0, qs);
        assert!(quota.used() > 0);
        let mut step = MetalStepDerived {
            rt: Some(Rc::new(RefCell::new(rt))),
            slots: vec![EligibleMetalSlot {
                slot: 0,
                hkv,
                gqa,
                hd,
            }],
            phys_rows: 64,
            max_chunk: 0,
            ring_mode: false,
        };

        let q_vals = synth_f32(n_rows * hq * hd, 0xA11);
        let q_buf = ctx.upload(&f32_to_le_bytes(&q_vals)).expect("q upload");
        {
            let _scope = step.scope();
            let mut frame = ctx.frame();
            encode_capture_q_if_active(
                &mut frame,
                0,
                hkv,
                gqa,
                hd,
                n_rows,
                &q_buf.range(0, q_buf.bytes()).unwrap(),
            )
            .expect("capture sampled");
            frame.drain().expect("drain copy");
        }
        step.fold_captured_q_grams().expect("fold sampled");
        {
            let rt_ref = step.rt.as_ref().unwrap().borrow();
            let qs = rt_ref.q_slots.get(&0).unwrap();
            assert_eq!(qs.rows_seen, cap_rows * gqa);
            assert_eq!(qs.pending_rows, 0);
            let metrics = qs.regularized_metrics().unwrap().unwrap();
            assert_eq!(metrics.len(), hkv);
            // Sampled rows for n=5, cap=3 are r = 0, 2, 4.
            for (kvh, got_m) in metrics.iter().enumerate().take(hkv) {
                let mut ref_g = vec![0.0f64; hd * hd];
                for &r in &[0usize, 2, 4] {
                    for g in 0..gqa {
                        let base = (r * hq + kvh * gqa + g) * hd;
                        for i in 0..hd {
                            for j in 0..hd {
                                ref_g[i * hd + j] +=
                                    f64::from(q_vals[base + i]) * f64::from(q_vals[base + j]);
                            }
                        }
                    }
                }
                let ref_m = regularized_qcov(&ref_g, hd).unwrap();
                let max_d = got_m
                    .iter()
                    .zip(&ref_m)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_d < 1e-5, "kvh={kvh}: q_gram mismatch {max_d}");
            }
        }
        // Check contiguous copy + truncate(0) wipe.
        {
            let _scope = step.scope();
            let mut frame = ctx.frame();
            encode_capture_q_if_active(
                &mut frame,
                0,
                hkv,
                gqa,
                hd,
                2,
                &q_buf.range(0, 2 * hq * hd * 4).unwrap(),
            )
            .expect("capture contiguous");
            frame.drain().expect("drain contiguous");
        }
        step.truncate_to_committed(0);
        {
            let rt_ref = step.rt.as_ref().unwrap().borrow();
            let qs = rt_ref.q_slots.get(&0).unwrap();
            assert_eq!(qs.rows_seen, 0);
            assert_eq!(qs.pending_rows, 0);
            assert!(qs.tri.is_empty());
        }
    }

    #[test]
    fn metal_parallel_fit_matches_serial_head_tables() {
        let ctx = MetalContext::new().expect("metal context");
        let (rows, hkv, gqa, hd) = (512usize, 2usize, 2usize, 32usize);
        let k_data = synth_f32(rows * hkv * hd, 0xC11);
        let v_data = synth_f32(rows * hkv * hd, 0xD22);
        let k_raw = f32_to_f16_bytes(&k_data);
        let v_raw = f32_to_f16_bytes(&v_data);
        let k_buf = ctx.upload(&k_raw).expect("k");
        let v_buf = ctx.upload(&v_raw).expect("v");
        let quota = Arc::new(Quota::new(0, 64 << 20));
        let cfg = DerivedRuntimeConfig {
            chunk_rows: rows,
            key_bits: 4,
            value_bits: 4,
            sink_exact: 0,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let mut slot = MetalDerivedSlot::new(&ctx, quota, cfg, 32, hkv, gqa, hd, 1).expect("slot");
        slot.seal_next_page(
            &ctx,
            k_buf.range(0, k_buf.bytes()).unwrap(),
            v_buf.range(0, v_buf.bytes()).unwrap(),
            rows,
            None,
        )
        .expect("parallel seal");
        let id_m = identity_metric(hd);
        let got_k_inv = slot.k_inv8.read(0, hkv * hd * hd).expect("k_inv8");
        let got_k_aux = slot.k_aux.read(0, hkv * 3 * hd * 4).expect("k_aux");
        let got_v_inv = slot.v_inv8.read(0, hkv * hd * hd).expect("v_inv8");
        let got_v_aux = slot.v_aux.read(0, hkv * 3 * hd * 4).expect("v_aux");
        for kvh in 0..hkv {
            let ek = MetalDerivedSlot::fit_one_head(
                &k_raw,
                rows,
                hkv,
                hd,
                kvh,
                slot.k_row_words,
                4.0,
                false,
                &id_m,
            )
            .expect("serial k");
            let ev = MetalDerivedSlot::fit_one_head(
                &v_raw,
                rows,
                hkv,
                hd,
                kvh,
                slot.v_row_words,
                4.0,
                true,
                &id_m,
            )
            .expect("serial v");
            let io = kvh * hd * hd;
            let ao = kvh * 3 * hd * 4;
            assert_eq!(&got_k_inv[io..io + hd * hd], i8_to_u8(&ek.inv).as_slice());
            assert_eq!(
                &got_k_aux[ao..ao + 3 * hd * 4],
                f32_to_le_bytes(&ek.aux).as_slice()
            );
            assert_eq!(&got_v_inv[io..io + hd * hd], i8_to_u8(&ev.inv).as_slice());
            assert_eq!(
                &got_v_aux[ao..ao + 3 * hd * 4],
                f32_to_le_bytes(&ev.aux).as_slice()
            );
        }
    }

    #[test]
    fn metal_derived_ring_wraps_and_matches_linear_reference() {
        let ctx = MetalContext::new().expect("metal context");
        let (hkv, gqa, hd) = (2usize, 4usize, 32usize);
        let hq = hkv * gqa;
        let (sink_exact, chunk_rows, n_pages, m_rows) = (4usize, 8usize, 3usize, 4usize);
        let total_rows = sink_exact + n_pages * chunk_rows + m_rows; // 32
        let ring_rows = 24usize; // wraps rows 24..32 over physical 0..8 (overwriting sinks 0..4!)
        let row_elems = hkv * hd;
        let row_bytes = row_elems * 2;
        let k_all = synth_f32(total_rows * row_elems, 0xBEEF);
        let v_all = synth_f32(total_rows * row_elems, 0xCAFE);
        let k_lin_raw = f32_to_f16_bytes(&k_all);
        let v_lin_raw = f32_to_f16_bytes(&v_all);
        let k_lin_buf = ctx.upload(&k_lin_raw).expect("k lin");
        let v_lin_buf = ctx.upload(&v_lin_raw).expect("v lin");

        let quota = Arc::new(Quota::new(0, 64 << 20));
        let lin_cfg = DerivedRuntimeConfig {
            chunk_rows,
            key_bits: 4,
            value_bits: 4,
            sink_exact,
            tile_g: 4,
            quota_bytes: 64 << 20,
            ring_mode: false,
        };
        let ring_cfg = lin_cfg.with_ring_mode(true);
        let mut lin_slot =
            MetalDerivedSlot::new(&ctx, Arc::clone(&quota), lin_cfg, 8, hkv, gqa, hd, 1)
                .expect("lin slot");
        let mut ring_slot =
            MetalDerivedSlot::new(&ctx, Arc::clone(&quota), ring_cfg, 8, hkv, gqa, hd, 1)
                .expect("ring slot");

        let k_ring_buf = ctx.allocate(ring_rows * row_bytes).expect("k ring");
        let v_ring_buf = ctx.allocate(ring_rows * row_bytes).expect("v ring");
        let sink_k = ctx
            .upload(&k_lin_raw[..sink_exact * row_bytes])
            .expect("sink k");
        let sink_v = ctx
            .upload(&v_lin_raw[..sink_exact * row_bytes])
            .expect("sink v");

        // Write rows incrementally into the ring and seal pages as each chunk finishes.
        let mut sealed = 0usize;
        for r in 0..total_rows {
            let phys = r % ring_rows;
            k_ring_buf
                .write(
                    phys * row_bytes,
                    &k_lin_raw[r * row_bytes..(r + 1) * row_bytes],
                )
                .expect("k ring write");
            v_ring_buf
                .write(
                    phys * row_bytes,
                    &v_lin_raw[r * row_bytes..(r + 1) * row_bytes],
                )
                .expect("v ring write");
            let committed = r + 1;
            while sink_exact + (sealed + 1) * chunk_rows <= committed {
                lin_slot
                    .seal_next_page(
                        &ctx,
                        k_lin_buf.range(0, k_lin_buf.bytes()).unwrap(),
                        v_lin_buf.range(0, v_lin_buf.bytes()).unwrap(),
                        total_rows,
                        None,
                    )
                    .expect("lin seal");
                ring_slot
                    .seal_next_page(
                        &ctx,
                        k_ring_buf.range(0, k_ring_buf.bytes()).unwrap(),
                        v_ring_buf.range(0, v_ring_buf.bytes()).unwrap(),
                        ring_rows,
                        None,
                    )
                    .expect("ring seal");
                sealed += 1;
            }
        }
        assert_eq!(sealed, n_pages);
        lin_slot
            .ensure_prefill_scratch(&ctx, m_rows)
            .expect("lin pf");
        ring_slot
            .ensure_prefill_scratch(&ctx, m_rows)
            .expect("ring pf");

        let q_pf = synth_f32(m_rows * hq * hd, 0xF00D);
        let q_pf_buf = ctx.upload(&f32_to_le_bytes(&q_pf)).expect("q pf");
        let out_bytes = m_rows * hq * hd * 4;
        let out_lin = ctx.allocate(out_bytes).expect("out lin");
        let out_ring = ctx.allocate(out_bytes).expect("out ring");
        let scale = (hd as f32).powf(-0.5);
        let p0 = sink_exact + n_pages * chunk_rows;
        {
            let mut frame = ctx.frame();
            lin_slot
                .encode_prefill_attend(
                    &mut frame,
                    q_pf_buf.range(0, q_pf_buf.bytes()).unwrap(),
                    k_lin_buf.range(0, k_lin_buf.bytes()).unwrap(),
                    v_lin_buf.range(0, v_lin_buf.bytes()).unwrap(),
                    None,
                    None,
                    None,
                    None,
                    out_lin.range(0, out_bytes).unwrap(),
                    total_rows,
                    p0,
                    m_rows,
                    scale,
                    hq * hd,
                )
                .expect("lin prefill");
            ring_slot
                .encode_prefill_attend(
                    &mut frame,
                    q_pf_buf.range(0, q_pf_buf.bytes()).unwrap(),
                    k_ring_buf.range(0, k_ring_buf.bytes()).unwrap(),
                    v_ring_buf.range(0, v_ring_buf.bytes()).unwrap(),
                    Some(sink_k.range(0, sink_k.bytes()).unwrap()),
                    Some(sink_v.range(0, sink_v.bytes()).unwrap()),
                    None,
                    None,
                    out_ring.range(0, out_bytes).unwrap(),
                    ring_rows,
                    p0,
                    m_rows,
                    scale,
                    hq * hd,
                )
                .expect("ring prefill");
            frame.drain().expect("drain prefill");
        }
        assert_eq!(lin_slot.read_status().unwrap(), 0);
        assert_eq!(ring_slot.read_status().unwrap(), 0);
        let ol = bytes_to_f32(&out_lin.read(0, out_bytes).unwrap());
        let or = bytes_to_f32(&out_ring.read(0, out_bytes).unwrap());
        let max_pf = ol
            .iter()
            .zip(&or)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_pf < 1e-4, "ring vs linear prefill max_diff={max_pf}");

        // Compare final single-row decode at kv_len = total_rows.
        let q1 = synth_f32(hq * hd, 0x1234);
        let q1_buf = ctx.upload(&f32_to_le_bytes(&q1)).expect("q1");
        let kv_len_buf = ctx.upload(&(total_rows as i32).to_le_bytes()).expect("len");
        let d_bytes = hq * hd * 4;
        let d_lin = ctx.allocate(d_bytes).expect("d lin");
        let d_ring = ctx.allocate(d_bytes).expect("d ring");
        lin_slot
            .decode_attend(
                &ctx,
                q1_buf.range(0, d_bytes).unwrap(),
                k_lin_buf.range(0, k_lin_buf.bytes()).unwrap(),
                v_lin_buf.range(0, v_lin_buf.bytes()).unwrap(),
                None,
                None,
                Some(kv_len_buf.range(0, 4).unwrap()),
                None,
                None,
                d_lin.range(0, d_bytes).unwrap(),
                total_rows,
                -1,
                scale,
                0,
                hq * hd,
            )
            .expect("lin decode");
        ring_slot
            .decode_attend(
                &ctx,
                q1_buf.range(0, d_bytes).unwrap(),
                k_ring_buf.range(0, k_ring_buf.bytes()).unwrap(),
                v_ring_buf.range(0, v_ring_buf.bytes()).unwrap(),
                Some(sink_k.range(0, sink_k.bytes()).unwrap()),
                Some(sink_v.range(0, sink_v.bytes()).unwrap()),
                Some(kv_len_buf.range(0, 4).unwrap()),
                None,
                None,
                d_ring.range(0, d_bytes).unwrap(),
                ring_rows,
                -1,
                scale,
                0,
                hq * hd,
            )
            .expect("ring decode");
        assert_eq!(lin_slot.read_status().unwrap(), 0);
        assert_eq!(ring_slot.read_status().unwrap(), 0);
        let dl = bytes_to_f32(&d_lin.read(0, d_bytes).unwrap());
        let dr = bytes_to_f32(&d_ring.read(0, d_bytes).unwrap());
        let max_dec = dl
            .iter()
            .zip(&dr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_dec < 1e-4, "ring vs linear decode max_diff={max_dec}");
    }
}
