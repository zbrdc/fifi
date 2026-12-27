//! Shared resident Gated DeltaProduct (GDP) Householder and DSA sparse GQA ops on Metal.
//!
//! This module mirrors CUDA `resident/block_ops.rs` ops 28 (`GDP_STEP`), 29 (`DSA_APPEND_SCORE`),
//! and 34 (`DSA_GQA`).
//! Delta-rule dots, per-head RMSNorm, and DSA indexer dots accumulate in `f32` because Metal
//! lacks `fp64`.
//! Every validation check returns `BadRequest` before any native call.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/gdp_dsa.metal");
const KERNEL_GDP_CONV: &str = "gdp_conv";
const KERNEL_GDP_DELTA: &str = "gdp_delta";
const KERNEL_DSA_APPEND: &str = "dsa_append";
const KERNEL_DSA_SCORE: &str = "dsa_score";
const KERNEL_DSA_GQA: &str = "dsa_gqa";

const WIDE_THREADS: usize = 256;
const GDP_THREADS: usize = 64;
const DSA_THREADS: usize = 128;
const VALUE_BYTES: usize = 4;
const TG_ALIGN: usize = 16;

const MAX_GDP_HEADS: usize = 128;
const MAX_GDP_DIM: usize = 256;
const MAX_HOUSEHOLDERS: usize = 8;
const MAX_DSA_CTX: usize = 1_048_576;
const MAX_DSA_HEADS: usize = 256;
const MAX_DSA_HD: usize = 512;
const MAX_DSA_IDX_HEADS: usize = 64;
const MAX_DSA_IDX_HD: usize = 512;
const MAX_DSA_TOPK: usize = 4_096;

/// Arguments for one fused single-token Gated DeltaProduct step.
#[derive(Clone, Copy)]
pub(crate) struct GdpStepCall<'b> {
    pub(crate) qk_heads: usize,
    pub(crate) d: usize,
    pub(crate) v_heads: usize,
    pub(crate) dv: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) householders: usize,
    pub(crate) eps: f32,
    pub(crate) decay_min: Option<f32>,
    pub(crate) raw: DeviceRange<'b>,
    pub(crate) alpha: DeviceRange<'b>,
    pub(crate) beta_logits: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) conv_w: DeviceRange<'b>,
    pub(crate) a_w: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) norm_w: DeviceRange<'b>,
    pub(crate) conv_state: DeviceRange<'b>,
    pub(crate) rec_state: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) mixed: DeviceRange<'b>,
}

/// Arguments for DSA KV/indexer append and score (`pos + 1 > dsa_topk`).
#[derive(Clone, Copy)]
pub(crate) struct DsaAppendScoreCall<'b> {
    pub(crate) pos: usize,
    pub(crate) max_ctx: usize,
    pub(crate) kv_heads: usize,
    pub(crate) hd: usize,
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_hd: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) weight_scale: f32,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) q_idx: DeviceRange<'b>,
    pub(crate) w_idx: DeviceRange<'b>,
    pub(crate) k_idx: DeviceRange<'b>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) idx_cache: DeviceRange<'b>,
    pub(crate) scores: DeviceRange<'b>,
}

/// Arguments for single-token GQA softmax attention over dense `0..=pos` or selected rows.
#[derive(Clone, Copy)]
pub(crate) struct DsaGqaCall<'b> {
    pub(crate) pos: usize,
    pub(crate) max_ctx: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) hd: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) attn_scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) selected: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpConvParams {
    conv_dim: u32,
}

const _: () = assert!(std::mem::size_of::<GdpConvParams>() == 4);

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpDeltaParams {
    qk_heads: u32,
    d: u32,
    v_heads: u32,
    dv: u32,
    householders: u32,
    has_decay_min: u32,
    eps: f32,
    decay_min: f32,
}

const _: () = assert!(std::mem::size_of::<GdpDeltaParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaAppendParams {
    pos: u32,
    kv_width: u32,
    dsa_hd: u32,
}

const _: () = assert!(std::mem::size_of::<DsaAppendParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaScoreParams {
    rows: u32,
    dsa_heads: u32,
    dsa_hd: u32,
    weight_scale: f32,
}

const _: () = assert!(std::mem::size_of::<DsaScoreParams>() == 16);

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaGqaParams {
    count: u32,
    use_selected: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    attn_scale: f32,
}

const _: () = assert!(std::mem::size_of::<DsaGqaParams>() == 24);

struct GdpPlan {
    conv_dim: usize,
    v_heads: usize,
    tg_bytes: usize,
    conv_bindings: [Binding; 4],
    conv_params: [u8; 4],
    delta_bindings: [Binding; 9],
    delta_params: [u8; 32],
}

struct DsaAppendScorePlan {
    copy_n: usize,
    score_rows: Option<usize>,
    append_bindings: [Binding; 6],
    append_params: [u8; 12],
    score_bindings: [Binding; 4],
    score_params: [u8; 16],
}

struct DsaGqaPlan {
    heads: usize,
    bindings: [Binding; 5],
    params: [u8; 24],
}

fn byte_len(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, f| acc.checked_mul(*f))
        .ok_or_else(|| EngError::BadRequest("Metal gdp_dsa byte size overflows".to_owned()))
}

fn write_words<const B: usize>(words: &[u32]) -> [u8; B] {
    debug_assert_eq!(words.len() * 4, B);
    let mut out = [0u8; B];
    for (slot, &w) in words.iter().enumerate() {
        out[slot * 4..slot * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn check_written_disjoint(
    written: &[(&str, &DeviceRange<'_>)],
    reads: &[(&str, &DeviceRange<'_>)],
) -> Result<(), EngError> {
    for (i, &(w_name, w)) in written.iter().enumerate() {
        for &(prev_name, prev) in &written[..i] {
            if overlaps(w, prev) {
                return Err(EngError::BadRequest(format!(
                    "Metal gdp_dsa {w_name} range overlaps {prev_name} range"
                )));
            }
        }
        for &(r_name, r) in reads {
            if overlaps(w, r) {
                return Err(EngError::BadRequest(format!(
                    "Metal gdp_dsa {w_name} range overlaps {r_name} range"
                )));
            }
        }
    }
    Ok(())
}

fn gdp_conv_dim(call: &GdpStepCall<'_>) -> Result<(usize, usize), EngError> {
    let q_dim = byte_len(&[call.qk_heads, call.d])?;
    let inner = byte_len(&[call.v_heads, call.dv])?;
    let k_dim = byte_len(&[q_dim, call.householders])?;
    let v_dim = byte_len(&[inner, call.householders])?;
    let conv_dim = q_dim
        .checked_add(k_dim)
        .and_then(|v| v.checked_add(v_dim))
        .ok_or_else(|| EngError::BadRequest("Metal GDP conv_dim overflows".to_owned()))?;
    Ok((inner, conv_dim))
}

fn plan_gdp_step(shared: &Shared, call: &GdpStepCall<'_>) -> Result<GdpPlan, EngError> {
    let (has_min, min_val) = match call.decay_min {
        Some(v) => (1usize, v),
        None => (0usize, 0.0),
    };
    if !(1..=MAX_GDP_HEADS).contains(&call.qk_heads)
        || call.v_heads != call.qk_heads
        || !(1..=MAX_GDP_DIM).contains(&call.d)
        || !(1..=MAX_GDP_DIM).contains(&call.dv)
        || call.conv_kernel != 4
        || !(1..=MAX_HOUSEHOLDERS).contains(&call.householders)
        || !call.eps.is_finite()
        || call.eps <= 0.0
        || (has_min == 1 && !min_val.is_finite())
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gdp_step geometry: qk_heads={}, v_heads={}, d={}, dv={}, conv_k={}, hh={}, eps={}",
            call.qk_heads,
            call.v_heads,
            call.d,
            call.dv,
            call.conv_kernel,
            call.householders,
            call.eps
        )));
    }
    let (inner, conv_dim) = gdp_conv_dim(call)?;
    let conv_need = byte_len(&[conv_dim, VALUE_BYTES])?;
    require_range(shared, "raw", &call.raw, conv_need, RANGE_ALIGN)?;
    require_range(
        shared,
        "alpha",
        &call.alpha,
        byte_len(&[call.qk_heads, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "beta_logits",
        &call.beta_logits,
        byte_len(&[call.qk_heads, call.householders, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "gate",
        &call.gate,
        byte_len(&[inner, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "conv_w",
        &call.conv_w,
        byte_len(&[conv_dim, call.conv_kernel, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "a_w",
        &call.a_w,
        byte_len(&[call.v_heads, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "dt_bias",
        &call.dt_bias,
        byte_len(&[call.v_heads, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "norm_w",
        &call.norm_w,
        byte_len(&[inner, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "conv_state",
        &call.conv_state,
        byte_len(&[conv_dim, 3, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "rec_state",
        &call.rec_state,
        byte_len(&[inner, call.d, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "out",
        &call.out,
        byte_len(&[inner, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(shared, "mixed", &call.mixed, conv_need, RANGE_ALIGN)?;
    let written = [
        ("conv_state", &call.conv_state),
        ("rec_state", &call.rec_state),
        ("out", &call.out),
        ("mixed", &call.mixed),
    ];
    let reads = [
        ("raw", &call.raw),
        ("alpha", &call.alpha),
        ("beta_logits", &call.beta_logits),
        ("gate", &call.gate),
        ("conv_w", &call.conv_w),
        ("a_w", &call.a_w),
        ("dt_bias", &call.dt_bias),
        ("norm_w", &call.norm_w),
    ];
    check_written_disjoint(&written, &reads)?;
    let smem_floats = call.d + call.householders * call.d + call.dv;
    let tg_bytes = byte_len(&[smem_floats, VALUE_BYTES])?.div_ceil(TG_ALIGN) * TG_ALIGN;
    let conv_params = GdpConvParams {
        conv_dim: conv_dim as u32,
    };
    let delta_params = GdpDeltaParams {
        qk_heads: call.qk_heads as u32,
        d: call.d as u32,
        v_heads: call.v_heads as u32,
        dv: call.dv as u32,
        householders: call.householders as u32,
        has_decay_min: has_min as u32,
        eps: call.eps,
        decay_min: min_val,
    };
    Ok(GdpPlan {
        conv_dim,
        v_heads: call.v_heads,
        tg_bytes,
        conv_bindings: [
            call.raw.binding(),
            call.conv_w.binding(),
            call.conv_state.binding(),
            call.mixed.binding(),
        ],
        conv_params: write_words(&[conv_params.conv_dim]),
        delta_bindings: [
            call.mixed.binding(),
            call.alpha.binding(),
            call.beta_logits.binding(),
            call.gate.binding(),
            call.a_w.binding(),
            call.dt_bias.binding(),
            call.norm_w.binding(),
            call.rec_state.binding(),
            call.out.binding(),
        ],
        delta_params: write_words(&[
            delta_params.qk_heads,
            delta_params.d,
            delta_params.v_heads,
            delta_params.dv,
            delta_params.householders,
            delta_params.has_decay_min,
            delta_params.eps.to_bits(),
            delta_params.decay_min.to_bits(),
        ]),
    })
}

fn plan_dsa_append_score(
    shared: &Shared,
    call: &DsaAppendScoreCall<'_>,
) -> Result<DsaAppendScorePlan, EngError> {
    if call.max_ctx == 0
        || call.max_ctx > MAX_DSA_CTX
        || call.pos >= call.max_ctx
        || call.kv_heads == 0
        || call.kv_heads > MAX_DSA_HEADS
        || call.hd == 0
        || call.hd > MAX_DSA_HD
        || call.dsa_heads == 0
        || call.dsa_heads > MAX_DSA_IDX_HEADS
        || call.dsa_hd == 0
        || call.dsa_hd > MAX_DSA_IDX_HD
        || call.dsa_topk == 0
        || call.dsa_topk > MAX_DSA_TOPK
        || !call.weight_scale.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal dsa_append_score geometry: pos={}, max_ctx={}, kv_heads={}, hd={}, dsa_heads={}, dsa_hd={}, topk={}",
            call.pos,
            call.max_ctx,
            call.kv_heads,
            call.hd,
            call.dsa_heads,
            call.dsa_hd,
            call.dsa_topk
        )));
    }
    let kv_w = byte_len(&[call.kv_heads, call.hd])?;
    let kv_row_need = byte_len(&[kv_w, VALUE_BYTES])?;
    let kv_cache_need = byte_len(&[call.max_ctx, kv_w, VALUE_BYTES])?;
    require_range(shared, "k", &call.k, kv_row_need, RANGE_ALIGN)?;
    require_range(shared, "v", &call.v, kv_row_need, RANGE_ALIGN)?;
    require_range(
        shared,
        "q_idx",
        &call.q_idx,
        byte_len(&[call.dsa_heads, call.dsa_hd, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "w_idx",
        &call.w_idx,
        byte_len(&[call.dsa_heads, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "k_idx",
        &call.k_idx,
        byte_len(&[call.dsa_hd, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(shared, "k_cache", &call.k_cache, kv_cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, kv_cache_need, RANGE_ALIGN)?;
    require_range(
        shared,
        "idx_cache",
        &call.idx_cache,
        byte_len(&[call.max_ctx, call.dsa_hd, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "scores",
        &call.scores,
        byte_len(&[call.max_ctx, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    let written = [
        ("k_cache", &call.k_cache),
        ("v_cache", &call.v_cache),
        ("idx_cache", &call.idx_cache),
        ("scores", &call.scores),
    ];
    let reads = [
        ("k", &call.k),
        ("v", &call.v),
        ("q_idx", &call.q_idx),
        ("w_idx", &call.w_idx),
        ("k_idx", &call.k_idx),
    ];
    check_written_disjoint(&written, &reads)?;
    let rows = call.pos + 1;
    let append_params = DsaAppendParams {
        pos: call.pos as u32,
        kv_width: kv_w as u32,
        dsa_hd: call.dsa_hd as u32,
    };
    let score_params = DsaScoreParams {
        rows: rows as u32,
        dsa_heads: call.dsa_heads as u32,
        dsa_hd: call.dsa_hd as u32,
        weight_scale: call.weight_scale,
    };
    Ok(DsaAppendScorePlan {
        copy_n: kv_w.max(call.dsa_hd),
        score_rows: (rows > call.dsa_topk).then_some(rows),
        append_bindings: [
            call.k.binding(),
            call.v.binding(),
            call.k_idx.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            call.idx_cache.binding(),
        ],
        append_params: write_words(&[
            append_params.pos,
            append_params.kv_width,
            append_params.dsa_hd,
        ]),
        score_bindings: [
            call.q_idx.binding(),
            call.w_idx.binding(),
            call.idx_cache.binding(),
            call.scores.binding(),
        ],
        score_params: write_words(&[
            score_params.rows,
            score_params.dsa_heads,
            score_params.dsa_hd,
            score_params.weight_scale.to_bits(),
        ]),
    })
}

fn plan_dsa_gqa(shared: &Shared, call: &DsaGqaCall<'_>) -> Result<DsaGqaPlan, EngError> {
    if call.max_ctx == 0
        || call.max_ctx > MAX_DSA_CTX
        || call.pos >= call.max_ctx
        || call.heads == 0
        || call.heads > MAX_DSA_HEADS
        || call.kv_heads == 0
        || call.kv_heads > MAX_DSA_HEADS
        || !call.heads.is_multiple_of(call.kv_heads)
        || call.hd == 0
        || call.hd > MAX_DSA_HD
        || call.dsa_topk == 0
        || call.dsa_topk > MAX_DSA_TOPK
        || !call.attn_scale.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal dsa_gqa geometry: pos={}, max_ctx={}, heads={}, kv_heads={}, hd={}, topk={}",
            call.pos, call.max_ctx, call.heads, call.kv_heads, call.hd, call.dsa_topk
        )));
    }
    let q_need = byte_len(&[call.heads, call.hd, VALUE_BYTES])?;
    let kv_cache_need = byte_len(&[call.max_ctx, call.kv_heads, call.hd, VALUE_BYTES])?;
    require_range(shared, "q", &call.q, q_need, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &call.k_cache, kv_cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, kv_cache_need, RANGE_ALIGN)?;
    require_range(
        shared,
        "selected",
        &call.selected,
        byte_len(&[call.dsa_topk, VALUE_BYTES])?,
        RANGE_ALIGN,
    )?;
    require_range(shared, "out", &call.out, q_need, RANGE_ALIGN)?;
    let written = [("out", &call.out)];
    let reads = [
        ("q", &call.q),
        ("k_cache", &call.k_cache),
        ("v_cache", &call.v_cache),
        ("selected", &call.selected),
    ];
    check_written_disjoint(&written, &reads)?;
    let rows = call.pos + 1;
    let use_selected = rows > call.dsa_topk;
    let count = if use_selected { call.dsa_topk } else { rows };
    let params = DsaGqaParams {
        count: count as u32,
        use_selected: u32::from(use_selected),
        heads: call.heads as u32,
        kv_heads: call.kv_heads as u32,
        hd: call.hd as u32,
        attn_scale: call.attn_scale,
    };
    Ok(DsaGqaPlan {
        heads: call.heads,
        bindings: [
            call.q.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            call.selected.binding(),
            call.out.binding(),
        ],
        params: write_words(&[
            params.count,
            params.use_selected,
            params.heads,
            params.kv_heads,
            params.hd,
            params.attn_scale.to_bits(),
        ]),
    })
}

impl MetalContext {
    /// Runs one fused single-token Gated DeltaProduct step and waits for completion.
    pub(crate) fn gdp_step(&self, call: GdpStepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gdp_step(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs DSA KV/indexer append and conditional score dispatch, then waits for completion.
    pub(crate) fn dsa_append_score(&self, call: DsaAppendScoreCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.dsa_append_score(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs single-token DSA GQA softmax attention and waits for completion.
    pub(crate) fn dsa_gqa(&self, call: DsaGqaCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.dsa_gqa(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one fused single-token Gated DeltaProduct step into the frame.
    pub(crate) fn gdp_step(&mut self, call: GdpStepCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_gdp_step(shared, &call)?;
        let conv_kernel = shared.kernel(KERNEL_GDP_CONV, SOURCE)?;
        let delta_kernel = shared.kernel(KERNEL_GDP_DELTA, SOURCE)?;
        let conv_grid: Grid = [plan.conv_dim.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(
            &conv_kernel,
            &plan.conv_bindings,
            &plan.conv_params,
            conv_grid,
            [WIDE_THREADS, 1, 1],
            1,
        )?;
        let delta_grid: Grid = [GDP_THREADS, plan.v_heads, 1];
        self.encode_with_threadgroup(
            &delta_kernel,
            &plan.delta_bindings,
            &plan.delta_params,
            delta_grid,
            [GDP_THREADS, 1, 1],
            1,
            plan.tg_bytes,
        )
    }

    /// Encodes DSA KV/indexer append and conditional score dispatch into the frame.
    pub(crate) fn dsa_append_score(
        &mut self,
        call: DsaAppendScoreCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_dsa_append_score(shared, &call)?;
        let append_kernel = shared.kernel(KERNEL_DSA_APPEND, SOURCE)?;
        let score_kernel = match plan.score_rows {
            Some(rows) => Some((rows, shared.kernel(KERNEL_DSA_SCORE, SOURCE)?)),
            None => None,
        };
        let append_grid: Grid = [plan.copy_n.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(
            &append_kernel,
            &plan.append_bindings,
            &plan.append_params,
            append_grid,
            [WIDE_THREADS, 1, 1],
            1,
        )?;
        if let Some((rows, kernel)) = score_kernel {
            let score_grid: Grid = [rows.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
            self.encode(
                &kernel,
                &plan.score_bindings,
                &plan.score_params,
                score_grid,
                [WIDE_THREADS, 1, 1],
                1,
            )?;
        }
        Ok(())
    }

    /// Encodes single-token DSA GQA softmax attention into the frame.
    pub(crate) fn dsa_gqa(&mut self, call: DsaGqaCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_dsa_gqa(shared, &call)?;
        let kernel = shared.kernel(KERNEL_DSA_GQA, SOURCE)?;
        let grid: Grid = [DSA_THREADS, plan.heads, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params,
            grid,
            [DSA_THREADS, 1, 1],
            1,
        )
    }
}
