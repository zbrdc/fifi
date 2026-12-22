//! Indexer-scored DeepSeek-style sparse GQA attention (no RoPE, dual LayerNorm indexer).
//!
//! Projects `q`, `k`, `v`, indexer `proj`, and raw indexer `k` from the normed input row; applies
//! LayerNorm (`dsa_eps`) to the indexer query input and key; projects `idx_q_b`; and runs
//! [`CudaContext::dsa_attend`] (`dsa_append_score` -> signed radix `qsa_select_signed` ->
//! `dsa_gqa`) per row before projecting `out`.

#![allow(dead_code, reason = "wired by NemoChonk LoopStep recipe in Slice 2C-3")]

use super::super::rows::{Map, Out, Rows, StepIo};
use crate::EngError;
use crate::kernels::cuda::DeviceBuffer;
use crate::kernels::cuda::resident::block_ops::BlockOp;
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

const F32: usize = size_of::<f32>();

/// Tensor names of one DSA sparse-attention layer.
pub(crate) struct Names {
    pub(crate) q: String,
    pub(crate) k: String,
    pub(crate) v: String,
    pub(crate) out: String,
    pub(crate) idx_k: String,
    pub(crate) idx_q_b: String,
    pub(crate) idx_proj: String,
    pub(crate) idx_q_norm_w: String,
    pub(crate) idx_q_norm_b: String,
    pub(crate) idx_k_norm_w: String,
    pub(crate) idx_k_norm_b: String,
}

impl Names {
    pub(crate) fn tensors(&self) -> [&str; 11] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.out,
            &self.idx_k,
            &self.idx_q_b,
            &self.idx_proj,
            &self.idx_q_norm_w,
            &self.idx_q_norm_b,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
        ]
    }

    pub(crate) fn dense_tensors(&self) -> [&str; 7] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.out,
            &self.idx_k,
            &self.idx_q_b,
            &self.idx_proj,
        ]
    }

    pub(crate) fn check(&self, map: &Map<'_>) -> Result<(), EngError> {
        for name in self.dense_tensors() {
            map.native(name)?;
        }
        for name in [
            &self.idx_q_norm_w,
            &self.idx_q_norm_b,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
        ] {
            map.raw(name)?;
        }
        Ok(())
    }
}

/// Geometry of one DSA sparse-attention layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_head_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) dsa_eps: f32,
    pub(crate) max_ctx: usize,
}

/// Per-layer KV and indexer key caches (`[max_ctx, ...]`).
pub(crate) struct Cache<'a> {
    pub(crate) keys: &'a DeviceBuffer,
    pub(crate) values: &'a DeviceBuffer,
    pub(crate) idx_keys: &'a DeviceBuffer,
}

/// Reusable workspace for one chunk of up to `n` rows.
pub(crate) struct Scratch<'a> {
    pub(crate) q: &'a DeviceBuffer,
    pub(crate) k: &'a DeviceBuffer,
    pub(crate) v: &'a DeviceBuffer,
    pub(crate) q_in_norm: &'a DeviceBuffer,
    pub(crate) q_in_norm_q8: &'a DeviceBuffer,
    pub(crate) q_idx: &'a DeviceBuffer,
    pub(crate) w_idx: &'a DeviceBuffer,
    pub(crate) k_raw: &'a DeviceBuffer,
    pub(crate) k_idx: &'a DeviceBuffer,
    pub(crate) attended: &'a DeviceBuffer,
    pub(crate) attended_q8: &'a DeviceBuffer,
    pub(crate) scores: &'a DeviceBuffer,
    pub(crate) selected: &'a DeviceBuffer,
}

fn checked_f32_bytes(label: &str, a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::BadRequest(format!("{label}: byte count overflows")))
}

/// Runs DSA sparse attention for `n` rows starting at cache position `p0` and writes `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix(
    io: &StepIo<'_>,
    names: &Names,
    dims: Dims,
    x: Rows<'_>,
    cache: Cache<'_>,
    sc: &Scratch<'_>,
    n: usize,
    p0: usize,
    out: &DeviceBuffer,
) -> Result<(), EngError> {
    let q_width = dims.heads.checked_mul(dims.head_dim);
    let kv_width = dims.kv_heads.checked_mul(dims.head_dim);
    let idx_q_width = dims.dsa_heads.checked_mul(dims.dsa_head_dim);
    let end_pos = p0.checked_add(n);
    let (Some(q_width), Some(kv_width), Some(idx_q_width), Some(end_pos)) =
        (q_width, kv_width, idx_q_width, end_pos)
    else {
        return Err(EngError::BadRequest(format!(
            "{}: DSA dimensions or position overflow",
            io.family
        )));
    };
    if n == 0
        || !(1..=65_536).contains(&dims.hidden)
        || !(1..=256).contains(&dims.heads)
        || !(1..=256).contains(&dims.kv_heads)
        || !dims.heads.is_multiple_of(dims.kv_heads)
        || !(1..=512).contains(&dims.head_dim)
        || !(1..=64).contains(&dims.dsa_heads)
        || !(1..=512).contains(&dims.dsa_head_dim)
        || !(1..=4_096).contains(&dims.dsa_topk)
        || dims.max_ctx > 1_048_576
        || dims.dsa_topk > dims.max_ctx
        || !dims.dsa_eps.is_finite()
        || dims.dsa_eps <= 0.0
        || end_pos > dims.max_ctx
    {
        return Err(EngError::BadRequest(format!(
            "{}: invalid DSA geometry or position range ({p0}..{end_pos} / {})",
            io.family, dims.max_ctx
        )));
    }
    let x_f32 = x.f32.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: DSA indexer requires f32 input rows",
            io.family
        ))
    })?;
    let (q_w, k_w, v_w, o_w) = (
        io.native(&names.q)?,
        io.native(&names.k)?,
        io.native(&names.v)?,
        io.native(&names.out)?,
    );
    let (ik_w, iq_w, ip_w) = (
        io.native(&names.idx_k)?,
        io.native(&names.idx_q_b)?,
        io.native(&names.idx_proj)?,
    );
    if q_w.k() != dims.hidden
        || k_w.k() != dims.hidden
        || v_w.k() != dims.hidden
        || iq_w.k() != dims.hidden
        || ik_w.k() != dims.hidden
        || ip_w.k() != dims.hidden
        || q_w.n_rows() != q_width
        || k_w.n_rows() != kv_width
        || v_w.n_rows() != kv_width
        || iq_w.n_rows() != idx_q_width
        || ik_w.n_rows() != dims.dsa_head_dim
        || ip_w.n_rows() != dims.dsa_heads
        || o_w.k() != q_width
        || o_w.n_rows() != dims.hidden
    {
        return Err(EngError::BadRequest(format!(
            "{}: DSA weight shapes do not match geometry",
            io.family
        )));
    }
    let hidden_bytes = checked_f32_bytes("dsa hidden", n, dims.hidden)?;
    let h_one_bytes = checked_f32_bytes("dsa hidden row", 1, dims.hidden)?;
    let q_bytes = checked_f32_bytes("dsa q", n, q_width)?;
    let kv_bytes = checked_f32_bytes("dsa kv", n, kv_width)?;
    let iq_bytes = checked_f32_bytes("dsa idx_q", n, idx_q_width)?;
    let ik_one_bytes = checked_f32_bytes("dsa idx_k row", 1, dims.dsa_head_dim)?;
    let ik_bytes = checked_f32_bytes("dsa idx_k", n, dims.dsa_head_dim)?;
    let iw_bytes = checked_f32_bytes("dsa idx_w", n, dims.dsa_heads)?;
    let kc_bytes = checked_f32_bytes("dsa k_cache", dims.max_ctx, kv_width)?;
    let ic_bytes = checked_f32_bytes("dsa idx_cache", dims.max_ctx, dims.dsa_head_dim)?;
    let scores_bytes = checked_f32_bytes("dsa scores", 1, dims.max_ctx)?;
    let sel_bytes = dims
        .dsa_topk
        .checked_mul(size_of::<i32>())
        .ok_or_else(|| EngError::BadRequest("dsa selected: byte count overflows".into()))?;

    let exact_norm = |name: &str, need: usize| -> Result<_, EngError> {
        let raw = io.raw(name)?;
        if raw.bytes() != need {
            return Err(EngError::BadRequest(format!(
                "{}: norm tensor {name} has {} bytes, expected {need}",
                io.family,
                raw.bytes()
            )));
        }
        Ok(raw.slice(0, need)?)
    };
    let (qn_w, qn_b, kn_w, kn_b) = (
        exact_norm(&names.idx_q_norm_w, h_one_bytes)?,
        exact_norm(&names.idx_q_norm_b, h_one_bytes)?,
        exact_norm(&names.idx_k_norm_w, ik_one_bytes)?,
        exact_norm(&names.idx_k_norm_b, ik_one_bytes)?,
    );

    // Pre-validate q8_1 packing and every scratch/cache/output fit before any launch.
    let q_in_rows = Rows::both(sc.q_in_norm_q8, sc.q_in_norm);
    let iq_q8_bytes = if io.reads_q8(iq_w, q_in_rows, n) {
        if !dims.hidden.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "{}: DSA q8_1 idx_q input requires hidden divisible by 32",
                io.family
            )));
        }
        let b = q8_1_bytes(dims.hidden, n)
            .ok_or_else(|| EngError::BadRequest("dsa q_in q8 bytes overflow".into()))?;
        let _ = sc.q_in_norm_q8.range(0, b)?;
        Some(b)
    } else {
        None
    };
    let att_rows = Rows::both(sc.attended_q8, sc.attended);
    let o_q8_bytes = if io.reads_q8(o_w, att_rows, n) {
        if !q_width.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "{}: DSA q8_1 out input requires q_width divisible by 32",
                io.family
            )));
        }
        let b = q8_1_bytes(q_width, n)
            .ok_or_else(|| EngError::BadRequest("dsa attended q8 bytes overflow".into()))?;
        let _ = sc.attended_q8.range(0, b)?;
        Some(b)
    } else {
        None
    };
    let (kc_r, vc_r, ic_r, sc_r, sel_r) = (
        cache.keys.range(0, kc_bytes)?,
        cache.values.range(0, kc_bytes)?,
        cache.idx_keys.range(0, ic_bytes)?,
        sc.scores.range(0, scores_bytes)?,
        sc.selected.range(0, sel_bytes)?,
    );
    let _ = (
        x_f32.range(0, hidden_bytes)?,
        sc.q.range(0, q_bytes)?,
        sc.k.range(0, kv_bytes)?,
        sc.v.range(0, kv_bytes)?,
        sc.q_in_norm.range(0, hidden_bytes)?,
        sc.q_idx.range(0, iq_bytes)?,
        sc.w_idx.range(0, iw_bytes)?,
        sc.k_raw.range(0, ik_bytes)?,
        sc.k_idx.range(0, ik_bytes)?,
        sc.attended.range(0, q_bytes)?,
        out.range(0, hidden_bytes)?,
    );

    io.project_into(q_w, x, n, Out::packed(sc.q, n, q_width)?)?;
    io.project_into(k_w, x, n, Out::packed(sc.k, n, kv_width)?)?;
    io.project_into(v_w, x, n, Out::packed(sc.v, n, kv_width)?)?;
    io.project_into(ip_w, x, n, Out::packed(sc.w_idx, n, dims.dsa_heads)?)?;
    io.project_into(ik_w, x, n, Out::packed(sc.k_raw, n, dims.dsa_head_dim)?)?;

    for r in 0..n {
        let h_off = r * h_one_bytes;
        let ik_off = r * ik_one_bytes;
        io.run(BlockOp::layer_norm(
            dims.hidden,
            dims.dsa_eps,
            x_f32.range(h_off, h_one_bytes)?,
            qn_w,
            qn_b,
            sc.q_in_norm.range(h_off, h_one_bytes)?,
        )?)?;
        io.run(BlockOp::layer_norm(
            dims.dsa_head_dim,
            dims.dsa_eps,
            sc.k_raw.range(ik_off, ik_one_bytes)?,
            kn_w,
            kn_b,
            sc.k_idx.range(ik_off, ik_one_bytes)?,
        )?)?;
    }

    if let Some(y_bytes) = iq_q8_bytes {
        io.ctx.quantize_q8_1_rows(
            io.stream,
            QuantizeCall {
                x: sc.q_in_norm.range(0, hidden_bytes)?,
                y: sc.q_in_norm_q8.range(0, y_bytes)?,
                k: dims.hidden,
                ncols: n,
            },
        )?;
    }
    io.project_into(iq_w, q_in_rows, n, Out::packed(sc.q_idx, n, idx_q_width)?)?;

    let attn_scale = 1.0f32 / (dims.head_dim as f32).sqrt();
    let weight_scale = 1.0f32 / (idx_q_width as f32).sqrt();
    for r in 0..n {
        let pos = p0 + r;
        io.ctx.dsa_attend(
            io.stream,
            (pos, dims.max_ctx),
            (dims.heads, dims.kv_heads, dims.head_dim),
            (dims.dsa_heads, dims.dsa_head_dim, dims.dsa_topk),
            (attn_scale, weight_scale),
            (
                sc.q.range(r * q_width * F32, q_width * F32)?,
                sc.k.range(r * kv_width * F32, kv_width * F32)?,
                sc.v.range(r * kv_width * F32, kv_width * F32)?,
                sc.q_idx.range(r * idx_q_width * F32, idx_q_width * F32)?,
                sc.w_idx
                    .range(r * dims.dsa_heads * F32, dims.dsa_heads * F32)?,
                sc.k_idx.range(r * ik_one_bytes, ik_one_bytes)?,
            ),
            (
                kc_r,
                vc_r,
                ic_r,
                sc_r,
                sel_r,
                sc.attended.range(r * q_width * F32, q_width * F32)?,
            ),
        )?;
    }

    if let Some(y_bytes) = o_q8_bytes {
        io.ctx.quantize_q8_1_rows(
            io.stream,
            QuantizeCall {
                x: sc.attended.range(0, q_bytes)?,
                y: sc.attended_q8.range(0, y_bytes)?,
                k: q_width,
                ncols: n,
            },
        )?;
    }
    io.project(o_w, att_rows, out, n)
}
