//! Model-agnostic GGUF `nextn` Multi-Token Prediction (MTP) head implementing [`MtpHead`].
//!
//! Reads the standard GGUF MTP block layout (`<arch>.nextn_predict_layers >= 1`, block index
//! `block_count - nextn_predict_layers`, e.g. `blk.56` in SenseNova-Loop 9B and Qwen3.5/3.6/3.8
//! checkpoints):
//!
//! 1. `eh = eh_proj * concat(RMSNorm(embed(token), enorm), RMSNorm(hidden, hnorm))`
//! 2. One full-attention decoder block (`attn_norm`, Q/K/V/O with QK-norm, partial RoPE, and
//!    optional interleaved Q-gate, plus `post_attention_norm` and SwiGLU `ffn_{gate,up,down}`) with
//!    its own rollback-safe KV cache.
//! 3. `logits = target_lm_head * RMSNorm(hidden_out, shared_head_norm)` -> greedy argmax +
//!    softmax probability (`HeadStep`).
//!
//! Weight matrices stay in their GGUF quantization (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`)
//! and project through [`GgufProjector`], so any family on CPU, CUDA, or Mac/Metal can load an
//! embedded GGUF MTP head without format-specific conversion.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared GGUF MTP head staged for cross-family serving integration"
    )
)]

use std::sync::Arc;

use super::{
    driver::DraftOutput,
    mtp::{HeadStep, MtpHead},
    window::Window,
};
use crate::{
    EngError,
    family::math::{dot, rms_plain, sigmoid, silu},
    family::project::{
        Projector,
        gguf::{GgufMatrix, GgufProjector},
    },
    weights::{GgufWeights, MetaValue, dequantize_into},
};

fn bad(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("GGUF MTP: {}", detail.into()))
}

/// Geometry of a single GGUF `nextn` MTP decoder layer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GgufMtpConfig {
    pub(crate) arch: String,
    pub(crate) block_index: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn_hidden: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) gated_query: bool,
    pub(crate) rope_dims: usize,
    pub(crate) rope_theta: f32,
    pub(crate) rms_eps: f32,
    pub(crate) vocab_size: usize,
}

impl GgufMtpConfig {
    /// Inspects a GGUF checkpoint header for an embedded `nextn` MTP block.
    pub(crate) fn from_weights(weights: &GgufWeights) -> Result<Self, EngError> {
        let h = weights.header();
        let arch = match h.meta("general.architecture") {
            Some(MetaValue::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err(bad("missing general.architecture")),
        };
        let u32_of = |key: &str| -> Result<usize, EngError> {
            let full = format!("{arch}.{key}");
            h.meta_u32(&full)
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .ok_or_else(|| bad(format!("missing or zero u32 metadata {full}")))
        };
        let f32_of = |key: &str, default: Option<f32>| -> Result<f32, EngError> {
            let full = format!("{arch}.{key}");
            match h.meta(&full) {
                Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
                None if default.is_some() => Ok(default.expect("checked")),
                _ => Err(bad(format!("missing or invalid f32 metadata {full}"))),
            }
        };

        let block_count = u32_of("block_count")?;
        let nextn = u32_of("nextn_predict_layers")?;
        if nextn >= block_count {
            return Err(bad(format!(
                "nextn_predict_layers ({nextn}) >= block_count ({block_count})"
            )));
        }
        let block_index = block_count - nextn;
        let hidden = u32_of("embedding_length")?;
        let ffn_hidden = u32_of("feed_forward_length")?;
        let heads_q = u32_of("attention.head_count")?;
        let heads_kv = u32_of("attention.head_count_kv")?;
        let head_dim = u32_of("attention.key_length")?;
        let value_dim = u32_of("attention.value_length")?;
        if head_dim != value_dim || !head_dim.is_multiple_of(2) || !heads_q.is_multiple_of(heads_kv)
        {
            return Err(bad("invalid MTP attention head geometry"));
        }
        let rope_dims = h
            .meta_u32(&format!("{arch}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim)
            .min(head_dim);
        let rope_theta = f32_of("rope.freq_base", Some(10_000.0))?;
        let rms_eps = f32_of("attention.layer_norm_rms_epsilon", Some(1e-6))?;

        let q_name = format!("blk.{block_index}.attn_q.weight");
        let q_tensor = h
            .tensor(&q_name)
            .ok_or_else(|| bad(format!("missing {q_name}")))?;
        if q_tensor.dims().len() != 2 || q_tensor.dims()[0] as usize != hidden {
            return Err(bad(format!("invalid {q_name} dimensions")));
        }
        let q_out = q_tensor.dims()[1] as usize;
        let plain_q = heads_q * head_dim;
        let gated_query = if q_out == 2 * plain_q {
            true
        } else if q_out == plain_q {
            false
        } else {
            return Err(bad(format!(
                "{q_name} output width {q_out} is neither {plain_q} nor {}",
                2 * plain_q
            )));
        };

        let vocab_size = match h.tensor("output.weight") {
            Some(t) if t.dims().len() == 2 => t.dims()[1] as usize,
            _ => match h.meta("tokenizer.ggml.tokens") {
                Some(MetaValue::Array(arr)) if arr.len > 0 => arr.len as usize,
                _ => return Err(bad("unable to determine MTP vocab_size")),
            },
        };

        Ok(Self {
            arch,
            block_index,
            hidden,
            ffn_hidden,
            heads_q,
            heads_kv,
            head_dim,
            gated_query,
            rope_dims,
            rope_theta,
            rms_eps,
            vocab_size,
        })
    }
}

struct MtpBlockWeights {
    eh_proj: GgufMatrix,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    attn_q: GgufMatrix,
    attn_k: GgufMatrix,
    attn_v: GgufMatrix,
    attn_o: GgufMatrix,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    post_norm: Vec<f32>,
    ffn_gate: GgufMatrix,
    ffn_up: GgufMatrix,
    ffn_down: GgufMatrix,
}

fn load_vec(weights: &GgufWeights, name: &str, expected: usize) -> Result<Vec<f32>, EngError> {
    let (ty, raw) = weights.read_tensor(name)?;
    let mut out = vec![0.0f32; expected];
    dequantize_into(ty, &raw, &mut out)?;
    Ok(out)
}

fn load_matrix(
    weights: &GgufWeights,
    name: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<GgufMatrix, EngError> {
    let t = weights
        .header()
        .tensor(name)
        .ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if t.dims() != [in_dim as u64, out_dim as u64] {
        return Err(bad(format!(
            "tensor {name} dims {:?} != [{in_dim}, {out_dim}]",
            t.dims()
        )));
    }
    GgufMatrix::new(weights.header(), name, out_dim, in_dim)
}

/// Model-agnostic GGUF `nextn` MTP head executing through [`GgufProjector`] + [`DraftOutput`].
pub(crate) struct GgufMtpHead<O> {
    config: GgufMtpConfig,
    projector: GgufProjector,
    block: MtpBlockWeights,
    output: O,
    /// Committed KV cache (`[pos][heads_kv * head_dim]`) of the MTP attention layer.
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    /// Speculative KV entries appended during the current `begin()`..`commit()` chain.
    draft_k: Vec<Vec<f32>>,
    draft_v: Vec<Vec<f32>>,
    /// Target's final hidden row for the last committed position (updated by the target executor).
    committed_hidden: Vec<f32>,
    /// Rolling hidden state advanced across chained `step()` calls.
    chain_hidden: Vec<f32>,
    /// Committed positions already reflected in `kv_k`/`kv_v`.
    committed_pos: usize,
}

impl<O: DraftOutput> GgufMtpHead<O> {
    /// Opens and validates the embedded `nextn` MTP block of `weights`.
    pub(crate) fn open(weights: Arc<GgufWeights>, output: O) -> Result<Self, EngError> {
        let config = GgufMtpConfig::from_weights(&weights)?;
        let stem = format!("blk.{}", config.block_index);
        let h = config.hidden;
        let q_out = if config.gated_query {
            2 * config.heads_q * config.head_dim
        } else {
            config.heads_q * config.head_dim
        };
        let kv_out = config.heads_kv * config.head_dim;

        let opt_vec = |name: &str, expected: usize| -> Result<Option<Vec<f32>>, EngError> {
            if weights.header().tensor(name).is_some() {
                Ok(Some(load_vec(&weights, name, expected)?))
            } else {
                Ok(None)
            }
        };

        let block = MtpBlockWeights {
            eh_proj: load_matrix(&weights, &format!("{stem}.nextn.eh_proj.weight"), 2 * h, h)?,
            enorm: load_vec(&weights, &format!("{stem}.nextn.enorm.weight"), h)?,
            hnorm: load_vec(&weights, &format!("{stem}.nextn.hnorm.weight"), h)?,
            shared_head_norm: load_vec(
                &weights,
                &format!("{stem}.nextn.shared_head_norm.weight"),
                h,
            )?,
            attn_norm: load_vec(&weights, &format!("{stem}.attn_norm.weight"), h)?,
            attn_q: load_matrix(&weights, &format!("{stem}.attn_q.weight"), h, q_out)?,
            attn_k: load_matrix(&weights, &format!("{stem}.attn_k.weight"), h, kv_out)?,
            attn_v: load_matrix(&weights, &format!("{stem}.attn_v.weight"), h, kv_out)?,
            attn_o: load_matrix(
                &weights,
                &format!("{stem}.attn_output.weight"),
                config.heads_q * config.head_dim,
                h,
            )?,
            attn_q_norm: opt_vec(&format!("{stem}.attn_q_norm.weight"), config.head_dim)?,
            attn_k_norm: opt_vec(&format!("{stem}.attn_k_norm.weight"), config.head_dim)?,
            post_norm: load_vec(&weights, &format!("{stem}.post_attention_norm.weight"), h)?,
            ffn_gate: load_matrix(
                &weights,
                &format!("{stem}.ffn_gate.weight"),
                h,
                config.ffn_hidden,
            )?,
            ffn_up: load_matrix(
                &weights,
                &format!("{stem}.ffn_up.weight"),
                h,
                config.ffn_hidden,
            )?,
            ffn_down: load_matrix(
                &weights,
                &format!("{stem}.ffn_down.weight"),
                config.ffn_hidden,
                h,
            )?,
        };
        let projector = GgufProjector::new(weights);
        Ok(Self {
            committed_hidden: vec![0.0; h],
            chain_hidden: vec![0.0; h],
            config,
            projector,
            block,
            output,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            draft_k: Vec::new(),
            draft_v: Vec::new(),
            committed_pos: 0,
        })
    }

    pub(crate) fn config(&self) -> &GgufMtpConfig {
        &self.config
    }

    /// Updates the committed hidden state supplied by the target trunk after prefill or commit.
    pub(crate) fn set_committed_hidden(&mut self, hidden: &[f32]) -> Result<(), EngError> {
        if hidden.len() != self.config.hidden {
            return Err(bad(format!(
                "committed hidden length {} != {}",
                hidden.len(),
                self.config.hidden
            )));
        }
        self.committed_hidden.copy_from_slice(hidden);
        Ok(())
    }

    /// Clears the MTP KV cache on session reset.
    pub(crate) fn reset(&mut self) {
        self.kv_k.clear();
        self.kv_v.clear();
        self.draft_k.clear();
        self.draft_v.clear();
        self.committed_hidden.fill(0.0);
        self.chain_hidden.fill(0.0);
        self.committed_pos = 0;
    }

    /// Runs one step of the single-layer MTP transformer block at `pos`, returning the new
    /// post-block hidden state and appending the step's K/V into `draft_k`/`draft_v`.
    fn forward_one(
        &mut self,
        token: u32,
        hidden_in: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, EngError> {
        let c = &self.config;
        let h = c.hidden;
        let emb = self.output.embedding(token)?;
        if emb.len() != h {
            return Err(bad(format!("embedding length {} != {h}", emb.len())));
        }
        let mut concat = Vec::with_capacity(2 * h);
        concat.extend_from_slice(&rms_plain(&emb, &self.block.enorm, c.rms_eps)?);
        concat.extend_from_slice(&rms_plain(hidden_in, &self.block.hnorm, c.rms_eps)?);
        let mut resid = self.projector.linear(&self.block.eh_proj, &concat)?;

        // Attention half
        let normed = rms_plain(&resid, &self.block.attn_norm, c.rms_eps)?;
        let q_raw = self.projector.linear(&self.block.attn_q, &normed)?;
        let mut k_row = self.projector.linear(&self.block.attn_k, &normed)?;
        let v_row = self.projector.linear(&self.block.attn_v, &normed)?;

        let hd = c.head_dim;
        let mut q_row = vec![0.0f32; c.heads_q * hd];
        let mut gate_row = vec![0.0f32; c.heads_q * hd];
        if c.gated_query {
            for head in 0..c.heads_q {
                let src = head * 2 * hd;
                q_row[head * hd..(head + 1) * hd].copy_from_slice(&q_raw[src..src + hd]);
                gate_row[head * hd..(head + 1) * hd]
                    .copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
            }
        } else {
            q_row.copy_from_slice(&q_raw);
        }

        if let Some(qn) = &self.block.attn_q_norm {
            for head in 0..c.heads_q {
                let norm = rms_plain(&q_row[head * hd..(head + 1) * hd], qn, c.rms_eps)?;
                q_row[head * hd..(head + 1) * hd].copy_from_slice(&norm);
            }
        }
        if let Some(kn) = &self.block.attn_k_norm {
            for head in 0..c.heads_kv {
                let norm = rms_plain(&k_row[head * hd..(head + 1) * hd], kn, c.rms_eps)?;
                k_row[head * hd..(head + 1) * hd].copy_from_slice(&norm);
            }
        }

        apply_partial_rope(&mut q_row, c.heads_q, hd, c.rope_dims, pos, c.rope_theta);
        apply_partial_rope(&mut k_row, c.heads_kv, hd, c.rope_dims, pos, c.rope_theta);

        self.draft_k.push(k_row);
        self.draft_v.push(v_row);

        let total_kv = self.kv_k.len() + self.draft_k.len();
        let gqa = c.heads_q / c.heads_kv;
        let inv_sqrt_d = (hd as f32).sqrt().recip();
        let mut attn_ctx = vec![0.0f32; c.heads_q * hd];
        let mut scores = vec![0.0f32; total_kv];

        for head in 0..c.heads_q {
            let qh = &q_row[head * hd..(head + 1) * hd];
            let kv_off = (head / gqa) * hd;
            let mut max_s = f32::NEG_INFINITY;
            for (t, s) in scores.iter_mut().enumerate() {
                let k_vec = if t < self.kv_k.len() {
                    &self.kv_k[t]
                } else {
                    &self.draft_k[t - self.kv_k.len()]
                };
                let sc = dot(qh, &k_vec[kv_off..kv_off + hd])? * inv_sqrt_d;
                *s = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let dst = &mut attn_ctx[head * hd..(head + 1) * hd];
            for (t, &w) in scores.iter().enumerate() {
                let v_vec = if t < self.kv_v.len() {
                    &self.kv_v[t]
                } else {
                    &self.draft_v[t - self.kv_v.len()]
                };
                let p = w / sum;
                for (d, &vv) in dst.iter_mut().zip(&v_vec[kv_off..kv_off + hd]) {
                    *d += p * vv;
                }
            }
            if c.gated_query {
                let gh = &gate_row[head * hd..(head + 1) * hd];
                for (d, &g) in dst.iter_mut().zip(gh) {
                    *d *= sigmoid(g);
                }
            }
        }

        let attn_out = self.projector.linear(&self.block.attn_o, &attn_ctx)?;
        for (r, a) in resid.iter_mut().zip(attn_out) {
            *r += a;
        }

        // FFN half
        let ffn_in = rms_plain(&resid, &self.block.post_norm, c.rms_eps)?;
        let gate = self.projector.linear(&self.block.ffn_gate, &ffn_in)?;
        let up = self.projector.linear(&self.block.ffn_up, &ffn_in)?;
        let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        let ffn_out = self.projector.linear(&self.block.ffn_down, &act)?;
        for (r, f) in resid.iter_mut().zip(ffn_out) {
            *r += f;
        }
        Ok(resid)
    }
}

impl<O: DraftOutput> MtpHead for GgufMtpHead<O> {
    fn begin(&mut self) -> Result<(), EngError> {
        self.draft_k.clear();
        self.draft_v.clear();
        self.chain_hidden.copy_from_slice(&self.committed_hidden);
        Ok(())
    }

    fn step(&mut self, previous: u32) -> Result<HeadStep, EngError> {
        let pos = self.committed_pos + self.draft_k.len();
        let hidden_in = self.chain_hidden.clone();
        let next_hidden = self.forward_one(previous, &hidden_in, pos)?;
        let head_in = rms_plain(
            &next_hidden,
            &self.block.shared_head_norm,
            self.config.rms_eps,
        )?;
        if let Some((token, probability)) = self.output.project_top1_prob(&head_in)? {
            self.chain_hidden = next_hidden;
            return Ok(HeadStep { token, probability });
        }
        let logits = self.output.project(&head_in)?;
        if logits.is_empty() {
            return Err(bad("target output head returned empty logits"));
        }
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        let denom: f32 = logits.iter().map(|&v| (v - best_val).exp()).sum();
        let prob = if denom > 0.0 && denom.is_finite() {
            (1.0 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.chain_hidden = next_hidden;
        Ok(HeadStep {
            token: best_id as u32,
            probability: prob,
        })
    }

    fn commit(&mut self, _window: &Window, kept_rows: usize) -> Result<(), EngError> {
        // Keep at most the accepted draft steps' KV entries and discard the rejected tail.
        let keep_drafts = kept_rows.saturating_sub(1).min(self.draft_k.len());
        self.kv_k.extend(self.draft_k.drain(..keep_drafts));
        self.kv_v.extend(self.draft_v.drain(..keep_drafts));
        self.draft_k.clear();
        self.draft_v.clear();
        self.committed_pos = self.kv_k.len();
        Ok(())
    }
}

fn apply_partial_rope(
    row: &mut [f32],
    heads: usize,
    head_dim: usize,
    rope_dims: usize,
    pos: usize,
    theta: f32,
) {
    let half = rope_dims / 2;
    if half == 0 {
        return;
    }
    let half_f = half as f32;
    for head in 0..heads {
        let slice = &mut row[head * head_dim..(head + 1) * head_dim];
        for j in 0..half {
            let angle = pos as f32 * theta.powf(-(j as f32) / half_f);
            let (s, c) = angle.sin_cos();
            let (a, b) = (slice[j], slice[half + j]);
            slice[j] = a * c - b * s;
            slice[half + j] = b * c + a * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::speculate::driver::Drafter;
    use crate::family::speculate::mtp::{ChainSettings, MtpDrafter};
    use crate::weights::GgufLimits;
    use std::path::Path;

    struct FakeOutput {
        hidden: usize,
        vocab: usize,
    }

    impl DraftOutput for FakeOutput {
        fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
            Ok((0..self.hidden)
                .map(|i| ((token as usize + i) % 7) as f32 * 0.1)
                .collect())
        }
        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            Ok((0..self.vocab)
                .map(|v| hidden[v % hidden.len()] + v as f32 * 0.01)
                .collect())
        }
    }

    fn write_synthetic_mtp_gguf() -> tempfile::NamedTempFile {
        // Build a minimal valid GGUF v3 file containing a 2-block arch where block 1 is the MTP block.
        let mut bytes = Vec::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let push_f32 = |buf: &mut Vec<u8>, v: f32| buf.extend_from_slice(&v.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            push_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            push_u32(buf, 8);
            push_str(buf, v);
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            push_u32(buf, 4);
            push_u32(buf, v);
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            push_str(buf, k);
            push_u32(buf, 6);
            push_f32(buf, v);
        };

        let h: u64 = 4;
        let ffn: u64 = 4;
        let hd: u64 = 4;
        let vocab: u64 = 8;

        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "output.weight",
                vec![h, vocab],
                vec![0.1; (h * vocab) as usize],
            ),
            (
                "blk.1.nextn.eh_proj.weight",
                vec![2 * h, h],
                vec![0.1; (2 * h * h) as usize],
            ),
            ("blk.1.nextn.enorm.weight", vec![h], vec![1.0; h as usize]),
            ("blk.1.nextn.hnorm.weight", vec![h], vec![1.0; h as usize]),
            (
                "blk.1.nextn.shared_head_norm.weight",
                vec![h],
                vec![1.0; h as usize],
            ),
            ("blk.1.attn_norm.weight", vec![h], vec![1.0; h as usize]),
            (
                "blk.1.attn_q.weight",
                vec![h, 2 * hd],
                vec![0.1; (h * 2 * hd) as usize],
            ),
            (
                "blk.1.attn_k.weight",
                vec![h, hd],
                vec![0.1; (h * hd) as usize],
            ),
            (
                "blk.1.attn_v.weight",
                vec![h, hd],
                vec![0.1; (h * hd) as usize],
            ),
            (
                "blk.1.attn_output.weight",
                vec![hd, h],
                vec![0.1; (hd * h) as usize],
            ),
            ("blk.1.attn_q_norm.weight", vec![hd], vec![1.0; hd as usize]),
            ("blk.1.attn_k_norm.weight", vec![hd], vec![1.0; hd as usize]),
            (
                "blk.1.post_attention_norm.weight",
                vec![h],
                vec![1.0; h as usize],
            ),
            (
                "blk.1.ffn_gate.weight",
                vec![h, ffn],
                vec![0.1; (h * ffn) as usize],
            ),
            (
                "blk.1.ffn_up.weight",
                vec![h, ffn],
                vec![0.1; (h * ffn) as usize],
            ),
            (
                "blk.1.ffn_down.weight",
                vec![ffn, h],
                vec![0.1; (ffn * h) as usize],
            ),
        ];

        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, tensors.len() as u64);
        push_u64(&mut bytes, 11);

        push_kv_str(&mut bytes, "general.architecture", "test_mtp");
        push_kv_u32(&mut bytes, "test_mtp.block_count", 2);
        push_kv_u32(&mut bytes, "test_mtp.nextn_predict_layers", 1);
        push_kv_u32(&mut bytes, "test_mtp.embedding_length", h as u32);
        push_kv_u32(&mut bytes, "test_mtp.feed_forward_length", ffn as u32);
        push_kv_u32(&mut bytes, "test_mtp.attention.head_count", 1);
        push_kv_u32(&mut bytes, "test_mtp.attention.head_count_kv", 1);
        push_kv_u32(&mut bytes, "test_mtp.attention.key_length", hd as u32);
        push_kv_u32(&mut bytes, "test_mtp.attention.value_length", hd as u32);
        push_kv_f32(&mut bytes, "test_mtp.rope.freq_base", 10_000.0);
        push_kv_f32(
            &mut bytes,
            "test_mtp.attention.layer_norm_rms_epsilon",
            1e-6,
        );

        let mut offset: u64 = 0;
        let mut payloads = Vec::new();
        for (name, dims, vals) in &tensors {
            push_str(&mut bytes, name);
            push_u32(&mut bytes, dims.len() as u32);
            for &d in dims {
                push_u64(&mut bytes, d);
            }
            push_u32(&mut bytes, 0); // F32
            push_u64(&mut bytes, offset);
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let padded = (raw.len() + 31) & !31;
            raw.resize(padded, 0);
            offset += padded as u64;
            payloads.push(raw);
        }
        let header_pad = (bytes.len() + 31) & !31;
        bytes.resize(header_pad, 0);
        for raw in payloads {
            bytes.extend_from_slice(&raw);
        }

        let mut file = tempfile::NamedTempFile::new().expect("temp gguf");
        std::io::Write::write_all(&mut file, &bytes).expect("write");
        file
    }

    #[test]
    fn gguf_mtp_head_drafts_chains_and_commits_kv_cleanly() {
        let file = write_synthetic_mtp_gguf();
        let weights = Arc::new(
            GgufWeights::open_any_type(
                file.path(),
                GgufLimits {
                    max_header_bytes: 1 << 20,
                    max_tensor_bytes: 1 << 20,
                },
                None,
            )
            .expect("open"),
        );
        let mut head = GgufMtpHead::open(
            weights,
            FakeOutput {
                hidden: 4,
                vocab: 8,
            },
        )
        .expect("open mtp head");
        assert!(head.config().gated_query);
        head.set_committed_hidden(&[0.2, 0.3, 0.4, 0.5])
            .expect("hidden");

        let mut drafter = MtpDrafter::new(
            head,
            ChainSettings {
                ceiling: 3,
                dynamic: false,
                confidence: 0.4,
            },
        );
        let proposal = drafter.propose(&[1, 2], 3).expect("propose");
        assert_eq!(proposal.tokens.len(), 3);
        assert_eq!(proposal.scores.len(), 3);
        let window = Window::new(2, proposal.tokens, proposal.scores);
        let accepted = crate::family::speculate::accept::Accepted {
            tokens: vec![0, 1, 2], // 2 drafts accepted + 1 bonus
            stopped: false,
        };
        drafter.observe(&window, &accepted).expect("observe");
    }

    #[test]
    fn gguf_mtp_head_uses_project_top1_prob_fast_path() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct FastTop1Output {
            project_calls: Arc<AtomicUsize>,
            top1_calls: Arc<AtomicUsize>,
        }
        impl DraftOutput for FastTop1Output {
            fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
                Ok(vec![(token as f32 + 1.0) * 0.1; 4])
            }
            fn project(&self, _hidden: &[f32]) -> Result<Vec<f32>, EngError> {
                self.project_calls.fetch_add(1, Ordering::Relaxed);
                panic!("full logits project must not run when project_top1_prob returns Some");
            }
            fn project_top1_prob(&self, _hidden: &[f32]) -> Result<Option<(u32, f32)>, EngError> {
                self.top1_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some((5, 0.75)))
            }
        }
        let file = write_synthetic_mtp_gguf();
        let weights = Arc::new(
            GgufWeights::open_any_type(
                file.path(),
                GgufLimits {
                    max_header_bytes: 1 << 20,
                    max_tensor_bytes: 1 << 20,
                },
                None,
            )
            .expect("open"),
        );
        let project_calls = Arc::new(AtomicUsize::new(0));
        let top1_calls = Arc::new(AtomicUsize::new(0));
        let mut head = GgufMtpHead::open(
            weights,
            FastTop1Output {
                project_calls: Arc::clone(&project_calls),
                top1_calls: Arc::clone(&top1_calls),
            },
        )
        .expect("open mtp head");
        head.set_committed_hidden(&[0.2, 0.3, 0.4, 0.5])
            .expect("hidden");
        let mut drafter = MtpDrafter::new(
            head,
            ChainSettings {
                ceiling: 2,
                dynamic: false,
                confidence: 0.4,
            },
        );
        let proposal = drafter.propose(&[1, 2], 2).expect("propose");
        let want_score = crate::family::speculate::calibrator::confidence_score(0.75);
        assert_eq!(proposal.tokens, vec![5, 5]);
        assert_eq!(proposal.scores, vec![want_score, want_score]);
        assert_eq!(top1_calls.load(Ordering::Relaxed), 2);
        assert_eq!(project_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[ignore = "requires SENSENOVA_GGUF pointing to SenseNova-Loop-9B GGUF"]
    fn opens_real_sensenova_loop_mtp_block() {
        let path = std::env::var_os("SENSENOVA_GGUF")
            .expect("set SENSENOVA_GGUF to SenseNova-Loop-9B GGUF");
        let weights = Arc::new(
            GgufWeights::open_any_type(
                Path::new(&path),
                GgufLimits {
                    max_header_bytes: 64 << 20,
                    max_tensor_bytes: 8 << 30,
                },
                None,
            )
            .expect("open sensenova"),
        );
        let cfg = GgufMtpConfig::from_weights(&weights).expect("parse mtp config");
        assert_eq!(cfg.block_index, 56);
        assert_eq!(cfg.hidden, 4096);
        assert!(cfg.gated_query);
        let head = GgufMtpHead::open(
            weights,
            FakeOutput {
                hidden: cfg.hidden,
                vocab: cfg.vocab_size,
            },
        )
        .expect("open real sensenova mtp head");
        assert_eq!(head.config().block_index, 56);
    }
}
