//! Portable FP32 DFlash2 forward pass and [`Drafter`] implementation.
//!
//! Row-major batches; GGUF's first dimension is contiguous. All shapes are driven by
//! [`Dflash2Config`], so the same implementation serves any target family on CPU, CUDA, or
//! Mac/Metal through [`TargetConditioning`].

use super::{Dflash2Config, Dflash2Drafter, bad};
use crate::{
    EngError,
    family::speculate::{
        accept::Accepted,
        driver::{Drafter, Proposal, TargetConditioning},
        window::Window,
    },
    weights::GgufWeights,
};

/// Greedy anchor and the selector's scored shortlist at one draft position.
pub(crate) type Selection = (usize, Vec<(usize, f32)>);

pub(super) type Rows = Vec<Vec<f32>>;

impl Drafter for Dflash2Drafter {
    fn propose(&mut self, _: &[u32], _: usize) -> Result<Proposal, EngError> {
        Ok(Proposal::default())
    }

    fn propose_conditioned(
        &mut self,
        history: &[u32],
        room: usize,
        ctx: Option<TargetConditioning<'_>>,
    ) -> Result<Proposal, EngError> {
        let (Some(ctx), Some((&anchor, committed))) = (ctx, history.split_last()) else {
            return Ok(Proposal::default());
        };
        if room == 0 || committed.is_empty() {
            return Ok(Proposal::default());
        }
        let c = &self.config;
        if anchor as usize >= c.vocab_size || committed.len() != ctx.features.len() {
            return Err(bad("target conditioning mismatch"));
        }
        let max_ctx = c.sliding_window.saturating_sub(1);
        let start = committed.len().saturating_sub(max_ctx);
        let taps: Rows = ctx.features[start..].iter().map(|r| r.to_vec()).collect();
        if taps.iter().any(|r| r.len() != c.tap_width()) {
            return Err(bad(format!(
                "target feature width mismatch (expected {})",
                c.tap_width()
            )));
        }
        let mut noise = vec![ctx.output.embedding(c.mask_token_id)?; c.block_size];
        noise[0] = ctx.output.embedding(anchor)?;
        let block = Block {
            weights: &self.weights,
            config: c,
        };
        let hidden = block.hidden(&taps, &noise, start)?;
        let selected = block.select(&hidden, anchor as usize, |r| ctx.output.project(r))?;
        Ok(Proposal {
            tokens: selected
                .into_iter()
                .take(room)
                .map(|(id, _)| id as u32)
                .collect(),
            scores: Vec::new(),
        })
    }

    fn observe(&mut self, _: &Window, _: &Accepted) -> Result<(), EngError> {
        Ok(())
    }
}

pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sums = [0.0f32; 8];
    let (a, ar) = x.as_chunks::<8>();
    let (b, br) = y.as_chunks::<8>();
    for (a, b) in a.iter().zip(b) {
        for k in 0..8 {
            sums[k] += a[k] * b[k];
        }
    }
    sums.into_iter().sum::<f32>() + ar.iter().zip(br).map(|(a, b)| a * b).sum::<f32>()
}

fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (a, b) in x.iter_mut().zip(w) {
        *a *= scale * b;
    }
}

pub(super) struct Block<'a> {
    pub(super) weights: &'a GgufWeights,
    pub(super) config: &'a Dflash2Config,
}

impl Block<'_> {
    fn values(&self, name: &str) -> Result<Vec<f32>, EngError> {
        let (ty, bytes) = self.weights.read_tensor(name)?;
        crate::weights::dequantize(ty, &bytes)
    }

    fn code(&self, name: &str, id: usize) -> Result<Vec<f32>, EngError> {
        let t = self
            .weights
            .header()
            .tensor(name)
            .ok_or_else(|| bad("missing selector codebook"))?;
        let ty = t.ggml_type();
        let rank = self.config.selector_rank as u64;
        let stride = rank / ty.block_elems() * ty.block_bytes();
        let mut bytes = vec![0u8; stride as usize];
        self.weights
            .read_range(name, id as u64 * stride, &mut bytes)?;
        crate::weights::dequantize(ty, &bytes)
    }

    fn linear(&self, x: &Rows, name: &str) -> Result<Rows, EngError> {
        let w = self.values(name)?;
        Ok(x.iter()
            .map(|r| w.chunks_exact(r.len()).map(|row| dot(row, r)).collect())
            .collect())
    }

    fn norms(&self, x: &mut Rows, name: &str) -> Result<(), EngError> {
        let w = self.values(name)?;
        let eps = self.config.rms_eps;
        for r in x {
            for chunk in r.chunks_exact_mut(w.len()) {
                rms_norm(chunk, &w, eps);
            }
        }
        Ok(())
    }

    fn attention(
        &self,
        layer: usize,
        prefix: &str,
        x: &Rows,
        ctx: &Rows,
        start: usize,
    ) -> Result<Rows, EngError> {
        let c = self.config;
        let both: Rows = ctx.iter().chain(x).cloned().collect();
        let mut q = self.linear(x, &format!("{prefix}.attn_q.weight"))?;
        let mut k = self.linear(&both, &format!("{prefix}.attn_k.weight"))?;
        let v = self.linear(&both, &format!("{prefix}.attn_v.weight"))?;
        self.norms(&mut q, &format!("{prefix}.attn_q_norm.weight"))?;
        self.norms(&mut k, &format!("{prefix}.attn_k_norm.weight"))?;
        rope(&mut q, start + ctx.len(), c.head_dim, c.rope_theta);
        rope(&mut k, start, c.head_dim, c.rope_theta);

        let hd = c.head_dim;
        let gqa = c.heads_q / c.heads_kv;
        let inv_sqrt_d = (hd as f32).sqrt().recip();
        let sliding = c.sliding_window_pattern[layer];
        let mut out = vec![vec![0.0f32; c.q_width()]; x.len()];
        for (i, row) in q.iter().enumerate() {
            let q_pos = ctx.len() + i;
            for (h, q_head) in row.chunks_exact(hd).enumerate() {
                let kv_start = (h / gqa) * hd;
                let kv_range = kv_start..kv_start + hd;
                let mut scores: Vec<f32> = k
                    .iter()
                    .enumerate()
                    .map(|(j, k_row)| {
                        let allowed = (!c.causal || j <= q_pos)
                            && (!sliding || j.abs_diff(q_pos) < c.sliding_window);
                        if allowed {
                            dot(q_head, &k_row[kv_range.clone()]) * inv_sqrt_d
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                    .collect();
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                }
                let denom = scores.iter().sum::<f32>();
                let dst_slice = &mut out[i][h * hd..(h + 1) * hd];
                for (s, v_row) in scores.iter().zip(&v) {
                    let weight = *s / denom;
                    for (dst, val) in dst_slice.iter_mut().zip(&v_row[kv_range.clone()]) {
                        *dst += weight * val;
                    }
                }
            }
        }
        self.linear(&out, &format!("{prefix}.attn_output.weight"))
    }

    pub(super) fn hidden(&self, taps: &Rows, noise: &Rows, start: usize) -> Result<Rows, EngError> {
        let mut ctx = self.linear(taps, "fc.weight")?;
        self.norms(&mut ctx, "enc.output_norm.weight")?;
        let mut x = noise.clone();
        let c = self.config;
        for i in 0..c.block_count {
            let p = format!("blk.{i}");
            for op in ["attn", "ffn"] {
                let prefix = format!("{p}.{op}");
                let mut y = x.clone();
                self.norms(&mut y, &format!("{prefix}_norm.weight"))?;
                let d = self.linear(&y, &format!("{prefix}_conv_proj.weight"))?;
                let base = self.values(&format!("{prefix}_conv_base"))?;
                let a = conv(&y, &d, &base, 0, c);
                let b = if op == "attn" {
                    self.attention(i, &p, &a, &ctx, start)?
                } else {
                    let mut gate = self.linear(&a, &format!("{p}.ffn_gate.weight"))?;
                    let up = self.linear(&a, &format!("{p}.ffn_up.weight"))?;
                    for (g, u) in gate.iter_mut().flatten().zip(up.iter().flatten()) {
                        *g = *g / (1.0 + (-*g).exp()) * u;
                    }
                    self.linear(&gate, &format!("{p}.ffn_down.weight"))?
                };
                for (r, v) in x
                    .iter_mut()
                    .flatten()
                    .zip(conv(&b, &d, &base, 1, c).into_iter().flatten())
                {
                    *r += v;
                }
            }
        }
        self.norms(&mut x, "output_norm.weight")?;
        Ok(x)
    }

    pub(super) fn select(
        &self,
        x: &Rows,
        mut anchor: usize,
        project: impl Fn(&[f32]) -> Result<Vec<f32>, EngError>,
    ) -> Result<Vec<Selection>, EngError> {
        let c = self.config;
        let proj = self.linear(x, "selector_hidden.weight")?;
        let mut output = Vec::with_capacity(x.len().saturating_sub(1));
        for i in 1..x.len() {
            let mut scores: Vec<_> = project(&x[i])?.into_iter().enumerate().collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            scores.truncate(c.selector_top_k);
            let mut best = (0, f32::NEG_INFINITY);
            let prev = self.code("selector_predecessor.weight", anchor)?;
            for (id, s) in &mut scores {
                let next = self.code("selector_successor.weight", *id)?;
                let correction: f32 = (0..c.selector_rank)
                    .map(|k| proj[i][k] * prev[k] * next[k])
                    .sum();
                *s = match c.softcap {
                    Some(cap) => cap * ((*s + correction) / cap).tanh(),
                    None => *s + correction,
                };
                if *s > best.1 {
                    best = (*id, *s);
                }
            }
            anchor = best.0;
            output.push((anchor, scores));
        }
        Ok(output)
    }
}

fn rope(rows: &mut Rows, start: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    let half_f = half as f32;
    for (t, row) in rows.iter_mut().enumerate() {
        for h in row.chunks_exact_mut(head_dim) {
            for j in 0..half {
                let angle = (t + start) as f32 * theta.powf(-(j as f32) / half_f);
                let (s, c) = angle.sin_cos();
                let (a, b) = (h[j], h[half + j]);
                h[j] = a * c - b * s;
                h[half + j] = b * c + a * s;
            }
        }
    }
}

fn conv(x: &Rows, d: &Rows, b: &[f32], side: usize, c: &Dflash2Config) -> Rows {
    let mut y = x.clone();
    let hidden = c.hidden;
    let ck = c.conv_kernel_size;
    let groups = c.conv_groups();
    let group_size = c.conv_group_size;
    for (i, row) in y.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = 0.0;
            let max_tap = (ck - 1).min(i);
            for tap in 0..=max_tap {
                let k = ck * side + tap;
                *v += (b[k * hidden + j] + d[i][k * groups + j / group_size]) * x[i - tap][j];
            }
        }
    }
    y
}
