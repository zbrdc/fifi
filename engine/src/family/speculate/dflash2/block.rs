//! Portable FP32 DFlash2 forward pass, incremental KV cache, and [`Drafter`] implementation.
//!
//! The batches are row-major. GGUF's first dimension is contiguous. All shapes are driven by
//! [`Dflash2Config`], so the same implementation serves any target family on CPU, CUDA,
//! or Mac/Metal through [`TargetConditioning`] and [`Dflash2Accelerator`].

use std::collections::{HashMap, VecDeque};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use std::sync::Arc;

use super::{Dflash2Config, Dflash2Drafter, bad};
use crate::{
    EngError,
    family::speculate::{
        accept::Accepted,
        driver::{DraftOutput, Drafter, Proposal, TargetConditioning},
        window::Window,
    },
    weights::GgufWeights,
};

/// Greedy anchor and the selector's scored shortlist at one draft position.
pub(crate) type Selection = (usize, Vec<(usize, f32)>);

pub(super) type Rows = Vec<Vec<f32>>;

/// Backend seam for accelerating DFlash2 linear projections (e.g. Metal/Mac GEMV or custom host).
pub(crate) trait Dflash2Accelerator {
    /// Projects `rows` (`[batch, in_dim]`) through the named GGUF weight matrix (`[in_dim, out_dim]`).
    fn project(&mut self, name: &str, rows: &Rows) -> Result<Rows, EngError>;
}

#[derive(Default)]
struct LayerKv {
    k: VecDeque<Vec<f32>>,
    v: VecDeque<Vec<f32>>,
}

/// Incremental per-layer committed K/V cache across CPU, Metal/Mac, and CUDA.
///
/// Target conditioning enters each DFlash2 block exclusively through
/// `fc -> enc.output_norm -> attn_k/attn_v`. Thus caching post-norm/post-RoPE `k` and `v` per layer
/// is bit-for-bit identical to recomputing all committed rows. The cache reduces per-step work from
/// O(context) to O(accepted).
pub(super) struct CachedDraftKv {
    layers: Vec<LayerKv>,
    start: usize,
    through: usize,
    head_fingerprint: u64,
    tail_fingerprint: u64,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    lineage: Option<Arc<()>>,
}

impl CachedDraftKv {
    pub(super) fn new(block_count: usize) -> Self {
        Self {
            layers: (0..block_count).map(|_| LayerKv::default()).collect(),
            start: 0,
            through: 0,
            head_fingerprint: 0,
            tail_fingerprint: 0,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: None,
        }
    }

    pub(super) fn invalidate(&mut self) {
        for layer in &mut self.layers {
            layer.k.clear();
            layer.v.clear();
        }
        self.start = 0;
        self.through = 0;
        self.head_fingerprint = 0;
        self.tail_fingerprint = 0;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.lineage = None;
        }
    }

    #[cfg(test)]
    pub(super) fn cached_range(&self) -> (usize, usize) {
        (self.start, self.through)
    }

    fn is_valid_prefix(&self, ctx: &TargetConditioning<'_>, new_start: usize) -> bool {
        if self.through == 0 || self.through > ctx.features.len() || self.start > new_start {
            return false;
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self
            .lineage
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, ctx.lineage))
        {
            return false;
        }
        if new_start >= self.through {
            return false;
        }
        row_fingerprint(&ctx.features[self.start]) == self.head_fingerprint
            && row_fingerprint(&ctx.features[self.through - 1]) == self.tail_fingerprint
    }

    fn trim_before(&mut self, new_start: usize) {
        if new_start > self.start {
            let drop_n = new_start - self.start;
            for layer in &mut self.layers {
                for _ in 0..drop_n {
                    layer.k.pop_front();
                    layer.v.pop_front();
                }
            }
            self.start = new_start;
        }
    }
}

pub(super) fn row_fingerprint(row: &[f32]) -> u64 {
    // Fast 64-bit FNV-1a over sampled + boundary words to catch rollbacks even without lineage.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let step = (row.len() / 32).max(1);
    let mut i = 0;
    while i < row.len() {
        h ^= u64::from(row[i].to_bits());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += step;
    }
    if let Some(&last) = row.last() {
        h ^= u64::from(last.to_bits());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ (row.len() as u64)
}

enum LinearEngine<'a> {
    Host,
    Accelerator(&'a mut dyn Dflash2Accelerator),
}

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
            return Err(bad(format!(
                "target conditioning mismatch (anchor={anchor}, vocab={}, committed={}, features={})",
                c.vocab_size,
                committed.len(),
                ctx.features.len()
            )));
        }
        let max_ctx = c.sliding_window.saturating_sub(1);
        let start = committed.len().saturating_sub(max_ctx);
        for row in &ctx.features[start..] {
            if row.len() != c.tap_width() {
                return Err(bad(format!(
                    "target feature width mismatch (expected {})",
                    c.tap_width()
                )));
            }
        }
        let profile = dflash2_profile_enabled();
        let t_embed = profile.then(std::time::Instant::now);
        let mask_emb = ctx.output.embedding(c.mask_token_id)?;
        let anchor_emb = ctx.output.embedding(anchor)?;
        if mask_emb.len() != c.hidden || anchor_emb.len() != c.hidden {
            return Err(bad(format!(
                "target embedding width mismatch (mask={}, anchor={}, expected {})",
                mask_emb.len(),
                anchor_emb.len(),
                c.hidden
            )));
        }
        let mut noise = vec![mask_emb; c.block_size];
        noise[0] = anchor_emb;
        let embed_ms = t_embed.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let count = room.min(c.block_size.saturating_sub(1));
        let t_all = profile.then(std::time::Instant::now);

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(device) = self.device.as_mut() {
            let cuda = ctx
                .output
                .cuda_context()
                .ok_or_else(|| bad("CUDA DFlash2 requires the target CUDA context"))?;
            let head_ms = std::cell::Cell::new(0.0f64);
            device.enqueue_hidden_and_selector(cuda, c, &ctx, &noise, start, count)?;
            let projected = device.project_draft_top_k_and_read_selector(
                c,
                count,
                c.selector_top_k,
                ctx.output,
                |ms| head_ms.set(head_ms.get() + ms),
                profile,
            )?;
            let t_after_hidden = profile.then(std::time::Instant::now);
            let block = Block {
                weights: &self.weights,
                config: c,
                preloaded: Some(&self.preloaded),
                engine: LinearEngine::Host,
                linear_ms: 0.0,
                linear_calls: 0,
            };
            let used_device_top_k = projected.top_k.is_some();
            let selected = match projected.top_k {
                Some(candidates) => block.select_from_candidates(
                    candidates,
                    &projected.selector_proj,
                    anchor as usize,
                )?,
                None => block.select_with_full_logits(
                    projected
                        .draft_hidden
                        .as_deref()
                        .expect("draft hidden read when device top-k returns None"),
                    &projected.selector_proj,
                    anchor as usize,
                    ctx.output,
                    |ms| head_ms.set(head_ms.get() + ms),
                    profile,
                )?,
            };
            if let (Some(ta), Some(th)) = (t_all, t_after_hidden) {
                let h_ms = head_ms.get();
                // On the device-handoff path, head_ms runs before th and includes the GPU wait on
                // hidden_ready; on the Ok(None) fallback, head_ms runs after th.
                let head_before_th = if used_device_top_k { h_ms } else { 0.0 };
                let hidden_ms =
                    (th.duration_since(ta).as_secs_f64() * 1000.0 - head_before_th).max(0.0);
                let total_ms = ta.elapsed().as_secs_f64() * 1000.0;
                let select_ms = (total_ms - hidden_ms - h_ms).max(0.0);
                let mode = if used_device_top_k {
                    "gpu_resident=1 device_handoff=1; head includes fwd wait"
                } else {
                    "gpu_resident=1 device_handoff=0"
                };
                eprintln!(
                    "dflash2_prof: total={total_ms:.2}ms embed={embed_ms:.2}ms hidden={hidden_ms:.2}ms ({mode}) head={h_ms:.2}ms select={select_ms:.2}ms (ctx={} count={count})",
                    ctx.features.len(),
                );
            }
            return Ok(Proposal {
                tokens: selected.into_iter().map(|(id, _)| id as u32).collect(),
                scores: Vec::new(),
            });
        }

        let engine = if let Some(accel) = self.accelerator.as_deref_mut() {
            LinearEngine::Accelerator(accel)
        } else {
            LinearEngine::Host
        };

        let mut block = Block {
            weights: &self.weights,
            config: c,
            preloaded: Some(&self.preloaded),
            engine,
            linear_ms: 0.0,
            linear_calls: 0,
        };
        let hidden = block.hidden_cached(&ctx, &noise, start, &mut self.kv_cache)?;
        let t_after_hidden = profile.then(std::time::Instant::now);
        let head_ms = std::cell::Cell::new(0.0f64);
        let selected = if hidden[..=count].len() <= 1 {
            Vec::new()
        } else {
            let draft_rows = &hidden[1..=count];
            let proj = block.linear(&draft_rows.to_vec(), "selector_hidden.weight")?;
            block.select_with_output(
                draft_rows,
                &proj,
                anchor as usize,
                ctx.output,
                |ms| head_ms.set(head_ms.get() + ms),
                profile,
            )?
        };
        if let (Some(ta), Some(th)) = (t_all, t_after_hidden) {
            let hidden_ms = th.duration_since(ta).as_secs_f64() * 1000.0;
            let total_ms = ta.elapsed().as_secs_f64() * 1000.0;
            let h_ms = head_ms.get();
            let select_ms = (total_ms - hidden_ms - h_ms).max(0.0);
            eprintln!(
                "dflash2_prof: total={total_ms:.2}ms embed={embed_ms:.2}ms hidden={hidden_ms:.2}ms (lin={:.2}ms cpu={:.2}ms calls={}) head={h_ms:.2}ms select={select_ms:.2}ms (ctx={} count={count})",
                block.linear_ms,
                (hidden_ms - block.linear_ms).max(0.0),
                block.linear_calls,
                ctx.features.len(),
            );
        }
        Ok(Proposal {
            tokens: selected.into_iter().map(|(id, _)| id as u32).collect(),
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

fn dflash2_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_DFLASH2_PROFILE").is_ok_and(|v| v == "1"))
}

pub(super) struct Block<'a> {
    pub(super) weights: &'a GgufWeights,
    pub(super) config: &'a Dflash2Config,
    preloaded: Option<&'a HashMap<String, Vec<f32>>>,
    engine: LinearEngine<'a>,
    linear_ms: f64,
    linear_calls: usize,
}

impl<'a> Block<'a> {
    #[cfg(test)]
    pub(super) fn host(weights: &'a GgufWeights, config: &'a Dflash2Config) -> Self {
        Self {
            weights,
            config,
            preloaded: None,
            engine: LinearEngine::Host,
            linear_ms: 0.0,
            linear_calls: 0,
        }
    }

    fn values(&self, name: &str) -> Result<Vec<f32>, EngError> {
        if let Some(cached) = self.preloaded.and_then(|m| m.get(name)) {
            return Ok(cached.clone());
        }
        let (ty, bytes) = self.weights.read_tensor(name)?;
        crate::weights::dequantize(ty, &bytes)
    }

    fn values_slice<'b>(
        &'b self,
        name: &str,
        owned: &'b mut Option<Vec<f32>>,
    ) -> Result<&'b [f32], EngError> {
        if let Some(cached) = self.preloaded.and_then(|m| m.get(name)) {
            return Ok(cached.as_slice());
        }
        let (ty, bytes) = self.weights.read_tensor(name)?;
        *owned = Some(crate::weights::dequantize(ty, &bytes)?);
        Ok(owned.as_deref().expect("stored above"))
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

    fn linear(&mut self, x: &Rows, name: &str) -> Result<Rows, EngError> {
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = dflash2_profile_enabled().then(std::time::Instant::now);
        let res = match &mut self.engine {
            LinearEngine::Host => {
                let w = self.values(name)?;
                Ok(x.iter()
                    .map(|r| w.chunks_exact(r.len()).map(|row| dot(row, r)).collect())
                    .collect())
            }
            LinearEngine::Accelerator(accel) => accel.project(name, x),
        };
        if let Some(t) = t0 {
            self.linear_ms += t.elapsed().as_secs_f64() * 1000.0;
            self.linear_calls += 1;
        }
        res
    }

    fn norms(&self, x: &mut Rows, name: &str) -> Result<(), EngError> {
        let mut owned = None;
        let w = self.values_slice(name, &mut owned)?;
        let eps = self.config.rms_eps;
        for r in x {
            for chunk in r.chunks_exact_mut(w.len()) {
                rms_norm(chunk, w, eps);
            }
        }
        Ok(())
    }

    fn attend_with_kv(
        &mut self,
        layer: usize,
        prefix: &str,
        x: &Rows,
        ctx_k: &VecDeque<Vec<f32>>,
        ctx_v: &VecDeque<Vec<f32>>,
        draft_pos_start: usize,
    ) -> Result<Rows, EngError> {
        let c = self.config;
        let mut q = self.linear(x, &format!("{prefix}.attn_q.weight"))?;
        let mut draft_k = self.linear(x, &format!("{prefix}.attn_k.weight"))?;
        let draft_v = self.linear(x, &format!("{prefix}.attn_v.weight"))?;
        self.norms(&mut q, &format!("{prefix}.attn_q_norm.weight"))?;
        self.norms(&mut draft_k, &format!("{prefix}.attn_k_norm.weight"))?;
        rope(&mut q, draft_pos_start, c.head_dim, c.rope_theta);
        rope(&mut draft_k, draft_pos_start, c.head_dim, c.rope_theta);

        let ctx_len = ctx_k.len();
        let total_kv = ctx_len + draft_k.len();
        let hd = c.head_dim;
        let gqa = c.heads_q / c.heads_kv;
        let inv_sqrt_d = (hd as f32).sqrt().recip();
        let sliding = c.sliding_window_pattern[layer];
        let mut out = vec![vec![0.0f32; c.q_width()]; x.len()];
        let mut scores = vec![0.0f32; total_kv];

        for (i, row) in q.iter().enumerate() {
            let q_pos = ctx_len + i;
            for (h, q_head) in row.chunks_exact(hd).enumerate() {
                let kv_start = (h / gqa) * hd;
                let kv_range = kv_start..kv_start + hd;
                let mut max_score = f32::NEG_INFINITY;
                for (j, score) in scores.iter_mut().enumerate() {
                    let allowed = (!c.causal || j <= q_pos)
                        && (!sliding || j.abs_diff(q_pos) < c.sliding_window);
                    if allowed {
                        let k_row = if j < ctx_len {
                            &ctx_k[j]
                        } else {
                            &draft_k[j - ctx_len]
                        };
                        let s = dot(q_head, &k_row[kv_range.clone()]) * inv_sqrt_d;
                        *score = s;
                        if s > max_score {
                            max_score = s;
                        }
                    } else {
                        *score = f32::NEG_INFINITY;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }
                let dst_slice = &mut out[i][h * hd..(h + 1) * hd];
                for (j, &s) in scores.iter().enumerate() {
                    let weight = s / denom;
                    let v_row = if j < ctx_len {
                        &ctx_v[j]
                    } else {
                        &draft_v[j - ctx_len]
                    };
                    for (dst, val) in dst_slice.iter_mut().zip(&v_row[kv_range.clone()]) {
                        *dst += weight * val;
                    }
                }
            }
        }
        self.linear(&out, &format!("{prefix}.attn_output.weight"))
    }

    fn hidden_cached(
        &mut self,
        ctx: &TargetConditioning<'_>,
        noise: &Rows,
        start: usize,
        cache: &mut CachedDraftKv,
    ) -> Result<Rows, EngError> {
        let committed_len = ctx.features.len();
        let new_from = if cache.is_valid_prefix(ctx, start) {
            cache.trim_before(start);
            cache.through
        } else {
            cache.invalidate();
            cache.start = start;
            start
        };

        let new_ctx = if new_from < committed_len {
            let new_taps: Rows = ctx.features[new_from..]
                .iter()
                .map(|r| r.to_vec())
                .collect();
            let mut projected = self.linear(&new_taps, "fc.weight")?;
            self.norms(&mut projected, "enc.output_norm.weight")?;
            projected
        } else {
            Vec::new()
        };

        let c = self.config;
        let mut x = noise.clone();
        for i in 0..c.block_count {
            let p = format!("blk.{i}");
            if !new_ctx.is_empty() {
                let mut new_k = self.linear(&new_ctx, &format!("{p}.attn_k.weight"))?;
                let new_v = self.linear(&new_ctx, &format!("{p}.attn_v.weight"))?;
                self.norms(&mut new_k, &format!("{p}.attn_k_norm.weight"))?;
                rope(&mut new_k, new_from, c.head_dim, c.rope_theta);
                let layer_kv = &mut cache.layers[i];
                layer_kv.k.extend(new_k);
                layer_kv.v.extend(new_v);
            }

            for op in ["attn", "ffn"] {
                let prefix = format!("{p}.{op}");
                let mut y = x.clone();
                self.norms(&mut y, &format!("{prefix}_norm.weight"))?;
                let d = self.linear(&y, &format!("{prefix}_conv_proj.weight"))?;
                let base_name = format!("{prefix}_conv_base");
                let mut owned_base = None;
                let a = {
                    let base = self.values_slice(&base_name, &mut owned_base)?;
                    conv(&y, &d, base, 0, c)
                };
                let b = if op == "attn" {
                    let layer_kv = &cache.layers[i];
                    self.attend_with_kv(i, &p, &a, &layer_kv.k, &layer_kv.v, committed_len)?
                } else {
                    let mut gate = self.linear(&a, &format!("{p}.ffn_gate.weight"))?;
                    let up = self.linear(&a, &format!("{p}.ffn_up.weight"))?;
                    for (g, u) in gate.iter_mut().flatten().zip(up.iter().flatten()) {
                        *g = *g / (1.0 + (-*g).exp()) * u;
                    }
                    self.linear(&gate, &format!("{p}.ffn_down.weight"))?
                };
                let mut owned_base2 = None;
                let base = self.values_slice(&base_name, &mut owned_base2)?;
                for (r, v) in x
                    .iter_mut()
                    .flatten()
                    .zip(conv(&b, &d, base, 1, c).into_iter().flatten())
                {
                    *r += v;
                }
            }
        }
        self.norms(&mut x, "output_norm.weight")?;

        cache.start = start;
        cache.through = committed_len;
        cache.head_fingerprint = row_fingerprint(&ctx.features[start]);
        cache.tail_fingerprint = row_fingerprint(&ctx.features[committed_len - 1]);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            cache.lineage = Some(Arc::clone(ctx.lineage));
        }
        Ok(x)
    }

    /// Cold (uncached) full forward pass over `taps` + `noise`, used by the oracle and parity tests.
    #[cfg(test)]
    pub(super) fn hidden(
        &mut self,
        taps: &Rows,
        noise: &Rows,
        start: usize,
    ) -> Result<Rows, EngError> {
        let mut ctx = self.linear(taps, "fc.weight")?;
        self.norms(&mut ctx, "enc.output_norm.weight")?;
        let mut x = noise.clone();
        let c = self.config;
        let draft_pos_start = start + ctx.len();
        for i in 0..c.block_count {
            let p = format!("blk.{i}");
            let mut ctx_k = self.linear(&ctx, &format!("{p}.attn_k.weight"))?;
            let ctx_v = self.linear(&ctx, &format!("{p}.attn_v.weight"))?;
            self.norms(&mut ctx_k, &format!("{p}.attn_k_norm.weight"))?;
            rope(&mut ctx_k, start, c.head_dim, c.rope_theta);
            let ctx_k: VecDeque<_> = ctx_k.into();
            let ctx_v: VecDeque<_> = ctx_v.into();

            for op in ["attn", "ffn"] {
                let prefix = format!("{p}.{op}");
                let mut y = x.clone();
                self.norms(&mut y, &format!("{prefix}_norm.weight"))?;
                let d = self.linear(&y, &format!("{prefix}_conv_proj.weight"))?;
                let base = self.values(&format!("{prefix}_conv_base"))?;
                let a = conv(&y, &d, &base, 0, c);
                let b = if op == "attn" {
                    self.attend_with_kv(i, &p, &a, &ctx_k, &ctx_v, draft_pos_start)?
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

    #[cfg(test)]
    pub(super) fn select(
        &mut self,
        x: &Rows,
        anchor: usize,
        project: impl Fn(&[f32]) -> Result<Vec<f32>, EngError>,
    ) -> Result<Vec<Selection>, EngError> {
        self.select_batch(x, anchor, |rows| rows.iter().map(|r| project(r)).collect())
    }

    #[cfg(test)]
    pub(super) fn select_batch(
        &mut self,
        x: &[Vec<f32>],
        anchor: usize,
        project_batch: impl Fn(&[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError>,
    ) -> Result<Vec<Selection>, EngError> {
        if x.len() <= 1 {
            return Ok(Vec::new());
        }
        let draft_rows = &x[1..];
        let proj = self.linear(&draft_rows.to_vec(), "selector_hidden.weight")?;
        self.select_with_proj(draft_rows, &proj, anchor, project_batch)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn select_with_full_logits(
        &self,
        draft_rows: &[Vec<f32>],
        proj: &[Vec<f32>],
        anchor: usize,
        output: &dyn DraftOutput,
        record_head_ms: impl Fn(f64),
        profile: bool,
    ) -> Result<Vec<Selection>, EngError> {
        if draft_rows.is_empty() {
            return Ok(Vec::new());
        }
        let t_h = profile.then(std::time::Instant::now);
        let candidates = output
            .project_batch(draft_rows)?
            .iter()
            .map(|logits| top_k_logits(logits, self.config.selector_top_k))
            .collect();
        if let Some(t) = t_h {
            record_head_ms(t.elapsed().as_secs_f64() * 1000.0);
        }
        self.select_from_candidates(candidates, proj, anchor)
    }

    fn select_with_output(
        &self,
        draft_rows: &[Vec<f32>],
        proj: &[Vec<f32>],
        anchor: usize,
        output: &dyn DraftOutput,
        record_head_ms: impl Fn(f64),
        profile: bool,
    ) -> Result<Vec<Selection>, EngError> {
        if draft_rows.is_empty() {
            return Ok(Vec::new());
        }
        let t_h = profile.then(std::time::Instant::now);
        let candidates = match output.project_batch_top_k(draft_rows, self.config.selector_top_k)? {
            Some(top_k) => top_k,
            None => output
                .project_batch(draft_rows)?
                .iter()
                .map(|logits| top_k_logits(logits, self.config.selector_top_k))
                .collect(),
        };
        if let Some(t) = t_h {
            record_head_ms(t.elapsed().as_secs_f64() * 1000.0);
        }
        self.select_from_candidates(candidates, proj, anchor)
    }

    #[cfg(test)]
    pub(super) fn select_with_proj(
        &self,
        draft_rows: &[Vec<f32>],
        proj: &[Vec<f32>],
        anchor: usize,
        project_batch: impl Fn(&[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError>,
    ) -> Result<Vec<Selection>, EngError> {
        if draft_rows.is_empty() {
            return Ok(Vec::new());
        }
        let batch_logits = project_batch(draft_rows)?;
        if batch_logits.len() != draft_rows.len() {
            return Err(bad(format!(
                "project_batch returned {} rows for {} draft positions",
                batch_logits.len(),
                draft_rows.len()
            )));
        }
        let candidates = batch_logits
            .iter()
            .map(|logits| top_k_logits(logits, self.config.selector_top_k))
            .collect();
        self.select_from_candidates(candidates, proj, anchor)
    }

    fn select_from_candidates(
        &self,
        candidates: Vec<Vec<(usize, f32)>>,
        proj: &[Vec<f32>],
        mut anchor: usize,
    ) -> Result<Vec<Selection>, EngError> {
        let c = self.config;
        if candidates.len() != proj.len() {
            return Err(bad(format!(
                "project_batch returned {} rows for {} draft positions",
                candidates.len(),
                proj.len()
            )));
        }
        let mut output = Vec::with_capacity(candidates.len());
        for (i, mut scores) in candidates.into_iter().enumerate() {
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

/// Exact O(V) top-`k` selection matching stable descending `total_cmp` (lower index wins ties).
pub(super) fn top_k_logits(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (id, &val) in logits.iter().enumerate() {
        if top.len() == k && val.total_cmp(&top[k - 1].1) != std::cmp::Ordering::Greater {
            continue;
        }
        let pos = top
            .iter()
            .position(|&(_, existing)| val.total_cmp(&existing) == std::cmp::Ordering::Greater)
            .unwrap_or(top.len());
        top.insert(pos, (id, val));
        if top.len() > k {
            top.pop();
        }
    }
    top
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
