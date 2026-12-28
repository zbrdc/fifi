//! The SenseNova-Decision trunk on an Apple Silicon Metal device.
//!
//! Mirrors the CUDA `DecisionDevice` contract over shared Metal resident kernels.
//! `DecisionMetal::open` stages `F16` and `BF16` weights once.
//! Activations stay `f32`, and each prompt runs inside one Metal `Frame` with zero persistent state.
//! Attention blocks call `attn_prep_chunk` (`SlotMode::Position`, `p0 = 0`) and `attn_full_rows`.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::{
    EngError,
    family::{
        mem::resource_ledger::ResourceLedger,
        project::{Projector, gguf::GgufMatrix},
        qwen::sensenova::decision::{ACTIVATION_HEADROOM_BYTES, DecisionWeights},
        step::loop_shape::LoopShape,
    },
    kernels::metal::{
        DeviceBuffer, DeviceRange, Frame, MetalContext,
        resident::{
            attn_full_rows::{ATTN_FULL_ROWS_MAX_ROWS, AttnFullRowsCall, AttnFullRowsShape},
            attn_prep::{AttnPrepChunkCall, AttnPrepShape, RopeParams, SlotMode},
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape, GEMV_MAX_M},
            gdn_conv::{GdnConvCall, GdnConvShape},
            gdn_delta::{GDN_EPS, GDN_HEAD_DIM, GdnDeltaCall, GdnDeltaShape, GdnDeltaWeights},
            rms_norm::RmsNormCall,
            swiglu_rows::{SwigluRowsCall, SwigluRowsShape},
        },
    },
    weights::{GgufType, GgufWeights},
};

use super::weights::{Layer, Mixer};

/// Maximum activation rows allowed in a single batched pass across Metal resident kernels.
const MAX_BATCH_TOKENS: usize = if ATTN_FULL_ROWS_MAX_ROWS < GEMV_MAX_M {
    ATTN_FULL_ROWS_MAX_ROWS
} else {
    GEMV_MAX_M
};

fn unsupported(message: &str) -> EngError {
    EngError::BadRequest(format!("sensenova-decision metal: {message}"))
}

fn round_16(bytes: usize) -> Result<usize, EngError> {
    bytes
        .checked_add(15)
        .map(|n| (n / 16) * 16)
        .ok_or_else(|| EngError::MemoryPlan("sensenova-decision metal: size overflows".into()))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn upload_f32(ctx: &MetalContext, values: &[f32]) -> Result<DeviceBuffer, EngError> {
    ctx.upload(&f32_bytes(values))
}

struct Weight {
    buffer: DeviceBuffer,
    dtype: DenseDtype,
    rows: usize,
    cols: usize,
}

impl Weight {
    fn stage(
        gguf: &GgufWeights,
        ctx: &MetalContext,
        matrix: &GgufMatrix,
    ) -> Result<Self, EngError> {
        const READ_THREADS: usize = 4;
        let name = matrix.name();
        let (rows, cols) = matrix.shape();
        let tensor = gguf
            .header()
            .tensor(name)
            .ok_or_else(|| unsupported(&format!("tensor {name} is missing")))?;
        let dtype = match tensor.ggml_type() {
            GgufType::F16 => DenseDtype::F16,
            GgufType::Bf16 => DenseDtype::Bf16,
            other => {
                return Err(unsupported(&format!(
                    "tensor {name} has dtype {other:?}; Metal dense_gemv takes F16 or BF16"
                )));
            }
        };
        let bytes = usize::try_from(tensor.byte_len())
            .map_err(|_| unsupported(&format!("tensor {name} does not fit address space")))?;
        let mut host = vec![0u8; bytes];
        gguf.read_range_parallel(name, 0, &mut host, READ_THREADS)?;
        let buffer = ctx.upload(&host)?;
        Ok(Self {
            buffer,
            dtype,
            rows,
            cols,
        })
    }

    fn project(
        &self,
        frame: &mut Frame,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        m: usize,
        y_off: usize,
        ld_y: usize,
    ) -> Result<(), EngError> {
        let y_slice = y.slice(y_off * 4, y.bytes() - y_off * 4)?;
        frame.dense_gemv(DenseGemvCall {
            shape: DenseGemvShape {
                m,
                rows: self.rows,
                cols: self.cols,
                ld_x: self.cols,
                ld_y,
            },
            dtype: self.dtype,
            w: self.buffer.range(0, self.buffer.bytes())?,
            x,
            y: y_slice,
        })
    }
}

enum MixerWeights {
    Delta {
        qkvz: Weight,
        beta_alpha: Weight,
        out: Weight,
        conv: DeviceBuffer,
        a: DeviceBuffer,
        dt_bias: DeviceBuffer,
        norm: DeviceBuffer,
    },
    Attn {
        q: Weight,
        k: Weight,
        v: Weight,
        o: Weight,
        q_norm: DeviceBuffer,
        k_norm: DeviceBuffer,
    },
}

struct Block {
    attn_norm: DeviceBuffer,
    post_norm: DeviceBuffer,
    mixer: MixerWeights,
    ffn_gate: Weight,
    ffn_up: Weight,
    ffn_down: Weight,
}

impl Block {
    fn stage(gguf: &GgufWeights, ctx: &MetalContext, layer: &Layer) -> Result<Self, EngError> {
        let mixer = match &layer.mixer {
            Mixer::Delta {
                qkvz,
                beta_alpha,
                out,
                conv,
                a,
                dt_bias,
                norm,
            } => MixerWeights::Delta {
                qkvz: Weight::stage(gguf, ctx, qkvz)?,
                beta_alpha: Weight::stage(gguf, ctx, beta_alpha)?,
                out: Weight::stage(gguf, ctx, out)?,
                conv: upload_f32(ctx, conv)?,
                a: upload_f32(ctx, a)?,
                dt_bias: upload_f32(ctx, dt_bias)?,
                norm: upload_f32(ctx, norm)?,
            },
            Mixer::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
            } => MixerWeights::Attn {
                q: Weight::stage(gguf, ctx, q)?,
                k: Weight::stage(gguf, ctx, k)?,
                v: Weight::stage(gguf, ctx, v)?,
                o: Weight::stage(gguf, ctx, o)?,
                q_norm: upload_f32(ctx, q_norm)?,
                k_norm: upload_f32(ctx, k_norm)?,
            },
        };
        Ok(Self {
            attn_norm: upload_f32(ctx, &layer.attn_norm)?,
            post_norm: upload_f32(ctx, &layer.post_norm)?,
            mixer,
            ffn_gate: Weight::stage(gguf, ctx, &layer.ffn_gate)?,
            ffn_up: Weight::stage(gguf, ctx, &layer.ffn_up)?,
            ffn_down: Weight::stage(gguf, ctx, &layer.ffn_down)?,
        })
    }
}

struct Work {
    tokens: usize,
    residual: DeviceBuffer,
    normed: DeviceBuffer,
    mixer: DeviceBuffer,
    core: DeviceBuffer,
    delta_proj: DeviceBuffer,
    conv_rows: DeviceBuffer,
    conv_state: DeviceBuffer,
    scan_state: DeviceBuffer,
    attn_proj: DeviceBuffer,
    q_rows: DeviceBuffer,
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    ffn_gu: DeviceBuffer,
    ffn_act: DeviceBuffer,
}

impl Work {
    fn new(ctx: &MetalContext, tokens: usize, shape: &LoopShape) -> Result<Self, EngError> {
        let alloc_rows = |width: usize, elem_bytes: usize| -> Result<DeviceBuffer, EngError> {
            let bytes = round_16(
                tokens
                    .checked_mul(width)
                    .and_then(|elems| elems.checked_mul(elem_bytes))
                    .ok_or_else(|| unsupported("workspace size overflows"))?,
            )?;
            ctx.allocate(bytes.max(16))
        };
        let alloc_f32 = |elems: usize| -> Result<DeviceBuffer, EngError> {
            let bytes = round_16(
                elems
                    .checked_mul(4)
                    .ok_or_else(|| unsupported("workspace size overflows"))?,
            )?;
            ctx.allocate(bytes.max(16))
        };
        let inner = shape.delta_inner();
        let conv_dim = shape.conv_dim();
        let delta_ld = shape.qkvz_dim() + 2 * shape.delta_value_heads;
        let q_width = shape.heads_q * shape.head_dim;
        let kv_width = shape.heads_kv * shape.head_dim;
        let attn_ld = 2 * q_width + 2 * kv_width;
        let core_width = inner.max(q_width);
        let conv_state_elems = 3usize
            .checked_mul(conv_dim)
            .ok_or_else(|| unsupported("workspace size overflows"))?;
        let scan_state_elems = shape
            .delta_value_heads
            .checked_mul(shape.delta_key_dim)
            .and_then(|n| n.checked_mul(shape.delta_value_dim))
            .ok_or_else(|| unsupported("workspace size overflows"))?;
        let ffn_gu_width = shape
            .feed_forward
            .checked_mul(2)
            .ok_or_else(|| unsupported("workspace size overflows"))?;
        Ok(Self {
            tokens,
            residual: alloc_rows(shape.hidden, 4)?,
            normed: alloc_rows(shape.hidden, 4)?,
            mixer: alloc_rows(shape.hidden, 4)?,
            core: alloc_rows(core_width, 4)?,
            delta_proj: alloc_rows(delta_ld, 4)?,
            conv_rows: alloc_rows(conv_dim, 4)?,
            conv_state: alloc_f32(conv_state_elems)?,
            scan_state: alloc_f32(scan_state_elems)?,
            attn_proj: alloc_rows(attn_ld, 4)?,
            q_rows: alloc_rows(q_width, 4)?,
            k_cache: alloc_rows(kv_width, 2)?,
            v_cache: alloc_rows(kv_width, 2)?,
            ffn_gu: alloc_rows(ffn_gu_width, 4)?,
            ffn_act: alloc_rows(shape.feed_forward, 4)?,
        })
    }
}

fn staged_weight_bytes(weights: &DecisionWeights) -> Result<usize, EngError> {
    let tensor_bytes = |matrix: &GgufMatrix| -> Result<usize, EngError> {
        let name = matrix.name();
        let tensor = weights
            .gguf
            .header()
            .tensor(name)
            .ok_or_else(|| unsupported(&format!("tensor {name} is missing")))?;
        usize::try_from(tensor.byte_len())
            .map_err(|_| unsupported(&format!("tensor {name} does not fit address space")))
    };
    let mut total = weights.output_norm.len().checked_mul(4).unwrap_or(0);
    for layer in &weights.layers {
        total = total
            .saturating_add(layer.attn_norm.len() * 4)
            .saturating_add(layer.post_norm.len() * 4)
            .saturating_add(tensor_bytes(&layer.ffn_gate)?)
            .saturating_add(tensor_bytes(&layer.ffn_up)?)
            .saturating_add(tensor_bytes(&layer.ffn_down)?);
        match &layer.mixer {
            Mixer::Delta {
                qkvz,
                beta_alpha,
                out,
                conv,
                a,
                dt_bias,
                norm,
            } => {
                for m in [qkvz, beta_alpha, out] {
                    total = total.saturating_add(tensor_bytes(m)?);
                }
                for v in [conv, a, dt_bias, norm] {
                    total = total.saturating_add(v.len() * 4);
                }
            }
            Mixer::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
            } => {
                for m in [q, k, v, o] {
                    total = total.saturating_add(tensor_bytes(m)?);
                }
                for vec in [q_norm, k_norm] {
                    total = total.saturating_add(vec.len() * 4);
                }
            }
        }
    }
    Ok(total)
}

fn token_offsets(lengths: &[usize]) -> Vec<(usize, usize)> {
    let mut off = 0usize;
    lengths
        .iter()
        .map(|&len| {
            let span = (off, len);
            off += len;
            span
        })
        .collect()
}

/// The SenseNova-Decision trunk resident on Apple Silicon Metal.
pub(crate) struct DecisionMetal {
    shape: LoopShape,
    rope: (usize, f32),
    blocks: Vec<Block>,
    output_norm: DeviceBuffer,
    ledger: Arc<ResourceLedger>,
    ctx: MetalContext,
}

impl DecisionMetal {
    pub(crate) fn open(weights: &DecisionWeights) -> Result<Self, EngError> {
        let shape = &weights.shape;
        if weights.rope.factor != 1.0 {
            return Err(unsupported("rope factor != 1.0 is unsupported"));
        }
        if (shape.delta_key_dim, shape.delta_value_dim) != (GDN_HEAD_DIM, GDN_HEAD_DIM) {
            return Err(unsupported(&format!(
                "delta dims ({}, {}) must be ({GDN_HEAD_DIM}, {GDN_HEAD_DIM})",
                shape.delta_key_dim, shape.delta_value_dim
            )));
        }
        if shape.eps.to_bits() != GDN_EPS.to_bits() {
            return Err(unsupported(&format!(
                "norm eps {} must match GDN_EPS {GDN_EPS}",
                shape.eps
            )));
        }
        let staged_bytes = staged_weight_bytes(weights)?;
        let required = staged_bytes.saturating_add(ACTIVATION_HEADROOM_BYTES);
        let ctx = MetalContext::new()?;
        let working_set = ctx.recommended_max_working_set_size()?;
        if working_set < required {
            return Err(EngError::MemoryPlan(format!(
                "sensenova-decision metal: needs {required} B ({staged_bytes} B weights + \
                 {ACTIVATION_HEADROOM_BYTES} B headroom), working set is {working_set} B"
            )));
        }
        let ledger = ResourceLedger::from_current_mac(
            None,
            staged_bytes as u64,
            None,
            false,
            0,
            ACTIVATION_HEADROOM_BYTES as u64,
        );
        let started = std::time::Instant::now();
        let blocks = weights
            .layers
            .iter()
            .map(|layer| Block::stage(&weights.gguf, &ctx, layer))
            .collect::<Result<Vec<_>, EngError>>()?;
        let output_norm = upload_f32(&ctx, &weights.output_norm)?;
        eprintln!(
            "sensenova-decision metal: {} blocks ({staged_bytes} B) staged on {} in {:.1} s",
            blocks.len(),
            ctx.device_name().unwrap_or_else(|_| "Metal".into()),
            started.elapsed().as_secs_f32()
        );
        Ok(Self {
            shape: *shape,
            rope: (weights.rope.dims, weights.rope.freq_base),
            blocks,
            output_norm,
            ledger,
            ctx,
        })
    }

    pub(crate) fn resource_ledger(&self) -> Arc<ResourceLedger> {
        Arc::clone(&self.ledger)
    }

    pub(crate) fn readout_rows_batch(
        &self,
        projector: &mut impl Projector<Weight = GgufMatrix>,
        weights: &DecisionWeights,
        sequences: &[&[u32]],
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        if sequences.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut readouts = Vec::with_capacity(sequences.len());
        for seq in sequences {
            if cancel.load(Ordering::SeqCst) {
                return Ok(None);
            }
            if seq.is_empty() || seq.len() > MAX_BATCH_TOKENS {
                return Err(EngError::BadRequest(format!(
                    "sensenova-decision metal: prompt length {} outside 1..={MAX_BATCH_TOKENS}",
                    seq.len()
                )));
            }
            let embedding = projector.rows(&weights.token_embd, seq)?;
            let hidden = self.trunk_batch(&embedding, &[seq.len()], true)?;
            readouts.push(hidden);
        }
        Ok(Some(readouts))
    }

    fn trunk_batch(
        &self,
        embedding: &[f32],
        lengths: &[usize],
        readouts_only: bool,
    ) -> Result<Vec<f32>, EngError> {
        let total_tokens: usize = lengths.iter().sum();
        if total_tokens == 0 || total_tokens > MAX_BATCH_TOKENS {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision metal: batch has {total_tokens} tokens, outside 1..={MAX_BATCH_TOKENS}"
            )));
        }
        let hidden = self.shape.hidden;
        if embedding.len() != total_tokens * hidden {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision metal: embedding holds {} values for {total_tokens}x{hidden}",
                embedding.len()
            )));
        }
        let work = Work::new(&self.ctx, total_tokens, &self.shape)?;
        work.residual.write(0, &f32_bytes(embedding))?;
        let spans = token_offsets(lengths);
        let mut frame = self.ctx.frame();
        for (at, block) in self.blocks.iter().enumerate() {
            self.block_batch(&mut frame, &work, at, block, &spans)?;
        }
        let rows = total_tokens * hidden * 4;
        frame.rms_norm(RmsNormCall {
            rows: total_tokens,
            n: hidden,
            eps: self.shape.eps,
            x: work.residual.range(0, rows)?,
            delta: Some(work.mixer.range(0, rows)?),
            weight: self.output_norm.range(0, self.output_norm.bytes())?,
            out: work.normed.range(0, rows)?,
        })?;
        frame.drain()?;

        if readouts_only {
            let mut out = Vec::with_capacity(spans.len() * hidden);
            for &(off, len) in &spans {
                let last = off + len - 1;
                let bytes = work.residual.read(last * hidden * 4, hidden * 4)?;
                for chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
            }
            return Ok(out);
        }
        let raw = work.residual.read(0, rows)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn block_batch(
        &self,
        frame: &mut Frame,
        work: &Work,
        at: usize,
        block: &Block,
        spans: &[(usize, usize)],
    ) -> Result<(), EngError> {
        let rows = work.tokens * self.shape.hidden * 4;
        let delta = (at > 0).then(|| work.mixer.range(0, rows)).transpose()?;
        frame.rms_norm(RmsNormCall {
            rows: work.tokens,
            n: self.shape.hidden,
            eps: self.shape.eps,
            x: work.residual.range(0, rows)?,
            delta,
            weight: block.attn_norm.range(0, block.attn_norm.bytes())?,
            out: work.normed.range(0, rows)?,
        })?;
        let normed = work.normed.range(0, rows)?;
        let mixer = work.mixer.range(0, rows)?;
        match &block.mixer {
            MixerWeights::Delta { .. } => {
                self.delta_batch(frame, work, block, normed, mixer, spans)?
            }
            MixerWeights::Attn { .. } => {
                self.attention_batch(frame, work, block, normed, mixer, spans)?
            }
        }
        frame.rms_norm(RmsNormCall {
            rows: work.tokens,
            n: self.shape.hidden,
            eps: self.shape.eps,
            x: work.residual.range(0, rows)?,
            delta: Some(mixer),
            weight: block.post_norm.range(0, block.post_norm.bytes())?,
            out: work.normed.range(0, rows)?,
        })?;
        self.ffn(frame, work, block, normed, mixer)
    }

    fn delta_batch(
        &self,
        frame: &mut Frame,
        work: &Work,
        block: &Block,
        normed: DeviceRange<'_>,
        mixer: DeviceRange<'_>,
        spans: &[(usize, usize)],
    ) -> Result<(), EngError> {
        let MixerWeights::Delta {
            qkvz,
            beta_alpha,
            out,
            conv,
            a,
            dt_bias,
            norm,
        } = &block.mixer
        else {
            unreachable!("delta block");
        };
        let (tokens, hidden) = (work.tokens, self.shape.hidden);
        let (qkvz_dim, heads, key_heads) = (
            self.shape.qkvz_dim(),
            self.shape.delta_value_heads,
            self.shape.delta_key_heads,
        );
        let conv_dim = self.shape.conv_dim();
        let inner = self.shape.delta_inner();
        let ld = qkvz_dim + 2 * heads;
        let proj = work.delta_proj.range(0, tokens * ld * 4)?;
        qkvz.project(frame, normed, proj, tokens, 0, ld)?;
        beta_alpha.project(frame, normed, proj, tokens, qkvz_dim, ld)?;

        for &(off, len) in spans {
            let proj_s = work.delta_proj.range(off * ld * 4, len * ld * 4)?;
            let conv_out_s = work
                .conv_rows
                .range(off * conv_dim * 4, len * conv_dim * 4)?;
            let core_s = work.core.range(off * inner * 4, len * inner * 4)?;
            let conv_state = work.conv_state.range(0, work.conv_state.bytes())?;
            let scan_state = work.scan_state.range(0, work.scan_state.bytes())?;
            frame.zero(&conv_state)?;
            frame.gdn_conv(GdnConvCall {
                shape: GdnConvShape {
                    m: len,
                    channels: conv_dim,
                    ld,
                },
                proj: proj_s,
                weights: conv.range(0, conv.bytes())?,
                state: conv_state,
                out: conv_out_s,
            })?;
            frame.zero(&scan_state)?;
            frame.gdn_delta(GdnDeltaCall {
                shape: GdnDeltaShape {
                    m: len,
                    n_k_heads: key_heads,
                    n_v_heads: heads,
                    conv_ld: conv_dim,
                    ld,
                    z_off: conv_dim,
                    beta_off: qkvz_dim,
                    alpha_off: qkvz_dim + heads,
                    grouped_key_heads: false,
                },
                eps: self.shape.eps,
                conv: conv_out_s,
                proj: proj_s,
                weights: GdnDeltaWeights {
                    a: a.range(0, a.bytes())?,
                    dt_bias: dt_bias.range(0, dt_bias.bytes())?,
                    norm_w: norm.range(0, norm.bytes())?,
                },
                state: scan_state,
                out: core_s,
            })?;
        }
        let core = work.core.range(0, tokens * inner * 4)?;
        out.project(frame, core, mixer, tokens, 0, hidden)
    }

    fn attention_batch(
        &self,
        frame: &mut Frame,
        work: &Work,
        block: &Block,
        normed: DeviceRange<'_>,
        mixer: DeviceRange<'_>,
        spans: &[(usize, usize)],
    ) -> Result<(), EngError> {
        let MixerWeights::Attn {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
        } = &block.mixer
        else {
            unreachable!("attention block");
        };
        let (tokens, hidden) = (work.tokens, self.shape.hidden);
        let (heads, kv_heads, head_dim) =
            (self.shape.heads_q, self.shape.heads_kv, self.shape.head_dim);
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let ld = 2 * q_width + 2 * kv_width;
        let proj = work.attn_proj.range(0, tokens * ld * 4)?;
        q.project(frame, normed, proj, tokens, 0, ld)?;
        k.project(frame, normed, proj, tokens, 2 * q_width, ld)?;
        v.project(frame, normed, proj, tokens, 2 * q_width + kv_width, ld)?;
        let (n_rot, rope_base) = self.rope;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for &(off, len) in spans {
            let proj_s = work.attn_proj.range(off * ld * 4, len * ld * 4)?;
            let q_s = work.q_rows.range(off * q_width * 4, len * q_width * 4)?;
            let k_s = work.k_cache.range(off * kv_width * 2, len * kv_width * 2)?;
            let v_s = work.v_cache.range(off * kv_width * 2, len * kv_width * 2)?;
            let core_s = work.core.range(off * q_width * 4, len * q_width * 4)?;
            frame.attn_prep_chunk(AttnPrepChunkCall {
                shape: AttnPrepShape {
                    m: len,
                    n_head: heads,
                    n_kv_head: kv_heads,
                    head_dim,
                    n_rot,
                    has_gate: true,
                    slot: SlotMode::Position,
                    rows: len,
                    ld,
                },
                rope: RopeParams {
                    eps: self.shape.eps,
                    rope_base,
                },
                p0: 0,
                proj: proj_s,
                q_norm: Some(q_norm.range(0, q_norm.bytes())?),
                k_norm: Some(k_norm.range(0, k_norm.bytes())?),
                inv_freq: None,
                k_cache: k_s,
                v_cache: v_s,
                q: q_s,
            })?;
            frame.attn_full_rows(AttnFullRowsCall {
                shape: AttnFullRowsShape {
                    m: len,
                    n_head: heads,
                    n_kv_head: kv_heads,
                    head_dim,
                    q_off: 0,
                    gate_off: head_dim,
                    gate_step: 2 * head_dim,
                    k_off: 0,
                    v_off: 0,
                    out_off: 0,
                    ld_q: q_width,
                    ld_gate: ld,
                    ld_k: kv_width,
                    ld_v: kv_width,
                    ld_out: q_width,
                },
                scale,
                q: q_s,
                gate: Some(proj_s),
                k: k_s,
                v: v_s,
                out: core_s,
            })?;
        }
        let core = work.core.range(0, tokens * q_width * 4)?;
        o.project(frame, core, mixer, tokens, 0, hidden)
    }

    fn ffn(
        &self,
        frame: &mut Frame,
        work: &Work,
        block: &Block,
        normed: DeviceRange<'_>,
        mixer: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (tokens, hidden, ff) = (work.tokens, self.shape.hidden, self.shape.feed_forward);
        let gu = work.ffn_gu.range(0, tokens * ff * 2 * 4)?;
        let act = work.ffn_act.range(0, tokens * ff * 4)?;
        block
            .ffn_gate
            .project(frame, normed, gu, tokens, 0, ff * 2)?;
        block
            .ffn_up
            .project(frame, normed, gu, tokens, ff, ff * 2)?;
        frame.swiglu_rows(SwigluRowsCall {
            shape: SwigluRowsShape {
                rows: tokens,
                n_ff: ff,
                up_off: ff,
                ld_in: ff * 2,
                ld_out: ff,
            },
            gu,
            act,
        })?;
        block.ffn_down.project(frame, act, mixer, tokens, 0, hidden)
    }
}
