//! The SenseNova-Decision trunk on an Apple Silicon Metal device.
//!
//! Mirrors the CUDA `DecisionDevice` contract over shared Metal resident kernels.
//! `DecisionMetal::open` stages `F16` and `BF16` weights once and reserves `DenseWeights` in
//! [`ResourceLedger`]. Activations stay `f32`, K/V rows stay `f16`, and each batch reserves
//! `ExecutionWorkspace` in [`ResourceLedger`] for the duration of one Metal `Frame` with zero
//! persistent state. Attention blocks call `attn_prep_chunk` (`SlotMode::Position`, `p0 = 0`)
//! and `attn_full_rows`.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::{
    EngError,
    family::{
        mem::{
            CommittedAllocation, DEVICE, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
            ResourceOwnerId, ResourceOwnerKind, available_memory_bytes,
        },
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
pub(crate) const MAX_BATCH_TOKENS: usize = if ATTN_FULL_ROWS_MAX_ROWS < GEMV_MAX_M {
    ATTN_FULL_ROWS_MAX_ROWS
} else {
    GEMV_MAX_M
};

/// Safety margin subtracted from free memory before sizing batched Metal workspaces.
const WORK_FREE_MARGIN_BYTES: usize = DEVICE.decision_metal_work_margin as usize;

fn unsupported(message: &str) -> EngError {
    EngError::Checkpoint(format!("sensenova-decision metal: {message}"))
}

fn overflow() -> EngError {
    EngError::MemoryPlan("sensenova-decision metal: size overflows".into())
}

fn round_16(bytes: usize) -> Result<usize, EngError> {
    bytes
        .checked_add(15)
        .map(|n| (n / 16) * 16)
        .ok_or_else(overflow)
}

fn row_bytes(tokens: usize, width: usize, elem_bytes: usize) -> Result<usize, EngError> {
    tokens
        .checked_mul(width)
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(overflow)
}

fn buf_bytes(raw: usize) -> Result<usize, EngError> {
    Ok(round_16(raw)?.max(16))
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

struct WorkLayout {
    delta_ld: usize,
    conv_dim: usize,
    q_width: usize,
    kv_width: usize,
    attn_ld: usize,
    ffn_gu_width: usize,
    core_width: usize,
    conv_state_bytes: usize,
    scan_state_bytes: usize,
    total_bytes: usize,
}

impl WorkLayout {
    fn new(tokens: usize, shape: &LoopShape) -> Result<Self, EngError> {
        let delta_inner = shape
            .delta_value_heads
            .checked_mul(shape.delta_value_dim)
            .ok_or_else(overflow)?;
        let conv_k = shape
            .delta_key_heads
            .checked_mul(shape.delta_key_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let conv_dim = conv_k.checked_add(delta_inner).ok_or_else(overflow)?;
        let qkvz_dim = conv_dim.checked_add(delta_inner).ok_or_else(overflow)?;
        let beta_alpha = shape
            .delta_value_heads
            .checked_mul(2)
            .ok_or_else(overflow)?;
        let delta_ld = qkvz_dim.checked_add(beta_alpha).ok_or_else(overflow)?;
        let q_width = shape
            .heads_q
            .checked_mul(shape.head_dim)
            .ok_or_else(overflow)?;
        let kv_width = shape
            .heads_kv
            .checked_mul(shape.head_dim)
            .ok_or_else(overflow)?;
        let attn_ld = q_width
            .checked_add(kv_width)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let ffn_gu_width = shape.feed_forward.checked_mul(2).ok_or_else(overflow)?;
        let core_width = delta_inner.max(q_width);
        let conv_state_bytes = 3usize
            .checked_mul(conv_dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        let scan_state_bytes = shape
            .delta_value_heads
            .checked_mul(shape.delta_key_dim)
            .and_then(|n| n.checked_mul(shape.delta_value_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        let f32_widths = [
            shape.hidden,
            shape.hidden,
            shape.hidden,
            core_width,
            delta_ld,
            conv_dim,
            attn_ld,
            q_width,
            ffn_gu_width,
            shape.feed_forward,
        ];
        let mut total_bytes = 0usize;
        for width in f32_widths {
            total_bytes = total_bytes
                .checked_add(buf_bytes(row_bytes(tokens, width, 4)?)?)
                .ok_or_else(overflow)?;
        }
        for width in [kv_width, kv_width] {
            total_bytes = total_bytes
                .checked_add(buf_bytes(row_bytes(tokens, width, 2)?)?)
                .ok_or_else(overflow)?;
        }
        for fixed in [conv_state_bytes, scan_state_bytes] {
            total_bytes = total_bytes
                .checked_add(buf_bytes(fixed)?)
                .ok_or_else(overflow)?;
        }
        Ok(Self {
            delta_ld,
            conv_dim,
            q_width,
            kv_width,
            attn_ld,
            ffn_gu_width,
            core_width,
            conv_state_bytes,
            scan_state_bytes,
            total_bytes,
        })
    }
}

/// Computes the exact 16-byte-rounded device bytes of all 14 Metal `Work` buffers.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "verified directly in unit tests")
)]
pub(crate) fn work_bytes(tokens: usize, shape: &LoopShape) -> Result<usize, EngError> {
    Ok(WorkLayout::new(tokens, shape)?.total_bytes)
}

/// Checks that every per-sequence slice stride is 16-byte aligned (`f32` x4, `f16` x8).
pub(crate) fn can_batch_slices(shape: &LoopShape) -> bool {
    let Ok(layout) = WorkLayout::new(1, shape) else {
        return false;
    };
    let Some(delta_inner) = shape.delta_value_heads.checked_mul(shape.delta_value_dim) else {
        return false;
    };
    let f32_widths = [
        shape.hidden,
        delta_inner,
        layout.q_width,
        layout.conv_dim,
        layout.delta_ld,
        layout.attn_ld,
    ];
    f32_widths.into_iter().all(|w| w > 0 && w.is_multiple_of(4))
        && layout.kv_width > 0
        && layout.kv_width.is_multiple_of(8)
}

/// Returns authoritative device batching headroom clamped by live available memory.
pub(crate) fn batch_headroom_bytes(ledger: &ResourceLedger, live_free: usize) -> usize {
    let avail = ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
    usize::try_from(avail).unwrap_or(usize::MAX).min(live_free)
}

/// Computes the largest batch token count fitting `free_bytes` minus safety margin.
pub(crate) fn max_batch_tokens_for_free(free_bytes: usize, shape: &LoopShape) -> usize {
    let budget = free_bytes.saturating_sub(WORK_FREE_MARGIN_BYTES);
    match WorkLayout::new(1, shape) {
        Ok(layout) if layout.total_bytes <= budget => {}
        _ => return 0,
    }
    let (mut lo, mut hi) = (1usize, MAX_BATCH_TOKENS);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if WorkLayout::new(mid, shape).is_ok_and(|l| l.total_bytes <= budget) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Greedily groups contiguous question lengths within `max_batch_tokens`.
pub(crate) fn partition_batches(
    lengths: &[usize],
    max_batch_tokens: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let mut start = 0;
    while start < lengths.len() {
        let mut sum = lengths[start];
        let mut end = start + 1;
        while end < lengths.len() {
            let Some(next) = sum.checked_add(lengths[end]) else {
                break;
            };
            if next > max_batch_tokens {
                break;
            }
            sum = next;
            end += 1;
        }
        batches.push(start..end);
        start = end;
    }
    batches
}

pub(crate) use super::decision::fits_with_headroom;

fn live_free_bytes_from(working_set: usize, available: Option<u64>) -> usize {
    let live = available
        .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
        .unwrap_or(working_set);
    live.min(working_set)
}

fn auto_live_free_bytes_from(working_set: usize, available: Option<u64>) -> Option<usize> {
    let b = available?;
    Some(usize::try_from(b).unwrap_or(usize::MAX).min(working_set))
}

fn live_free_bytes(ctx: &MetalContext) -> Result<usize, EngError> {
    let working_set = ctx.recommended_max_working_set_size()?;
    Ok(live_free_bytes_from(working_set, available_memory_bytes()))
}

/// Returns true on Apple Silicon Metal with enough live free memory for weights and headroom.
/// Returns false for a missing device, an unavailable memory query, or insufficient free memory.
pub(crate) fn qualified_default() -> bool {
    MetalContext::new()
        .and_then(|ctx| ctx.recommended_max_working_set_size())
        .ok()
        .and_then(|working_set| auto_live_free_bytes_from(working_set, available_memory_bytes()))
        .is_some_and(fits_with_headroom)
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
        let byte_off = y_off.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("sensenova-decision metal: y offset overflows".into())
        })?;
        let byte_len = y.bytes().checked_sub(byte_off).ok_or_else(|| {
            EngError::BadRequest("sensenova-decision metal: y range too small".into())
        })?;
        let y_slice = y.slice(byte_off, byte_len)?;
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

/// Workspace buffers for one Metal pass. `_alloc` drops last so buffers free before ledger bytes.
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
    _alloc: CommittedAllocation,
}

impl Work {
    fn new(
        ctx: &MetalContext,
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        tokens: usize,
        shape: &LoopShape,
    ) -> Result<Self, EngError> {
        let layout = WorkLayout::new(tokens, shape)?;
        let live_free = live_free_bytes(ctx)?;
        let headroom = batch_headroom_bytes(ledger, live_free);
        let required = layout
            .total_bytes
            .checked_add(WORK_FREE_MARGIN_BYTES)
            .ok_or_else(overflow)?;
        if headroom < required {
            return Err(EngError::MemoryPlan(format!(
                "sensenova-decision metal: workspace needs {} B (+ {WORK_FREE_MARGIN_BYTES} B margin), headroom is {headroom} B (live free {live_free} B)",
                layout.total_bytes
            )));
        }
        let reservation = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExecutionWorkspace,
                layout.total_bytes as u64,
            )
            .map_err(|err| EngError::MemoryPlan(format!("sensenova-decision metal: {err}")))?;
        let alloc_rows = |width: usize, elem_bytes: usize| -> Result<DeviceBuffer, EngError> {
            ctx.allocate(buf_bytes(row_bytes(tokens, width, elem_bytes)?)?)
        };
        let alloc_fixed =
            |raw: usize| -> Result<DeviceBuffer, EngError> { ctx.allocate(buf_bytes(raw)?) };
        Ok(Self {
            tokens,
            residual: alloc_rows(shape.hidden, 4)?,
            normed: alloc_rows(shape.hidden, 4)?,
            mixer: alloc_rows(shape.hidden, 4)?,
            core: alloc_rows(layout.core_width, 4)?,
            delta_proj: alloc_rows(layout.delta_ld, 4)?,
            conv_rows: alloc_rows(layout.conv_dim, 4)?,
            conv_state: alloc_fixed(layout.conv_state_bytes)?,
            scan_state: alloc_fixed(layout.scan_state_bytes)?,
            attn_proj: alloc_rows(layout.attn_ld, 4)?,
            q_rows: alloc_rows(layout.q_width, 4)?,
            k_cache: alloc_rows(layout.kv_width, 2)?,
            v_cache: alloc_rows(layout.kv_width, 2)?,
            ffn_gu: alloc_rows(layout.ffn_gu_width, 4)?,
            ffn_act: alloc_rows(shape.feed_forward, 4)?,
            _alloc: reservation.commit(),
        })
    }
}

fn weight_overflow() -> EngError {
    EngError::MemoryPlan("sensenova-decision metal: weight size overflows".into())
}

fn add_vec_bytes(total: usize, vec: &[f32]) -> Result<usize, EngError> {
    let bytes = vec.len().checked_mul(4).ok_or_else(weight_overflow)?;
    total.checked_add(bytes).ok_or_else(weight_overflow)
}

fn staged_weight_bytes(weights: &DecisionWeights) -> Result<usize, EngError> {
    let add_tensor = |total: usize, matrix: &GgufMatrix| -> Result<usize, EngError> {
        let name = matrix.name();
        let tensor = weights
            .gguf
            .header()
            .tensor(name)
            .ok_or_else(|| unsupported(&format!("tensor {name} is missing")))?;
        if !matches!(tensor.ggml_type(), GgufType::F16 | GgufType::Bf16) {
            return Err(unsupported(&format!(
                "tensor {name} has dtype {:?}; Metal dense_gemv takes F16 or BF16",
                tensor.ggml_type()
            )));
        }
        let bytes = usize::try_from(tensor.byte_len())
            .map_err(|_| unsupported(&format!("tensor {name} does not fit address space")))?;
        total.checked_add(bytes).ok_or_else(weight_overflow)
    };
    let mut total = add_vec_bytes(0, &weights.output_norm)?;
    for layer in &weights.layers {
        total = add_vec_bytes(total, &layer.attn_norm)?;
        total = add_vec_bytes(total, &layer.post_norm)?;
        for m in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down] {
            total = add_tensor(total, m)?;
        }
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
                    total = add_tensor(total, m)?;
                }
                for v in [conv, a, dt_bias, norm] {
                    total = add_vec_bytes(total, v)?;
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
                    total = add_tensor(total, m)?;
                }
                for vec in [q_norm, k_norm] {
                    total = add_vec_bytes(total, vec)?;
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
/// Fields drop in declaration order: buffers first, then ledger commitment, owner, ledger, context.
pub(crate) struct DecisionMetal {
    shape: LoopShape,
    rope: (usize, f32),
    blocks: Vec<Block>,
    output_norm: DeviceBuffer,
    _weights_alloc: CommittedAllocation,
    owner: ResourceOwnerId,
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
        let required = staged_bytes
            .checked_add(ACTIVATION_HEADROOM_BYTES)
            .ok_or_else(overflow)?;
        let ctx = MetalContext::new()?;
        let working_set = ctx.recommended_max_working_set_size()?;
        let live_free = live_free_bytes(&ctx)?;
        if live_free < required {
            return Err(EngError::MemoryPlan(format!(
                "sensenova-decision metal: needs {required} B ({staged_bytes} B weights + \
                 {ACTIVATION_HEADROOM_BYTES} B headroom), available memory is {live_free} B \
                 (working set {working_set} B)"
            )));
        }
        let ledger =
            ResourceLedger::from_current_mac(Some(working_set as u64), 0, None, false, 0, 0)?;
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "sensenova-decision-metal");
        let reservation = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                staged_bytes as u64,
            )
            .map_err(|err| EngError::MemoryPlan(format!("sensenova-decision metal: {err}")))?;
        let started = std::time::Instant::now();
        let blocks = weights
            .layers
            .iter()
            .map(|layer| Block::stage(&weights.gguf, &ctx, layer))
            .collect::<Result<Vec<_>, EngError>>()?;
        let output_norm = upload_f32(&ctx, &weights.output_norm)?;
        let weights_alloc = reservation.commit();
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
            _weights_alloc: weights_alloc,
            owner,
            ledger,
            ctx,
        })
    }

    pub(crate) fn resource_ledger(&self) -> Arc<ResourceLedger> {
        Arc::clone(&self.ledger)
    }

    #[cfg(test)]
    pub(crate) fn rows(
        &self,
        projector: &mut impl Projector<Weight = GgufMatrix>,
        weights: &DecisionWeights,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, EngError> {
        if tokens.is_empty() || tokens.len() > MAX_BATCH_TOKENS {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision metal: prompt length {} outside 1..={MAX_BATCH_TOKENS}",
                tokens.len()
            )));
        }
        let embedding = projector.rows(&weights.token_embd, tokens)?;
        let hidden = self.trunk_batch(&embedding, &[tokens.len()], false)?;
        Ok(hidden
            .chunks_exact(self.shape.hidden)
            .map(<[f32]>::to_vec)
            .collect())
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
        let lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();
        for &len in &lengths {
            if len == 0 || len > MAX_BATCH_TOKENS {
                return Err(EngError::BadRequest(format!(
                    "sensenova-decision metal: prompt length {len} outside 1..={MAX_BATCH_TOKENS}"
                )));
            }
        }
        if cancel.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let max_tokens = if can_batch_slices(&self.shape) {
            let live_free = live_free_bytes(&self.ctx)?;
            let free = batch_headroom_bytes(&self.ledger, live_free);
            let max_t = max_batch_tokens_for_free(free, &self.shape);
            if max_t == 0 {
                return Err(EngError::MemoryPlan(format!(
                    "sensenova-decision metal: insufficient headroom ({free} B, live free {live_free} B) for workspace plus {WORK_FREE_MARGIN_BYTES} B margin"
                )));
            }
            max_t
        } else {
            0
        };
        let mut readouts = Vec::with_capacity(sequences.len());
        for batch in partition_batches(&lengths, max_tokens) {
            if cancel.load(Ordering::SeqCst) {
                return Ok(None);
            }
            let batch_lengths = &lengths[batch.clone()];
            let total: usize = batch_lengths.iter().sum();
            let mut packed = Vec::with_capacity(total);
            for seq in &sequences[batch] {
                packed.extend_from_slice(seq);
            }
            let embedding = projector.rows(&weights.token_embd, &packed)?;
            let hidden = self.trunk_batch(&embedding, batch_lengths, true)?;
            for row in hidden.chunks_exact(self.shape.hidden) {
                readouts.push(row.to_vec());
            }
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
        if total_tokens.checked_mul(hidden) != Some(embedding.len()) {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision metal: embedding holds {} values for {total_tokens}x{hidden}",
                embedding.len()
            )));
        }
        let work = Work::new(
            &self.ctx,
            &self.ledger,
            self.owner,
            total_tokens,
            &self.shape,
        )?;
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
                if len == 0 {
                    return Err(EngError::BadRequest(
                        "sensenova-decision metal: empty sequence in batch".into(),
                    ));
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{
        project::gguf::GgufProjector, qwen::sensenova::weights, step::loop_shape::RopePlan,
    };
    use crate::weights::GgufLimits;
    use std::{fs::File, os::unix::fs::FileExt};

    fn decision_4b_shape() -> LoopShape {
        LoopShape {
            hidden: 2560,
            feed_forward: 9216,
            heads_q: 16,
            heads_kv: 4,
            head_dim: 256,
            delta_key_heads: 16,
            delta_value_heads: 32,
            delta_key_dim: 128,
            delta_value_dim: 128,
            conv_kernel: 4,
            vocab: 248_320,
            context: 262_144,
            eps: GDN_EPS,
        }
    }

    #[test]
    fn work_bytes_matches_pinned_decision_4b_formula() {
        let shape = decision_4b_shape();
        assert_eq!(work_bytes(735, &shape).unwrap(), 223_659_776);
        assert!(work_bytes(usize::MAX, &shape).is_err());
    }

    #[test]
    fn can_batch_slices_accepts_decision_4b_and_rejects_unaligned_width() {
        let shape = decision_4b_shape();
        assert!(can_batch_slices(&shape));
        let mut bad_hidden = shape;
        bad_hidden.hidden = 2562;
        assert!(!can_batch_slices(&bad_hidden));
        let mut bad_kv = shape;
        bad_kv.heads_kv = 1;
        bad_kv.head_dim = 4;
        assert!(!can_batch_slices(&bad_kv));
    }

    #[test]
    fn partition_batches_respects_budget_and_preserves_order() {
        assert!(partition_batches(&[], 500).is_empty());
        assert_eq!(partition_batches(&[240, 240, 255], 735), vec![0..3]);
        assert_eq!(partition_batches(&[240, 240, 255], 500), vec![0..2, 2..3]);
        assert_eq!(partition_batches(&[900, 100, 100], 500), vec![0..1, 1..3]);
        assert_eq!(partition_batches(&[240, 240], 0), vec![0..1, 1..2]);
    }

    #[test]
    fn batch_headroom_bytes_uses_unified_ledger_headroom_and_clamps_to_live_free() {
        const GIB: u64 = 1 << 30;
        let shape = decision_4b_shape();
        let ledger_headroom = work_bytes(500, &shape).unwrap() + WORK_FREE_MARGIN_BYTES;
        let other_reserved = 2 * GIB;
        let cap = other_reserved + ledger_headroom as u64;
        let ledger = Arc::new(ResourceLedger::unified(cap + GIB, Some(cap)));
        assert_eq!(
            ledger.canonical_device_domain(),
            PhysicalMemoryDomain::UnifiedMemory
        );
        let other = ledger.register_owner(ResourceOwnerKind::Engine, "other-owner");
        let _other_alloc = ledger
            .try_reserve(
                other,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                other_reserved,
            )
            .unwrap()
            .commit();
        let effective = batch_headroom_bytes(&ledger, (16 * GIB) as usize);
        assert_eq!(effective, ledger_headroom);
        assert_eq!(max_batch_tokens_for_free(effective, &shape), 500);
        assert_eq!(batch_headroom_bytes(&ledger, 128 << 20), 128 << 20);
        let batch_owner = ledger.register_owner(ResourceOwnerKind::Engine, "sensenova-metal");
        let batches = partition_batches(&[240, 240, 255], 500);
        assert_eq!(batches, vec![0..2, 2..3]);
        for batch in batches {
            let tokens: usize = [240usize, 240, 255][batch].iter().sum();
            let bytes = work_bytes(tokens, &shape).unwrap() as u64;
            let res = ledger
                .try_reserve(
                    batch_owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExecutionWorkspace,
                    bytes,
                )
                .unwrap();
            drop(res);
        }
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::ExecutionWorkspace
                )
                .committed_physical_bytes(),
            0
        );
    }

    fn gguf_string(text: &str) -> Vec<u8> {
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out
    }

    fn f32_payload(count: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for i in 0..count {
            let x = (((i as u64)
                .wrapping_mul(6364136223846793005u64)
                .wrapping_add(seed)
                >> 33)
                % 1001) as f32;
            let val = (x / 500.0 - 1.0) * scale;
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn f16_payload(count: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let x = (((i as u64)
                .wrapping_mul(2862933555777941757u64)
                .wrapping_add(seed)
                >> 33)
                % 1001) as f32;
            let val = half::f16::from_f32((x / 500.0 - 1.0) * scale);
            out.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        out
    }

    fn bf16_payload(count: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let x = (((i as u64)
                .wrapping_mul(1442695040888963407u64)
                .wrapping_add(seed)
                >> 33)
                % 1001) as f32;
            let val = half::bf16::from_f32((x / 500.0 - 1.0) * scale);
            out.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        out
    }

    fn pos_f32_payload(count: usize, base: f32, step: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for i in 0..count {
            let val = base + (i as f32) * step;
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn build_synthetic_weights(
        shape: &LoopShape,
        rope_factor: f32,
    ) -> (tempfile::NamedTempFile, DecisionWeights) {
        const ALIGN: u64 = 32;
        struct Spec {
            name: String,
            dims: Vec<u64>,
            ty: GgufType,
            data: Vec<u8>,
        }
        let mut specs = Vec::new();
        fn add_mat(
            specs: &mut Vec<Spec>,
            name: String,
            rows: usize,
            cols: usize,
            ty: GgufType,
            seed: u64,
            scale: f32,
        ) {
            let data = match ty {
                GgufType::F16 => f16_payload(rows * cols, seed, scale),
                GgufType::Bf16 => bf16_payload(rows * cols, seed, scale),
                _ => f32_payload(rows * cols, seed, scale),
            };
            specs.push(Spec {
                name,
                dims: vec![cols as u64, rows as u64],
                ty,
                data,
            });
        }
        fn add_vec(specs: &mut Vec<Spec>, name: String, len: usize, data: Vec<u8>) {
            specs.push(Spec {
                name,
                dims: vec![len as u64],
                ty: GgufType::F32,
                data,
            });
        }
        add_mat(
            &mut specs,
            "token_embd.weight".into(),
            shape.vocab,
            shape.hidden,
            GgufType::F16,
            11,
            0.25,
        );
        add_vec(
            &mut specs,
            "output_norm.weight".into(),
            shape.hidden,
            pos_f32_payload(shape.hidden, 0.9, 0.001),
        );
        add_mat(
            &mut specs,
            "cls.output.weight".into(),
            2,
            shape.hidden,
            GgufType::F16,
            17,
            0.1,
        );

        // Layer 0: GDN Delta (F16 + BF16 mix), Layer 1: Gated Full Attention (F16 + BF16 mix).
        let conv_dim = shape.conv_dim();
        let qkvz = shape.qkvz_dim();
        let inner = shape.delta_inner();
        add_vec(
            &mut specs,
            "blk.0.attn_norm.weight".into(),
            shape.hidden,
            pos_f32_payload(shape.hidden, 0.8, 0.002),
        );
        add_vec(
            &mut specs,
            "blk.0.post_attention_norm.weight".into(),
            shape.hidden,
            pos_f32_payload(shape.hidden, 0.85, 0.002),
        );
        add_mat(
            &mut specs,
            "blk.0.attn_qkv_gate.weight".into(),
            qkvz,
            shape.hidden,
            GgufType::F16,
            23,
            0.08,
        );
        add_mat(
            &mut specs,
            "blk.0.ssm_beta_alpha.weight".into(),
            2 * shape.delta_value_heads,
            shape.hidden,
            GgufType::Bf16,
            29,
            0.08,
        );
        add_mat(
            &mut specs,
            "blk.0.ssm_out.weight".into(),
            shape.hidden,
            inner,
            GgufType::F16,
            31,
            0.08,
        );
        specs.push(Spec {
            name: "blk.0.ssm_conv1d.weight".into(),
            dims: vec![shape.conv_kernel as u64, conv_dim as u64],
            ty: GgufType::F32,
            data: f32_payload(shape.conv_kernel * conv_dim, 37, 0.15),
        });
        // Negative ssm_a convention (-exp(A_log)).
        add_vec(
            &mut specs,
            "blk.0.ssm_a".into(),
            shape.delta_value_heads,
            pos_f32_payload(shape.delta_value_heads, -0.5, -0.1),
        );
        add_vec(
            &mut specs,
            "blk.0.ssm_dt.bias".into(),
            shape.delta_value_heads,
            pos_f32_payload(shape.delta_value_heads, -0.2, 0.05),
        );
        add_vec(
            &mut specs,
            "blk.0.ssm_norm.weight".into(),
            shape.delta_value_dim,
            pos_f32_payload(shape.delta_value_dim, 0.9, 0.001),
        );
        add_mat(
            &mut specs,
            "blk.0.ffn_gate.weight".into(),
            shape.feed_forward,
            shape.hidden,
            GgufType::Bf16,
            41,
            0.06,
        );
        add_mat(
            &mut specs,
            "blk.0.ffn_up.weight".into(),
            shape.feed_forward,
            shape.hidden,
            GgufType::F16,
            43,
            0.06,
        );
        add_mat(
            &mut specs,
            "blk.0.ffn_down.weight".into(),
            shape.hidden,
            shape.feed_forward,
            GgufType::Bf16,
            47,
            0.06,
        );

        let qk = shape.heads_q * shape.head_dim;
        let kv = shape.heads_kv * shape.head_dim;
        add_vec(
            &mut specs,
            "blk.1.attn_norm.weight".into(),
            shape.hidden,
            pos_f32_payload(shape.hidden, 0.95, 0.001),
        );
        add_vec(
            &mut specs,
            "blk.1.post_attention_norm.weight".into(),
            shape.hidden,
            pos_f32_payload(shape.hidden, 0.9, 0.001),
        );
        add_mat(
            &mut specs,
            "blk.1.attn_q.weight".into(),
            2 * qk,
            shape.hidden,
            GgufType::F16,
            53,
            0.08,
        );
        add_mat(
            &mut specs,
            "blk.1.attn_k.weight".into(),
            kv,
            shape.hidden,
            GgufType::Bf16,
            59,
            0.08,
        );
        add_mat(
            &mut specs,
            "blk.1.attn_v.weight".into(),
            kv,
            shape.hidden,
            GgufType::F16,
            61,
            0.08,
        );
        add_mat(
            &mut specs,
            "blk.1.attn_output.weight".into(),
            shape.hidden,
            qk,
            GgufType::Bf16,
            67,
            0.08,
        );
        add_vec(
            &mut specs,
            "blk.1.attn_q_norm.weight".into(),
            shape.head_dim,
            pos_f32_payload(shape.head_dim, 0.9, 0.002),
        );
        add_vec(
            &mut specs,
            "blk.1.attn_k_norm.weight".into(),
            shape.head_dim,
            pos_f32_payload(shape.head_dim, 0.95, 0.002),
        );
        add_mat(
            &mut specs,
            "blk.1.ffn_gate.weight".into(),
            shape.feed_forward,
            shape.hidden,
            GgufType::F16,
            71,
            0.06,
        );
        add_mat(
            &mut specs,
            "blk.1.ffn_up.weight".into(),
            shape.feed_forward,
            shape.hidden,
            GgufType::Bf16,
            73,
            0.06,
        );
        add_mat(
            &mut specs,
            "blk.1.ffn_down.weight".into(),
            shape.hidden,
            shape.feed_forward,
            GgufType::F16,
            79,
            0.06,
        );

        let mut head = b"GGUF".to_vec();
        head.extend_from_slice(&3u32.to_le_bytes());
        head.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        let mut offsets = Vec::with_capacity(specs.len());
        let mut at = 0u64;
        for s in &specs {
            head.extend_from_slice(&gguf_string(&s.name));
            head.extend_from_slice(&(s.dims.len() as u32).to_le_bytes());
            for d in &s.dims {
                head.extend_from_slice(&d.to_le_bytes());
            }
            head.extend_from_slice(&s.ty.id().to_le_bytes());
            head.extend_from_slice(&at.to_le_bytes());
            offsets.push(at);
            at = (at + s.data.len() as u64).div_ceil(ALIGN) * ALIGN;
        }
        let data_start = (head.len() as u64).div_ceil(ALIGN) * ALIGN;
        head.resize(data_start as usize, 0);
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = File::create(tmp.path()).unwrap();
        file.write_all_at(&head, 0).unwrap();
        for (s, off) in specs.iter().zip(&offsets) {
            file.write_all_at(&s.data, data_start + off).unwrap();
        }
        file.set_len(data_start + at).unwrap();

        let limits = GgufLimits {
            max_header_bytes: 1 << 22,
            max_tensor_bytes: 1 << 28,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(tmp.path(), limits, None).unwrap());
        let header = gguf.header();
        let l0 = weights::block_weights(&gguf, header, shape, "blk.0", true).unwrap();
        let l1 = weights::block_weights(&gguf, header, shape, "blk.1", false).unwrap();
        let token_embd =
            weights::matrix(&gguf, "token_embd.weight", shape.vocab, shape.hidden).unwrap();
        let output_norm =
            weights::f32_vector(&gguf, header, "output_norm.weight", shape.hidden).unwrap();
        let classes = weights::matrix(&gguf, "cls.output.weight", 2, shape.hidden).unwrap();
        let dw = DecisionWeights {
            gguf,
            shape: *shape,
            rope: RopePlan {
                dims: shape.head_dim,
                sections: [shape.head_dim / 2, 0, 0, 0],
                freq_base: 10000.0,
                factor: rope_factor,
                original_context: 2048,
            },
            layers: vec![l0, l1],
            recurrent: vec![true, false],
            token_embd,
            output_norm,
            classes,
            codes: vec!["A".into(), "B".into()],
        };
        (tmp, dw)
    }

    #[test]
    fn metal_synthetic_trunk_matches_host_and_packs_multi_sequence_batch() {
        if MetalContext::new().is_err() {
            return;
        }
        let shape = LoopShape {
            hidden: 128,
            feed_forward: 256,
            heads_q: 2,
            heads_kv: 1,
            head_dim: 64,
            delta_key_heads: 1,
            delta_value_heads: 1,
            delta_key_dim: 128,
            delta_value_dim: 128,
            conv_kernel: 4,
            vocab: 32,
            context: 2048,
            eps: GDN_EPS,
        };
        // Unsupported configs must fail with EngError::Checkpoint.
        let (_t_rope, bad_rope) = build_synthetic_weights(&shape, 2.0);
        assert!(matches!(
            DecisionMetal::open(&bad_rope),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_delta = shape;
        bad_delta.delta_key_dim = 64;
        let (_t_delta, bad_delta_w) = build_synthetic_weights(&bad_delta, 1.0);
        assert!(matches!(
            DecisionMetal::open(&bad_delta_w),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_eps = shape;
        bad_eps.eps = 1e-5;
        let (_t_eps, bad_eps_w) = build_synthetic_weights(&bad_eps, 1.0);
        assert!(matches!(
            DecisionMetal::open(&bad_eps_w),
            Err(EngError::Checkpoint(_))
        ));

        let (_tmp, dw) = build_synthetic_weights(&shape, 1.0);
        let metal = DecisionMetal::open(&dw).unwrap();
        let ledger = metal.resource_ledger();
        let domain = ledger.canonical_device_domain();
        let cat_bytes = |cat| {
            ledger
                .snapshot()
                .category(domain, cat)
                .committed_physical_bytes()
        };
        let dense_bytes = cat_bytes(ResourceCategory::DenseWeights);
        assert!(dense_bytes > 0);
        assert_eq!(cat_bytes(ResourceCategory::ExecutionWorkspace), 0);

        let mut projector = GgufProjector::new(Arc::clone(&dw.gguf)).with_workers(2);
        let seq_long: [u32; 9] = [1, 5, 3, 12, 7, 19, 2, 24, 11];
        let seq_short: [u32; 3] = [4, 15, 8];
        let seq_mid: [u32; 6] = [9, 0, 21, 6, 13, 27];

        // 1. Full-sequence parity vs CPU host trunk.
        let host_rows = super::super::decision::trunk(&mut projector, &dw, &seq_long).unwrap();
        let metal_rows = metal.rows(&mut projector, &dw, &seq_long).unwrap();
        assert_eq!(host_rows.len(), metal_rows.len());
        let mut worst_abs = 0.0f32;
        let mut host_max = 0.0f32;
        for (h_row, m_row) in host_rows.iter().zip(&metal_rows) {
            for (&a, &b) in h_row.iter().zip(m_row) {
                host_max = host_max.max(a.abs());
                worst_abs = worst_abs.max((a - b).abs());
            }
        }
        eprintln!(
            "synthetic 2-layer metal vs host (9 tokens): worst_abs={worst_abs:e} host_max={host_max:e}"
        );
        assert!(
            worst_abs < 1e-3,
            "worst_abs={worst_abs:e} host_max={host_max:e}"
        );

        // 2. Packed multi-sequence batch (longer before shorter) matches single-sequence & host.
        let cancel = AtomicBool::new(false);
        let seqs: [&[u32]; 3] = [&seq_long, &seq_short, &seq_mid];
        let packed = metal
            .readout_rows_batch(&mut projector, &dw, &seqs, &cancel)
            .unwrap()
            .unwrap();
        assert_eq!(packed.len(), 3);
        for (idx, &seq) in seqs.iter().enumerate() {
            let single = metal
                .readout_rows_batch(&mut projector, &dw, &[seq], &cancel)
                .unwrap()
                .unwrap();
            let host = super::super::decision::trunk(&mut projector, &dw, seq).unwrap();
            let host_last = host.last().unwrap();
            let mut vs_single = 0.0f32;
            let mut vs_host = 0.0f32;
            for ((&p, &s), &h) in packed[idx].iter().zip(&single[0]).zip(host_last) {
                vs_single = vs_single.max((p - s).abs());
                vs_host = vs_host.max((p - h).abs());
            }
            eprintln!(
                "seq[{idx}] len={}: packed_vs_single={vs_single:e} packed_vs_host={vs_host:e}",
                seq.len()
            );
            assert!(vs_single < 1e-5, "seq[{idx}] vs_single={vs_single:e}");
            assert!(vs_host < 1e-3, "seq[{idx}] vs_host={vs_host:e}");
        }

        // 3. Cancellation returns Ok(None).
        let canceled = AtomicBool::new(true);
        assert!(
            metal
                .readout_rows_batch(&mut projector, &dw, &seqs, &canceled)
                .unwrap()
                .is_none()
        );

        // 4. DenseWeights retained while open; ExecutionWorkspace released after every pass.
        assert_eq!(cat_bytes(ResourceCategory::DenseWeights), dense_bytes);
        assert_eq!(cat_bytes(ResourceCategory::ExecutionWorkspace), 0);
    }

    #[test]
    fn auto_live_free_bytes_fails_closed_when_vm_stat_is_unavailable() {
        let ws = super::super::decision::STAGED_WEIGHT_BYTES + ACTIVATION_HEADROOM_BYTES;
        assert_eq!(live_free_bytes_from(ws, None), ws);
        assert_eq!(auto_live_free_bytes_from(ws, None), None);
        assert_eq!(
            auto_live_free_bytes_from(ws, Some((ws - 1) as u64)),
            Some(ws - 1)
        );
        assert_eq!(
            auto_live_free_bytes_from(ws, Some((ws + 1024) as u64)),
            Some(ws)
        );
        assert_eq!(auto_live_free_bytes_from(ws, Some(u64::MAX)), Some(ws));
    }

    /// On a live Apple Silicon host, `qualified_default` matches weights plus activation headroom.
    #[test]
    #[ignore = "needs a Metal device"]
    fn qualified_default_matches_metal_live_free_memory() {
        let working_set = {
            let ctx = MetalContext::new().unwrap();
            ctx.recommended_max_working_set_size().unwrap()
        };
        let expected = auto_live_free_bytes_from(working_set, available_memory_bytes())
            .is_some_and(fits_with_headroom);
        assert_eq!(qualified_default(), expected);
    }
}
