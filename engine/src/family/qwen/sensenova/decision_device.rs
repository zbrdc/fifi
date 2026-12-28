//! The SenseNova-Decision trunk on a CUDA device. One pass covers a whole prompt: the shared
//! kernels run over the checkpoint's own floating-point weight blocks, with f32 activations,
//! and nothing persists between passes. A pass takes the token embedding rows from the host and
//! returns the hidden row of every token, the input of the host readout.
//!
//! `DecisionDevice::open` stages every weight once, with the bytes of the file as stored. The
//! dense matvec reads `F32`, `F16` and `BF16` itself, so no quantization sits in between.
//! A recurrent block runs the conv kernel and the sequential scan over zeroed states. An
//! attention block runs the chunked-prefill preparation, the full-row attention over every
//! key and its output gate. Each norm is the fused residual-add and RMSNorm kernel, so a
//! block makes one pass over its rows.

use crate::{
    EngError,
    family::mem::resource_ledger::{
        CommittedAllocation, ResourceCategory, ResourceLedger, ResourceOwnerId, ResourceOwnerKind,
    },
    family::{
        project::{Projector, gguf::GgufMatrix},
        qwen::sensenova::decision::DecisionWeights,
        step::loop_shape::LoopShape,
    },
    kernels::cuda::{
        Admission, CudaContext, DeviceBuffer, DeviceRange, DeviceStream, Growth, WorkspaceShape,
        plan::{TILE_COLS, TILE_ROWS},
        prefill::{
            attn_full_rows::{AttnFullRowsCall, AttnFullRowsShape, MAX_ROWS},
            attn_prep_chunk::{AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode},
            gdn_scan_seq::{
                GDN_SCAN_EPS, GDN_SCAN_HEAD_DIM, GdnForm, GdnGate, GdnKeyHeads, GdnL2,
                GdnScanSeqCall, ScanShape, ScanWeights,
            },
            swiglu_rows::{SwigluRowsCall, SwigluRowsShape},
        },
        resident::{
            add_norm_pack::AddNormCall,
            attn_prep::{RopeParams, SlotMode},
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape},
            gdn_conv::{ConvCall, ConvShape, conv_bytes},
        },
    },
    weights::{GgufType, GgufWeights},
};

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(crate) use super::decision::{ACTIVATION_HEADROOM_BYTES, STAGED_WEIGHT_BYTES};
use super::weights::{Layer, Mixer};

/// Returns true for a device with staged weight capacity plus activation headroom.
pub(crate) fn fits_with_headroom(free_bytes: usize) -> bool {
    free_bytes >= STAGED_WEIGHT_BYTES.saturating_add(ACTIVATION_HEADROOM_BYTES)
}

/// Sums the byte footprint of every tensor and vector staged on the device.
pub(crate) fn staged_weight_bytes(weights: &DecisionWeights) -> Result<usize, EngError> {
    let tensor_bytes = |matrix: &GgufMatrix| -> Result<usize, EngError> {
        let name = matrix.name();
        let tensor = weights
            .gguf
            .header()
            .tensor(name)
            .ok_or_else(|| unsupported(&format!("tensor {name} is missing")))?;
        usize::try_from(tensor.byte_len())
            .map_err(|_| unsupported(&format!("tensor {name} does not fit the address space")))
    };
    let vec_bytes = |values: &[f32]| values.len().checked_mul(4);
    let mut total =
        vec_bytes(&weights.output_norm).ok_or_else(|| unsupported("output_norm size overflows"))?;
    for layer in &weights.layers {
        let mut add = |bytes: usize| -> Result<(), EngError> {
            total = total
                .checked_add(bytes)
                .ok_or_else(|| unsupported("staged weight byte sum overflows"))?;
            Ok(())
        };
        add(vec_bytes(&layer.attn_norm).ok_or_else(|| unsupported("norm size overflows"))?)?;
        add(vec_bytes(&layer.post_norm).ok_or_else(|| unsupported("norm size overflows"))?)?;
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
                    add(tensor_bytes(m)?)?;
                }
                for v in [conv, a, dt_bias, norm] {
                    add(vec_bytes(v).ok_or_else(|| unsupported("vector size overflows"))?)?;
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
                    add(tensor_bytes(m)?)?;
                }
                for vec in [q_norm, k_norm] {
                    add(vec_bytes(vec).ok_or_else(|| unsupported("vector size overflows"))?)?;
                }
            }
        }
        for m in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down] {
            add(tensor_bytes(m)?)?;
        }
    }
    Ok(total)
}

/// The value of an unset switch on Linux `native-cuda` builds.
/// Returns true for a visible device 0 with enough free memory for weights and headroom.
/// Returns false for a missing device, a failed memory query, or insufficient free memory.
pub(crate) fn qualified_default() -> bool {
    matches!(crate::kernels::cuda::device_count(), Ok(count) if count > 0)
        && crate::kernels::cuda::memory_info_first_device()
            .is_ok_and(|(free, _)| fits_with_headroom(free))
}

/// Threads of the parallel file read of one staged tensor.
const READ_THREADS: usize = 4;
/// Bytes of the pack scratch `add_norm_pack` writes below 17 rows.
const PACK_BYTES: usize = 1_048_592;
/// Free device memory kept outside transient batch workspaces.
pub(crate) const WORK_FREE_MARGIN_BYTES: usize = 128 * 1024 * 1024;
/// Maximum activation rows allowed in a single batched pass across shared kernels.
const MAX_BATCH_TOKENS: usize = if MAX_ROWS < DenseGemvShape::MAX_ACTIVATION_ROWS {
    MAX_ROWS
} else {
    DenseGemvShape::MAX_ACTIVATION_ROWS
};

fn round_16(bytes: usize) -> Result<usize, EngError> {
    bytes
        .checked_add(15)
        .map(|n| (n / 16) * 16)
        .ok_or_else(|| EngError::MemoryPlan("sensenova-decision: workspace size overflows".into()))
}

fn row_bytes(tokens: usize, width: usize) -> Result<usize, EngError> {
    tokens
        .checked_mul(width)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("sensenova-decision: workspace size overflows".into()))
}

struct WorkLayout {
    delta_ld: usize,
    conv_dim: usize,
    q_width: usize,
    kv_width: usize,
    attn_ld: usize,
    ffn_width: usize,
    core_width: usize,
    conv_state: usize,
    scan_state: usize,
    pack: usize,
    total_bytes: usize,
}

impl WorkLayout {
    fn new(tokens: usize, shape: &LoopShape) -> Result<Self, EngError> {
        let overflow =
            || EngError::MemoryPlan("sensenova-decision: workspace size overflows".into());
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
        let conv_state = conv_bytes(ConvShape {
            m: 1,
            channels: conv_dim,
            ld: delta_ld,
        })?
        .state;
        let scan_state = shape
            .delta_value_heads
            .checked_mul(shape.delta_key_dim)
            .and_then(|n| n.checked_mul(shape.delta_value_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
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
        let ffn_width = shape.feed_forward.checked_mul(2).ok_or_else(overflow)?;
        let core_width = delta_inner.max(q_width);
        let pack = tokens
            .checked_mul(shape.hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?
            .max(PACK_BYTES);
        let widths = [
            shape.hidden,
            shape.hidden,
            shape.hidden,
            core_width,
            delta_ld,
            conv_dim,
            attn_ld,
            q_width,
            kv_width,
            kv_width,
            ffn_width,
            shape.feed_forward,
        ];
        let mut total_bytes = 0usize;
        for width in widths {
            total_bytes = total_bytes
                .checked_add(round_16(row_bytes(tokens, width)?)?)
                .ok_or_else(overflow)?;
        }
        for fixed in [conv_state, scan_state, pack] {
            total_bytes = total_bytes
                .checked_add(round_16(fixed)?)
                .ok_or_else(overflow)?;
        }
        Ok(Self {
            delta_ld,
            conv_dim,
            q_width,
            kv_width,
            attn_ld,
            ffn_width,
            core_width,
            conv_state,
            scan_state,
            pack,
            total_bytes,
        })
    }
}

/// Computes the exact 16-byte-rounded device bytes of all 15 `Work` buffers.
pub(crate) fn work_bytes(tokens: usize, shape: &LoopShape) -> Result<usize, EngError> {
    Ok(WorkLayout::new(tokens, shape)?.total_bytes)
}

/// Returns true for a shape whose per-sequence slice strides are 16-byte aligned.
pub(crate) fn can_batch_slices(shape: &LoopShape) -> bool {
    let widths = [
        shape.hidden,
        shape.delta_inner(),
        shape.heads_q * shape.head_dim,
        shape.heads_kv * shape.head_dim,
        shape.conv_dim(),
        shape.qkvz_dim() + 2 * shape.delta_value_heads,
        2 * (shape.heads_q + shape.heads_kv) * shape.head_dim,
    ];
    widths.into_iter().all(|w| w > 0 && w.is_multiple_of(4))
}

/// Returns authoritative device batching headroom clamped by live device free memory.
pub(crate) fn batch_headroom_bytes(ledger: &ResourceLedger, device_free: usize) -> usize {
    let avail = ledger.domain_headroom(ledger.canonical_device_domain());
    usize::try_from(avail)
        .unwrap_or(usize::MAX)
        .min(device_free)
}

/// Computes the largest batch token count fitting `free_bytes` minus safety margin.
pub(crate) fn max_batch_tokens_for_free(free_bytes: usize, shape: &LoopShape) -> usize {
    let budget = free_bytes.saturating_sub(WORK_FREE_MARGIN_BYTES);
    match work_bytes(1, shape) {
        Ok(b) if b <= budget => {}
        _ => return 0,
    }
    let (mut lo, mut hi) = (1usize, MAX_BATCH_TOKENS);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if work_bytes(mid, shape).is_ok_and(|b| b <= budget) {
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

fn token_offsets(lengths: &[usize]) -> Vec<(usize, usize)> {
    let mut off = 0usize;
    lengths
        .iter()
        .map(|&len| {
            let cur = off;
            off += len;
            (cur, len)
        })
        .collect()
}

fn unsupported(detail: &str) -> EngError {
    EngError::Checkpoint(format!(
        "sensenova-decision: the device trunk refuses this checkpoint: {detail}"
    ))
}

/// The place of one fused projection, (`m`, `ld_x`, `col`, `ld_y`). The call covers `m` rows.
/// A row of `x` holds `ld_x` floats. The outputs start at column `col` of a row of `ld_y`
/// floats.
struct At(usize, usize, usize, usize);

/// The smallest workspace the context accepts, one tile: this trunk keeps its own activations.
fn admission() -> Admission {
    Admission {
        shapes: vec![WorkspaceShape {
            n_rows: TILE_ROWS as usize,
            k: TILE_COLS as usize,
            tokens: 1,
        }],
        growth: Growth::Fixed,
    }
}

/// Refuses a prompt above the row cap of the shared kernels. The refusal comes before the
/// trunk gathers the embedding rows or allocates a device buffer. The host pass takes the
/// model's whole context. The device pass takes one row block.
fn check_tokens(tokens: usize) -> Result<(), EngError> {
    if tokens > MAX_ROWS {
        return Err(EngError::BadRequest(format!(
            "sensenova-decision: the device trunk takes at most {MAX_ROWS} tokens in one pass \
             and this prompt has {tokens}. --device cpu takes the model's context"
        )));
    }
    Ok(())
}

/// Uploads `values` as f32.
fn f32_buffer(ctx: &CudaContext, values: &[f32]) -> Result<DeviceBuffer, EngError> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    ctx.upload(&bytes)
}

/// A weight matrix on the device with the bytes of the file as stored.
struct Matrix {
    buffer: DeviceBuffer,
    dtype: DenseDtype,
    rows: usize,
    cols: usize,
}

impl Matrix {
    /// Reads tensor `matrix` and uploads it. The dense matvec reads `F32`, `F16` and `BF16` as
    /// stored. Every other type is a refusal.
    fn upload(
        gguf: &GgufWeights,
        ctx: &CudaContext,
        matrix: &GgufMatrix,
    ) -> Result<Self, EngError> {
        let name = matrix.name();
        let (rows, cols) = matrix.shape();
        let tensor = gguf
            .header()
            .tensor(name)
            .ok_or_else(|| unsupported(&format!("tensor {name} is missing")))?;
        let dtype = match tensor.ggml_type() {
            GgufType::F32 => DenseDtype::F32,
            GgufType::F16 => DenseDtype::F16,
            GgufType::Bf16 => DenseDtype::Bf16,
            other => {
                return Err(unsupported(&format!(
                    "tensor {name} has type {other:?}; the trunk reads F32, F16 and BF16"
                )));
            }
        };
        let bytes = usize::try_from(tensor.byte_len())
            .map_err(|_| unsupported(&format!("tensor {name} does not fit the address space")))?;
        let mut host = vec![0u8; bytes];
        gguf.read_range_parallel(name, 0, &mut host, READ_THREADS)?;
        Ok(Self {
            buffer: ctx.upload(&host)?,
            dtype,
            rows,
            cols,
        })
    }

    /// Queues `y[t][col..][..rows] = x[t][..cols] . W^T` for the `m` rows of `at`.
    fn project(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        at: At,
    ) -> Result<(), EngError> {
        let At(m, ld_x, col, ld_y) = at;
        let start = y.offset() + col * 4;
        let y = y.buffer().range(start, ((m - 1) * ld_y + self.rows) * 4)?;
        ctx.dense_gemv(
            stream,
            DenseGemvCall {
                shape: DenseGemvShape {
                    m,
                    rows: self.rows,
                    cols: self.cols,
                    ld_x,
                    ld_y,
                },
                dtype: self.dtype,
                w: self.buffer.range(0, self.buffer.bytes())?,
                x,
                y,
            },
        )
    }
}

/// The mixer weights of one block on the device.
enum MixerWeights {
    Delta {
        qkvz: Matrix,
        beta_alpha: Matrix,
        out: Matrix,
        conv: DeviceBuffer,
        a: DeviceBuffer,
        dt_bias: DeviceBuffer,
        norm: DeviceBuffer,
    },
    Attn {
        q: Matrix,
        k: Matrix,
        v: Matrix,
        o: Matrix,
        q_norm: DeviceBuffer,
        k_norm: DeviceBuffer,
    },
}

/// The weights of one block on the device.
struct Block {
    attn_norm: DeviceBuffer,
    post_norm: DeviceBuffer,
    mixer: MixerWeights,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Block {
    /// Reads and uploads every weight of `layer`.
    fn stage(gguf: &GgufWeights, ctx: &CudaContext, layer: &Layer) -> Result<Self, EngError> {
        let matrix = |matrix: &GgufMatrix| Matrix::upload(gguf, ctx, matrix);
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
                qkvz: matrix(qkvz)?,
                beta_alpha: matrix(beta_alpha)?,
                out: matrix(out)?,
                conv: f32_buffer(ctx, conv)?,
                a: f32_buffer(ctx, a)?,
                dt_bias: f32_buffer(ctx, dt_bias)?,
                norm: f32_buffer(ctx, norm)?,
            },
            Mixer::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
            } => MixerWeights::Attn {
                q: matrix(q)?,
                k: matrix(k)?,
                v: matrix(v)?,
                o: matrix(o)?,
                q_norm: f32_buffer(ctx, q_norm)?,
                k_norm: f32_buffer(ctx, k_norm)?,
            },
        };
        Ok(Self {
            attn_norm: f32_buffer(ctx, &layer.attn_norm)?,
            post_norm: f32_buffer(ctx, &layer.post_norm)?,
            mixer,
            gate: matrix(&layer.ffn_gate)?,
            up: matrix(&layer.ffn_up)?,
            down: matrix(&layer.ffn_down)?,
        })
    }
}

/// The activations of one pass, `tokens` rows in every buffer.
/// `_alloc` sits last so all device buffers drop before ledger bytes release.
struct Work {
    tokens: usize,
    /// The residual rows. The pass writes the embedding here at its start.
    residual: DeviceBuffer,
    /// The normalized rows, the input of every projection.
    normed: DeviceBuffer,
    /// The mixer output of the current block, then its FFN output.
    mixer: DeviceBuffer,
    /// The scan rows of a recurrent block, or the attended rows of an attention block.
    core: DeviceBuffer,
    /// The recurrent projection rows `[qkvz | beta | alpha]`.
    delta_proj: DeviceBuffer,
    conv_rows: DeviceBuffer,
    conv_state: DeviceBuffer,
    scan_state: DeviceBuffer,
    /// The attention projection rows `[q | gate] per head | k | v`.
    attn_proj: DeviceBuffer,
    q_rows: DeviceBuffer,
    k_rows: DeviceBuffer,
    v_rows: DeviceBuffer,
    /// The FFN projection rows `[gate | up]`.
    ffn: DeviceBuffer,
    gated: DeviceBuffer,
    /// The fp16 pack scratch of the norm kernel. No consumer reads it here.
    pack: DeviceBuffer,
    _alloc: CommittedAllocation,
}

impl Work {
    fn new(
        ctx: &CudaContext,
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        tokens: usize,
        shape: &LoopShape,
    ) -> Result<Self, EngError> {
        let layout = WorkLayout::new(tokens, shape)?;
        let reservation = ledger
            .try_reserve(
                owner,
                ledger.canonical_device_domain(),
                ResourceCategory::ExecutionWorkspace,
                layout.total_bytes as u64,
            )
            .map_err(|err| EngError::MemoryPlan(format!("sensenova-decision: {err}")))?;
        let buffer =
            |bytes: usize| -> Result<DeviceBuffer, EngError> { ctx.allocate(round_16(bytes)?) };
        let rows =
            |width: usize| -> Result<DeviceBuffer, EngError> { buffer(row_bytes(tokens, width)?) };
        let work = Self {
            tokens,
            residual: rows(shape.hidden)?,
            normed: rows(shape.hidden)?,
            mixer: rows(shape.hidden)?,
            core: rows(layout.core_width)?,
            delta_proj: rows(layout.delta_ld)?,
            conv_rows: rows(layout.conv_dim)?,
            // The byte count is the conv kernel's own: its state ring holds three taps a channel.
            conv_state: buffer(layout.conv_state)?,
            scan_state: buffer(layout.scan_state)?,
            attn_proj: rows(layout.attn_ld)?,
            q_rows: rows(layout.q_width)?,
            k_rows: rows(layout.kv_width)?,
            v_rows: rows(layout.kv_width)?,
            ffn: rows(layout.ffn_width)?,
            gated: rows(shape.feed_forward)?,
            pack: buffer(layout.pack)?,
            _alloc: reservation.commit(),
        };
        Ok(work)
    }
}

/// The trunk on one CUDA device: the staged blocks. Every pass allocates its own workspace
/// with the row count of its prompt, so nothing of one question carries into the next. Fields
/// drop in declaration order: buffers first, then the ledger commitment, then the context.
pub(crate) struct DecisionDevice {
    stream: DeviceStream,
    shape: LoopShape,
    /// The rotary dimension count and base of the attention blocks.
    rope: (usize, f32),
    blocks: Vec<Block>,
    output_norm: DeviceBuffer,
    _weights_alloc: CommittedAllocation,
    owner: ResourceOwnerId,
    ledger: Arc<ResourceLedger>,
    ctx: CudaContext,
}

impl DecisionDevice {
    /// Takes an adapter lease, reserves weight memory in `ResourceLedger`, and stages all blocks.
    pub(crate) fn open(weights: &DecisionWeights) -> Result<Self, EngError> {
        let shape = &weights.shape;
        if weights.rope.factor != 1.0 {
            return Err(unsupported(
                "it scales the rope; the trunk takes the plain rope",
            ));
        }
        let dims = (shape.delta_key_dim, shape.delta_value_dim);
        if dims != (GDN_SCAN_HEAD_DIM, GDN_SCAN_HEAD_DIM) {
            return Err(unsupported(&format!(
                "its recurrent heads are {dims:?} lanes wide; the scan takes 128 by 128"
            )));
        }
        if shape.eps.to_bits() != GDN_SCAN_EPS.to_bits() {
            return Err(unsupported(&format!(
                "its norm eps is {}; the scan takes {GDN_SCAN_EPS}",
                shape.eps
            )));
        }
        let staged_bytes = staged_weight_bytes(weights)?;
        let required = staged_bytes.saturating_add(ACTIVATION_HEADROOM_BYTES);
        let ctx = CudaContext::with_admission(&admission())?;
        let mem = ctx.memory_info()?;
        if mem.free < required {
            return Err(EngError::MemoryPlan(format!(
                "sensenova-decision: device needs {required} B ({staged_bytes} B weights + \
                 {ACTIVATION_HEADROOM_BYTES} B headroom), free VRAM is {} B",
                mem.free
            )));
        }
        let ledger = ResourceLedger::cuda_arc(&ctx)?;
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "sensenova-decision");
        let reservation = ledger
            .try_reserve(
                owner,
                ledger.canonical_device_domain(),
                ResourceCategory::DenseWeights,
                staged_bytes as u64,
            )
            .map_err(|err| EngError::MemoryPlan(format!("sensenova-decision: {err}")))?;
        let stream = ctx.stream()?;
        let started = std::time::Instant::now();
        let blocks = weights
            .layers
            .iter()
            .map(|layer| Block::stage(&weights.gguf, &ctx, layer))
            .collect::<Result<Vec<_>, EngError>>()?;
        let output_norm = f32_buffer(&ctx, &weights.output_norm)?;
        let weights_alloc = reservation.commit();
        eprintln!(
            "sensenova-decision: {} blocks ({staged_bytes} B) staged on the device in {:.1} s",
            blocks.len(),
            started.elapsed().as_secs_f32()
        );
        Ok(Self {
            stream,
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

    /// Returns the shared `ResourceLedger` tracking this device's staged weight allocation.
    pub(crate) fn resource_ledger(&self) -> Arc<ResourceLedger> {
        Arc::clone(&self.ledger)
    }

    /// The hidden rows of `tokens` after the last block, one per token: the trunk on the
    /// device over the token embedding that `projector` gathers on the host.
    #[cfg(test)]
    pub(crate) fn rows(
        &self,
        projector: &mut impl Projector<Weight = GgufMatrix>,
        weights: &DecisionWeights,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, EngError> {
        check_tokens(tokens.len())?;
        let embedding = projector.rows(&weights.token_embd, tokens)?;
        let hidden = self.trunk_batch(&embedding, &[tokens.len()], false)?;
        Ok(hidden
            .chunks_exact(self.shape.hidden)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// Returns the final readout row of each sequence, batching across one weight read.
    /// Checks `cancel` between batches and returns `Ok(None)` on cancellation.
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
            if len == 0 {
                return Err(EngError::BadRequest(
                    "sensenova-decision: empty prompt".into(),
                ));
            }
            check_tokens(len)?;
        }
        let max_tokens = if can_batch_slices(&self.shape) {
            let free = batch_headroom_bytes(&self.ledger, self.ctx.memory_info()?.free);
            max_batch_tokens_for_free(free, &self.shape)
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

    /// Runs one batched trunk pass over contiguous sequences in `lengths`.
    /// Setting `readouts_only` to true downloads only the last row per sequence.
    fn trunk_batch(
        &self,
        embedding: &[f32],
        lengths: &[usize],
        readouts_only: bool,
    ) -> Result<Vec<f32>, EngError> {
        let total_tokens: usize = lengths.iter().sum();
        if total_tokens == 0 || total_tokens > MAX_BATCH_TOKENS {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision: batch has {total_tokens} tokens, outside 1..={MAX_BATCH_TOKENS}"
            )));
        }
        let hidden = self.shape.hidden;
        if embedding.len() != total_tokens * hidden {
            return Err(EngError::BadRequest(format!(
                "sensenova-decision: the embedding holds {} values for {total_tokens} tokens of {hidden} lanes",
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
        let bytes: Vec<u8> = embedding
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        work.residual.write_at(&self.stream, 0, &bytes)?;
        let spans = token_offsets(lengths);
        for (at, block) in self.blocks.iter().enumerate() {
            self.block_batch(&work, at, block, &spans)?;
        }
        // The last FFN output joins the residual. The kernel always writes a norm; the readout
        // takes the residual, so no f32 norm output is asked for.
        self.norm(
            &work,
            Some(work.mixer.range(0, total_tokens * hidden * 4)?),
            &self.output_norm,
            false,
        )?;
        self.stream.synchronize()?;
        if readouts_only {
            let mut out = Vec::with_capacity(spans.len() * hidden);
            let mut row_bytes = vec![0u8; hidden * 4];
            for &(off, len) in &spans {
                let last = off + len - 1;
                let range = work.residual.range(last * hidden * 4, hidden * 4)?;
                self.ctx.download_range(range, &mut row_bytes)?;
                for chunk in row_bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
            }
            return Ok(out);
        }
        let mut out = vec![0u8; work.residual.bytes()];
        self.ctx.download(&work.residual, &mut out)?;
        out.truncate(total_tokens * hidden * 4);
        Ok(out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect())
    }

    /// The fused residual add and RMSNorm. The kernel adds `delta` to `residual`. The optional
    /// `out` buffer then receives `norm(residual) * weight`.
    fn norm(
        &self,
        work: &Work,
        delta: Option<DeviceRange<'_>>,
        weight: &DeviceBuffer,
        out: bool,
    ) -> Result<(), EngError> {
        let rows = work.tokens * self.shape.hidden * 4;
        self.ctx.add_norm_pack(
            &self.stream,
            AddNormCall {
                m: work.tokens,
                n: self.shape.hidden,
                eps: self.shape.eps,
                h: work.residual.range(0, rows)?,
                delta,
                weight: weight.range(0, weight.bytes())?,
                xf: work.pack.range(0, work.pack.bytes())?,
                norm_out: out.then(|| work.normed.range(0, rows)).transpose()?,
            },
        )
    }

    /// One block across batched sequences: shared norms, projections, and FFN, per-sequence mixers.
    fn block_batch(
        &self,
        work: &Work,
        at: usize,
        block: &Block,
        spans: &[(usize, usize)],
    ) -> Result<(), EngError> {
        let rows = work.tokens * self.shape.hidden * 4;
        let delta = (at > 0).then(|| work.mixer.range(0, rows)).transpose()?;
        self.norm(work, delta, &block.attn_norm, true)?;
        let normed = work.normed.range(0, rows)?;
        let mixer = work.mixer.range(0, rows)?;
        match &block.mixer {
            MixerWeights::Delta { .. } => self.delta_batch(work, block, normed, mixer, spans)?,
            MixerWeights::Attn { .. } => self.attention_batch(work, block, normed, mixer, spans)?,
        }
        self.norm(work, Some(mixer), &block.post_norm, true)?;
        self.ffn(work, block, normed, mixer)
    }

    /// The recurrent mixer of `block`: batched projections, isolated per-sequence conv and scan.
    fn delta_batch(
        &self,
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
            unreachable!("a recurrent block");
        };
        let (ctx, stream) = (&self.ctx, &self.stream);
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
        qkvz.project(ctx, stream, normed, proj, At(tokens, hidden, 0, ld))?;
        beta_alpha.project(ctx, stream, normed, proj, At(tokens, hidden, qkvz_dim, ld))?;
        let form = GdnForm {
            key_heads: GdnKeyHeads::Tiled,
            l2: GdnL2::AddEps,
            gate: GdnGate::Silu,
        };
        for &(off, len) in spans {
            let proj_s = work.delta_proj.range(off * ld * 4, len * ld * 4)?;
            let conv_out_s = work
                .conv_rows
                .range(off * conv_dim * 4, len * conv_dim * 4)?;
            let core_s = work.core.range(off * inner * 4, len * inner * 4)?;
            let conv_state_bytes = work.conv_state.bytes();
            let scan_state_bytes = work.scan_state.bytes();
            work.conv_state.zero_at(stream, 0, conv_state_bytes)?;
            ctx.gdn_conv(
                stream,
                ConvCall {
                    shape: ConvShape {
                        m: len,
                        channels: conv_dim,
                        ld,
                    },
                    proj: proj_s,
                    weights: conv.range(0, conv.bytes())?,
                    state: work.conv_state.range(0, conv_state_bytes)?,
                    out: conv_out_s,
                },
            )?;
            work.scan_state.zero_at(stream, 0, scan_state_bytes)?;
            let scan = ScanShape {
                m: len,
                p0: 0,
                ctx_tokens: len,
                n_k_heads: key_heads,
                n_v_heads: heads,
                head_dim: self.shape.delta_key_dim,
                conv_ld: conv_dim,
                ld,
                z_off: conv_dim,
                beta_off: qkvz_dim,
                alpha_off: qkvz_dim + heads,
            };
            ctx.gdn_scan_seq_form(
                stream,
                GdnScanSeqCall {
                    shape: scan,
                    eps: self.shape.eps,
                    conv: conv_out_s,
                    proj: proj_s,
                    weights: ScanWeights {
                        a: a.range(0, a.bytes())?,
                        dt_bias: dt_bias.range(0, dt_bias.bytes())?,
                        norm_w: norm.range(0, norm.bytes())?,
                    },
                    state: work.scan_state.range(0, scan_state_bytes)?,
                    o_out: core_s,
                    status: None,
                },
                form,
            )?;
        }
        let core = work.core.range(0, tokens * inner * 4)?;
        out.project(ctx, stream, core, mixer, At(tokens, inner, 0, hidden))
    }

    /// The attention mixer of `block`: batched projections, isolated per-sequence prep and attention.
    fn attention_batch(
        &self,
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
            unreachable!("an attention block");
        };
        let (ctx, stream) = (&self.ctx, &self.stream);
        let (tokens, hidden) = (work.tokens, self.shape.hidden);
        let (heads, kv_heads, head_dim) =
            (self.shape.heads_q, self.shape.heads_kv, self.shape.head_dim);
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let ld = 2 * q_width + 2 * kv_width;
        let proj = work.attn_proj.range(0, tokens * ld * 4)?;
        q.project(ctx, stream, normed, proj, At(tokens, hidden, 0, ld))?;
        k.project(
            ctx,
            stream,
            normed,
            proj,
            At(tokens, hidden, 2 * q_width, ld),
        )?;
        v.project(
            ctx,
            stream,
            normed,
            proj,
            At(tokens, hidden, 2 * q_width + kv_width, ld),
        )?;
        let (n_rot, rope_base) = self.rope;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for &(off, len) in spans {
            let proj_s = work.attn_proj.range(off * ld * 4, len * ld * 4)?;
            let q_s = work.q_rows.range(off * q_width * 4, len * q_width * 4)?;
            let k_s = work.k_rows.range(off * kv_width * 4, len * kv_width * 4)?;
            let v_s = work.v_rows.range(off * kv_width * 4, len * kv_width * 4)?;
            let core_s = work.core.range(off * q_width * 4, len * q_width * 4)?;
            ctx.attn_prep_chunk(
                stream,
                AttnPrepChunkCall {
                    shape: AttnPrepChunkShape {
                        m: len,
                        n_head: heads,
                        n_kv_head: kv_heads,
                        head_dim,
                        n_rot,
                        has_gate: true,
                        slot: SlotMode::Position,
                        rows: len,
                        ld,
                        p0: 0,
                    },
                    rope: RopeParams {
                        eps: self.shape.eps,
                        rope_base,
                    },
                    proj: proj_s,
                    norms: Some((
                        q_norm.range(0, q_norm.bytes())?,
                        k_norm.range(0, k_norm.bytes())?,
                    )),
                    q: q_s,
                    mode: PrepChunkMode::RowsOut {
                        k_rows: k_s,
                        v_rows: v_s,
                    },
                    status: None,
                    inv_freq: None,
                },
            )?;
            ctx.attn_full_rows(
                stream,
                AttnFullRowsCall {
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
                },
            )?;
        }
        let core = work.core.range(0, tokens * q_width * 4)?;
        o.project(ctx, stream, core, mixer, At(tokens, q_width, 0, hidden))
    }

    /// The FFN of `block`: the gate and up projections into one buffer, the SwiGLU and the
    /// down projection.
    fn ffn(
        &self,
        work: &Work,
        block: &Block,
        normed: DeviceRange<'_>,
        mixer: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (ctx, stream) = (&self.ctx, &self.stream);
        let (tokens, hidden) = (work.tokens, self.shape.hidden);
        let ff = self.shape.feed_forward;
        let gu = work.ffn.range(0, tokens * 2 * ff * 4)?;
        block
            .gate
            .project(ctx, stream, normed, gu, At(tokens, hidden, 0, 2 * ff))?;
        block
            .up
            .project(ctx, stream, normed, gu, At(tokens, hidden, ff, 2 * ff))?;
        let act = work.gated.range(0, tokens * ff * 4)?;
        ctx.swiglu_rows(
            stream,
            SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: tokens,
                    n_ff: ff,
                    up_off: ff,
                    ld_in: 2 * ff,
                    ld_out: ff,
                },
                gu,
                act,
            },
        )?;
        block
            .down
            .project(ctx, stream, act, mixer, At(tokens, ff, 0, hidden))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };

    use super::{
        ACTIVATION_HEADROOM_BYTES, EngError, LoopShape, MAX_BATCH_TOKENS, MAX_ROWS,
        STAGED_WEIGHT_BYTES, WORK_FREE_MARGIN_BYTES, batch_headroom_bytes, can_batch_slices,
        check_tokens, fits_with_headroom, max_batch_tokens_for_free, partition_batches,
        qualified_default, work_bytes,
    };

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
            eps: 1e-6,
        }
    }

    #[test]
    fn work_bytes_matches_pinned_decision_4b_formula() {
        let shape = decision_4b_shape();
        assert_eq!(work_bytes(735, &shape).unwrap(), 230_433_536);
        assert!(work_bytes(usize::MAX, &shape).is_err());
    }

    #[test]
    fn can_batch_slices_accepts_decision_4b_and_rejects_unaligned_width() {
        let shape = decision_4b_shape();
        assert!(can_batch_slices(&shape));
        let mut unaligned = shape;
        unaligned.hidden = 2562;
        assert!(!can_batch_slices(&unaligned));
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
    fn max_batch_tokens_for_free_scales_with_budget_and_caps_at_max_rows() {
        let shape = decision_4b_shape();
        assert_eq!(max_batch_tokens_for_free(WORK_FREE_MARGIN_BYTES, &shape), 0);
        let need_735 = work_bytes(735, &shape).unwrap() + WORK_FREE_MARGIN_BYTES;
        assert_eq!(max_batch_tokens_for_free(need_735, &shape), 735);
        assert_eq!(max_batch_tokens_for_free(need_735 - 1, &shape), 734);
        assert_eq!(
            max_batch_tokens_for_free(100 * (1 << 30), &shape),
            MAX_BATCH_TOKENS
        );
    }

    fn fits_staged_weights(free_bytes: usize) -> bool {
        free_bytes >= STAGED_WEIGHT_BYTES
    }

    /// The row cap is a refusal by name at the first count above it. The last count below passes.
    #[test]
    fn refuses_a_prompt_above_the_row_cap() {
        assert!(check_tokens(MAX_ROWS).is_ok());
        let EngError::BadRequest(text) = check_tokens(MAX_ROWS + 1).unwrap_err() else {
            panic!("the row cap is a BadRequest");
        };
        assert!(
            text.contains(&MAX_ROWS.to_string()) && text.contains("--device cpu"),
            "{text}"
        );
    }

    /// Free memory below the staged weight byte count stays on the host trunk.
    #[test]
    fn fits_staged_weights_checks_the_threshold() {
        assert_eq!(
            24 * 225_923_840 + 8 * 214_980_608 + 10_240,
            STAGED_WEIGHT_BYTES
        );
        assert!(!fits_staged_weights(0));
        assert!(!fits_staged_weights(6 * (1 << 30)));
        assert!(!fits_staged_weights(STAGED_WEIGHT_BYTES - 1));
        assert!(fits_staged_weights(STAGED_WEIGHT_BYTES));
        assert!(fits_staged_weights(STAGED_WEIGHT_BYTES + 1));
        assert!(fits_staged_weights(16 * (1 << 30)));
        assert!(!fits_with_headroom(STAGED_WEIGHT_BYTES));
        assert!(!fits_with_headroom(
            STAGED_WEIGHT_BYTES + ACTIVATION_HEADROOM_BYTES - 1
        ));
        assert!(fits_with_headroom(
            STAGED_WEIGHT_BYTES + ACTIVATION_HEADROOM_BYTES
        ));
    }

    #[test]
    fn batch_headroom_bytes_uses_discrete_ledger_headroom_to_split_batches() {
        const GIB: usize = 1 << 30;
        let shape = decision_4b_shape();
        let ledger_headroom = work_bytes(500, &shape).unwrap() + WORK_FREE_MARGIN_BYTES;
        let other_reserved = 4 * GIB;
        let device_cap = (other_reserved + ledger_headroom) as u64;
        let ledger = Arc::new(ResourceLedger::discrete(device_cap, 8 * GIB as u64));
        let other = ledger.register_owner(ResourceOwnerKind::Engine, "other-owner");
        let _other_alloc = ledger
            .try_reserve(
                other,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                other_reserved as u64,
            )
            .unwrap()
            .commit();
        let raw_device_free = 16 * GIB;
        let effective_free = batch_headroom_bytes(&ledger, raw_device_free);
        assert_eq!(effective_free, ledger_headroom);
        let raw_max_tokens = max_batch_tokens_for_free(raw_device_free, &shape);
        let max_tokens = max_batch_tokens_for_free(effective_free, &shape);
        assert_eq!(max_tokens, 500);
        assert!(max_tokens < raw_max_tokens);
        let lengths = [240usize, 240, 255];
        let batches = partition_batches(&lengths, max_tokens);
        assert_eq!(batches, vec![0..2, 2..3]);
        let batch_owner = ledger.register_owner(ResourceOwnerKind::Engine, "sensenova-batch");
        for batch in batches {
            let batch_tokens: usize = lengths[batch].iter().sum();
            let bytes = work_bytes(batch_tokens, &shape).unwrap() as u64;
            let reservation = ledger
                .try_reserve(
                    batch_owner,
                    ledger.canonical_device_domain(),
                    ResourceCategory::ExecutionWorkspace,
                    bytes,
                )
                .unwrap();
            drop(reservation);
        }
    }

    #[test]
    fn batch_headroom_bytes_uses_unified_ledger_headroom_and_clamps_to_device_free() {
        const GIB: u64 = 1 << 30;
        let ledger = Arc::new(ResourceLedger::unified(16 * GIB, Some(12 * GIB)));
        assert_eq!(
            ledger.canonical_device_domain(),
            PhysicalMemoryDomain::UnifiedMemory
        );
        let host_owner = ledger.register_owner(ResourceOwnerKind::HostStepState, "host");
        let dev_owner = ledger.register_owner(ResourceOwnerKind::Engine, "device");
        let host_alloc = ledger
            .try_reserve(
                host_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::DenseWeights,
                5 * GIB,
            )
            .unwrap()
            .commit();
        let dev_alloc = ledger
            .try_reserve(
                dev_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                7 * GIB,
            )
            .unwrap()
            .commit();
        let expected_headroom = (4 * GIB) as usize;
        assert_eq!(
            ledger.domain_headroom(ledger.canonical_device_domain()),
            expected_headroom as u64
        );
        assert_eq!(
            batch_headroom_bytes(&ledger, (10 * GIB) as usize),
            expected_headroom
        );
        let dropped_device_free = GIB as usize;
        assert_eq!(
            batch_headroom_bytes(&ledger, dropped_device_free),
            dropped_device_free
        );
        drop(dev_alloc);
        drop(host_alloc);
        assert_eq!(
            batch_headroom_bytes(&ledger, (20 * GIB) as usize),
            (16 * GIB) as usize
        );
    }

    /// On a live CUDA host, `qualified_default` matches weights plus activation headroom.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn qualified_default_matches_first_device_free_memory() {
        let (free, _) = crate::kernels::cuda::memory_info_first_device().unwrap();
        assert_eq!(qualified_default(), fits_with_headroom(free));
    }
}
