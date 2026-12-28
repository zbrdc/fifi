//! Model-agnostic Vulkan resident step runner over GGUF weights and [`super::recipe`].
//!
//! Reads dense GQA transformer metadata from the GGUF header.
//! Packs weights into [`VulkanWeights`] slabs and allocates [`Core`] and [`State`] through
//! [`OnVulkan`].
//! Runs [`walk::visits`] with [`DeviceWalk`] and [`Head`] in one [`VulkanFrame`] submission per
//! chunk or token. [`VulkanTokenStepper`] adapts the runner to [`TokenStepper`].

use std::path::Path;

use super::attend::{self, At, AttendRows};
use super::ffn::{self, Join};
use super::head::{Head, HeadWeight};
use super::layout::{PositionEncoding, StepStateLayout};
use super::recipe::{DeviceWalk, Forward, Layer, Mixer, Model, Scoring, Site};
use super::rows::{Out, Rows, StepIo, Vulkan};
use super::scratch::{Alloc, Core, OnVulkan, Widths, Zeroed};
use super::state::State;
use super::walk;
use crate::EngError;
use crate::family::gguf_model::read_architecture;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::session::TokenStepper;
use crate::family::yarn_policy::YarnPolicy;
use crate::kernels::vulkan::{
    VulkanBuffer, VulkanContext, VulkanFrame, VulkanRange, VulkanWeights,
};
use crate::weights::{GgufHeader, GgufLimits, GgufType, GgufWeights, MetaValue, gguf_dequant};

/// Maximum GGUF header bytes admitted for a dense checkpoint (128 MiB).
const GGUF_MAX_HEADER_BYTES: u64 = 128 << 20;

/// Maximum GGUF tensor bytes admitted for a dense checkpoint (16 GiB).
const GGUF_MAX_TENSOR_BYTES: u64 = 16 << 30;

/// Default prompt chunk length for Vulkan prefill.
const DEFAULT_MAX_CHUNK: usize = 64;

/// Maps known GGUF architectures to static family labels without leaking allocations.
fn static_family_name(arch: &str) -> &'static str {
    match arch {
        "qwen3" => "qwen3",
        "qwen3vl" => "qwen3vl",
        "qwen2" => "qwen2",
        "llama" => "llama",
        "mistral" => "mistral",
        "granite" => "granite",
        "phi3" => "phi3",
        _ => "vulkan-dense",
    }
}

/// Parses dense GQA transformer metadata from a GGUF header.
struct DenseSpec {
    family: String,
    block_count: usize,
    hidden: usize,
    ff_width: usize,
    vocab: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    rot_dims: usize,
    eps: f32,
    freq_base: f32,
    has_qk_norm: bool,
    head_weight_name: &'static str,
    context_limit: usize,
}

fn meta_nonzero_usize(header: &GgufHeader, arch: &str, key: &str) -> Result<usize, EngError> {
    let raw = header.meta_u64(&format!("{arch}.{key}")).ok_or_else(|| {
        EngError::Checkpoint(format!("{arch}: metadata key {key} is missing or invalid"))
    })?;
    let val = usize::try_from(raw)
        .map_err(|_| EngError::Checkpoint(format!("{arch}: {key} overflows usize")))?;
    if val == 0 {
        return Err(EngError::Checkpoint(format!(
            "{arch}: {key} must be nonzero"
        )));
    }
    Ok(val)
}

fn meta_positive_f32(header: &GgufHeader, arch: &str, key: &str) -> Result<f32, EngError> {
    match header.meta(&format!("{arch}.{key}")) {
        Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
        Some(MetaValue::F64(v)) if v.is_finite() && *v > 0.0 => Ok(*v as f32),
        _ => Err(EngError::Checkpoint(format!(
            "{arch}: metadata key {key} is missing or not positive"
        ))),
    }
}

fn read_rope_dims(weights: &GgufWeights, arch: &str, head_dim: usize) -> Result<usize, EngError> {
    let header = weights.header();
    if let Some(raw) = header.meta_u64(&format!("{arch}.rope.dimension_count")) {
        let dims = usize::try_from(raw).map_err(|_| {
            EngError::Checkpoint(format!("{arch}: rope.dimension_count overflows usize"))
        })?;
        return Ok(dims);
    }
    let key = format!("{arch}.rope.dimension_sections");
    let Some(MetaValue::Array(meta)) = header.meta(&key) else {
        return Ok(head_dim);
    };
    if meta.len > 16 || !matches!(meta.elem_type, 4 | 5) {
        return Ok(head_dim);
    }
    let byte_len = usize::try_from(meta.byte_range.end - meta.byte_range.start)
        .map_err(|_| EngError::Checkpoint(format!("{arch}: {key} length overflows usize")))?;
    let mut raw = vec![0u8; byte_len];
    weights.read_header_range(meta.byte_range.start, &mut raw)?;
    let mut sum = 0usize;
    for chunk in raw.as_chunks::<4>().0 {
        let part = if meta.elem_type == 5 {
            let signed = i32::from_le_bytes(*chunk);
            if signed < 0 {
                return Ok(head_dim);
            }
            signed as usize
        } else {
            u32::from_le_bytes(*chunk) as usize
        };
        let Some(next) = sum.checked_add(part) else {
            return Ok(head_dim);
        };
        sum = next;
    }
    let rot_dims = sum.checked_mul(2).unwrap_or(0);
    if rot_dims == 0 || rot_dims > head_dim {
        return Ok(head_dim);
    }
    Ok(rot_dims)
}

fn parse_dense_spec(weights: &GgufWeights) -> Result<DenseSpec, EngError> {
    let header = weights.header();
    let arch = read_architecture(header, EngError::Checkpoint)?;
    let block_count = meta_nonzero_usize(header, arch, "block_count")?;
    let hidden = meta_nonzero_usize(header, arch, "embedding_length")?;
    let ff_width = meta_nonzero_usize(header, arch, "feed_forward_length")?;
    let heads_q = meta_nonzero_usize(header, arch, "attention.head_count")?;
    let heads_kv = header
        .meta_u64(&format!("{arch}.attention.head_count_kv"))
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(heads_q);
    if !heads_q.is_multiple_of(heads_kv) {
        return Err(EngError::Checkpoint(format!(
            "{arch}: head_count {heads_q} is not divisible by head_count_kv {heads_kv}"
        )));
    }
    let head_dim = header
        .meta_u64(&format!("{arch}.attention.key_length"))
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(hidden / heads_q);
    let eps = meta_positive_f32(header, arch, "attention.layer_norm_rms_epsilon")?;
    let freq_base = meta_positive_f32(header, arch, "rope.freq_base")?;
    let rot_dims = read_rope_dims(weights, arch, head_dim)?;
    validate_dense_geometry(arch, head_dim, rot_dims)?;
    let context_limit = header
        .meta_u64(&format!("{arch}.context_length"))
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(4096);
    let embd = header
        .tensor("token_embd.weight")
        .ok_or_else(|| EngError::Checkpoint(format!("{arch}: missing token_embd.weight")))?;
    if embd.dims().len() != 2 {
        return Err(EngError::Checkpoint(format!(
            "{arch}: token_embd.weight must be rank 2"
        )));
    }
    let vocab = usize::try_from(embd.dims()[1])
        .map_err(|_| EngError::Checkpoint(format!("{arch}: vocab overflows usize")))?;
    if vocab == 0 {
        return Err(EngError::Checkpoint(format!(
            "{arch}: vocab must be nonzero"
        )));
    }
    if usize::try_from(embd.dims()[0]).ok() != Some(hidden) {
        return Err(EngError::Checkpoint(format!(
            "{arch}: token_embd.weight width {} differs from embedding_length {hidden}",
            embd.dims()[0]
        )));
    }
    validate_dense_blocks(header, arch, block_count, heads_q, head_dim)?;
    let head_weight_name = if header.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let has_qk_norm = header.tensor("blk.0.attn_q_norm.weight").is_some()
        && header.tensor("blk.0.attn_k_norm.weight").is_some();
    Ok(DenseSpec {
        family: arch.to_owned(),
        block_count,
        hidden,
        ff_width,
        vocab,
        heads_q,
        heads_kv,
        head_dim,
        rot_dims,
        eps,
        freq_base,
        has_qk_norm,
        head_weight_name,
        context_limit,
    })
}

fn validate_dense_geometry(arch: &str, head_dim: usize, rot_dims: usize) -> Result<(), EngError> {
    if matches!(arch, "gemma" | "gemma2" | "gemma3" | "gemma4") {
        return Err(EngError::Backend {
            operation: "vulkan_runner::open_gguf",
            message: format!(
                "{arch}: (1 + w) RMSNorm and post-norm layers are not yet supported on Vulkan"
            ),
        });
    }
    if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(2) {
        return Err(EngError::Checkpoint(format!(
            "{arch}: VulkanStepRunner requires even head_dim in 2..=256, got {head_dim}"
        )));
    }
    if rot_dims > head_dim || !rot_dims.is_multiple_of(2) {
        return Err(EngError::Checkpoint(format!(
            "{arch}: VulkanStepRunner requires even rot_dims in 0..={head_dim}, got {rot_dims}"
        )));
    }
    Ok(())
}

fn validate_dense_blocks(
    header: &GgufHeader,
    arch: &str,
    block_count: usize,
    heads_q: usize,
    head_dim: usize,
) -> Result<(), EngError> {
    let q_expected = (heads_q as u64).checked_mul(head_dim as u64);
    for slot in 0..block_count {
        for suffix in [
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ] {
            let name = format!("blk.{slot}.{suffix}");
            if header.tensor(&name).is_some() {
                return Err(EngError::Backend {
                    operation: "vulkan_runner::open_gguf",
                    message: format!("{arch}: unsupported tensor {name} on VulkanStepRunner"),
                });
            }
        }
        let q_name = format!("blk.{slot}.attn_q.weight");
        if let Some(q_tensor) = header.tensor(&q_name)
            && q_tensor.dims().len() == 2
            && Some(q_tensor.dims()[1]) != q_expected
        {
            return Err(EngError::Checkpoint(format!(
                "{arch}: VulkanStepRunner supports non-gated dense attention only ({q_name} rows={}, expected {q_expected:?})",
                q_tensor.dims()[1]
            )));
        }
    }
    Ok(())
}

fn build_dense_layers(spec: &DenseSpec) -> Vec<Layer> {
    (0..spec.block_count)
        .map(|slot| {
            let stem = format!("blk.{slot}");
            Layer {
                norms: [
                    Some(format!("{stem}.attn_norm.weight")),
                    Some(format!("{stem}.ffn_norm.weight")),
                ],
                site: Site::Plain,
                mixer: Mixer::Attend {
                    scoring: Scoring::Rotary {
                        stem: stem.clone(),
                        gate: None,
                        norms: spec.has_qk_norm,
                        sinks: None,
                    },
                    slot,
                },
                forward: Forward::Dense([
                    format!("{stem}.ffn_gate.weight"),
                    format!("{stem}.ffn_up.weight"),
                    format!("{stem}.ffn_down.weight"),
                ]),
            }
        })
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(
    ctx: &VulkanContext,
    buffer: &VulkanBuffer,
    count: usize,
) -> Result<Vec<f32>, EngError> {
    let mut raw = vec![0u8; count * 4];
    VulkanBuffer::download(ctx, buffer, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn read_u32(ctx: &VulkanContext, buffer: &VulkanBuffer) -> Result<u32, EngError> {
    let mut raw = [0u8; 4];
    VulkanBuffer::download(ctx, buffer, 0, &mut raw)?;
    Ok(u32::from_le_bytes(raw))
}

fn read_embed_row(
    file: &GgufWeights,
    ty: GgufType,
    row_bytes: usize,
    hidden: usize,
    token: u32,
    raw_buf: &mut [u8],
    out_row: &mut [f32],
) -> Result<(), EngError> {
    let offset = (token as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| EngError::BadRequest("embedding row offset overflows".to_owned()))?;
    file.read_range("token_embd.weight", offset, &mut raw_buf[..row_bytes])?;
    gguf_dequant::dequantize_into(ty, &raw_buf[..row_bytes], &mut out_row[..hidden])
}

/// Shared resident Vulkan runner for dense GQA + SwiGLU GGUF checkpoints.
///
/// Field declaration order drops all child Vulkan objects before `ctx`.
pub(crate) struct VulkanStepRunner {
    frame: VulkanFrame,
    weights: VulkanWeights,
    core: Core<VulkanBuffer>,
    state: State<VulkanBuffer>,
    ffn_gate_up: VulkanBuffer,
    ffn_act: VulkanBuffer,
    ffn_act_q8: VulkanBuffer,
    attn_query: VulkanBuffer,
    attn_part: VulkanBuffer,
    inv_freq: VulkanBuffer,
    pos_buf: VulkanBuffer,
    kv_len_buf: VulkanBuffer,
    attn_status: VulkanBuffer,
    ctx: VulkanContext,
    file: GgufWeights,
    embd_type: GgufType,
    embd_row_bytes: usize,
    layers: Vec<Layer>,
    attn_dims: attend::Dims,
    head_weight_name: &'static str,
    family: &'static str,
    hidden: usize,
    ff_width: usize,
    vocab: usize,
    eps: f32,
    max_chunk: usize,
    cache_rows: usize,
}

impl VulkanStepRunner {
    /// Opens a dense GGUF checkpoint on `ctx` with KV cache capacity `cache_rows`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Checkpoint`] for unsupported checkpoint layouts,
    /// [`EngError::BadRequest`] for invalid geometry or tensor types, and
    /// [`EngError::Backend`] for Vulkan failures.
    pub(crate) fn open_gguf(
        ctx: VulkanContext,
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 {
            return Err(EngError::BadRequest(
                "VulkanStepRunner requires cache_rows above zero".to_owned(),
            ));
        }
        let limits = GgufLimits {
            max_header_bytes: GGUF_MAX_HEADER_BYTES,
            max_tensor_bytes: GGUF_MAX_TENSOR_BYTES,
        };
        let file = GgufWeights::open(path, limits, None)?;
        let spec = parse_dense_spec(&file)?;
        if cache_rows > spec.context_limit {
            return Err(EngError::BadRequest(format!(
                "{}: cache_rows {cache_rows} exceeds context_length {}",
                spec.family, spec.context_limit
            )));
        }
        let embd_tensor = file
            .header()
            .tensor("token_embd.weight")
            .ok_or_else(|| EngError::Checkpoint("missing token_embd.weight".to_owned()))?;
        let embd_type = embd_tensor.ggml_type();
        if !embd_tensor.byte_len().is_multiple_of(spec.vocab as u64) {
            return Err(EngError::Checkpoint(format!(
                "{}: token_embd.weight byte length {} is not divisible by vocab {}",
                spec.family,
                embd_tensor.byte_len(),
                spec.vocab
            )));
        }
        let embd_row_bytes = usize::try_from(embd_tensor.byte_len() / spec.vocab as u64)
            .map_err(|_| EngError::Checkpoint("embedding row bytes overflow usize".to_owned()))?;
        let layers = build_dense_layers(&spec);
        let mut raw_names: Vec<String> = vec!["output_norm.weight".to_owned()];
        let mut native_names: Vec<String> = vec![spec.head_weight_name.to_owned()];
        for slot in 0..spec.block_count {
            let stem = format!("blk.{slot}");
            raw_names.push(format!("{stem}.attn_norm.weight"));
            raw_names.push(format!("{stem}.ffn_norm.weight"));
            if spec.has_qk_norm {
                raw_names.push(format!("{stem}.attn_q_norm.weight"));
                raw_names.push(format!("{stem}.attn_k_norm.weight"));
            }
            native_names.push(format!("{stem}.attn_q.weight"));
            native_names.push(format!("{stem}.attn_k.weight"));
            native_names.push(format!("{stem}.attn_v.weight"));
            native_names.push(format!("{stem}.attn_output.weight"));
            native_names.push(format!("{stem}.ffn_gate.weight"));
            native_names.push(format!("{stem}.ffn_up.weight"));
            native_names.push(format!("{stem}.ffn_down.weight"));
        }
        let raw_refs: Vec<&str> = raw_names.iter().map(String::as_str).collect();
        let native_refs: Vec<&str> = native_names.iter().map(String::as_str).collect();
        let weights = VulkanWeights::load_gguf(&ctx, &file, &raw_refs, &native_refs)?;
        let frame = VulkanFrame::new(&ctx)?;

        let chunk = max_chunk.clamp(1, DEFAULT_MAX_CHUNK).min(cache_rows);
        let q_width = spec
            .heads_q
            .checked_mul(spec.head_dim)
            .ok_or_else(|| EngError::Checkpoint(format!("{}: q_width overflows", spec.family)))?;
        let kv_width = spec
            .heads_kv
            .checked_mul(spec.head_dim)
            .ok_or_else(|| EngError::Checkpoint(format!("{}: kv_width overflows", spec.family)))?;
        let proj_width = kv_width
            .checked_mul(2)
            .and_then(|v| v.checked_add(q_width))
            .ok_or_else(|| {
                EngError::Checkpoint(format!("{}: proj_width overflows", spec.family))
            })?;
        let ffn_gate_up_len = chunk
            .checked_mul(2)
            .and_then(|v| v.checked_mul(spec.ff_width))
            .ok_or_else(|| {
                EngError::Checkpoint(format!("{}: ffn_gate_up size overflows", spec.family))
            })?;
        let ffn_act_len = chunk.checked_mul(spec.ff_width).ok_or_else(|| {
            EngError::Checkpoint(format!("{}: ffn_act size overflows", spec.family))
        })?;
        let attn_query_len = chunk.checked_mul(q_width).ok_or_else(|| {
            EngError::Checkpoint(format!("{}: attn_query size overflows", spec.family))
        })?;
        let alloc = Zeroed(OnVulkan(&ctx));
        let core = Core::new(
            &alloc,
            Widths {
                rows: chunk,
                hidden: spec.hidden,
                streams: 1,
                proj: proj_width,
                conv: 1,
                read: q_width,
                product: 0,
                vocab: spec.vocab,
                fixup: 4,
            },
        )?;
        let ffn_gate_up = alloc.floats(ffn_gate_up_len)?;
        let ffn_act = alloc.floats(ffn_act_len)?;
        let ffn_act_q8 = alloc.bytes(4)?;
        let attn_query = alloc.floats(attn_query_len)?;
        let attn_part = alloc.bytes(4)?;

        let policy = YarnPolicy::unscaled(
            spec.family.as_str(),
            spec.rot_dims,
            f64::from(spec.freq_base),
            spec.context_limit,
        )?;
        let inv_freq_bytes = f32_bytes(&policy.inv_freqs_f32());
        let inv_freq = VulkanBuffer::device_local(&ctx, inv_freq_bytes.len().max(4) as u64)?;
        if !inv_freq_bytes.is_empty() {
            VulkanBuffer::upload(&ctx, &inv_freq, 0, &inv_freq_bytes)?;
        }
        let pos_buf = VulkanBuffer::device_local(&ctx, 4)?;
        let kv_len_buf = VulkanBuffer::device_local(&ctx, 4)?;
        let attn_status = VulkanBuffer::device_local(&ctx, 4)?;
        VulkanBuffer::upload(&ctx, &pos_buf, 0, &0i32.to_le_bytes())?;
        VulkanBuffer::upload(&ctx, &kv_len_buf, 0, &1i32.to_le_bytes())?;
        attn_status.zero(&frame)?;

        let position_encoding = PositionEncoding::rotary(
            spec.rot_dims,
            spec.freq_base,
            1.0,
            spec.context_limit,
            [0; 3],
            None,
        );
        let state_layout = StepStateLayout::builder(cache_rows)
            .position_encoding(position_encoding)
            .attention_uniform(
                spec.block_count,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: spec.heads_kv as u64,
                    head_dim: spec.head_dim as u64,
                },
                None,
            )
            .finalize()?;
        let state = State::from_layout(&alloc, &state_layout)?;

        let attn_dims = attend::Dims {
            heads: spec.heads_q,
            kv_heads: spec.heads_kv,
            head_dim: spec.head_dim,
            scale: 1.0 / (spec.head_dim as f32).sqrt(),
            eps: spec.eps,
            rot_dims: spec.rot_dims,
            freq_base: spec.freq_base,
            row_splits: 1,
        };
        let family = static_family_name(&spec.family);
        Ok(Self {
            frame,
            weights,
            core,
            state,
            ffn_gate_up,
            ffn_act,
            ffn_act_q8,
            attn_query,
            attn_part,
            inv_freq,
            pos_buf,
            kv_len_buf,
            attn_status,
            ctx,
            file,
            embd_type,
            embd_row_bytes,
            layers,
            attn_dims,
            head_weight_name: spec.head_weight_name,
            family,
            hidden: spec.hidden,
            ff_width: spec.ff_width,
            vocab: spec.vocab,
            eps: spec.eps,
            max_chunk: chunk,
            cache_rows,
        })
    }

    /// Returns the active Vulkan context capabilities summary.
    pub(crate) fn device_summary(&self) -> String {
        self.ctx.capabilities().summary()
    }

    /// Returns total device-local weight bytes stored in slabs.
    pub(crate) fn weight_bytes(&self) -> u64 {
        self.weights.total_bytes()
    }

    /// Returns the number of weight slabs allocated.
    pub(crate) fn slab_count(&self) -> usize {
        self.weights.slab_count()
    }

    /// Returns the model vocabulary size.
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// Zeroes all KV planes and resets the attention status word.
    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        self.state.reset_on::<Vulkan>(&self.frame)?;
        self.attn_status.zero(&self.frame)
    }

    fn upload_embeddings(&self, tokens: &[u32]) -> Result<(), EngError> {
        let mut raw_buf = vec![0u8; self.embd_row_bytes];
        let mut host = vec![0.0f32; tokens.len() * self.hidden];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.vocab {
                return Err(EngError::BadRequest(format!(
                    "{}: token {tok} is outside vocab {}",
                    self.family, self.vocab
                )));
            }
            let dst = &mut host[i * self.hidden..(i + 1) * self.hidden];
            read_embed_row(
                &self.file,
                self.embd_type,
                self.embd_row_bytes,
                self.hidden,
                tok,
                &mut raw_buf,
                dst,
            )?;
        }
        VulkanBuffer::upload(&self.ctx, &self.core.resid[0], 0, &f32_bytes(&host))
    }

    fn check_status(&self) -> Result<(), EngError> {
        let status = read_u32(&self.ctx, &self.attn_status)?;
        if status != 0 {
            return Err(EngError::Backend {
                operation: "vulkan step",
                message: format!("{}: attention status fault 0x{status:x}", self.family),
            });
        }
        Ok(())
    }

    /// Runs prompt tokens starting at `p0` through the trunk without the output head.
    pub(crate) fn feed_tokens(&mut self, tokens: &[u32], p0: usize) -> Result<(), EngError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let end = p0.checked_add(tokens.len()).ok_or_else(|| {
            EngError::BadRequest(format!("{}: position overflow in feed_tokens", self.family))
        })?;
        if end > self.cache_rows {
            return Err(EngError::ContextLimit(format!(
                "{}: feed range {p0}..{end} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let piece = &tokens[offset..(offset + self.max_chunk).min(tokens.len())];
            let pos = p0 + offset;
            let n = piece.len();
            if n == 1 {
                VulkanBuffer::upload(&self.ctx, &self.pos_buf, 0, &(pos as i32).to_le_bytes())?;
                VulkanBuffer::upload(
                    &self.ctx,
                    &self.kv_len_buf,
                    0,
                    &((pos + 1) as i32).to_le_bytes(),
                )?;
            }
            self.upload_embeddings(piece)?;
            self.frame.begin()?;
            let walk_res = walk::visits(&mut DeviceWalk::<_, Vulkan>::new(self), n, pos, |_, _| {
                Ok(())
            });
            let finish_res = self.frame.finish();
            walk_res?;
            finish_res?;
            self.check_status()?;
            offset += n;
        }
        Ok(())
    }

    /// Runs one token at `pos` through the trunk and output head, returning finite logits.
    pub(crate) fn decode_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        if pos >= self.cache_rows {
            return Err(EngError::ContextLimit(format!(
                "{}: decode position {pos} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        VulkanBuffer::upload(&self.ctx, &self.pos_buf, 0, &(pos as i32).to_le_bytes())?;
        VulkanBuffer::upload(
            &self.ctx,
            &self.kv_len_buf,
            0,
            &((pos + 1) as i32).to_le_bytes(),
        )?;
        self.upload_embeddings(&[token])?;
        self.frame.begin()?;
        let res = (|| -> Result<(), EngError> {
            walk::visits(&mut DeviceWalk::<_, Vulkan>::new(self), 1, pos, |_, _| {
                Ok(())
            })?;
            let io = self.io(false);
            let cur = self.core.cur.get();
            let x = VulkanRange::whole(&self.core.resid[cur])
                .slice(0, self.hidden * 4)
                .ok_or_else(|| EngError::BadRequest("residual slice out of bounds".to_owned()))?;
            let head = Head {
                norm: Some(io.raw("output_norm.weight")?),
                eps: self.eps,
                weight: HeadWeight::Native(io.native(self.head_weight_name)?),
                softcap: None,
                normed: self.core.normed_rows_for::<Vulkan>(),
                logits: &self.core.logits,
            };
            head.logits(&io, x)
        })();
        let finish_res = self.frame.finish();
        res?;
        finish_res?;
        self.check_status()?;
        let logits = read_f32(&self.ctx, &self.core.logits, self.vocab)?;
        if let Some((idx, &val)) = logits.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::Backend {
                operation: "vulkan decode logits",
                message: format!("{}: non-finite logit {val} at id {idx}", self.family),
            });
        }
        Ok(logits)
    }
}

impl Model<Vulkan> for VulkanStepRunner {
    fn family(&self) -> &'static str {
        self.family
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Vulkan> {
        StepIo {
            family: self.family,
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<VulkanBuffer> {
        &self.core
    }

    fn state(&self) -> &State<VulkanBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn attend(
        &self,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, Vulkan>, At<'_, Vulkan>), EngError> {
        let rows = AttendRows {
            input: self.core.normed_rows_for::<Vulkan>(),
            proj: &self.core.proj,
            query: &self.attn_query,
            attended: Rows::both(&self.core.read_q8, &self.core.read),
            part: &self.attn_part,
            inv_freq: &self.inv_freq,
            indexer: None,
            out: &self.core.mix_out,
            q8: None,
        };
        let at = if n > 1 {
            At::Chunk { p0, sm_count: 1 }
        } else {
            At::Row {
                pos: VulkanRange::whole(&self.pos_buf),
                kv_len: VulkanRange::whole(&self.kv_len_buf),
                status: VulkanRange::whole(&self.attn_status),
            }
        };
        Ok((self.attn_dims, rows, at))
    }

    fn dense(&self, n: usize) -> Result<(Join, ffn::Scratch<'_, Vulkan>), EngError> {
        let bytes = n
            .checked_mul(2 * self.ff_width)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("ffn scratch size overflows".to_owned()))?;
        let gu = VulkanRange::whole(&self.ffn_gate_up)
            .slice(0, bytes)
            .ok_or_else(|| EngError::BadRequest("ffn gate/up scratch too small".to_owned()))?;
        let ld = 2 * self.ff_width;
        Ok((
            Join::Swiglu,
            ffn::Scratch {
                gate: Out {
                    dst: gu,
                    ld,
                    col_off: 0,
                },
                up: Out {
                    dst: gu,
                    ld,
                    col_off: self.ff_width,
                },
                act: Rows::both(&self.ffn_act_q8, &self.ffn_act),
            },
        ))
    }
}

/// Adapts [`VulkanStepRunner`] to [`TokenStepper`].
pub(crate) struct VulkanTokenStepper {
    runner: VulkanStepRunner,
    fed: usize,
}

impl VulkanTokenStepper {
    /// Wraps `runner` starting at position `0`.
    pub(crate) fn new(runner: VulkanStepRunner) -> Self {
        Self { runner, fed: 0 }
    }
}

impl TokenStepper for VulkanTokenStepper {
    const OPERATION: &'static str = "vulkan step";

    fn enforces_output_constraints(&self) -> bool {
        false
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.runner.feed_tokens(tokens, self.fed)?;
        self.fed += tokens.len();
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let out = self.runner.decode_logits(token, self.fed)?;
        self.fed += 1;
        Ok(out)
    }

    fn fed(&self) -> usize {
        self.fed
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.runner.reset()?;
        self.fed = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use super::*;

    fn argmax(values: &[f32]) -> u32 {
        values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32)
    }

    #[test]
    fn static_family_name_maps_known_and_fallback() {
        assert_eq!(static_family_name("qwen3vl"), "qwen3vl");
        assert_eq!(static_family_name("llama"), "llama");
        assert_eq!(static_family_name("qwen3"), "qwen3");
        assert_eq!(static_family_name("gemma3"), "vulkan-dense");
        assert_eq!(static_family_name("unknown-arch"), "vulkan-dense");
    }

    #[test]
    fn build_dense_layers_matches_block_count_and_qk_norm() {
        let spec = DenseSpec {
            family: "qwen3vl".to_owned(),
            block_count: 2,
            hidden: 64,
            ff_width: 128,
            vocab: 256,
            heads_q: 4,
            heads_kv: 2,
            head_dim: 16,
            rot_dims: 16,
            eps: 1e-6,
            freq_base: 10_000.0,
            has_qk_norm: true,
            head_weight_name: "output.weight",
            context_limit: 512,
        };
        let layers = build_dense_layers(&spec);
        assert_eq!(layers.len(), 2);
        assert!(matches!(layers[0].site, Site::Plain));
        assert!(matches!(
            &layers[1].mixer,
            Mixer::Attend {
                scoring: Scoring::Rotary {
                    stem,
                    gate: None,
                    norms: true,
                    sinks: None,
                },
                slot: 1,
            } if stem == "blk.1"
        ));
        assert!(matches!(
            &layers[0].forward,
            Forward::Dense([g, u, d])
                if g == "blk.0.ffn_gate.weight"
                    && u == "blk.0.ffn_up.weight"
                    && d == "blk.0.ffn_down.weight"
        ));
    }

    #[test]
    fn argmax_selects_highest_logit() {
        assert_eq!(argmax(&[-3.0, 1.5, 0.2, 4.25, 4.25]), 4);
        assert_eq!(argmax(&[-5.0, -1.0, -2.0]), 1);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    #[ignore = "requires a Vulkan GPU and FIFI_VULKAN_TEST_GGUF pointing to a dense GGUF checkpoint"]
    fn vulkan_dense_gguf_generates_text_on_selected_device() {
        let Some(path) = std::env::var_os("FIFI_VULKAN_TEST_GGUF").map(PathBuf::from) else {
            if std::env::var_os("FIFI_TEST_REQUIRE_DATA").is_some() {
                panic!("missing FIFI_VULKAN_TEST_GGUF");
            }
            eprintln!("skipping: FIFI_VULKAN_TEST_GGUF is unset");
            return;
        };
        if !path.is_file() {
            if std::env::var_os("FIFI_TEST_REQUIRE_DATA").is_some() {
                panic!("missing required GGUF checkpoint {}", path.display());
            }
            eprintln!("skipping: missing {}", path.display());
            return;
        }
        let bundle =
            crate::tokenizer::gguf::bundle_from_lone_gguf(&path).expect("gguf tokenizer bundle");
        let prompt = "The capital of France is";
        let prompt_ids = bundle.tokenizer().encode(prompt).expect("encode prompt");
        assert!(!prompt_ids.is_empty(), "empty prompt ids");

        let t_load = Instant::now();
        let ctx = crate::kernels::vulkan::test_context();
        let mut runner = VulkanStepRunner::open_gguf(ctx, &path, 256, 32).expect("open runner");
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[vulkan] device={} slabs={} weight_bytes={} load_s={load_s:.2}",
            runner.device_summary(),
            runner.slab_count(),
            runner.weight_bytes(),
        );

        let t_prefill = Instant::now();
        let last_idx = prompt_ids.len() - 1;
        if last_idx > 0 {
            runner
                .feed_tokens(&prompt_ids[..last_idx], 0)
                .expect("prefill prompt");
        }
        let first_logits = runner
            .decode_logits(prompt_ids[last_idx], last_idx)
            .expect("first logits");
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let mut generated = vec![argmax(&first_logits)];
        for pos in prompt_ids.len()..prompt_ids.len() + 23 {
            let next_in = *generated.last().expect("last token");
            let logits = runner.decode_logits(next_in, pos).expect("decode logits");
            generated.push(argmax(&logits));
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let decoded = bundle.tokenizer().decode(&generated).expect("decode text");
        let tok_s = (generated.len().saturating_sub(1)) as f64 / decode_s.max(1e-9);
        eprintln!(
            "[vulkan] prefill_ms={prefill_ms:.1} decode_tok_s={tok_s:.2} ids={generated:?} text={decoded:?}"
        );
        assert!(!decoded.trim().is_empty(), "decoded text was empty");
    }
}
