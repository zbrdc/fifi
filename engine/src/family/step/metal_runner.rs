//! Model-agnostic Metal resident step runner over mapped GGUF weights and [`super::recipe`].
//!
//! Opens a GGUF file zero-copy through [`WeightMap`] and indexes its quantized and dense tensors in
//! [`MetalWeights`]. Allocates the shared [`Core`], [`State`], and optional [`moe::Scratch`] on
//! Metal. Runs [`walk::visits`] + [`Head::logits`] for chunked prompt prefill and single-token
//! decode. [`MetalTokenStepper`] adapts the runner to [`TokenStepper`] so it plugs directly into
//! the shared [`crate::family::executor::SerialDecode`] without a per-family executor.

use std::path::Path;
use std::rc::Rc;

use super::attend::{self, At, AttendRows};
use super::delta;
use super::ffn::{self, Join};
use super::head::{Head, HeadWeight};
use super::input_rows::{MetalNgramBlock, NgramRowSource, gather as gather_ngram};
use super::layout::{
    AttentionSpec, KV_INT8_G32, PositionEncoding, QsaIndexFormat, QsaIndexerSpec, RecurrentKind,
    SlidingWindow, StepStateLayout,
};
use super::moe;
use super::recipe::{Forward, Layer, Mixer, Model, Scoring, Site, Walk, gate_fuses};
use super::rows::{Device, HyperDtype, Metal, Out, Rows, StepIo, q8};
use super::scratch::{Core, OnMetal, Widths, Zeroed};
use super::site::{self, Gated, GatedWeights};
use super::snapshot::{SnapshotShape, StateSnapshot};
use super::state::State;
use super::state_disk::{RowStreamingReassembler, SparseSlotParts, export_sparse_snapshot_slot};
use super::walk::{self, Visits};
use crate::EngError;
use crate::digest::FastSha256;
use crate::family::kv_format::{KvFormat, KvRowShape, KvTransformMeta};
use crate::family::parking::{PARK_FORMAT_VERSION, ParkIdentity, ParkProfile};
use crate::family::sampler::Sampler;
use crate::family::scoring::CompactRow;
use crate::family::session::{Kept, TokenStepper, sample_logits};
use crate::family::session_park::{
    AnchorKind, AttentionVisitKind, BlockTier, GdnSnapshot, RecurrentKind as ParkRecurrentKind,
    SessionParkConfig, SessionParkStore,
};
use crate::family::step::chunk_identity::{CausalChunkNamespace, CausalNamespaceSpec};
use crate::family::yarn_policy::{self, RopeScaleOverride, YarnPolicy};
use crate::kernels::metal::resident::qsa_attn::QSA_ATTN_PART_STRIDE;
use crate::kernels::metal::resident::tail_reduce::{SHORTLIST_K, TailScratch};
use crate::kernels::metal::{
    DenseDtype, DeviceBuffer as MetalBuffer, HcBroadcastCall, HcMeanRowsCall, MetalContext,
    MetalFrame, MetalWeights, WeightMap,
};
use crate::weights::{GgufHeader, MetaValue, dequantize};
use half::{bf16, f16};

/// Model-agnostic geometry passed by a hybrid-attention family into [`MetalStepRunner::open_gguf_hybrid`].
pub(crate) struct HybridMetalSpec {
    pub(crate) family: &'static str,
    pub(crate) context: usize,
    pub(crate) block_count: usize,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    pub(crate) freq_base_swa: Option<f32>,
    pub(crate) gated_queries: bool,
    pub(crate) uninterleave_qk: bool,
    pub(crate) logit_scale: Option<f32>,
    pub(crate) embed_norm_eps: Option<f32>,
    pub(crate) final_softcap: Option<f32>,
    pub(crate) moe: Option<moe::Dims>,
    pub(crate) dense_ff: Option<usize>,
    pub(crate) shared_ff: Option<usize>,
    pub(crate) max_ff: usize,
    pub(crate) layers: Vec<Layer>,
    pub(crate) attn_slot_dims: Vec<attend::Dims>,
    pub(crate) attn_slot_window: Vec<Option<usize>>,
    pub(crate) attn_slot_swa: Vec<bool>,
    pub(crate) sliding_slots: Vec<Option<SlidingWindow>>,
    pub(crate) position_encoding: PositionEncoding,
}

/// Maximum GGUF header bytes admitted for opening a mapped checkpoint (covers 250k+ vocab tables).
const GGUF_MAX_HEADER_BYTES: u64 = 128 << 20;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn normalize_embed_row(row: &mut [f32], eps: Option<f32>) {
    if let Some(eps) = eps {
        crate::family::step::embed_norm::norm_embed_rows(row, row.len(), eps);
    }
}

fn read_f32(buffer: &MetalBuffer, count: usize) -> Result<Vec<f32>, EngError> {
    let raw = buffer.read(0, count * 4)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn read_u32_word(buffer: &MetalBuffer) -> Result<u32, EngError> {
    let raw = buffer.read(0, 4)?;
    Ok(u32::from_le_bytes(raw[..4].try_into().map_err(|_| {
        EngError::Backend {
            operation: "metal status read",
            message: "short status read".to_owned(),
        }
    })?))
}

/// Model-agnostic geometry passed by a mixed-stream channel-delta + latent-attention family into
/// [`MetalStepRunner::open_gguf_mixed_latent`].
pub(crate) struct MixedLatentMetalSpec {
    pub(crate) family: &'static str,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) context: usize,
    pub(crate) eps: f32,
    pub(crate) ffn_join: Join,
    pub(crate) layers: Vec<Layer>,
    pub(crate) delta_dims: delta::Dims,
    pub(crate) channel_time_rank: usize,
    pub(crate) latent_dims: attend::latent::Dims,
    pub(crate) slot_to_factor: Vec<usize>,
    pub(crate) factors: Vec<(MetalBuffer, MetalBuffer)>,
    pub(crate) hc_eps: f32,
    pub(crate) hc_magnitude: f32,
    pub(crate) moe: Option<moe::Dims>,
    pub(crate) dense_ff: Option<usize>,
    pub(crate) shared_ff: Option<usize>,
    pub(crate) max_ff: usize,
    pub(crate) position_encoding: PositionEncoding,
    pub(crate) forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
}

struct MetalMixedSiteScratch {
    eps: f32,
    magnitude: f32,
    branch: MetalBuffer,
    post: MetalBuffer,
    comb: MetalBuffer,
    head: MetalBuffer,
}

struct MetalChannelDeltaScratch {
    low: MetalBuffer,
    decay_in: MetalBuffer,
    decay: MetalBuffer,
    gate_in: MetalBuffer,
    beta: MetalBuffer,
    delta: MetalBuffer,
    strengths: MetalBuffer,
}

struct MetalLatentScratch {
    dims: attend::latent::Dims,
    factors: Vec<(MetalBuffer, MetalBuffer)>,
    slot_to_factor: Vec<usize>,
    query_low: MetalBuffer,
    query_low_q8: MetalBuffer,
    query: MetalBuffer,
    latent: MetalBuffer,
    absorbed: MetalBuffer,
    part: MetalBuffer,
    mixed: MetalBuffer,
    attended: MetalBuffer,
    gate: MetalBuffer,
    gated: MetalBuffer,
    gated_q8: MetalBuffer,
}

fn alloc_mixed_latent_scratch(
    ctx: &MetalContext,
    max_chunk: usize,
    spec: &MixedLatentMetalSpec,
) -> Result<
    (
        MetalMixedSiteScratch,
        MetalChannelDeltaScratch,
        MetalLatentScratch,
    ),
    EngError,
> {
    let streams = site::MIXED;
    let hidden = spec.hidden;
    let vh = spec.delta_dims.value_heads;
    let vd = spec.delta_dims.value_dim;
    let delta_width = vh * vd;
    let mixed = MetalMixedSiteScratch {
        eps: spec.hc_eps,
        magnitude: spec.hc_magnitude,
        branch: ctx.allocate(max_chunk * hidden * 4)?,
        post: ctx.allocate(max_chunk * streams * 4)?,
        comb: ctx.allocate(max_chunk * streams * streams * 4)?,
        head: ctx.allocate(hidden * 4)?,
    };
    let channel = MetalChannelDeltaScratch {
        low: ctx.allocate(max_chunk * spec.channel_time_rank * 4)?,
        decay_in: ctx.allocate(max_chunk * delta_width * 4)?,
        decay: ctx.allocate(max_chunk * delta_width * 4)?,
        gate_in: ctx.allocate(max_chunk * delta_width * 4)?,
        beta: ctx.allocate(max_chunk * vh * 4)?,
        delta: ctx.allocate(max_chunk * vh * 4)?,
        strengths: ctx.allocate(max_chunk * (delta_width + vh) * 4)?,
    };
    let d = spec.latent_dims;
    let row = d.rank + d.rot_dims;
    let q_row = d.key_dim + d.rot_dims;
    let attn_w = d.heads * d.head_dim;
    let sub_rows = max_chunk.clamp(1, 128);
    let latent = MetalLatentScratch {
        dims: d,
        factors: Vec::new(),
        slot_to_factor: spec.slot_to_factor.clone(),
        query_low: ctx.allocate(max_chunk * d.query_rank * 4)?,
        query_low_q8: ctx.allocate(q8(d.query_rank, max_chunk))?,
        query: ctx.allocate(max_chunk * d.heads * q_row * 4)?,
        latent: ctx.allocate(max_chunk * row * 4)?,
        absorbed: ctx.allocate(sub_rows * d.heads * row * 4)?,
        part: ctx.allocate(attend::latent::PART_ROWS * 8 * (d.rank + 4) * 4)?,
        mixed: ctx.allocate(sub_rows * d.heads * d.rank * 4)?,
        attended: ctx.allocate(max_chunk * attn_w * 4)?,
        gate: ctx.allocate(max_chunk * attn_w * 4)?,
        gated: ctx.allocate(max_chunk * attn_w * 4)?,
        gated_q8: ctx.allocate(q8(attn_w, max_chunk))?,
    };
    Ok((mixed, channel, latent))
}

/// Declarative gated hyper-connection site layout for [`MetalStepRunner::open_gguf_gated_sparse`].
#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
pub(crate) struct GatedSiteSpec {
    pub(crate) branches: usize,
    pub(crate) rank: usize,
    pub(crate) head_tensors: [String; 3],
    pub(crate) head_dtype: HyperDtype,
    pub(crate) half_dtypes: [HyperDtype; 2],
}

/// Declarative QSA sparse indexer layout for [`MetalStepRunner::open_gguf_gated_sparse`].
#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
pub(crate) struct SparseIndexerSpec {
    pub(crate) dims: attend::IndexerDims,
    pub(crate) format: QsaIndexFormat,
}

/// Declarative n-gram PLE block specification for [`MetalStepRunner::open_gguf_gated_sparse`].
#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
pub(crate) struct NgramSpec {
    pub(crate) layer: usize,
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) embed: usize,
    pub(crate) rows_per_token: usize,
    pub(crate) row_dim: usize,
    pub(crate) row_bytes: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) ngram: usize,
    pub(crate) eps: f32,
    pub(crate) scale: f32,
    pub(crate) dtype: DenseDtype,
    pub(crate) key: String,
    pub(crate) value: String,
    pub(crate) norm_key: String,
    pub(crate) norm_query: String,
    pub(crate) norm_conv: String,
    pub(crate) conv: String,
    pub(crate) source: Box<dyn NgramRowSource>,
}

/// Model-agnostic geometry passed into [`MetalStepRunner::open_gguf_gated_sparse`].
#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
pub(crate) struct GatedSparseModelSpec {
    pub(crate) family: &'static str,
    pub(crate) layers: Vec<Layer>,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) delta_dims: Option<delta::Dims>,
    pub(crate) delta_heads_form: delta::GdnHeadsForm,
    pub(crate) attn_dims: attend::Dims,
    /// `(experts, used, expert_ff, shared_ff)` for routed MoE layers.
    pub(crate) moe_dims: Option<(usize, usize, usize, usize)>,
    pub(crate) inv_freqs: Vec<f32>,
    pub(crate) position_encoding: PositionEncoding,
    pub(crate) gated: GatedSiteSpec,
    pub(crate) sparse: SparseIndexerSpec,
    pub(crate) ngram: Option<NgramSpec>,
    pub(crate) exclude_tensors: Vec<String>,
    pub(crate) gamma_one_plus_w_f16: Vec<String>,
    pub(crate) gamma_one_plus_w_bf16: Vec<String>,
    pub(crate) gamma_one_plus_w_f32: Vec<String>,
    pub(crate) f16_cast_raw: Vec<String>,
    pub(crate) raw_overrides: Vec<super::gated_cuda_load::RawStageEntry>,
}

struct GatedScratch {
    branches: usize,
    rank: usize,
    head_tensors: [String; 3],
    head_dtype: HyperDtype,
    half_dtypes: [HyperDtype; 2],
    gate: MetalBuffer,
    normed: MetalBuffer,
    low: MetalBuffer,
    mix: MetalBuffer,
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn encode_f16_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn encode_bf16_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn stage_converted_weights(
    ctx: &MetalContext,
    map: &WeightMap,
    spec: &GatedSparseModelSpec,
) -> Result<Vec<(String, MetalBuffer)>, EngError> {
    let mut out = Vec::new();
    let mut stage_shifted =
        |names: &[String], encode: fn(&[f32]) -> Vec<u8>| -> Result<(), EngError> {
            for name in names {
                let t = map.header().tensor(name).ok_or_else(|| {
                    EngError::Checkpoint(format!("{}: missing tensor {name}", spec.family))
                })?;
                let vals = dequantize(t.ggml_type(), map.tensor_bytes(name)?)?;
                let shifted: Vec<f32> = vals.into_iter().map(|v| v - 1.0).collect();
                out.push((name.clone(), ctx.upload(&encode(&shifted))?));
            }
            Ok(())
        };
    stage_shifted(&spec.gamma_one_plus_w_f16, encode_f16_le)?;
    stage_shifted(&spec.gamma_one_plus_w_bf16, encode_bf16_le)?;
    stage_shifted(&spec.gamma_one_plus_w_f32, f32_bytes)?;
    for name in &spec.f16_cast_raw {
        let t = map.header().tensor(name).ok_or_else(|| {
            EngError::Checkpoint(format!("{}: missing tensor {name}", spec.family))
        })?;
        if matches!(
            t.ggml_type(),
            crate::weights::GgufType::F16
                | crate::weights::GgufType::Bf16
                | crate::weights::GgufType::Q80
        ) {
            continue;
        }
        let vals = dequantize(t.ggml_type(), map.tensor_bytes(name)?)?;
        out.push((name.clone(), ctx.upload(&encode_f16_le(&vals))?));
    }
    let mut override_seen: std::collections::HashSet<String> =
        out.iter().map(|(existing, _)| existing.clone()).collect();
    for entry in &spec.raw_overrides {
        if !override_seen.insert(entry.name.clone()) {
            return Err(EngError::BadRequest(format!(
                "{}: duplicate raw override target {}",
                spec.family, entry.name
            )));
        }
        let src_name = entry.source_name();
        let t = map.header().tensor(src_name).ok_or_else(|| {
            EngError::Checkpoint(format!("{}: missing tensor {src_name}", spec.family))
        })?;
        let raw = map.tensor_bytes(src_name)?;
        let src_slice = match entry.rows {
            Some(slice) => {
                let (offset, len) = super::gated_cuda_load::slice_row_bytes(
                    &entry.name,
                    t.ggml_type(),
                    t.dims(),
                    slice,
                )?;
                let start = usize::try_from(offset).map_err(|_| {
                    EngError::MemoryPlan(format!(
                        "{}: raw override {} offset overflows usize",
                        spec.family, entry.name
                    ))
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "{}: raw override {} range overflows usize",
                        spec.family, entry.name
                    ))
                })?;
                raw.get(start..end).ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "{}: raw override {} range [{start}..{end}) exceeds {src_name} length {}",
                        spec.family,
                        entry.name,
                        raw.len()
                    ))
                })?
            }
            None => raw,
        };
        let (_, encoded) = super::gated_cuda_load::encode_raw_stage_bytes(
            &entry.name,
            t.ggml_type(),
            src_slice,
            entry.kind,
            entry.target,
        )?;
        out.push((entry.name.clone(), ctx.upload(&encoded)?));
    }
    Ok(out)
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn checked_bytes(what: &str, dims: &[usize]) -> Result<usize, EngError> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| EngError::MemoryPlan(format!("{what} bytes overflow")))
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn validate_gated_sparse_spec(spec: &GatedSparseModelSpec) -> Result<(), EngError> {
    if spec.hidden == 0 || spec.vocab == 0 || spec.gated.branches == 0 || spec.gated.rank == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: hidden, vocab, gated.branches, and gated.rank must be positive",
            spec.family
        )));
    }
    if let Some(d) = spec.delta_dims
        && d.conv_kernel == 0
    {
        return Err(EngError::BadRequest(format!(
            "{}: delta conv_kernel must be at least 1",
            spec.family
        )));
    }
    if let Some(ng) = spec.ngram.as_ref() {
        if ng.layer > spec.layers.len() {
            return Err(EngError::BadRequest(format!(
                "{}: ngram layer {} exceeds layer count {}",
                spec.family,
                ng.layer,
                spec.layers.len()
            )));
        }
        if ng.branches != spec.gated.branches || ng.hidden != spec.hidden {
            return Err(EngError::BadRequest(format!(
                "{}: ngram shape ({}x{}) does not match gated site ({}x{})",
                spec.family, ng.branches, ng.hidden, spec.gated.branches, spec.hidden
            )));
        }
        if ng.conv_kernel < 2 || ng.ngram == 0 {
            return Err(EngError::BadRequest(format!(
                "{}: ngram requires conv_kernel >= 2 and ngram >= 1",
                spec.family
            )));
        }
    }
    Ok(())
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn gated_sparse_widths<'a>(
    ctx: &'a MetalContext,
    spec: &GatedSparseModelSpec,
    max_chunk: usize,
) -> Result<(Zeroed<OnMetal<'a>>, Widths), EngError> {
    let hq = spec.attn_dims.heads;
    let hkv = spec.attn_dims.kv_heads;
    let hd = spec.attn_dims.head_dim;
    let idx_q = checked_bytes(
        "indexer query width",
        &[
            spec.sparse.dims.heads as usize,
            spec.sparse.dims.head_dim as usize,
        ],
    )?;
    let idx_k = spec.sparse.dims.head_dim as usize;
    let qg_cols = checked_bytes("sparse query+gate width", &[hq, 2, hd])?;
    let kv_cols = checked_bytes("sparse kv width", &[2, hkv, hd])?;
    let sparse_proj = qg_cols
        .checked_add(kv_cols)
        .and_then(|v| v.checked_add(idx_q))
        .and_then(|v| v.checked_add(idx_k))
        .ok_or_else(|| EngError::MemoryPlan("sparse projection width overflow".to_owned()))?;
    let delta_proj = match spec.delta_dims {
        Some(d) => {
            let vd2 = d
                .value_dim
                .checked_add(2)
                .ok_or_else(|| EngError::MemoryPlan("delta width overflow".to_owned()))?;
            let tail = checked_bytes("delta tail width", &[d.value_heads, vd2])?;
            d.conv_dim
                .checked_add(tail)
                .ok_or_else(|| EngError::MemoryPlan("delta projection width overflow".to_owned()))?
        }
        None => 0,
    };
    let conv = spec.delta_dims.map_or(0, |d| d.conv_dim);
    let attn_read = checked_bytes("attention read width", &[hq, hd])?;
    let delta_read = match spec.delta_dims {
        Some(d) => checked_bytes("delta read width", &[d.value_heads, d.value_dim])?,
        None => 0,
    };
    let widths = Widths {
        rows: max_chunk,
        hidden: spec.hidden,
        streams: spec.gated.branches,
        proj: delta_proj.max(sparse_proj),
        conv,
        read: delta_read.max(attn_read),
        product: 0,
        vocab: spec.vocab,
        fixup: 4,
    };
    Ok((Zeroed(OnMetal(ctx)), widths))
}

#[allow(clippy::type_complexity)]
#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn build_gated_moe(
    ctx: &MetalContext,
    alloc: &Zeroed<OnMetal<'_>>,
    moe_dims: Option<(usize, usize, usize, usize)>,
    hidden: usize,
    max_chunk: usize,
) -> Result<
    (
        Option<(moe::Dims, moe::Scratch<MetalBuffer>)>,
        Option<usize>,
        Option<(MetalBuffer, MetalBuffer, MetalBuffer)>,
    ),
    EngError,
> {
    let Some((experts, used, inner, shared_inner)) = moe_dims else {
        return Ok((None, None, None));
    };
    let dims = moe::Dims {
        hidden,
        inner,
        experts,
        used,
        gated_shared: true,
    };
    let scratch = moe::Scratch::new(alloc, dims, max_chunk)?;
    let shared_gate_up = ctx.allocate(checked_bytes(
        "shared gate+up",
        &[max_chunk, 2, shared_inner, 4],
    )?)?;
    let shared_act = ctx.allocate(checked_bytes("shared act", &[max_chunk, shared_inner, 4])?)?;
    let shared_act_q8 = ctx.allocate(q8(shared_inner, max_chunk).max(4))?;
    Ok((
        Some((dims, scratch)),
        Some(shared_inner),
        Some((shared_gate_up, shared_act, shared_act_q8)),
    ))
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn build_gated_sparse_scratch(
    ctx: &MetalContext,
    spec: &mut GatedSparseModelSpec,
    cache_rows: usize,
    max_chunk: usize,
) -> Result<
    (
        GatedScratch,
        IndexerScratch,
        Option<MetalNgramRuntime>,
        usize,
    ),
    EngError,
> {
    let width = checked_bytes("gated width", &[spec.gated.branches, spec.hidden])?;
    let gated = GatedScratch {
        branches: spec.gated.branches,
        rank: spec.gated.rank,
        head_tensors: spec.gated.head_tensors.clone(),
        head_dtype: spec.gated.head_dtype,
        half_dtypes: spec.gated.half_dtypes,
        gate: ctx.allocate(checked_bytes(
            "gated gate",
            &[max_chunk, spec.gated.branches, 4],
        )?)?,
        normed: ctx.allocate(checked_bytes("gated normed", &[max_chunk, width, 4])?)?,
        low: ctx.allocate(checked_bytes(
            "gated low",
            &[max_chunk, spec.gated.rank, 4],
        )?)?,
        mix: ctx.allocate(checked_bytes("gated mix", &[max_chunk, width, 4])?)?,
    };
    let ratio = spec.sparse.dims.ratio as usize;
    if ratio == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: sparse indexer ratio must be positive",
            spec.family
        )));
    }
    let idx_heads = spec.sparse.dims.heads as usize;
    let idx_dim = spec.sparse.dims.head_dim as usize;
    let cap_blocks = cache_rows.div_ceil(ratio);
    let budget_blocks = (spec.sparse.dims.budget as usize / ratio).min(cap_blocks);
    let indexer = IndexerScratch {
        queries: ctx.allocate(checked_bytes(
            "indexer queries",
            &[max_chunk, idx_heads, idx_dim, 4],
        )?)?,
        scores: ctx.allocate(checked_bytes(
            "indexer scores",
            &[max_chunk, cap_blocks, 4],
        )?)?,
        chosen: ctx.allocate(checked_bytes(
            "indexer chosen",
            &[max_chunk, budget_blocks.max(1), 4],
        )?)?,
    };
    let Some(ng) = spec.ngram.take() else {
        return Ok((gated, indexer, None, 0));
    };
    let ring_len = super::input_rows::ring_len(width, ng.conv_kernel, ng.ngram)?;
    let ring_bytes = checked_bytes("ngram ring", &[ring_len, 4])?;
    let raw_bytes = checked_bytes("ngram raw", &[max_chunk, ng.rows_per_token, ng.row_bytes])?;
    let rt = MetalNgramRuntime {
        raw: ctx.allocate(raw_bytes.max(4))?,
        rows: ctx.allocate(checked_bytes("ngram rows", &[max_chunk, ng.embed, 4])?)?,
        keys: ctx.allocate(checked_bytes("ngram keys", &[max_chunk, width, 4])?)?,
        projected: ctx.allocate(checked_bytes(
            "ngram projected",
            &[max_chunk, ng.hidden, 4],
        )?)?,
        gated: ctx.allocate(checked_bytes("ngram gated", &[width, 4])?)?,
        normed: ctx.allocate(checked_bytes("ngram normed", &[width, 4])?)?,
        update: ctx.allocate(checked_bytes("ngram update", &[max_chunk, width, 4])?)?,
        ring: ctx.upload(&vec![0u8; ring_bytes])?,
        history: Vec::new(),
        spec: ng,
    };
    Ok((gated, indexer, Some(rt), ring_bytes))
}

#[allow(
    dead_code,
    reason = "wired into Qwen4 Metal serving in a follow-up slice"
)]
fn build_gated_sparse_layout(
    spec: &GatedSparseModelSpec,
    cache_rows: usize,
) -> Result<StepStateLayout, EngError> {
    let mut delta_slots = 0usize;
    let mut layout =
        StepStateLayout::builder(cache_rows).position_encoding(spec.position_encoding.clone());
    let row_shape = KvRowShape {
        heads_kv: spec.attn_dims.kv_heads as u64,
        head_dim: spec.attn_dims.head_dim as u64,
    };
    let qsa_spec = QsaIndexerSpec::with_format(
        spec.sparse.dims.ratio,
        spec.sparse.dims.head_dim,
        spec.sparse.format,
    )?;
    for layer in &spec.layers {
        match &layer.mixer {
            Mixer::Delta { .. } => delta_slots += 1,
            Mixer::Attend { scoring, .. } => {
                let mut attn_spec = AttentionSpec::uniform(KvFormat::F16, row_shape, None);
                if matches!(scoring, Scoring::Sparse { .. }) {
                    attn_spec.indexer = Some(qsa_spec);
                }
                layout = layout.push_attention(attn_spec);
            }
            Mixer::Mamba { .. } | Mixer::None => {}
        }
    }
    if delta_slots > 0 {
        let d = spec.delta_dims.ok_or_else(|| {
            EngError::BadRequest(format!("{}: delta layers require delta_dims", spec.family))
        })?;
        layout = layout.recurrent_with_kind(
            RecurrentKind::DeltaNet,
            delta_slots,
            d.conv_dim * (d.conv_kernel - 1),
            d.value_heads * d.key_dim * d.value_dim,
        );
    }
    layout.finalize()
}

struct IndexerScratch {
    queries: MetalBuffer,
    scores: MetalBuffer,
    chosen: MetalBuffer,
}

/// Per-session carried n-gram PLE state on a shared [`MetalStepRunner`].
pub(crate) struct MetalNgramState {
    ring: MetalBuffer,
    history: Vec<u32>,
}

struct MetalNgramRuntime {
    spec: NgramSpec,
    raw: MetalBuffer,
    rows: MetalBuffer,
    keys: MetalBuffer,
    projected: MetalBuffer,
    gated: MetalBuffer,
    normed: MetalBuffer,
    update: MetalBuffer,
    ring: MetalBuffer,
    history: Vec<u32>,
}

/// Shared resident Metal runner executing any [`Layer`] recipe over mapped GGUF weights.
pub(crate) struct MetalStepRunner {
    ctx: MetalContext,
    frame: MetalFrame,
    tail: TailScratch,
    weights: Rc<MetalWeights>,
    tap_scratch: Option<MetalBuffer>,
    layers: Vec<Layer>,
    delta_dims: Option<delta::Dims>,
    delta_heads_form: delta::GdnHeadsForm,
    attn_dims: Option<attend::Dims>,
    attn_slot_dims: Vec<attend::Dims>,
    attn_slot_window: Vec<Option<usize>>,
    attn_slot_swa: Vec<bool>,
    moe: Option<(moe::Dims, moe::Scratch<MetalBuffer>)>,
    moe_heat: Option<super::metal_moe_heat::MetalMoeHeat>,
    dense_ff: Option<usize>,
    shared_ff: Option<usize>,
    ffn_scratch: Option<(MetalBuffer, MetalBuffer, MetalBuffer)>,
    ffn_join: Join,
    forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
    mixed_site: Option<MetalMixedSiteScratch>,
    channel_delta: Option<MetalChannelDeltaScratch>,
    latent: Option<MetalLatentScratch>,
    streams: usize,
    gated: Option<GatedScratch>,
    indexer_scratch: Option<IndexerScratch>,
    ngram: Option<MetalNgramRuntime>,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    attn_query: MetalBuffer,
    attn_part: MetalBuffer,
    inv_freq: MetalBuffer,
    inv_freq_swa: Option<MetalBuffer>,
    pos_buf: MetalBuffer,
    kv_len_buf: MetalBuffer,
    attn_status: MetalBuffer,
    hidden: usize,
    vocab: usize,
    eps: f32,
    embed_norm_eps: Option<f32>,
    final_softcap: Option<f32>,
    max_chunk: usize,
    cache_rows: usize,
    family: &'static str,
    kv_format: KvFormat,
    state_layout: StepStateLayout,
    derived_ring_rows: Option<usize>,
    snapshot_shape: SnapshotShape,
    position_encoding: PositionEncoding,
    weights_hex: String,
    streaming_restore: Option<RowStreamingReassembler>,
    derived: super::derived_attention::metal_runtime::MetalStepDerived,
}

/// Resolves `FIFI_STEP_KV_FORMAT` for [`MetalStepRunner`]. Default stays `F16`. Setting `q8` or `int8`
/// opts into `Int8G32` (`head_dim` signed `i8` codes followed by `head_dim / 32` `f16` scales).
fn resolve_metal_step_kv_format(raw: Option<&str>) -> Result<KvFormat, EngError> {
    let Some(pair) = super::parse_step_kv_plane_pair(raw)? else {
        return Ok(KvFormat::F16);
    };
    if pair.k == KvFormat::F16 && pair.v == KvFormat::F16 && pair.transform == KvTransformMeta::NONE
    {
        return Ok(KvFormat::F16);
    }
    if pair.k == KV_INT8_G32 && pair.v == KV_INT8_G32 && pair.transform == KvTransformMeta::NONE {
        return Ok(KV_INT8_G32);
    }
    Err(EngError::BadRequest(format!(
        "FIFI_STEP_KV_FORMAT={} is not supported by MetalStepRunner (supported: f16, q8)",
        pair.canonical_label()
    )))
}

fn env_metal_step_kv_format() -> Result<KvFormat, EngError> {
    let raw = crate::env_switch::read_env_opt(
        "FIFI_STEP_KV_FORMAT",
        std::env::var("FIFI_STEP_KV_FORMAT"),
    )
    .map_err(EngError::BadRequest)?;
    resolve_metal_step_kv_format(raw.as_deref())
}

fn check_metal_kv_format_compat(kv_format: KvFormat) -> Result<(), EngError> {
    if kv_format != KvFormat::F16 && kv_format != KV_INT8_G32 {
        return Err(EngError::BadRequest(format!(
            "MetalStepRunner only supports F16 or Int8G32 KV cache (got {kv_format:?})"
        )));
    }
    if kv_format == KV_INT8_G32 && super::derived_state::enabled() {
        return Err(EngError::BadRequest(
            "MetalStepRunner does not support FIFI_STEP_KV_FORMAT=q8 together with FIFI_KVQ_DERIVED_STATE=1"
                .to_owned(),
        ));
    }
    Ok(())
}

fn metal_kv_format_tag(kv_format: KvFormat) -> &'static str {
    if kv_format == KV_INT8_G32 {
        "int8-g32"
    } else {
        "f16"
    }
}

fn metal_derived_ring_rows(
    layers: &[Layer],
    attn_slot_window: &[Option<usize>],
    attn_slot_dims: &[attend::Dims],
    default_dims: Option<attend::Dims>,
    cache_rows: usize,
    max_chunk: usize,
) -> Option<usize> {
    if !super::derived_state::enabled() {
        return None;
    }
    let has_eligible = layers.iter().any(|layer| {
        let Mixer::Attend { slot, .. } = layer.mixer else {
            return false;
        };
        if attn_slot_window.get(slot).copied().flatten().is_some() {
            return false;
        }
        attn_slot_dims
            .get(slot)
            .copied()
            .or(default_dims)
            .is_some_and(|dims| {
                super::derived_attention::runtime_policy::eligible_geometry(
                    dims.heads,
                    dims.kv_heads,
                    dims.head_dim,
                )
            })
    });
    if !has_eligible {
        return None;
    }
    let ring = super::derived_attention::runtime_policy::ring_rows_for_prefill(max_chunk);
    (cache_rows > ring).then_some(ring)
}

fn metal_kv_admit_bytes(layout: &StepStateLayout, derived_ring_rows: Option<usize>) -> usize {
    let Some(ring_rows) = derived_ring_rows else {
        return layout.kv_slab_bytes();
    };
    layout
        .attention()
        .iter()
        .map(|visit| {
            if visit.physical_rows == 0 {
                return 0;
            }
            let eff_rows = if visit.sliding.is_some() {
                visit.physical_rows
            } else {
                visit.physical_rows.min(ring_rows)
            };
            let k_b = visit
                .k_plane_bytes
                .div_ceil(visit.physical_rows)
                .saturating_mul(eff_rows);
            let v_b = visit
                .v_plane_bytes
                .div_ceil(visit.physical_rows)
                .saturating_mul(eff_rows);
            k_b.saturating_add(v_b)
        })
        .fold(0usize, usize::saturating_add)
}

fn open_metal_state<A: super::scratch::Alloc<Buf = MetalBuffer>>(
    alloc: &A,
    layout: &StepStateLayout,
    derived_ring_rows: Option<usize>,
    family: &str,
) -> Result<State<MetalBuffer>, EngError> {
    if let Some(ring_rows) = derived_ring_rows
        && layout.rows() > ring_rows
    {
        let state = State::from_layout_derived_ring_kv(alloc, layout, ring_rows)?;
        eprintln!(
            "{family} metal: f16 kv backing = derived_ring (logical_rows={}, ring_rows={}, f16_reduction={:.2}x)",
            layout.rows(),
            ring_rows,
            layout.rows() as f64 / ring_rows as f64,
        );
        return Ok(state);
    }
    State::from_layout(alloc, layout)
}

type SlotPlaneSpans = (
    Option<super::state_disk::RowPlaneSpan>,
    Option<super::state_disk::RowPlaneSpan>,
);

fn group_plane_spans_by_slot(
    planes: Vec<super::state_disk::RowPlaneSpan>,
    n_visits: usize,
) -> Option<Vec<SlotPlaneSpans>> {
    let mut by_slot = vec![(None, None); n_visits];
    for span in planes {
        let entry = by_slot.get_mut(span.visit_slot)?;
        let slot = if span.is_value {
            &mut entry.1
        } else {
            &mut entry.0
        };
        if slot.replace(span).is_some() {
            return None;
        }
    }
    Some(by_slot)
}

fn push_fixed_streaming_target<'a>(
    targets: &mut Vec<crate::family::kv_disk::SlabTarget<'a>>,
    buf: Option<&'a mut MetalBuffer>,
    offset: usize,
    len: usize,
) -> Option<()> {
    if len == 0 {
        return Some(());
    }
    let slice = buf?.range_bytes_mut(0, len).ok()?;
    targets.push((offset, slice));
    Some(())
}

fn build_streaming_restore_targets<'a>(
    state: &'a mut State<MetalBuffer>,
    by_slot: Vec<SlotPlaneSpans>,
    ring_len: usize,
    record_len: usize,
    total_bytes: usize,
) -> Option<Vec<crate::family::kv_disk::SlabTarget<'a>>> {
    let (ring_buf, record_buf, visits) = state.streaming_buffers_mut();
    if visits.len() != by_slot.len() {
        return None;
    }
    let mut targets: Vec<crate::family::kv_disk::SlabTarget<'a>> =
        Vec::with_capacity(2 + by_slot.len() * 4);
    push_fixed_streaming_target(&mut targets, ring_buf, 0, ring_len)?;
    push_fixed_streaming_target(&mut targets, record_buf, ring_len, record_len)?;
    let mut covered = ring_len + record_len;
    for ((k_buf, v_buf, spec), (k_span, v_span)) in visits.into_iter().zip(by_slot) {
        for (buf_opt, span_opt) in [(Some(k_buf), k_span), (v_buf, v_span)] {
            let Some(span) = span_opt else {
                continue;
            };
            let buf = buf_opt?;
            let plane_len = span.slab_end.saturating_sub(span.slab_start);
            if span.row_bytes == 0 || !plane_len.is_multiple_of(span.row_bytes) {
                return None;
            }
            let rows = plane_len / span.row_bytes;
            if rows == 0 {
                continue;
            }
            super::state_disk::push_metal_plane_targets(
                &mut targets,
                buf,
                spec.physical_rows,
                spec.sliding.is_some(),
                span.slab_start,
                span.first_logical_pos,
                rows,
                span.row_bytes,
            )
            .ok()?;
            covered = covered.saturating_add(plane_len);
        }
    }
    (covered == total_bytes).then_some(targets)
}

impl MetalStepRunner {
    /// Opens a routed-expert delta+attention GGUF zero-copy on Metal using a caller-supplied recipe parser.
    pub(crate) fn open_gguf_routed(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        arch: &str,
        parse_model: impl FnOnce(
            &GgufHeader,
            Option<RopeScaleOverride>,
        ) -> Result<super::trunk_recipe::Model, EngError>,
    ) -> Result<Self, EngError> {
        let kv_format = env_metal_step_kv_format()?;
        Self::open_gguf_routed_with_kv_format(
            path,
            cache_rows,
            max_chunk,
            arch,
            kv_format,
            parse_model,
        )
    }

    pub(crate) fn open_gguf_routed_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        arch: &str,
        kv_format: KvFormat,
        parse_model: impl FnOnce(
            &GgufHeader,
            Option<RopeScaleOverride>,
        ) -> Result<super::trunk_recipe::Model, EngError>,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 || max_chunk == 0 {
            return Err(EngError::BadRequest(format!(
                "MetalStepRunner requires positive cache_rows ({cache_rows}) and max_chunk ({max_chunk})"
            )));
        }
        check_metal_kv_format_compat(kv_format)?;
        let ctx = MetalContext::new()?;
        let map = WeightMap::open(&ctx, path, GGUF_MAX_HEADER_BYTES)?;
        let weights_bytes = ctx.live_bytes();
        let scale_override = yarn_policy::env_scale_override()?;
        let model = parse_model(map.header(), scale_override)?;
        let yarn = YarnPolicy::from_header_for_arch(map.header(), arch, scale_override)?;
        let s = &model.shape;
        let (layers, slots) =
            crate::family::step::trunk_recipe::layers(&model.visits, model.blocks);
        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::gguf_identity_digest(map.header(), path, None).map_err(|error| {
                EngError::Checkpoint(format!("{arch} metal prefix identity: {error}"))
            })?,
        );
        let mut weights = MetalWeights::from_map(map);

        let delta_dims = delta::Dims {
            key_heads: s.delta_key_heads,
            key_dim: s.delta_key_dim,
            value_heads: s.delta_value_heads,
            value_dim: s.delta_value_dim,
            conv_kernel: s.conv_kernel,
            conv_dim: s.conv_dim(),
        };
        let row_splits = if cache_rows > 65_536 { 64 } else { 32 };
        let attn_dims = attend::Dims {
            heads: s.heads_q,
            kv_heads: s.heads_kv,
            head_dim: s.head_dim,
            scale: yarn.attn_scale(s.head_dim),
            eps: s.eps,
            rot_dims: model.rope.dims,
            freq_base: model.rope.freq_base,
            row_splits,
        };
        // A checkpoint that keeps an attention output gate apart from its query gets the gate
        // merged into the query per head before any layer reads its weights.
        weights.fuse_gates(&ctx, &gate_fuses(&layers, attn_dims.head_dim))?;

        let alloc = Zeroed(OnMetal(&ctx));
        let proj_w = (delta_dims.conv_dim + delta_dims.value_heads * (delta_dims.value_dim + 2))
            .max(
                attn_dims.heads * 2 * attn_dims.head_dim
                    + 2 * attn_dims.kv_heads * attn_dims.head_dim,
            );
        let read_w = (delta_dims.value_heads * delta_dims.value_dim)
            .max(attn_dims.heads * attn_dims.head_dim);
        let core = Core::new(
            &alloc,
            Widths {
                rows: max_chunk,
                hidden: s.hidden,
                streams: 1,
                proj: proj_w,
                conv: delta_dims.conv_dim,
                read: read_w,
                product: 0,
                vocab: s.vocab,
                fixup: 4,
            },
        )?;
        let (moe, shared_ff, ffn_scratch) = match model.experts {
            Some((experts, used)) => {
                let dims = moe::Dims {
                    hidden: s.hidden,
                    inner: s.feed_forward,
                    experts,
                    used,
                    gated_shared: true,
                };
                let scratch = {
                    let scratch = moe::Scratch::new(&alloc, dims, max_chunk)?;
                    #[cfg(all(
                        feature = "native-ane",
                        target_os = "macos",
                        target_arch = "aarch64"
                    ))]
                    let scratch = {
                        let mut scratch = scratch;
                        scratch.ane_shared = super::metal_ane::MetalAneShared::try_build(
                            &ctx,
                            &weights,
                            model.family,
                            &layers,
                            s.hidden,
                            s.feed_forward,
                            max_chunk,
                        )?;
                        scratch
                    };
                    scratch
                };
                let shared_inner = s.feed_forward;
                let shared_gate_up = ctx.allocate(max_chunk * 2 * shared_inner * 4)?;
                let shared_act = ctx.allocate(max_chunk * shared_inner * 4)?;
                let shared_act_q8 = ctx.allocate(q8(shared_inner, max_chunk))?;
                (
                    Some((dims, scratch)),
                    Some(shared_inner),
                    Some((shared_gate_up, shared_act, shared_act_q8)),
                )
            }
            None => (None, None, None),
        };
        let attn_query = ctx.allocate(max_chunk * attn_dims.heads * attn_dims.head_dim * 4)?;
        let attn_part = ctx.allocate(attn_dims.row_part_bytes(max_chunk)?)?;
        let inv_freq = ctx.upload(&f32_bytes(&yarn.inv_freqs_f32()))?;
        let pos_buf = ctx.upload(&0i32.to_le_bytes())?;
        let kv_len_buf = ctx.upload(&1i32.to_le_bytes())?;
        let attn_status = ctx.upload(&0i32.to_le_bytes())?;

        let scratch_bytes = ctx.live_bytes().saturating_sub(weights_bytes);
        let derived_ring_rows = if kv_format == KV_INT8_G32 {
            None
        } else {
            metal_derived_ring_rows(&layers, &[], &[], Some(attn_dims), cache_rows, max_chunk)
        };
        let delta_bytes = slots
            .delta
            .saturating_mul(
                delta_dims
                    .conv_dim
                    .saturating_mul(delta_dims.conv_kernel.saturating_sub(1))
                    .saturating_add(
                        delta_dims
                            .value_heads
                            .saturating_mul(delta_dims.key_dim)
                            .saturating_mul(delta_dims.value_dim),
                    ),
            )
            .saturating_mul(4);
        let position_encoding = PositionEncoding::rotary(
            model.rope.dims,
            model.rope.freq_base,
            model.rope.factor,
            model.rope.original_context,
            [
                model.rope.sections[0] as u32,
                model.rope.sections[1] as u32,
                model.rope.sections[2] as u32,
            ],
            None,
        );
        let mut state_layout =
            StepStateLayout::builder(cache_rows).position_encoding(position_encoding.clone());
        if slots.delta > 0 {
            state_layout = state_layout.recurrent_with_kind(
                RecurrentKind::DeltaNet,
                slots.delta,
                delta_dims.conv_dim * (delta_dims.conv_kernel - 1),
                delta_dims.value_heads * delta_dims.key_dim * delta_dims.value_dim,
            );
        }
        let state_layout = state_layout
            .attention_uniform(
                slots.attend,
                kv_format,
                KvRowShape {
                    heads_kv: attn_dims.kv_heads as u64,
                    head_dim: attn_dims.head_dim as u64,
                },
                None,
            )
            .finalize()?;
        let kv_bytes = metal_kv_admit_bytes(&state_layout, derived_ring_rows);
        super::metal_serve::check_metal_working_set_admission(
            model.family,
            weights_bytes,
            kv_bytes,
            delta_bytes.saturating_add(scratch_bytes),
            cache_rows,
            ctx.recommended_max_working_set_size()?,
        )?;
        let snapshot_shape = SnapshotShape::from_layout(&state_layout, 0)?;
        let state = open_metal_state(&alloc, &state_layout, derived_ring_rows, model.family)?;

        let frame = MetalFrame::new(ctx.frame());
        let tail = TailScratch::new(&ctx)?;
        let moe_heat = moe
            .as_ref()
            .map(|(dims, _)| {
                super::metal_moe_heat::MetalMoeHeat::from_env_for_layers(
                    &ctx,
                    &layers,
                    dims.experts,
                    dims.used,
                    max_chunk,
                )
            })
            .transpose()?
            .flatten();
        let runner = Self {
            ctx,
            frame,
            tail,
            weights: Rc::new(weights),
            tap_scratch: None,
            layers,
            delta_dims: Some(delta_dims),
            delta_heads_form: delta::GdnHeadsForm::GgmlSilu,
            attn_dims: Some(attn_dims),
            attn_slot_dims: Vec::new(),
            attn_slot_window: Vec::new(),
            attn_slot_swa: Vec::new(),
            moe,
            moe_heat,
            dense_ff: None,
            shared_ff,
            ffn_scratch,
            ffn_join: Join::Swiglu,
            forward_steer: None,
            mixed_site: None,
            channel_delta: None,
            latent: None,
            streams: 1,
            gated: None,
            indexer_scratch: None,
            ngram: None,
            core,
            state,
            attn_query,
            attn_part,
            inv_freq,
            inv_freq_swa: None,
            pos_buf,
            kv_len_buf,
            attn_status,
            hidden: s.hidden,
            vocab: s.vocab,
            eps: s.eps,
            embed_norm_eps: None,
            final_softcap: None,
            max_chunk,
            cache_rows,
            family: model.family,
            kv_format,
            state_layout,
            derived_ring_rows,
            snapshot_shape,
            position_encoding,
            weights_hex,
            streaming_restore: None,
            derived: super::derived_attention::metal_runtime::MetalStepDerived::disabled(),
        };

        runner.finish_open()
    }

    fn finish_open(mut self) -> Result<Self, EngError> {
        let ring_mode = self.state.is_derived_ring();
        let phys_rows = if ring_mode {
            (0..self.layers.len())
                .find_map(|slot| {
                    self.state
                        .visit_spec(slot)
                        .ok()
                        .filter(|s| s.sliding.is_none())
                        .map(|s| s.physical_rows)
                })
                .unwrap_or(self.cache_rows)
        } else {
            self.cache_rows
        };
        self.derived = if self.kv_format == KV_INT8_G32 {
            super::derived_attention::metal_runtime::MetalStepDerived::disabled()
        } else {
            super::derived_attention::metal_runtime::MetalStepDerived::open(
                &self.ctx,
                &self.layers,
                &self.attn_slot_window,
                &self.attn_slot_dims,
                self.attn_dims,
                phys_rows,
                self.max_chunk,
                ring_mode,
            )?
        };
        {
            let map_view = self.io(false).map();
            for (slot, layer) in self.layers.iter().enumerate() {
                let attn = self.attn_slot_dims.get(slot).copied().or(self.attn_dims);
                layer.check_with(&map_view, self.delta_dims, attn)?;
            }
            let _ = map_view.native("output.weight")?;
            if let Some(g) = &self.gated {
                for name in &g.head_tensors {
                    let _ = map_view.raw(name)?;
                }
            } else {
                let _ = map_view.raw("output_norm.weight")?;
            }
        }
        let _ = self
            .weights
            .dequantize_row(self.family, "token_embd.weight", 0)?;

        Ok(self)
    }

    /// Opens a gated hyper-connection, QSA sparse-attention, and optional n-gram PLE GGUF on Metal.
    #[allow(
        dead_code,
        reason = "wired into Qwen4 Metal serving in a follow-up slice"
    )]
    pub(crate) fn open_gguf_gated_sparse(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        parse_spec: impl FnOnce(&GgufHeader) -> Result<GatedSparseModelSpec, EngError>,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 || max_chunk == 0 {
            return Err(EngError::BadRequest(format!(
                "MetalStepRunner requires positive cache_rows ({cache_rows}) and max_chunk ({max_chunk})"
            )));
        }
        let ctx = MetalContext::new()?;
        let probe = crate::weights::GgufWeights::open_any_type(
            path,
            crate::weights::GgufLimits {
                max_header_bytes: GGUF_MAX_HEADER_BYTES,
                max_tensor_bytes: 1 << 40,
            },
            None,
        )?;
        let mut spec = parse_spec(probe.header())?;
        drop(probe);
        validate_gated_sparse_spec(&spec)?;
        let exclude_refs: Vec<&str> = spec.exclude_tensors.iter().map(String::as_str).collect();
        let map = WeightMap::open_excluding(&ctx, path, GGUF_MAX_HEADER_BYTES, &exclude_refs)?;
        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::gguf_identity_digest(map.header(), path, None).map_err(|error| {
                EngError::Checkpoint(format!("{} metal prefix identity: {error}", spec.family))
            })?,
        );
        let staged_raw = stage_converted_weights(&ctx, &map, &spec)?;
        let mut weights = MetalWeights::from_map(map);
        for (name, buf) in staged_raw {
            weights.insert_raw(name, buf);
        }
        weights.fuse_gates(&ctx, &gate_fuses(&spec.layers, spec.attn_dims.head_dim))?;
        let weights_bytes = ctx.live_bytes();

        let (alloc, widths) = gated_sparse_widths(&ctx, &spec, max_chunk)?;
        let core = Core::new(&alloc, widths)?;
        let (moe, shared_ff, ffn_scratch) =
            build_gated_moe(&ctx, &alloc, spec.moe_dims, spec.hidden, max_chunk)?;
        let state_layout = build_gated_sparse_layout(&spec, cache_rows)?;
        let (gated_scratch, indexer_scratch, ngram_rt, extra_fixed_bytes) =
            build_gated_sparse_scratch(&ctx, &mut spec, cache_rows, max_chunk)?;
        let hq = spec.attn_dims.heads;
        let hd = spec.attn_dims.head_dim;
        let attn_query = ctx.allocate(checked_bytes("attn_query", &[max_chunk, hq, hd, 4])?)?;
        let sparse_part_bytes = checked_bytes(
            "QSA part",
            &[
                max_chunk,
                hq,
                spec.attn_dims.row_splits,
                QSA_ATTN_PART_STRIDE,
                4,
            ],
        )?;
        let part_bytes = spec
            .attn_dims
            .row_part_bytes(max_chunk)?
            .max(sparse_part_bytes);
        let attn_part = ctx.allocate(part_bytes)?;
        let inv_freq = ctx.upload(&f32_bytes(&spec.inv_freqs))?;
        let pos_buf = ctx.upload(&0i32.to_le_bytes())?;
        let kv_len_buf = ctx.upload(&1i32.to_le_bytes())?;
        let attn_status = ctx.upload(&0i32.to_le_bytes())?;
        let frame = MetalFrame::new(ctx.frame());
        let tail = TailScratch::new(&ctx)?;

        let derived_ring_rows = None;
        let kv_bytes = metal_kv_admit_bytes(&state_layout, derived_ring_rows);
        let state_and_scratch = ctx
            .live_bytes()
            .saturating_sub(weights_bytes)
            .saturating_add(state_layout.recurrent_slab_bytes())
            .saturating_add(state_layout.qsa_raw_rings_bytes());
        super::metal_serve::check_metal_working_set_admission(
            spec.family,
            weights_bytes,
            kv_bytes,
            state_and_scratch,
            cache_rows,
            ctx.recommended_max_working_set_size()?,
        )?;
        let mut snapshot_shape = SnapshotShape::from_layout(&state_layout, 0)?;
        if extra_fixed_bytes > 0 {
            let ple_tail = super::snapshot::host_ple_tail_bytes(extra_fixed_bytes / 4)?;
            let total = snapshot_shape
                .extra_fixed
                .unwrap_or(0)
                .checked_add(ple_tail)
                .ok_or_else(|| {
                    EngError::MemoryPlan("extra_fixed snapshot size overflow".to_owned())
                })?;
            snapshot_shape.extra_fixed = Some(total);
        }
        let state = open_metal_state(&alloc, &state_layout, derived_ring_rows, spec.family)?;

        let moe_heat = moe
            .as_ref()
            .map(|(dims, _)| {
                super::metal_moe_heat::MetalMoeHeat::from_env_for_layers(
                    &ctx,
                    &spec.layers,
                    dims.experts,
                    dims.used,
                    max_chunk,
                )
            })
            .transpose()?
            .flatten();
        let runner = Self {
            ctx,
            frame,
            tail,
            weights: Rc::new(weights),
            tap_scratch: None,
            layers: spec.layers,
            delta_dims: spec.delta_dims,
            delta_heads_form: spec.delta_heads_form,
            attn_dims: Some(spec.attn_dims),
            attn_slot_dims: Vec::new(),
            attn_slot_window: Vec::new(),
            attn_slot_swa: Vec::new(),
            moe,
            moe_heat,
            dense_ff: None,
            shared_ff,
            ffn_scratch,
            ffn_join: Join::Swiglu,
            forward_steer: None,
            mixed_site: None,
            channel_delta: None,
            latent: None,
            streams: spec.gated.branches,
            gated: Some(gated_scratch),
            indexer_scratch: Some(indexer_scratch),
            ngram: ngram_rt,
            core,
            state,
            attn_query,
            attn_part,
            inv_freq,
            inv_freq_swa: None,
            pos_buf,
            kv_len_buf,
            attn_status,
            hidden: spec.hidden,
            vocab: spec.vocab,
            eps: spec.eps,
            embed_norm_eps: None,
            final_softcap: None,
            max_chunk,
            cache_rows,
            family: spec.family,
            kv_format: KvFormat::F16,
            state_layout,
            derived_ring_rows,
            snapshot_shape,
            position_encoding: spec.position_encoding,
            weights_hex,
            streaming_restore: None,
            derived: super::derived_attention::metal_runtime::MetalStepDerived::disabled(),
        };
        runner.finish_open()
    }

    /// Opens a hybrid-attention GGUF zero-copy on Metal from a caller-supplied [`HybridMetalSpec`].
    pub(crate) fn open_gguf_hybrid(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        parse_spec: impl FnOnce(&GgufHeader, &[u8], usize, usize) -> Result<HybridMetalSpec, EngError>,
    ) -> Result<Self, EngError> {
        let kv_format = env_metal_step_kv_format()?;
        Self::open_gguf_hybrid_with_kv_format(path, cache_rows, max_chunk, kv_format, parse_spec)
    }

    pub(crate) fn open_gguf_hybrid_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        kv_format: KvFormat,
        parse_spec: impl FnOnce(&GgufHeader, &[u8], usize, usize) -> Result<HybridMetalSpec, EngError>,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 || max_chunk == 0 {
            return Err(EngError::BadRequest(format!(
                "MetalStepRunner requires positive cache_rows ({cache_rows}) and max_chunk ({max_chunk})"
            )));
        }
        check_metal_kv_format_compat(kv_format)?;
        let ctx = MetalContext::new()?;
        let map = WeightMap::open(&ctx, path, GGUF_MAX_HEADER_BYTES)?;
        let weights_bytes = ctx.live_bytes();
        let row_splits = if cache_rows > 65_536 { 64 } else { 32 };
        let slack = max_chunk.max(16);
        let spec = parse_spec(map.header(), map.file_bytes(), row_splits, slack)?;
        if cache_rows > spec.context.saturating_add(1) {
            return Err(EngError::BadRequest(format!(
                "{}: requested cache_rows {cache_rows} exceeds model context {} + 1",
                spec.family, spec.context
            )));
        }
        let attn_dims = spec.attn_slot_dims.first().copied().ok_or_else(|| {
            EngError::Checkpoint(format!("{}: block_count must be positive", spec.family))
        })?;
        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::gguf_identity_digest(map.header(), path, None).map_err(|error| {
                EngError::Checkpoint(format!("{} metal prefix identity: {error}", spec.family))
            })?,
        );

        let mut weights = MetalWeights::from_map(map);
        if let Some(scale) = spec.logit_scale
            && (scale - 1.0).abs() > f32::EPSILON
        {
            weights.scale_raw_f32(&ctx, spec.family, "output_norm.weight", scale)?;
        }
        let fuses = gate_fuses(&spec.layers, spec.head_dim);
        if spec.uninterleave_qk {
            weights.fuse_gates_uninterleave_qk(&ctx, &fuses)?;
            let k_names: Vec<String> = (0..spec.block_count)
                .map(|i| format!("blk.{i}.attn_k.weight"))
                .collect();
            weights.uninterleave_qk_rows(&ctx, &k_names, spec.head_dim)?;
        } else {
            weights.fuse_gates(&ctx, &fuses)?;
        }

        let alloc = Zeroed(OnMetal(&ctx));
        let q_mult = if spec.gated_queries { 2 } else { 1 };
        let proj_w = q_mult * spec.heads_q * spec.head_dim + 2 * spec.heads_kv * spec.head_dim;
        let read_w = spec.heads_q * spec.head_dim;
        let core = Core::new(
            &alloc,
            Widths {
                rows: max_chunk,
                hidden: spec.hidden,
                streams: 1,
                proj: proj_w,
                conv: 1,
                read: read_w,
                product: 0,
                vocab: spec.vocab,
                fixup: 4,
            },
        )?;
        let moe = match spec.moe {
            Some(dims) => Some((dims, moe::Scratch::new(&alloc, dims, max_chunk)?)),
            None => None,
        };
        let ffn_scratch = if spec.max_ff > 0 {
            Some((
                ctx.allocate(max_chunk * 2 * spec.max_ff * 4)?,
                ctx.allocate(max_chunk * spec.max_ff * 4)?,
                ctx.allocate(q8(spec.max_ff, max_chunk))?,
            ))
        } else {
            None
        };

        let attn_query = ctx.allocate(max_chunk * spec.heads_q * spec.head_dim * 4)?;
        let attn_part = ctx.allocate(attn_dims.row_part_bytes(max_chunk)?)?;
        let full_policy = YarnPolicy::unscaled(
            spec.family,
            spec.rot_dims,
            f64::from(spec.freq_base),
            spec.context,
        )?;
        let inv_freq = ctx.upload(&f32_bytes(&full_policy.inv_freqs_f32()))?;
        let inv_freq_swa = match spec.freq_base_swa {
            Some(freq_swa) => {
                let swa_policy = YarnPolicy::unscaled(
                    spec.family,
                    spec.rot_dims,
                    f64::from(freq_swa),
                    spec.context,
                )?;
                Some(ctx.upload(&f32_bytes(&swa_policy.inv_freqs_f32()))?)
            }
            None => None,
        };
        let pos_buf = ctx.upload(&0i32.to_le_bytes())?;
        let kv_len_buf = ctx.upload(&1i32.to_le_bytes())?;
        let attn_status = ctx.upload(&0i32.to_le_bytes())?;

        let scratch_bytes = ctx.live_bytes().saturating_sub(weights_bytes);
        let kv_shape = KvRowShape {
            heads_kv: spec.heads_kv as u64,
            head_dim: spec.head_dim as u64,
        };
        let mut layout_builder =
            StepStateLayout::builder(cache_rows).position_encoding(spec.position_encoding.clone());
        for sw in spec.sliding_slots {
            layout_builder =
                layout_builder.push_attention(AttentionSpec::uniform(kv_format, kv_shape, sw));
        }
        let state_layout = layout_builder.finalize()?;
        let snapshot_shape = SnapshotShape::from_layout(&state_layout, 0)?;
        let derived_ring_rows = if kv_format == KV_INT8_G32 {
            None
        } else {
            metal_derived_ring_rows(
                &spec.layers,
                &spec.attn_slot_window,
                &spec.attn_slot_dims,
                Some(attn_dims),
                cache_rows,
                max_chunk,
            )
        };
        let kv_bytes = metal_kv_admit_bytes(&state_layout, derived_ring_rows);
        super::metal_serve::check_metal_working_set_admission(
            spec.family,
            weights_bytes,
            kv_bytes,
            scratch_bytes,
            cache_rows,
            ctx.recommended_max_working_set_size()?,
        )?;
        let state = open_metal_state(&alloc, &state_layout, derived_ring_rows, spec.family)?;

        let frame = MetalFrame::new(ctx.frame());
        let tail = TailScratch::new(&ctx)?;
        let moe_heat = moe
            .as_ref()
            .map(|(dims, _)| {
                super::metal_moe_heat::MetalMoeHeat::from_env_for_layers(
                    &ctx,
                    &spec.layers,
                    dims.experts,
                    dims.used,
                    max_chunk,
                )
            })
            .transpose()?
            .flatten();
        let runner = Self {
            ctx,
            frame,
            tail,
            weights: Rc::new(weights),
            tap_scratch: None,
            layers: spec.layers,
            delta_dims: None,
            delta_heads_form: delta::GdnHeadsForm::GgmlSilu,
            attn_dims: Some(attn_dims),
            attn_slot_dims: spec.attn_slot_dims,
            attn_slot_window: spec.attn_slot_window,
            attn_slot_swa: spec.attn_slot_swa,
            moe,
            moe_heat,
            dense_ff: spec.dense_ff,
            shared_ff: spec.shared_ff,
            ffn_scratch,
            ffn_join: Join::Swiglu,
            forward_steer: None,
            mixed_site: None,
            channel_delta: None,
            latent: None,
            streams: 1,
            gated: None,
            indexer_scratch: None,
            ngram: None,
            core,
            state,
            attn_query,
            attn_part,
            inv_freq,
            inv_freq_swa,
            pos_buf,
            kv_len_buf,
            attn_status,
            hidden: spec.hidden,
            vocab: spec.vocab,
            eps: spec.eps,
            embed_norm_eps: spec.embed_norm_eps,
            final_softcap: spec.final_softcap,
            max_chunk,
            cache_rows,
            family: spec.family,
            kv_format,
            state_layout,
            derived_ring_rows,
            snapshot_shape,
            position_encoding: spec.position_encoding,
            weights_hex,
            streaming_restore: None,
            derived: super::derived_attention::metal_runtime::MetalStepDerived::disabled(),
        };

        runner.finish_open()
    }

    /// Opens a mixed-stream, channel-delta, and absorbed latent-attention GGUF zero-copy on
    /// Metal from a caller-supplied [`MixedLatentMetalSpec`].
    pub(crate) fn open_gguf_mixed_latent(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        build_spec: impl FnOnce(
            &Path,
            &MetalContext,
            &mut MetalWeights,
            usize,
            usize,
        ) -> Result<MixedLatentMetalSpec, EngError>,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 || max_chunk == 0 {
            return Err(EngError::BadRequest(format!(
                "MetalStepRunner requires positive cache_rows ({cache_rows}) and max_chunk ({max_chunk})"
            )));
        }
        let ctx = MetalContext::new()?;
        let map = WeightMap::open(&ctx, path, GGUF_MAX_HEADER_BYTES)?;
        let weights_bytes = ctx.live_bytes();
        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::gguf_identity_digest(map.header(), path, None)
                .map_err(|error| EngError::Checkpoint(format!("metal prefix identity: {error}")))?,
        );
        let mut weights = MetalWeights::from_map(map);
        let mut spec = build_spec(path, &ctx, &mut weights, cache_rows, max_chunk)?;
        if cache_rows > spec.context.saturating_add(1) {
            return Err(EngError::BadRequest(format!(
                "{}: requested cache_rows {cache_rows} exceeds model context {} + 1",
                spec.family, spec.context
            )));
        }
        if spec.layers.is_empty()
            || !spec.hc_eps.is_finite()
            || spec.hc_eps <= 0.0
            || !spec.hc_magnitude.is_finite()
            || spec.hc_magnitude <= 0.0
            || spec.channel_time_rank == 0
        {
            return Err(EngError::BadRequest(format!(
                "{}: invalid mixed-latent Metal spec",
                spec.family
            )));
        }
        let delta_slots = spec
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Delta { .. }))
            .count();
        if delta_slots > 0 && spec.delta_dims.conv_kernel < 2 {
            return Err(EngError::BadRequest(format!(
                "{}: delta conv_kernel must be >= 2, found {}",
                spec.family, spec.delta_dims.conv_kernel
            )));
        }
        let mut latent_slots = 0usize;
        for layer in &spec.layers {
            match &layer.mixer {
                Mixer::Attend {
                    scoring: Scoring::Latent(_),
                    ..
                } => latent_slots += 1,
                Mixer::Attend { .. } => {
                    return Err(EngError::BadRequest(format!(
                        "{}: open_gguf_mixed_latent accepts only Scoring::Latent attention layers",
                        spec.family
                    )));
                }
                _ => {}
            }
        }
        if spec.factors.is_empty()
            || spec.slot_to_factor.len() != latent_slots
            || spec.slot_to_factor.iter().any(|&i| i >= spec.factors.len())
        {
            return Err(EngError::BadRequest(format!(
                "{}: invalid latent factor mapping ({} slots, {} map entries, {} factors)",
                spec.family,
                latent_slots,
                spec.slot_to_factor.len(),
                spec.factors.len()
            )));
        }
        if let Some(fs) = &spec.forward_steer {
            fs.validate(spec.family, spec.layers.len())?;
            fs.validate_for_layers(spec.family, &spec.layers)?;
        }
        super::recipe::validate_forward_steer_bytes(
            spec.family,
            spec.hidden,
            spec.forward_steer.as_ref(),
            |name| Ok(weights.raw(spec.family, name)?.bytes()),
        )?;
        let alloc = Zeroed(OnMetal(&ctx));
        let delta_width = spec.delta_dims.value_heads * spec.delta_dims.value_dim;
        let latent_width = spec.latent_dims.heads * spec.latent_dims.head_dim;
        let core = Core::new(
            &alloc,
            Widths {
                rows: max_chunk,
                hidden: spec.hidden,
                streams: site::MIXED,
                proj: spec.delta_dims.conv_dim,
                conv: spec.delta_dims.conv_dim,
                read: delta_width.max(latent_width),
                product: 0,
                vocab: spec.vocab,
                fixup: 4,
            },
        )?;
        let moe = spec
            .moe
            .map(|dims| Ok::<_, EngError>((dims, moe::Scratch::new(&alloc, dims, max_chunk)?)))
            .transpose()?;
        let ffn_scratch = if spec.max_ff > 0 {
            Some((
                ctx.allocate(max_chunk * 2 * spec.max_ff * 4)?,
                ctx.allocate(max_chunk * spec.max_ff * 4)?,
                ctx.allocate(q8(spec.max_ff, max_chunk))?,
            ))
        } else {
            None
        };
        let (mixed, channel, mut latent) = alloc_mixed_latent_scratch(&ctx, max_chunk, &spec)?;
        latent.factors = std::mem::take(&mut spec.factors);
        let attn_query = ctx.allocate(16)?;
        let attn_part = ctx.allocate(16)?;
        let inv_freq = ctx.allocate(16)?;
        let pos_buf = ctx.upload(&0i32.to_le_bytes())?;
        let kv_len_buf = ctx.upload(&1i32.to_le_bytes())?;
        let attn_status = ctx.upload(&0i32.to_le_bytes())?;

        let scratch_bytes = ctx.live_bytes().saturating_sub(weights_bytes);
        let mut layout_builder =
            StepStateLayout::builder(cache_rows).position_encoding(spec.position_encoding.clone());
        if delta_slots > 0 {
            layout_builder = layout_builder.recurrent_with_kind(
                RecurrentKind::DeltaNet,
                delta_slots,
                spec.delta_dims.conv_dim * (spec.delta_dims.conv_kernel - 1),
                spec.delta_dims.value_heads * spec.delta_dims.key_dim * spec.delta_dims.value_dim,
            );
        }
        let mla_row = (spec.latent_dims.rank + spec.latent_dims.rot_dims) as u64;
        for _ in 0..latent_slots {
            layout_builder = layout_builder.push_attention(AttentionSpec::single_plane(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: mla_row,
                },
                None,
            ));
        }
        let state_layout = layout_builder.finalize()?;
        let snapshot_shape = SnapshotShape::from_layout(&state_layout, 0)?;
        let kv_bytes = metal_kv_admit_bytes(&state_layout, None);
        super::metal_serve::check_metal_working_set_admission(
            spec.family,
            weights_bytes,
            kv_bytes,
            scratch_bytes,
            cache_rows,
            ctx.recommended_max_working_set_size()?,
        )?;
        let state = open_metal_state(&alloc, &state_layout, None, spec.family)?;
        let frame = MetalFrame::new(ctx.frame());
        let tail = TailScratch::new(&ctx)?;
        let moe_heat = moe
            .as_ref()
            .map(|(dims, _)| {
                super::metal_moe_heat::MetalMoeHeat::from_env_for_layers(
                    &ctx,
                    &spec.layers,
                    dims.experts,
                    dims.used,
                    max_chunk,
                )
            })
            .transpose()?
            .flatten();
        let runner = Self {
            ctx,
            frame,
            tail,
            weights: Rc::new(weights),
            tap_scratch: None,
            layers: spec.layers,
            delta_dims: Some(spec.delta_dims),
            delta_heads_form: delta::GdnHeadsForm::GgmlSilu,
            attn_dims: None,
            attn_slot_dims: Vec::new(),
            attn_slot_window: Vec::new(),
            attn_slot_swa: Vec::new(),
            moe,
            moe_heat,
            dense_ff: spec.dense_ff,
            shared_ff: spec.shared_ff,
            ffn_scratch,
            ffn_join: spec.ffn_join,
            forward_steer: spec.forward_steer,
            mixed_site: Some(mixed),
            channel_delta: Some(channel),
            latent: Some(latent),
            streams: 1,
            gated: None,
            indexer_scratch: None,
            ngram: None,
            core,
            state,
            attn_query,
            attn_part,
            inv_freq,
            inv_freq_swa: None,
            pos_buf,
            kv_len_buf,
            attn_status,
            hidden: spec.hidden,
            vocab: spec.vocab,
            eps: spec.eps,
            embed_norm_eps: None,
            final_softcap: None,
            max_chunk,
            cache_rows,
            family: spec.family,
            kv_format: KvFormat::F16,
            state_layout,
            derived_ring_rows: None,
            snapshot_shape,
            position_encoding: spec.position_encoding,
            weights_hex,
            streaming_restore: None,
            derived: super::derived_attention::metal_runtime::MetalStepDerived::disabled(),
        };
        runner.finish_open()
    }

    fn make_ffn_scratch(
        &self,
        inner: usize,
        n: usize,
        role: &str,
    ) -> Result<ffn::Scratch<'_, Metal>, EngError> {
        let Some((gate_up, act, act_q8)) = &self.ffn_scratch else {
            return Err(EngError::BadRequest(format!(
                "{}: no {role} scratch configured",
                self.family
            )));
        };
        let ld = 2 * inner;
        let dst = gate_up.range(0, n * ld * 4)?;
        Ok(ffn::Scratch {
            gate: Out {
                dst,
                ld,
                col_off: 0,
            },
            up: Out {
                dst,
                ld,
                col_off: inner,
            },
            act: Rows::both(act_q8, act),
        })
    }

    /// Opens a Mellum 2.1 routed-expert GGUF (`mellum`, e.g. Mellum2.1-12B-A2.5B-Thinking-Q8_0)
    /// zero-copy on Metal with per-layer sliding-window / YaRN full attention and softmax-only MoE.
    pub(crate) fn open_gguf_mellum(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
    ) -> Result<Self, EngError> {
        let kv_format = env_metal_step_kv_format()?;
        Self::open_gguf_mellum_with_kv_format(path, cache_rows, max_chunk, kv_format)
    }

    pub(crate) fn open_gguf_mellum_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        kv_format: KvFormat,
    ) -> Result<Self, EngError> {
        if cache_rows == 0 || max_chunk == 0 {
            return Err(EngError::BadRequest(format!(
                "MetalStepRunner requires positive cache_rows ({cache_rows}) and max_chunk ({max_chunk})"
            )));
        }
        check_metal_kv_format_compat(kv_format)?;
        let ctx = MetalContext::new()?;
        let map = WeightMap::open(&ctx, path, GGUF_MAX_HEADER_BYTES)?;
        let weights_bytes = ctx.live_bytes();
        let header = map.header();
        let arch = "mellum";
        let reject = |what: String| EngError::Checkpoint(format!("{arch}: {what}"));
        crate::family::gguf_model::expect_architecture(header, arch, reject)?;
        let count = |key: &str| header.meta_arch_nonzero_usize(arch, key);
        let real = |key: &str| header.meta_arch_positive_f32(arch, key);
        let opt_real = |key: &str, default: f32| {
            header
                .meta_arch_opt_positive_f32(arch, key)
                .ok()
                .flatten()
                .unwrap_or(default)
        };

        let block_count = count("block_count")?;
        let hidden = count("embedding_length")?;
        let heads_q = count("attention.head_count")?;
        let heads_kv = count("attention.head_count_kv")?;
        let head_dim = count("attention.key_length")?;
        if head_dim != count("attention.value_length")? {
            return Err(reject("attention key and value lengths differ".to_owned()));
        }
        let eps = real("attention.layer_norm_rms_epsilon")?;
        let experts = count("expert_count")?;
        let used = count("expert_used_count")?;
        let expert_ff = count("expert_feed_forward_length")?;
        let context = count("context_length")?;
        let vocab = match header.meta("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(meta)) => meta.len as usize,
            _ => return Err(reject("tokenizer.ggml.tokens is missing".to_owned())),
        };
        let rot_dims = header
            .meta_u32(&format!("{arch}.rope.dimension_count"))
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(head_dim);
        let freq_base = opt_real("rope.freq_base", 10_000.0);
        let freq_base_swa = opt_real("rope.freq_base_swa", freq_base);

        let swa_window = header
            .meta_u32(&format!("{arch}.attention.sliding_window"))
            .map(|v| v as usize)
            .unwrap_or(0);
        let is_swa: Vec<bool> = if swa_window > 0 {
            match header.meta(&format!("{arch}.attention.sliding_window_pattern")) {
                Some(MetaValue::Array(arr))
                    if arr.elem_type == 7 && arr.len as usize == block_count =>
                {
                    let slice = &map.file_bytes()
                        [arr.byte_range.start as usize..arr.byte_range.end as usize];
                    slice.iter().map(|&b| b != 0).collect()
                }
                Some(MetaValue::U32(period)) if *period > 0 => {
                    let p = *period as usize;
                    (0..block_count).map(|i| (i + 1) % p != 0).collect()
                }
                _ => (0..block_count).map(|i| (i + 1) % 4 != 0).collect(),
            }
        } else {
            vec![false; block_count]
        };

        let is_yarn = matches!(
            header.meta(&format!("{arch}.rope.scaling.type")),
            Some(MetaValue::String(s)) if s == "yarn"
        );
        let (full_inv_freq, full_scale, yarn_factor, yarn_orig_ctx) = if is_yarn {
            let factor = opt_real("rope.scaling.factor", 1.0);
            let orig_ctx = header
                .meta_u32(&format!("{arch}.rope.scaling.original_context_length"))
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(context);
            let beta_fast = opt_real("rope.scaling.yarn_beta_fast", 32.0);
            let beta_slow = opt_real("rope.scaling.yarn_beta_slow", 1.0);
            // llama.cpp applies mscale = 1 + 0.1*ln(factor) to both Q and K in ggml_rope_ext,
            // scaling Q·K^T by mscale^2 on full-attention layers.
            let policy = YarnPolicy::yarn(
                arch,
                rot_dims,
                f64::from(freq_base),
                f64::from(factor),
                orig_ctx,
                f64::from(beta_fast),
                f64::from(beta_slow),
                1.0,
            )?;
            let mscale = policy.mscale();
            let scale = ((mscale * mscale) / (head_dim as f64).sqrt()) as f32;
            (policy.inv_freqs_f32(), scale, factor, orig_ctx)
        } else {
            let policy = YarnPolicy::unscaled(arch, rot_dims, f64::from(freq_base), context)?;
            (
                policy.inv_freqs_f32(),
                (head_dim as f32).sqrt().recip(),
                1.0,
                context,
            )
        };
        let swa_policy = YarnPolicy::unscaled(arch, rot_dims, f64::from(freq_base_swa), context)?;
        let swa_inv_freq = swa_policy.inv_freqs_f32();
        let swa_scale = (head_dim as f32).sqrt().recip();

        let full_dims = attend::Dims {
            heads: heads_q,
            kv_heads: heads_kv,
            head_dim,
            scale: full_scale,
            eps,
            rot_dims,
            freq_base,
            row_splits: 16,
        };
        let swa_dims = attend::Dims {
            heads: heads_q,
            kv_heads: heads_kv,
            head_dim,
            scale: swa_scale,
            eps,
            rot_dims,
            freq_base: freq_base_swa,
            row_splits: 16,
        };

        let mut layers = Vec::with_capacity(block_count);
        let mut attn_slot_dims = Vec::with_capacity(block_count);
        let mut attn_slot_window = Vec::with_capacity(block_count);
        for (i, &swa) in is_swa.iter().enumerate() {
            let stem = format!("blk.{i}");
            layers.push(Layer {
                norms: [
                    Some(format!("{stem}.attn_norm.weight")),
                    Some(format!("{stem}.ffn_norm.weight")),
                ],
                site: Site::Plain,
                mixer: Mixer::Attend {
                    scoring: Scoring::Rotary {
                        stem: stem.clone(),
                        gate: None,
                        norms: true,
                        sinks: None,
                    },
                    slot: i,
                },
                forward: Forward::Routed(moe::Names {
                    router: format!("{stem}.ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: ["gate", "up", "down"]
                        .map(|part| format!("{stem}.ffn_{part}_exps.weight")),
                    shared: [String::new(), String::new(), String::new()],
                }),
            });
            attn_slot_dims.push(if swa { swa_dims } else { full_dims });
            attn_slot_window.push(if swa && swa_window > 0 {
                Some(swa_window)
            } else {
                None
            });
        }

        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::gguf_identity_digest(map.header(), path, None).map_err(|error| {
                EngError::Checkpoint(format!("mellum metal prefix identity: {error}"))
            })?,
        );
        let mut weights = MetalWeights::from_map(map);
        weights.fuse_gates(&ctx, &gate_fuses(&layers, head_dim))?;
        let alloc = Zeroed(OnMetal(&ctx));
        let proj_w = heads_q * head_dim + 2 * heads_kv * head_dim;
        let read_w = heads_q * head_dim;
        let core = Core::new(
            &alloc,
            Widths {
                rows: max_chunk,
                hidden,
                streams: 1,
                proj: proj_w,
                conv: 1,
                read: read_w,
                product: 0,
                vocab,
                fixup: 4,
            },
        )?;
        let moe_dims = moe::Dims {
            hidden,
            inner: expert_ff,
            experts,
            used,
            gated_shared: false,
        };
        let moe_scratch = moe::Scratch::new(&alloc, moe_dims, max_chunk)?;
        let attn_query = ctx.allocate(max_chunk * heads_q * head_dim * 4)?;
        let attn_part = full_dims.row_part_bytes(max_chunk)?;
        let attn_part = ctx.allocate(attn_part)?;
        let inv_freq = ctx.upload(&f32_bytes(&full_inv_freq))?;
        let inv_freq_swa = Some(ctx.upload(&f32_bytes(&swa_inv_freq))?);
        let pos_buf = ctx.upload(&0i32.to_le_bytes())?;
        let kv_len_buf = ctx.upload(&1i32.to_le_bytes())?;
        let attn_status = ctx.upload(&0i32.to_le_bytes())?;

        let scratch_bytes = ctx.live_bytes().saturating_sub(weights_bytes);
        let derived_ring_rows = if kv_format == KV_INT8_G32 {
            None
        } else {
            metal_derived_ring_rows(
                &layers,
                &attn_slot_window,
                &attn_slot_dims,
                Some(full_dims),
                cache_rows,
                max_chunk,
            )
        };
        let position_encoding = PositionEncoding::rotary(
            rot_dims,
            freq_base,
            yarn_factor,
            yarn_orig_ctx,
            [0, 0, 0],
            Some(freq_base_swa),
        );
        let state_layout = StepStateLayout::builder(cache_rows)
            .position_encoding(position_encoding.clone())
            .attention_uniform(
                block_count,
                kv_format,
                KvRowShape {
                    heads_kv: heads_kv as u64,
                    head_dim: head_dim as u64,
                },
                None,
            )
            .finalize()?;
        let kv_bytes = metal_kv_admit_bytes(&state_layout, derived_ring_rows);
        super::metal_serve::check_metal_working_set_admission(
            "mellum",
            weights_bytes,
            kv_bytes,
            scratch_bytes,
            cache_rows,
            ctx.recommended_max_working_set_size()?,
        )?;
        let snapshot_shape = SnapshotShape::from_layout(&state_layout, 0)?;
        let state = open_metal_state(&alloc, &state_layout, derived_ring_rows, "mellum")?;

        let frame = MetalFrame::new(ctx.frame());
        let tail = TailScratch::new(&ctx)?;
        let moe_heat = super::metal_moe_heat::MetalMoeHeat::from_env_for_layers(
            &ctx,
            &layers,
            moe_dims.experts,
            moe_dims.used,
            max_chunk,
        )?;
        let runner = Self {
            ctx,
            frame,
            tail,
            weights: Rc::new(weights),
            tap_scratch: None,
            layers,
            delta_dims: None,
            delta_heads_form: delta::GdnHeadsForm::GgmlSilu,
            attn_dims: Some(full_dims),
            attn_slot_dims,
            attn_slot_window,
            attn_slot_swa: is_swa,
            moe: Some((moe_dims, moe_scratch)),
            moe_heat,
            dense_ff: None,
            shared_ff: None,
            ffn_scratch: None,
            ffn_join: Join::Swiglu,
            forward_steer: None,
            mixed_site: None,
            channel_delta: None,
            latent: None,
            streams: 1,
            gated: None,
            indexer_scratch: None,
            ngram: None,
            core,
            state,
            attn_query,
            attn_part,
            inv_freq,
            inv_freq_swa,
            pos_buf,
            kv_len_buf,
            attn_status,
            hidden,
            vocab,
            eps,
            embed_norm_eps: None,
            final_softcap: None,
            max_chunk,
            cache_rows,
            family: "mellum",
            kv_format,
            state_layout,
            derived_ring_rows,
            snapshot_shape,
            position_encoding,
            weights_hex,
            streaming_restore: None,
            derived: super::derived_attention::metal_runtime::MetalStepDerived::disabled(),
        };

        runner.finish_open()
    }

    pub(crate) fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub(crate) fn kv_format_tag(&self) -> &'static str {
        metal_kv_format_tag(self.kv_format)
    }

    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }

    pub(crate) fn trunk_visits(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        let Some(fs) = self.forward_steer.as_ref() else {
            return Ok(None);
        };
        let scale = fs.resolve_effort(effort)?;
        Ok(Some((scale, fs.is_default_scale(scale))))
    }

    pub(crate) fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        let Some(fs) = self.forward_steer.as_mut() else {
            return Ok(());
        };
        fs.scale = fs.resolve_effort(effort)?;
        Ok(())
    }

    pub(crate) fn parts_share_forward_steer(
        &self,
        part_scales: impl IntoIterator<Item = Option<f32>>,
        includes_active: bool,
    ) -> bool {
        self.forward_steer
            .as_ref()
            .is_none_or(|fs| fs.parts_share_scale(part_scales, includes_active))
    }

    pub(crate) fn begin_window_forward_steer(
        &mut self,
        part_scales: &[Option<f32>],
    ) -> Result<Option<f32>, EngError> {
        let Some(fs) = self.forward_steer.as_mut() else {
            return Ok(None);
        };
        let common = fs.common_batch_scale(self.family, part_scales.iter().copied())?;
        let prev = fs.scale;
        fs.scale = common;
        Ok(Some(prev))
    }

    pub(crate) fn restore_forward_steer_scale(&mut self, prev: Option<f32>) {
        if let (Some(fs), Some(prev)) = (self.forward_steer.as_mut(), prev) {
            fs.scale = prev;
        }
    }

    #[cfg(test)]
    pub(crate) fn active_forward_steer_scale(&self) -> Option<f32> {
        self.forward_steer.as_ref().map(|fs| fs.scale)
    }

    pub(crate) fn default_forward_steer_scale(&self) -> Option<f32> {
        self.forward_steer.as_ref().map(|fs| fs.default_scale)
    }

    pub(crate) fn swap_forward_steer_scale(&mut self, part_scale: &mut Option<f32>) {
        if let Some(fs) = self.forward_steer.as_mut() {
            let slot = part_scale.get_or_insert(fs.default_scale);
            std::mem::swap(&mut fs.scale, slot);
        }
    }

    pub(crate) fn embed_norm_eps(&self) -> Option<f32> {
        self.embed_norm_eps
    }

    /// Returns the tightest active sliding-window attention ring spec across all attention slots.
    pub(crate) fn swa_ring_spec(&self) -> Option<crate::family::speculate::rollback::SwaRingSpec> {
        use crate::family::speculate::rollback::SwaRingSpec;
        let mut tightest: Option<SwaRingSpec> = None;
        for (slot, maybe_window) in self.attn_slot_window.iter().enumerate() {
            let Some(window) = *maybe_window else {
                continue;
            };
            let physical_rows = self
                .state
                .visit_spec(slot)
                .map_or(self.cache_rows, |spec| spec.physical_rows);
            let spec = SwaRingSpec {
                window,
                slack: physical_rows.saturating_sub(window),
            };
            tightest = Some(match tightest {
                Some(prev) if prev.slack <= spec.slack => prev,
                _ => spec,
            });
        }
        tightest
    }

    /// Builds a draft-head adapter sharing this runner's context and mapped weights.
    pub(crate) fn metal_head_output(
        &self,
        max_m: usize,
    ) -> Result<super::metal_dflash2::MetalHeadOutput, EngError> {
        super::metal_dflash2::MetalHeadOutput::new(
            self.ctx.clone(),
            Rc::clone(&self.weights),
            self.family,
            self.vocab,
            self.hidden,
            max_m,
            self.embed_norm_eps,
        )
    }

    /// Applies a step-boundary MoE cassette selection through [`MetalWeights`] copy-on-swap.
    /// Drains queued Metal commands before weight changes and refuses dense or shared-head runs.
    pub(crate) fn apply_cassette_op(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        let Some((moe_dims, _)) = self.moe.as_ref() else {
            return super::cassette::unsupported_outcome();
        };
        let expert_count = moe_dims.experts;
        let Some(weights) = Rc::get_mut(&mut self.weights) else {
            return super::metal_moe_heat::error_outcome(
                op,
                EngError::BadRequest(
                    "cassette switching is unavailable while a speculative draft head shares Metal weights"
                        .to_owned(),
                ),
            );
        };
        if let Err(err) = self.frame.drain() {
            return super::metal_moe_heat::error_outcome(op, err);
        }
        super::metal_moe_heat::apply_metal_weights_cassette(&self.ctx, weights, expert_count, op)
    }

    pub(crate) fn moe_heat_counts(
        &self,
    ) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.moe_heat
            .as_ref()
            .and_then(super::metal_moe_heat::MetalMoeHeat::counts_snapshot)
    }

    #[cfg(test)]
    pub(crate) fn enable_moe_heat_for_test(
        &mut self,
        cfg: crate::family::mem::moe_heat::MoeHeatConfig,
    ) -> Result<(), EngError> {
        let Some((dims, _)) = self.moe.as_ref() else {
            return Err(EngError::BadRequest(
                "test runner has no routed MoE layer".to_owned(),
            ));
        };
        self.moe_heat = super::metal_moe_heat::MetalMoeHeat::from_layers_with_config(
            &self.ctx,
            &self.layers,
            dims.experts,
            dims.used,
            self.max_chunk,
            cfg,
        )?;
        Ok(())
    }

    pub(crate) fn cache_rows(&self) -> usize {
        self.cache_rows
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.ctx.live_bytes()
    }

    pub(crate) fn live_buffers(&self) -> usize {
        self.ctx.live_buffers()
    }

    pub(crate) fn recommended_max_working_set_size(&self) -> Result<usize, EngError> {
        self.ctx.recommended_max_working_set_size()
    }

    pub(crate) fn snapshot_shape(&self) -> &SnapshotShape {
        &self.snapshot_shape
    }

    pub(crate) fn state_layout(&self) -> &StepStateLayout {
        &self.state_layout
    }

    pub(crate) fn supports_full_kv_snapshot(&self) -> bool {
        !self.is_derived_enabled() && self.state.supports_metal_snapshot()
    }

    pub(crate) fn export_snapshot(&self, fed: usize) -> Result<StateSnapshot, EngError> {
        if self.is_derived_enabled() {
            return Err(EngError::BadRequest(format!(
                "{}: full-KV snapshot export is not supported with FIFI_KVQ_DERIVED_STATE=1",
                self.family
            )));
        }
        let base = self.state.export_metal_snapshot(&self.frame, fed)?;
        let Some(ng) = &self.ngram else {
            return Ok(base);
        };
        let raw = ng.ring.read(0, ng.ring.bytes())?;
        let tail = super::input_rows::pack_kept_ngram_tail(&ng.history, &raw, ng.spec.ngram)?;
        super::snapshot::splice_extra_fixed_tail(base, &tail)
    }

    pub(crate) fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        if self.is_derived_enabled() {
            return Err(EngError::BadRequest(format!(
                "{}: full-KV snapshot import is not supported with FIFI_KVQ_DERIVED_STATE=1",
                self.family
            )));
        }
        let split = match &self.ngram {
            Some(ng) => {
                let ring_len = ng.ring.bytes() / 4;
                let tail_len = super::snapshot::host_ple_tail_bytes(ring_len)?;
                let (base, tail) = super::snapshot::split_extra_fixed_tail(snap, tail_len)?;
                let (history, ring_bytes) =
                    super::input_rows::unpack_kept_ngram_tail(tail, ring_len, ng.spec.ngram)?;
                Some((base, history, ring_bytes))
            }
            None => None,
        };
        let base_snap = split.as_ref().map_or(snap, |(base, _, _)| base);
        self.state
            .import_metal_snapshot_at(&self.frame, base_snap, base_snap.fed())?;
        self.streaming_restore = None;
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        self.derived.reset();
        if let (Some(ng), Some((_, history, ring_bytes))) = (&mut self.ngram, split) {
            if let Err(err) = ng.ring.write(0, &ring_bytes) {
                let _ = self.reset_running();
                return Err(err);
            }
            ng.history = history;
        }
        Ok(())
    }

    /// Reports whether this Metal runner supports host-backed pure-attention `SessionParkStore`.
    pub(crate) fn supports_session_park(&self) -> bool {
        self.ngram.is_none()
            && !self.is_derived_enabled()
            && self.state.supports_metal_snapshot()
            && !self.state.has_indexer()
            && self.state.running().next().is_none()
    }

    /// Opens a host-backed [`SessionParkStore`] matching this runner's attention topology and KV
    /// encoding, returning `(store, block_tokens)` so callers share exact chunking.
    ///
    /// Binds `text_identity` and `adapter` digests into the store namespace and park identity.
    pub(crate) fn open_session_park_store(
        &self,
        config: SessionParkConfig,
        text_identity: Option<&crate::tokenizer::TokenizerIdentity>,
        adapter: Option<&str>,
    ) -> Result<(SessionParkStore, usize), EngError> {
        if self.ngram.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: session park is not supported with n-gram PLE state",
                self.family
            )));
        }
        if self.is_derived_enabled() {
            return Err(EngError::BadRequest(format!(
                "{}: session park is not supported with FIFI_KVQ_DERIVED_STATE=1",
                self.family
            )));
        }
        let block_tokens = config.block_tokens;
        let (visit_meta, heads_kv, head_dim, q8_kv, full_block_bytes) =
            self.state.metal_park_layout(block_tokens)?;
        let mut model_h = FastSha256::new();
        model_h.update(b"fifi.metal_park.model.v1\0");
        model_h.update(self.family.as_bytes());
        model_h.update(b"\0");
        model_h.update(self.weights_hex.as_bytes());
        let model_digest = model_h.finalize();

        let mut layout_h = FastSha256::new();
        layout_h.update(b"fifi.metal_park.layout.v1\0");
        layout_h.update(self.family.as_bytes());
        layout_h.update(b"\0");
        layout_h.update(self.kv_format_tag().as_bytes());
        layout_h.update(&(block_tokens as u64).to_le_bytes());
        layout_h.update(&(visit_meta.len() as u64).to_le_bytes());
        for meta in &visit_meta {
            match meta.kind {
                AttentionVisitKind::Global => layout_h.update(&[0]),
                AttentionVisitKind::MlaLatent => layout_h.update(&[1]),
                AttentionVisitKind::LocalWindow { window_rows } => {
                    layout_h.update(&[2]);
                    layout_h.update(&(window_rows as u64).to_le_bytes());
                }
            }
            layout_h.update(&(meta.row_bytes as u64).to_le_bytes());
        }
        let layout_digest = layout_h.finalize();

        let (tokenizer_digest, tmpl_digest, template_digest) = match text_identity {
            Some(tid) => {
                let (tok, tmpl) = super::chunk_identity::step_text_digests([0u8; 32], tid);
                let park_tmpl = super::chunk_identity::park_template_digest(tok, tmpl);
                (tok, tmpl, park_tmpl)
            }
            None => ([0u8; 32], [0u8; 32], [0u8; 32]),
        };
        let adapter_digest = if adapter.is_some() || text_identity.is_some() {
            let mut h = FastSha256::new();
            h.update(b"fifi.metal_park.adapter.v1\0");
            h.update(match adapter {
                Some(name) => name.as_bytes(),
                None => b"",
            });
            h.update(b"\0");
            h.update(&tmpl_digest);
            h.finalize()
        } else {
            [0u8; 32]
        };
        let ns_spec = CausalNamespaceSpec {
            model_digest,
            tokenizer_digest,
            adapter_digest,
            rope_and_layout_digest: layout_digest,
            tenant_scope: [0u8; 32],
        };
        let identity = ParkIdentity {
            model: model_digest,
            template: template_digest,
            cache_config: layout_digest,
            format: PARK_FORMAT_VERSION,
            profile: if q8_kv {
                ParkProfile::Q8
            } else {
                ParkProfile::F16
            },
            images: Vec::new(),
        };
        let store = SessionParkStore::new_host_mixed(
            config,
            CausalChunkNamespace::from_spec(&ns_spec),
            identity,
            visit_meta,
            0,
            ParkRecurrentKind::None,
            heads_kv,
            head_dim,
            crate::family::session_park::ParkKvFormat::from_q8_kv(q8_kv),
            false,
            full_block_bytes,
        )?;
        Ok((store, block_tokens))
    }

    /// Exports content-addressed full blocks, global tail rows, and sliding-window rings into
    /// `park` for pure-attention Metal states.
    pub(crate) fn save_session_park_anchor(
        &self,
        park: &mut SessionParkStore,
        block_tokens: usize,
        fed: usize,
        key: &[u32],
        kind: AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        if !self.supports_session_park() {
            return Err(EngError::BadRequest(format!(
                "{}: session park save requires a pure-attention F16 or KV_INT8_G32 Metal state",
                self.family
            )));
        }
        if block_tokens == 0 || fed + 1 != key.len() {
            return Ok(false);
        }
        self.frame.drain()?;
        let global_slots: Vec<usize> = park
            .visit_meta()
            .iter()
            .enumerate()
            .filter_map(|(slot, m)| matches!(m.kind, AttentionVisitKind::Global).then_some(slot))
            .collect();
        let local_slots: Vec<(usize, usize)> = park
            .visit_meta()
            .iter()
            .enumerate()
            .filter_map(|(slot, m)| match m.kind {
                AttentionVisitKind::LocalWindow { window_rows } => Some((slot, window_rows)),
                _ => None,
            })
            .collect();
        let full_blocks = fed / block_tokens;
        let tail_rows = fed % block_tokens;
        park.save_mixed_anchor_with_blocks(
            key,
            kind,
            cancel,
            |block_idx, visit_slot| {
                let start = block_idx * block_tokens;
                Ok(Some(self.state.export_metal_visit_rows(
                    visit_slot,
                    start,
                    block_tokens,
                )?))
            },
            || {
                let mut tail_kv = Vec::with_capacity(global_slots.len());
                if tail_rows > 0 {
                    let tail_start = full_blocks * block_tokens;
                    for &slot in &global_slots {
                        tail_kv.push(
                            self.state
                                .export_metal_visit_rows(slot, tail_start, tail_rows)?,
                        );
                    }
                }
                let mut local_kv = Vec::with_capacity(local_slots.len());
                for &(slot, window_rows) in &local_slots {
                    let start = fed.saturating_sub(window_rows);
                    let len = fed - start;
                    local_kv.push(self.state.export_metal_visit_rows(slot, start, len)?);
                }
                Ok(Some((
                    tail_kv,
                    local_kv,
                    GdnSnapshot {
                        buffers: Vec::new(),
                    },
                )))
            },
        )
    }

    /// Restores the longest matching anchor from `park` into this Metal state and commits hit
    /// telemetry. Resets runner state before returning any import error.
    pub(crate) fn restore_session_park_anchor(
        &mut self,
        park: &mut SessionParkStore,
        block_tokens: usize,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        if !self.supports_session_park() {
            return Err(EngError::BadRequest(format!(
                "{}: session park restore requires a pure-attention F16 or KV_INT8_G32 Metal state",
                self.family
            )));
        }
        if block_tokens == 0 {
            return Err(EngError::BadRequest(
                "metal session park: block_tokens must be positive".to_owned(),
            ));
        }
        let eff_limit = limit.min(self.cache_rows().saturating_add(1));
        let Some((anchor_idx, anchor, loaded)) = park.find_and_load_longest(prompt, eff_limit)?
        else {
            return Ok(0);
        };
        let fed = anchor.key.len() - 1;
        let global_slots: Vec<usize> = park
            .visit_meta()
            .iter()
            .enumerate()
            .filter_map(|(slot, m)| matches!(m.kind, AttentionVisitKind::Global).then_some(slot))
            .collect();
        let local_slots: Vec<(usize, usize)> = park
            .visit_meta()
            .iter()
            .enumerate()
            .filter_map(|(slot, m)| match m.kind {
                AttentionVisitKind::LocalWindow { window_rows } => Some((slot, window_rows)),
                _ => None,
            })
            .collect();
        let full_blocks = anchor.full_blocks;
        let tail_rows = anchor.tail_rows;
        let gs = global_slots.len();
        let expected_loaded = full_blocks.checked_mul(gs);
        if fed > self.cache_rows()
            || expected_loaded != Some(loaded.len())
            || (tail_rows > 0 && anchor.tail_kv.len() != gs)
            || anchor.local_window_kv.len() != local_slots.len()
        {
            return Err(EngError::Checkpoint(format!(
                "{}: session park anchor geometry mismatch (fed={fed}, cap={}, loaded={}/{:?}, tail={}/{gs}, local={}/{})",
                self.family,
                self.cache_rows(),
                loaded.len(),
                expected_loaded,
                anchor.tail_kv.len(),
                anchor.local_window_kv.len(),
                local_slots.len()
            )));
        }
        let mut timings: Vec<(BlockTier, u64, u64)> = Vec::with_capacity(loaded.len());
        let res = (|| -> Result<(), EngError> {
            self.frame.drain()?;
            self.state.lifecycle(super::state::StateTransition::Restore);
            for b in 0..full_blocks {
                for (g_ord, &visit_slot) in global_slots.iter().enumerate() {
                    let (tier, ref bytes, io_ns) = loaded[b * gs + g_ord];
                    if bytes.is_empty() {
                        continue;
                    }
                    let t0 = std::time::Instant::now();
                    self.state.import_metal_visit_rows(
                        visit_slot,
                        b * block_tokens,
                        block_tokens,
                        bytes.as_slice(),
                    )?;
                    let h2d_ns = t0.elapsed().as_nanos() as u64;
                    timings.push((tier, bytes.len() as u64, io_ns.saturating_add(h2d_ns)));
                }
            }
            if tail_rows > 0 {
                let tail_start = full_blocks * block_tokens;
                for (&visit_slot, bytes) in global_slots.iter().zip(anchor.tail_kv.iter()) {
                    self.state
                        .import_metal_visit_rows(visit_slot, tail_start, tail_rows, bytes)?;
                }
            }
            for (&(visit_slot, window_rows), bytes) in
                local_slots.iter().zip(anchor.local_window_kv.iter())
            {
                let start = fed.saturating_sub(window_rows);
                let len = fed - start;
                self.state
                    .import_metal_visit_rows(visit_slot, start, len, bytes)?;
            }
            self.streaming_restore = None;
            self.attn_status.write(0, &0u32.to_le_bytes())?;
            if let Some((_, scratch)) = &self.moe {
                scratch.status.write(0, &0u32.to_le_bytes())?;
            }
            self.derived.reset();
            Ok(())
        })();
        if let Err(err) = res {
            let _ = self.reset();
            return Err(err);
        }
        park.commit_loaded_restore(anchor_idx, &anchor, timings);
        Ok(anchor.key.len())
    }

    pub(crate) fn warm_kept_from_snapshot(&self, snap: &StateSnapshot) -> Result<Kept, EngError> {
        let Some(ng) = &self.ngram else {
            return Ok(snap.recurrent_kept());
        };
        let ring_len = ng.ring.bytes() / 4;
        let tail_len = super::snapshot::host_ple_tail_bytes(ring_len)?;
        super::input_rows::warm_kept_with_ple_tail(snap, tail_len, ring_len, ng.spec.ngram)
    }

    pub(crate) fn position_encoding(&self) -> &PositionEncoding {
        &self.position_encoding
    }

    pub(crate) fn weights_hex(&self) -> &str {
        &self.weights_hex
    }

    pub(crate) fn is_derived_enabled(&self) -> bool {
        self.derived_ring_rows.is_some()
            || self.state.is_derived_ring()
            || self.derived.is_enabled()
    }

    #[cfg(test)]
    pub(super) fn set_derived_ring_rows_for_test(&mut self, rows: Option<usize>) {
        self.derived_ring_rows = rows;
    }

    pub(crate) fn has_ngram(&self) -> bool {
        self.ngram.is_some()
    }

    pub(super) fn ngram_layer(&self) -> Option<usize> {
        self.ngram.as_ref().map(|ng| ng.spec.layer)
    }

    fn ngram_ring_bytes(&self) -> usize {
        self.ngram.as_ref().map_or(0, |ng| ng.ring.bytes())
    }

    pub(crate) fn layout_for_cells(&self, cells: usize) -> Result<StepStateLayout, EngError> {
        let mut builder = StepStateLayout::builder(cells);
        if let Some(pe) = self.state_layout.position_encoding() {
            builder = builder.position_encoding(pe.clone());
        }
        let rec = self.state_layout.recurrent();
        if rec.slots > 0 {
            builder = builder.recurrent_with_kind(
                rec.kind,
                rec.slots,
                rec.ring_floats,
                rec.record_floats,
            );
        }
        for (slot, visit) in self.state_layout.attention().iter().enumerate() {
            if visit.transform != KvTransformMeta::NONE
                || !State::<MetalBuffer>::metal_visit_formats_supported(
                    visit.k_format,
                    visit.v_format,
                )
            {
                return Err(EngError::BadRequest(format!(
                    "{}: pooled Metal state visit {slot} uses unsupported format or transform",
                    self.family
                )));
            }
            let mut spec = match visit.v_format {
                Some(vf) => {
                    AttentionSpec::asymmetric(visit.k_format, vf, visit.row_shape, visit.sliding)
                }
                None => AttentionSpec::single_plane(visit.k_format, visit.row_shape, visit.sliding),
            };
            if let Some(indexer) = visit.indexer {
                spec = spec.with_indexer(indexer);
            }
            builder = builder.push_attention(spec);
        }
        builder.finalize()
    }

    pub(crate) fn part_bytes_at(&self, cells: usize) -> u64 {
        let Ok(layout) = self.layout_for_cells(cells) else {
            return 0;
        };
        let kv = metal_kv_admit_bytes(&layout, self.derived_ring_rows) as u64;
        kv.saturating_add(layout.recurrent_exact_bytes() as u64)
            .saturating_add(layout.qsa_raw_rings_bytes() as u64)
            .saturating_add(self.ngram_ring_bytes() as u64)
    }

    pub(crate) fn allocate_part_for_cells(
        &self,
        cells: usize,
    ) -> Result<(State<MetalBuffer>, Option<MetalNgramState>), EngError> {
        if self.is_derived_enabled() {
            return Err(EngError::BadRequest(format!(
                "{}: pooled Metal sessions do not yet support FIFI_KVQ_DERIVED_STATE=1",
                self.family
            )));
        }
        let layout = self.layout_for_cells(cells)?;
        let ring_bytes = self.ngram_ring_bytes();
        let add_bytes = layout
            .kv_slab_bytes()
            .saturating_add(layout.recurrent_exact_bytes())
            .saturating_add(layout.qsa_raw_rings_bytes())
            .saturating_add(ring_bytes);
        super::metal_serve::check_metal_working_set_admission(
            self.family,
            self.ctx.live_bytes(),
            add_bytes,
            0,
            cells,
            self.ctx.recommended_max_working_set_size()?,
        )?;
        let alloc = Zeroed(OnMetal(&self.ctx));
        let state = open_metal_state(&alloc, &layout, None, self.family)?;
        let ngram = if ring_bytes > 0 {
            let ring = self.ctx.upload(&vec![0u8; ring_bytes])?;
            Some(MetalNgramState {
                ring,
                history: Vec::new(),
            })
        } else {
            None
        };
        Ok((state, ngram))
    }

    pub(crate) fn grow_state_for_cells(
        &mut self,
        state: &State<MetalBuffer>,
        cells: usize,
        fed: usize,
    ) -> Result<State<MetalBuffer>, EngError> {
        if self.is_derived_enabled() {
            return Err(EngError::BadRequest(format!(
                "{}: pooled Metal sessions do not yet support FIFI_KVQ_DERIVED_STATE=1",
                self.family
            )));
        }
        if cells <= state.rows() {
            return Err(EngError::BadRequest(format!(
                "{}: grow target {cells} must exceed current rows {}",
                self.family,
                state.rows()
            )));
        }
        let layout = self.layout_for_cells(cells)?;
        let new_bytes = layout
            .kv_slab_bytes()
            .saturating_add(layout.recurrent_exact_bytes())
            .saturating_add(layout.qsa_raw_rings_bytes());
        super::metal_serve::check_metal_working_set_admission(
            self.family,
            self.ctx.live_bytes(),
            new_bytes,
            0,
            cells,
            self.ctx.recommended_max_working_set_size()?,
        )?;
        state.grow_metal(&self.ctx, &mut self.frame, &layout, fed)
    }

    pub(crate) fn sync_for_reclaim(&self) -> Result<(), EngError> {
        self.frame.drain().map(|_| ())
    }

    pub(crate) fn swap_state(
        &mut self,
        other_state: &mut State<MetalBuffer>,
        other_restore: &mut Option<RowStreamingReassembler>,
        other_ngram: &mut Option<MetalNgramState>,
    ) -> Result<(), EngError> {
        match (self.ngram.as_ref(), other_ngram.as_ref()) {
            (Some(ng), Some(other)) if ng.ring.bytes() != other.ring.bytes() => {
                return Err(EngError::BadRequest(format!(
                    "{}: pooled n-gram ring bytes {} do not match runner {}",
                    self.family,
                    other.ring.bytes(),
                    ng.ring.bytes()
                )));
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(EngError::BadRequest(format!(
                    "{}: pooled n-gram state presence does not match runner",
                    self.family
                )));
            }
            (Some(_), Some(_)) | (None, None) => {}
        }
        self.frame.drain()?;
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        std::mem::swap(&mut self.state, other_state);
        std::mem::swap(&mut self.streaming_restore, other_restore);
        if let (Some(ng), Some(other)) = (self.ngram.as_mut(), other_ngram.as_mut()) {
            std::mem::swap(&mut ng.ring, &mut other.ring);
            std::mem::swap(&mut ng.history, &mut other.history);
        }
        self.cache_rows = self.state.rows();
        Ok(())
    }

    pub(super) fn supports_batched_window(&self) -> bool {
        let has_mixed = self
            .layers
            .iter()
            .any(|layer| matches!(layer.site, Site::Mixed { .. }));
        let has_gated = self
            .layers
            .iter()
            .any(|layer| matches!(layer.site, Site::Gated { .. }));
        let has_latent = self.layers.iter().any(|layer| {
            matches!(
                layer.mixer,
                Mixer::Attend {
                    scoring: attend::Scoring::Latent(_),
                    ..
                }
            )
        });
        let has_sparse = self.layers.iter().any(|layer| {
            matches!(
                layer.mixer,
                Mixer::Attend {
                    scoring: attend::Scoring::Sparse { .. },
                    ..
                }
            )
        });
        let has_channel_delta = self.layers.iter().any(|layer| {
            matches!(
                layer.mixer,
                Mixer::Delta { ref names, .. }
                    if matches!(names.rule, delta::RuleNames::Channels { .. })
            )
        });
        super::metal_window::supports_batched_window(
            self.max_chunk,
            self.is_derived_enabled(),
            self.ngram
                .as_ref()
                .is_none_or(|ng| ng.spec.layer <= self.layers.len())
                && (!has_gated || self.gated.is_some())
                && (!has_sparse || self.indexer_scratch.is_some())
                && (!has_mixed || self.mixed_site.is_some())
                && (!has_latent || self.latent.is_some())
                && (!has_channel_delta || self.channel_delta.is_some()),
            &self.layers,
        )
    }

    pub(super) fn direct_window_rows(&self) -> usize {
        super::metal_window::direct_window_rows(self.max_chunk)
    }

    /// Runs one batched decode window across `states`.
    ///
    /// Reset every participating part on any error after the walk starts.
    pub(super) fn step_window_logits(
        &mut self,
        states: &[&State<MetalBuffer>],
        positions: &[usize],
        tokens: &[u32],
        ngrams: Option<&mut [&mut MetalNgramState]>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.step_window_logits_inner(states, positions, tokens, ngrams, None)
    }

    #[cfg(test)]
    pub(super) fn step_window_logits_with_tile_cap(
        &mut self,
        states: &[&State<MetalBuffer>],
        positions: &[usize],
        tokens: &[u32],
        ngrams: Option<&mut [&mut MetalNgramState]>,
        tile_cap: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.step_window_logits_inner(states, positions, tokens, ngrams, Some(tile_cap))
    }

    fn step_window_logits_inner(
        &mut self,
        states: &[&State<MetalBuffer>],
        positions: &[usize],
        tokens: &[u32],
        ngrams: Option<&mut [&mut MetalNgramState]>,
        max_tile_rows: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let n = states.len();
        super::metal_window::validate_window(
            self.family,
            self.supports_batched_window(),
            self.direct_window_rows(),
            self.vocab,
            states,
            positions,
            tokens,
        )?;
        match (self.ngram.as_ref(), ngrams.as_deref()) {
            (Some(ng_rt), Some(parts)) => {
                if parts.len() != n {
                    return Err(EngError::BadRequest(format!(
                        "{}: Metal batched window expected {n} n-gram states, got {}",
                        self.family,
                        parts.len()
                    )));
                }
                let expected = ng_rt.ring.bytes();
                for (slot, part_ng) in parts.iter().enumerate() {
                    if part_ng.ring.bytes() != expected {
                        return Err(EngError::BadRequest(format!(
                            "{}: window slot {slot} n-gram ring bytes {} != {expected}",
                            self.family,
                            part_ng.ring.bytes()
                        )));
                    }
                }
            }
            (Some(_), None) => {
                return Err(EngError::BadRequest(format!(
                    "{}: Metal batched window requires per-session n-gram PLE state",
                    self.family
                )));
            }
            (None, Some(_)) => {
                return Err(EngError::BadRequest(format!(
                    "{}: Metal batched window received unexpected n-gram PLE state",
                    self.family
                )));
            }
            (None, None) => {}
        }
        if max_tile_rows == Some(0) {
            return Err(EngError::BadRequest(format!(
                "{}: Metal window tile cap must be >= 1",
                self.family
            )));
        }
        let mut tile_cap = self.tail.ensure_row_score_batch(&self.ctx, self.vocab, n)?;
        if self.final_softcap.is_some() {
            let cap_rows =
                (crate::kernels::metal::resident::softcap::SOFTCAP_MAX_N / self.vocab).max(1);
            tile_cap = tile_cap.min(cap_rows);
        }
        if let Some(cap) = max_tile_rows {
            tile_cap = tile_cap.min(cap);
        }
        self.embed_chunk_inputs(tokens)?;
        let next_histories = if let (Some(ng_rt), Some(part_ngrams)) =
            (&self.ngram, ngrams.as_deref())
        {
            let expected = ng_rt
                .spec
                .rows_per_token
                .checked_mul(ng_rt.spec.row_bytes)
                .ok_or_else(|| EngError::BadRequest("n-gram batch bytes overflow".to_owned()))?;
            let total = n
                .checked_mul(expected)
                .ok_or_else(|| EngError::BadRequest("n-gram window bytes overflow".to_owned()))?;
            let mut combined = Vec::with_capacity(total);
            let mut histories = Vec::with_capacity(n);
            for (slot, (part_ng, &tok)) in part_ngrams.iter().zip(tokens).enumerate() {
                let batch = gather_ngram(&*ng_rt.spec.source, &part_ng.history, &[tok])?;
                if batch.bytes.len() != expected {
                    return Err(EngError::Checkpoint(format!(
                        "{}: window slot {slot} gathered {} n-gram bytes, expected {expected}",
                        self.family,
                        batch.bytes.len()
                    )));
                }
                combined.extend_from_slice(&batch.bytes);
                histories.push(batch.history);
            }
            ng_rt.raw.write(0, &combined)?;
            Some(histories)
        } else {
            None
        };
        if let Some(heat) = &self.moe_heat {
            heat.begin_step();
        }
        let walk_res = {
            let ring_bufs: Option<Vec<&MetalBuffer>> = ngrams
                .as_deref()
                .map(|parts| parts.iter().map(|part_ng| &part_ng.ring).collect());
            super::metal_window::run_window_walk(self, states, positions, n, ring_bufs.as_deref())
        };
        if let Err(err) = walk_res {
            let _ = self.frame.drain();
            return Err(err);
        }
        let cur = self.core.cur.get();
        let mut out = Vec::with_capacity(n);
        for offset in (0..n).step_by(tile_cap) {
            let tile_n = (n - offset).min(tile_cap);
            if let Err(err) = self.encode_window_head_tile(cur, offset, tile_n) {
                let _ = self.frame.drain();
                return Err(err);
            }
            self.drain_and_check()?;
            if let Some(heat) = &self.moe_heat {
                heat.harvest_step(false)?;
            }
            let logits_buf = self
                .tail
                .batch_logits()
                .expect("allocated batch logits scratch");
            let flat = read_f32(logits_buf, tile_n * self.vocab)?;
            super::metal_window::push_checked_logit_rows(self.family, &flat, self.vocab, &mut out)?;
        }
        if let (Some(part_ngrams), Some(histories)) = (ngrams, next_histories) {
            for (part_ng, history) in part_ngrams.iter_mut().zip(histories) {
                part_ng.history = history;
            }
        }
        Ok(out)
    }

    fn encode_window_head_tile(
        &self,
        cur: usize,
        offset: usize,
        tile_n: usize,
    ) -> Result<(), EngError> {
        let logits_buf = self
            .tail
            .batch_logits()
            .expect("allocated batch logits scratch");
        if let Some(g) = &self.gated {
            let io = self.io(false);
            let gated = self.gated_site()?;
            let weights = GatedWeights {
                dtype: g.head_dtype,
                norm: io.raw(&g.head_tensors[0])?,
                down: io.raw(&g.head_tensors[1])?,
                up: io.raw(&g.head_tensors[2])?,
                inject: None,
            };
            gated.read_at(&io, weights, &self.core.resid[cur], offset, tile_n)?;
            io.project(
                io.native("output.weight")?,
                self.core.normed_rows(),
                logits_buf,
                tile_n,
            )?;
            if let Some(cap) = self.final_softcap {
                let logits = logits_buf.range(0, tile_n * self.vocab * 4)?;
                Metal::softcap_in_place(&io, logits, tile_n * self.vocab, cap)?;
            }
            return Ok(());
        }
        let x = if let Some(ms) = &self.mixed_site {
            let row_stride = site::MIXED * self.hidden * 4;
            let copy_bytes = tile_n * self.hidden * 4;
            self.frame.borrow_mut().hc_mean_rows(HcMeanRowsCall {
                rows: tile_n,
                streams: site::MIXED,
                dim: self.hidden,
                resid: self.core.resid[cur].range(offset * row_stride, tile_n * row_stride)?,
                out: ms.branch.range(0, copy_bytes)?,
            })?;
            ms.branch.range(0, copy_bytes)?
        } else {
            self.core.resid[cur].range(offset * self.hidden * 4, tile_n * self.hidden * 4)?
        };
        let normed_f32 = self.core.normed.range(0, tile_n * self.hidden * 4)?;
        let normed_q8 = self.core.normed_q8.range(0, q8(self.hidden, tile_n))?;
        let io = self.io(false);
        let norm_weight = io.raw("output_norm.weight")?;
        let head_weight = io.native("output.weight")?;
        io.norm(
            tile_n,
            crate::family::step::rows::Norm {
                d: self.hidden,
                eps: self.eps,
                x,
                delta: None,
                weight: <Metal as crate::family::step::rows::Device>::range_slice(
                    norm_weight,
                    0,
                    self.hidden * 4,
                )?,
            },
            normed_f32,
            normed_q8,
        )?;
        io.project(head_weight, self.core.normed_rows(), logits_buf, tile_n)?;
        if let Some(cap) = self.final_softcap {
            let logits = logits_buf.range(0, tile_n * self.vocab * 4)?;
            Metal::softcap_in_place(&io, logits, tile_n * self.vocab, cap)?;
        }
        Ok(())
    }

    /// Reads `row_count` logical KV rows starting at `first_pos` from `buf` in logical order,
    /// handling both linear full-attention planes and modulo-`physical_rows` sliding-window rings.
    fn read_plane_rows(
        buf: &MetalBuffer,
        physical_rows: usize,
        is_ring: bool,
        first_pos: usize,
        row_count: usize,
        row_bytes: usize,
    ) -> Result<Vec<u8>, EngError> {
        if row_count == 0 {
            return Ok(Vec::new());
        }
        let total = row_count.checked_mul(row_bytes).ok_or_else(|| {
            EngError::MemoryPlan("metal streaming export plane bytes overflow".into())
        })?;
        if !is_ring {
            let off = first_pos.checked_mul(row_bytes).ok_or_else(|| {
                EngError::MemoryPlan("metal streaming export byte offset overflow".into())
            })?;
            return buf.read(off, total);
        }
        if row_count > physical_rows || physical_rows == 0 {
            return Err(EngError::BadRequest(format!(
                "metal streaming export: row_count {row_count} exceeds ring capacity {physical_rows}"
            )));
        }
        let start_cell = first_pos % physical_rows;
        let first_run = row_count.min(physical_rows - start_cell);
        let first_bytes = first_run * row_bytes;
        let mut out = buf.read(start_cell * row_bytes, first_bytes)?;
        let rem = row_count - first_run;
        if rem > 0 {
            let tail = buf.read(0, rem * row_bytes)?;
            out.extend_from_slice(&tail);
        }
        Ok(out)
    }

    /// Writes `row_count` logical KV rows starting at `first_pos` into `buf`, handling both linear
    /// full-attention planes and modulo-`physical_rows` sliding-window rings.
    fn write_plane_rows(
        buf: &MetalBuffer,
        physical_rows: usize,
        is_ring: bool,
        first_pos: usize,
        row_count: usize,
        row_bytes: usize,
        raw: &[u8],
    ) -> Result<(), EngError> {
        let expected = row_count.checked_mul(row_bytes).ok_or_else(|| {
            EngError::MemoryPlan("metal streaming restore plane bytes overflow".into())
        })?;
        if raw.len() != expected {
            return Err(EngError::BadRequest(format!(
                "metal streaming restore: raw length {} != expected {expected}",
                raw.len()
            )));
        }
        if row_count == 0 {
            return Ok(());
        }
        if !is_ring {
            let off = first_pos.checked_mul(row_bytes).ok_or_else(|| {
                EngError::MemoryPlan("metal streaming restore byte offset overflow".into())
            })?;
            return buf.write(off, raw);
        }
        if row_count > physical_rows || physical_rows == 0 {
            return Err(EngError::BadRequest(format!(
                "metal streaming restore: row_count {row_count} exceeds ring capacity {physical_rows}"
            )));
        }
        let start_cell = first_pos % physical_rows;
        let first_run = row_count.min(physical_rows - start_cell);
        let split_bytes = first_run * row_bytes;
        buf.write(start_cell * row_bytes, &raw[..split_bytes])?;
        if split_bytes < raw.len() {
            buf.write(0, &raw[split_bytes..])?;
        }
        Ok(())
    }

    /// Exports only the unpersisted prefix tail and fixed recurrent state of `self.state` via
    /// shared [`export_sparse_snapshot_slot`]. Produces a sparse
    /// [`crate::family::kv_disk::SparseCanonicalSlot`] carrying only the dirty full-attention tail
    /// `skip_prefix_rows..positions`, active SWA windows, and recurrent buffers.
    pub(crate) fn export_sparse_slot(
        &mut self,
        positions: usize,
        skip_prefix_rows: usize,
    ) -> Result<Option<SparseSlotParts>, EngError> {
        if self.state.is_derived_ring() {
            return Err(EngError::BadRequest(format!(
                "{}: sparse Metal export is unsupported with derived_ring KV backing",
                self.family
            )));
        }
        if self.snapshot_shape.extra_fixed.is_some()
            || self
                .snapshot_shape
                .visits
                .iter()
                .any(|v| v.indexer.is_some())
        {
            return Err(EngError::BadRequest(format!(
                "{}: sparse Metal export does not support extra fixed buffers or QSA indexers",
                self.family
            )));
        }
        if positions > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: sparse export positions {positions} > cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        self.frame.drain()?;
        let ring_len = self.snapshot_shape.ring.unwrap_or(0);
        let record_len = self.snapshot_shape.record.unwrap_or(0);
        let mut fixed_bytes = Vec::with_capacity(ring_len + record_len);
        if ring_len > 0 {
            let buf = self.state.ring_buffer().ok_or_else(|| {
                EngError::BadRequest(format!("{}: missing recurrent ring buffer", self.family))
            })?;
            if buf.bytes() != ring_len {
                return Err(EngError::BadRequest(format!(
                    "{}: recurrent ring bytes {} != shape {ring_len}",
                    self.family,
                    buf.bytes()
                )));
            }
            fixed_bytes.extend_from_slice(&buf.read(0, ring_len)?);
        }
        if record_len > 0 {
            let buf = self.state.record_buffer().ok_or_else(|| {
                EngError::BadRequest(format!("{}: missing recurrent record buffer", self.family))
            })?;
            if buf.bytes() != record_len {
                return Err(EngError::BadRequest(format!(
                    "{}: recurrent record bytes {} != shape {record_len}",
                    self.family,
                    buf.bytes()
                )));
            }
            fixed_bytes.extend_from_slice(&buf.read(0, record_len)?);
        }
        let state = &self.state;
        let shape = &self.snapshot_shape;
        let family = self.family;
        export_sparse_snapshot_slot(
            shape,
            positions,
            skip_prefix_rows,
            fixed_bytes,
            |slot, read_start, read_rows, k_seg, v_opt| {
                let spec = state.visit_spec(slot)?;
                let vshape = shape.visits.get(slot).ok_or_else(|| {
                    EngError::BadRequest(format!("{family}: unknown visit slot {slot}"))
                })?;
                let is_ring = spec.sliding.is_some();
                let k_row_bytes =
                    usize::try_from(vshape.k_format.plane_position_bytes(vshape.row_shape)?)
                        .map_err(|_| {
                            EngError::MemoryPlan("metal sparse export k_row_bytes overflow".into())
                        })?;
                let k_read = Self::read_plane_rows(
                    state.key_buffer(slot)?,
                    spec.physical_rows,
                    is_ring,
                    read_start,
                    read_rows,
                    k_row_bytes,
                )?;
                k_seg.copy_from_slice(&k_read);
                if let Some(v_seg) = v_opt {
                    let vf = vshape.v_format.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "{family}: visit {slot} carries no value plane"
                        ))
                    })?;
                    let v_buf = state.value_buffer(slot)?.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "{family}: missing value buffer for visit {slot}"
                        ))
                    })?;
                    let v_row_bytes = usize::try_from(vf.plane_position_bytes(vshape.row_shape)?)
                        .map_err(|_| {
                        EngError::MemoryPlan("metal sparse export v_row_bytes overflow".into())
                    })?;
                    let v_read = Self::read_plane_rows(
                        v_buf,
                        spec.physical_rows,
                        is_ring,
                        read_start,
                        read_rows,
                        v_row_bytes,
                    )?;
                    v_seg.copy_from_slice(&v_read);
                }
                Ok(())
            },
        )
        .map(Some)
    }

    /// Initializes bounded-RAM streaming NVMe restoration directly into `self.state` Metal buffers
    /// using the shared [`RowStreamingReassembler`].
    pub(crate) fn begin_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        if self.state.is_derived_ring() {
            return Err(EngError::BadRequest(format!(
                "{}: streaming Metal restore is unsupported with derived_ring KV backing",
                self.family
            )));
        }
        if self.snapshot_shape.extra_fixed.is_some()
            || self
                .snapshot_shape
                .visits
                .iter()
                .any(|v| v.indexer.is_some())
        {
            return Err(EngError::BadRequest(format!(
                "{}: streaming Metal restore does not support extra fixed buffers or QSA indexers",
                self.family
            )));
        }
        if positions > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: streaming restore positions {positions} > cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        self.frame.drain()?;
        let reassembler =
            RowStreamingReassembler::from_snapshot_shape(&self.snapshot_shape, positions)?;
        self.streaming_restore = Some(reassembler);
        Ok(())
    }

    /// Places one verified chunk directly into `self.state` KV planes or fixed recurrent staging
    /// through the shared concurrent-reader [`RowStreamingReassembler`].
    pub(crate) fn place_streaming_chunk(
        &mut self,
        slab_offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        let Some(ref mut reassembler) = self.streaming_restore else {
            return Err(EngError::BadRequest(format!(
                "{}: streaming restore chunk arrived before begin",
                self.family
            )));
        };
        let state = &self.state;
        let shape = &self.snapshot_shape;
        let family = self.family;
        reassembler.place_chunk(
            slab_offset,
            bytes,
            |visit_slot, first_pos, count, is_value, raw| {
                let spec = state.visit_spec(visit_slot)?;
                let vshape = shape.visits.get(visit_slot).ok_or_else(|| {
                    EngError::BadRequest(format!("{family}: unknown visit slot {visit_slot}"))
                })?;
                let (buf, fmt) = if is_value {
                    let vf = vshape.v_format.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "{family}: visit {visit_slot} carries no value plane"
                        ))
                    })?;
                    let vb = state.value_buffer(visit_slot)?.ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "{family}: missing value buffer for visit {visit_slot}"
                        ))
                    })?;
                    (vb, vf)
                } else {
                    (state.key_buffer(visit_slot)?, vshape.k_format)
                };
                let row_bytes = usize::try_from(fmt.plane_position_bytes(vshape.row_shape)?)
                    .map_err(|_| {
                        EngError::MemoryPlan("metal streaming restore row_bytes overflow".into())
                    })?;
                Self::write_plane_rows(
                    buf,
                    spec.physical_rows,
                    spec.sliding.is_some(),
                    first_pos,
                    count,
                    row_bytes,
                    raw,
                )
            },
        )
    }

    /// Commits a completed streaming restore into `self.state`'s recurrent buffers and clears
    /// status words only after exact full-slab coverage verification succeeds.
    pub(crate) fn finish_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        let Some(reassembler) = self.streaming_restore.take() else {
            return Err(EngError::BadRequest(format!(
                "{}: streaming restore finish called without active session",
                self.family
            )));
        };
        let fixed_buf = reassembler.finish(positions)?;
        let ring_len = self.snapshot_shape.ring.unwrap_or(0);
        let record_len = self.snapshot_shape.record.unwrap_or(0);
        if fixed_buf.len() != ring_len + record_len {
            return Err(EngError::BadRequest(format!(
                "{}: streaming restore fixed payload {} B != expected {} B",
                self.family,
                fixed_buf.len(),
                ring_len + record_len
            )));
        }
        if ring_len > 0 {
            let ring_buf = self.state.ring_buffer().ok_or_else(|| {
                EngError::BadRequest(format!("{}: missing recurrent ring buffer", self.family))
            })?;
            ring_buf.write(0, &fixed_buf[..ring_len])?;
        }
        if record_len > 0 {
            let record_buf = self.state.record_buffer().ok_or_else(|| {
                EngError::BadRequest(format!("{}: missing recurrent record buffer", self.family))
            })?;
            record_buf.write(0, &fixed_buf[ring_len..ring_len + record_len])?;
        }
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        self.derived.reset();
        Ok(())
    }

    /// Aborts a failed or corrupt streaming restore and clears sequence state cleanly.
    pub(crate) fn abort_streaming_restore(&mut self) {
        self.streaming_restore = None;
        let _ = self.reset();
    }

    /// Reads a verified disk checkpoint directly into this runner's unified-memory Metal buffers
    /// through disjoint `(slab_offset, &mut [u8])` slices, bypassing `RowStreamingReassembler`,
    /// intermediate chunk buffers, and host-to-buffer copy passes.
    pub(crate) fn try_direct_streaming_restore(
        &mut self,
        positions: usize,
        read: &mut dyn FnMut(&mut [crate::family::kv_disk::SlabTarget<'_>]) -> Result<(), bool>,
    ) -> Result<bool, bool> {
        if self.streaming_restore.is_some()
            || self.state.is_derived_ring()
            || self.snapshot_shape.extra_fixed.is_some()
            || self
                .snapshot_shape
                .visits
                .iter()
                .any(|v| v.indexer.is_some())
            || positions > self.cache_rows
        {
            return Ok(false);
        }
        let Ok((total_bytes, fixed_bytes, planes)) =
            super::state_disk::plan_snapshot_slab(&self.snapshot_shape, positions)
        else {
            return Ok(false);
        };
        let ring_len = self.snapshot_shape.ring.unwrap_or(0);
        let record_len = self.snapshot_shape.record.unwrap_or(0);
        if fixed_bytes != ring_len.saturating_add(record_len) {
            return Ok(false);
        }
        if self.frame.drain().is_err() {
            return Ok(false);
        }
        let Some(by_slot) = group_plane_spans_by_slot(planes, self.snapshot_shape.visits.len())
        else {
            return Ok(false);
        };
        let read_res = {
            let Some(mut targets) = build_streaming_restore_targets(
                &mut self.state,
                by_slot,
                ring_len,
                record_len,
                total_bytes,
            ) else {
                return Ok(false);
            };
            read(&mut targets)
        };
        if let Err(removed) = read_res {
            self.abort_streaming_restore();
            return Err(removed);
        }
        if self.attn_status.write(0, &0u32.to_le_bytes()).is_err() {
            self.abort_streaming_restore();
            return Err(false);
        }
        if let Some((_, scratch)) = &self.moe
            && scratch.status.write(0, &0u32.to_le_bytes()).is_err()
        {
            self.abort_streaming_restore();
            return Err(false);
        }
        self.derived.reset();
        Ok(true)
    }

    /// Resets every carried DeltaNet ring/record and KV cache plane on the GPU.
    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        self.state.reset(&self.frame)?;
        if let Some(ng) = &mut self.ngram {
            ng.ring
                .zero_at(&mut self.frame.borrow_mut(), 0, ng.ring.bytes())?;
            ng.history.clear();
        }
        self.frame.drain()?;
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        self.derived.reset();
        Ok(())
    }

    /// Resets only the carried recurrent running state (DeltaNet rings and records) and status
    /// words, leaving position-addressed KV cache planes intact for prompt prefix reuse.
    pub(crate) fn reset_running(&mut self) -> Result<(), EngError> {
        self.state.reset_running_on::<Metal>(&self.frame)?;
        if let Some(ng) = &mut self.ngram {
            ng.ring
                .zero_at(&mut self.frame.borrow_mut(), 0, ng.ring.bytes())?;
            ng.history.clear();
        }
        self.frame.drain()?;
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        self.derived.reset();
        Ok(())
    }

    /// Byte size of one kept recurrent running-state snapshot (`0` for pure-attention models).
    pub(crate) fn kept_bytes(&self) -> u64 {
        let base: u64 = self
            .state
            .running()
            .map(|buffer| buffer.bytes() as u64)
            .sum();
        let ple = self.ngram.as_ref().map_or(0, |ng| {
            super::snapshot::host_ple_tail_bytes(ng.ring.bytes() / 4).unwrap_or(0) as u64
        });
        base.saturating_add(ple)
    }

    /// Captures the carried recurrent running state after `rows` committed positions while leaving
    /// position-addressed KV cache planes resident on Metal.
    pub(crate) fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        if rows > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: kept row count {rows} exceeds cache capacity {}",
                self.family, self.cache_rows
            )));
        }
        self.frame.drain()?;
        let mut parts = Vec::new();
        for buffer in self.state.running() {
            parts.push(buffer.read(0, buffer.bytes())?);
        }
        if let Some(ng) = &self.ngram {
            let raw = ng.ring.read(0, ng.ring.bytes())?;
            parts.push(super::input_rows::pack_kept_ngram_tail(
                &ng.history,
                &raw,
                ng.spec.ngram,
            )?);
        }
        Ok(Kept { rows, parts })
    }

    /// Restores a kept recurrent running state onto Metal. Rejects mismatched depth or shape
    /// before mutating any buffer. Zeroes running state on a mid-way write failure.
    pub(crate) fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        if kept.rows > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: kept step state at {} rows exceeds cache capacity {}",
                self.family, kept.rows, self.cache_rows
            )));
        }
        self.frame.drain()?;
        let (base_parts, ng_part) = if self.ngram.is_some() {
            let Some((ng_part, base_parts)) = kept.parts.split_last() else {
                return Err(EngError::BadRequest(format!(
                    "{}: kept state is missing its n-gram PLE trailer",
                    self.family
                )));
            };
            (base_parts, Some(ng_part.as_slice()))
        } else {
            (kept.parts.as_slice(), None)
        };
        let sizes = self.state.running().map(MetalBuffer::bytes);
        if !sizes.eq(base_parts.iter().map(Vec::len)) {
            return Err(EngError::BadRequest(format!(
                "{}: kept step state has another shape than the runner",
                self.family
            )));
        }
        let unpacked_ng = match (&self.ngram, ng_part) {
            (Some(ng), Some(raw)) => Some(super::input_rows::unpack_kept_ngram_tail(
                raw,
                ng.ring.bytes() / 4,
                ng.spec.ngram,
            )?),
            _ => None,
        };
        self.state.lifecycle(super::state::StateTransition::Rewind);
        let write_res = self
            .state
            .running()
            .zip(base_parts)
            .try_for_each(|(buffer, part)| buffer.write(0, part));
        if write_res.is_err() {
            let _ = self.reset_running();
            return write_res;
        }
        if let (Some(ng), Some((history, ring_bytes))) = (&mut self.ngram, unpacked_ng) {
            if let Err(err) = ng.ring.write(0, &ring_bytes) {
                let _ = self.reset_running();
                return Err(err);
            }
            ng.history = history;
        }
        self.attn_status.write(0, &0u32.to_le_bytes())?;
        if let Some((_, scratch)) = &self.moe {
            scratch.status.write(0, &0u32.to_le_bytes())?;
        }
        self.derived.truncate_to_committed(kept.rows);
        Ok(())
    }

    fn check_status_words(&self) -> Result<(), EngError> {
        let attn_bits = read_u32_word(&self.attn_status)?;
        if attn_bits != 0 {
            return Err(EngError::Backend {
                operation: "metal rotary attention",
                message: format!(
                    "{}: attention status word nonzero ({attn_bits})",
                    self.family
                ),
            });
        }
        if let Some((_, scratch)) = &self.moe {
            let moe_bits = read_u32_word(&scratch.status)?;
            if moe_bits != 0 {
                return Err(EngError::Backend {
                    operation: "metal moe router",
                    message: format!("{}: router status word nonzero ({moe_bits})", self.family),
                });
            }
        }
        self.derived.check_status()?;
        Ok(())
    }

    fn write_input_rows(&self, host_rows: &[f32], n: usize) -> Result<(), EngError> {
        self.core.cur.set(0);
        if let Some(ms) = &self.mixed_site {
            ms.branch.write(0, &f32_bytes(host_rows))?;
            self.frame.borrow_mut().hc_broadcast(HcBroadcastCall {
                rows: n,
                streams: site::MIXED,
                dim: self.hidden,
                src: ms.branch.range(0, n * self.hidden * 4)?,
                dst: self.core.resid[0].range(0, n * site::MIXED * self.hidden * 4)?,
            })
        } else {
            self.core.resid[0].write(0, &f32_bytes(host_rows))
        }
    }

    fn embed_row(&self, tok: u32) -> Result<Vec<f32>, EngError> {
        let mut row =
            self.weights
                .dequantize_row(self.family, "token_embd.weight", tok as usize)?;
        normalize_embed_row(&mut row, self.embed_norm_eps);
        Ok(row)
    }

    #[cfg(test)]
    pub(crate) fn embed_row_for_test(&self, tok: u32) -> Result<Vec<f32>, EngError> {
        self.embed_row(tok)
    }

    fn embed_chunk_inputs(&self, chunk: &[u32]) -> Result<(), EngError> {
        let mut host_rows = Vec::with_capacity(chunk.len() * self.streams * self.hidden);
        for &tok in chunk {
            let row = self.embed_row(tok)?;
            for _ in 0..self.streams {
                host_rows.extend_from_slice(&row);
            }
        }
        self.write_input_rows(&host_rows, chunk.len())
    }

    fn prepare_chunk_inputs(&mut self, chunk: &[u32]) -> Result<(), EngError> {
        self.embed_chunk_inputs(chunk)?;
        if let Some(ng) = &mut self.ngram {
            let batch = gather_ngram(&*ng.spec.source, &ng.history, chunk)?;
            let expected = chunk
                .len()
                .checked_mul(ng.spec.rows_per_token)
                .and_then(|v| v.checked_mul(ng.spec.row_bytes))
                .ok_or_else(|| EngError::BadRequest("n-gram batch bytes overflow".to_owned()))?;
            if batch.bytes.len() != expected {
                return Err(EngError::Checkpoint(format!(
                    "{}: gathered {} n-gram bytes, expected {expected}",
                    self.family,
                    batch.bytes.len()
                )));
            }
            ng.raw.write(0, &batch.bytes)?;
            ng.history = batch.history;
        }
        Ok(())
    }

    fn build_ngram_block<'a>(
        io: &StepIo<'a, Metal>,
        ng: &'a MetalNgramRuntime,
        ring: crate::kernels::metal::DeviceRange<'a>,
    ) -> Result<MetalNgramBlock<'a>, EngError> {
        let s = &ng.spec;
        Ok(MetalNgramBlock {
            branches: s.branches,
            hidden: s.hidden,
            embed: s.embed,
            rows_per_token: s.rows_per_token,
            row_dim: s.row_dim,
            row_bytes: s.row_bytes,
            conv_kernel: s.conv_kernel,
            ngram: s.ngram,
            eps: s.eps,
            scale: s.scale,
            dtype: s.dtype,
            key: io.raw(&s.key)?,
            value: io.raw(&s.value)?,
            norm_key: io.raw(&s.norm_key)?,
            norm_query: io.raw(&s.norm_query)?,
            norm_conv: io.raw(&s.norm_conv)?,
            conv: io.raw(&s.conv)?,
            raw: ng.raw.range(0, ng.raw.bytes())?,
            rows: ng.rows.range(0, ng.rows.bytes())?,
            keys: ng.keys.range(0, ng.keys.bytes())?,
            projected: ng.projected.range(0, ng.projected.bytes())?,
            gated: ng.gated.range(0, ng.gated.bytes())?,
            normed: ng.normed.range(0, ng.normed.bytes())?,
            update: ng.update.range(0, ng.update.bytes())?,
            ring,
        })
    }

    fn fold_ngram(&self, n: usize) -> Result<(), EngError> {
        let Some(ng) = &self.ngram else {
            return Ok(());
        };
        let s = &ng.spec;
        let width = s.branches * s.hidden;
        let io = self.io(false);
        let ring_len = super::input_rows::ring_len(width, s.conv_kernel, s.ngram)?;
        let block = Self::build_ngram_block(&io, ng, ng.ring.range(0, ring_len * 4)?)?;
        block.project(&self.frame, n)?;
        let (cur, next) = (self.core.cur.get(), self.core.cur.get() ^ 1);
        let bytes = n * width * 4;
        block.fold(
            &self.frame,
            self.core.resid[cur].range(0, bytes)?,
            self.core.resid[next].range(0, bytes)?,
            n,
        )?;
        self.core.cur.set(next);
        Ok(())
    }

    pub(super) fn fold_ngram_parts(
        &self,
        n: usize,
        rings: Option<&[&MetalBuffer]>,
    ) -> Result<(), EngError> {
        let Some(ng) = &self.ngram else {
            return Ok(());
        };
        let Some(rings) = rings else {
            return Err(EngError::BadRequest(format!(
                "{}: Metal batched window missing per-session n-gram rings",
                self.family
            )));
        };
        if rings.len() != n {
            return Err(EngError::BadRequest(format!(
                "{}: Metal batched window expected {n} n-gram rings, got {}",
                self.family,
                rings.len()
            )));
        }
        let s = &ng.spec;
        let width = s.branches * s.hidden;
        let ring_bytes = super::input_rows::ring_len(width, s.conv_kernel, s.ngram)? * 4;
        let mut ring_ranges = Vec::with_capacity(n);
        for &buf in rings {
            ring_ranges.push(buf.range(0, ring_bytes)?);
        }
        let io = self.io(false);
        let block = Self::build_ngram_block(&io, ng, ring_ranges[0])?;
        block.project(&self.frame, n)?;
        let (cur, next) = (self.core.cur.get(), self.core.cur.get() ^ 1);
        let bytes = n * width * 4;
        block.fold_multi_ring(
            &self.frame,
            self.core.resid[cur].range(0, bytes)?,
            self.core.resid[next].range(0, bytes)?,
            &ring_ranges,
        )?;
        self.core.cur.set(next);
        Ok(())
    }

    fn run_chunk_walk(&self, n: usize, pos: usize) -> Result<(), EngError> {
        let mut walker = Walk(self);
        walker.begin(n)?;
        if self.ngram.as_ref().is_some_and(|ng| ng.spec.layer == 0) {
            self.fold_ngram(n)?;
        }
        let range = walker.range();
        walk::visits_in(&mut walker, range, n, pos, |visit, half| {
            if half == walk::Half::Forward
                && self
                    .ngram
                    .as_ref()
                    .is_some_and(|ng| visit + 1 == ng.spec.layer)
            {
                self.fold_ngram(n)?;
            }
            Ok(())
        })
    }

    /// Reports whether this runner accepts precomputed embedding row feeds.
    ///
    /// Runners with token-conditioned n-gram PLE state refuse raw embedding rows.
    pub(crate) fn supports_embed_rows(&self) -> bool {
        self.ngram.is_none()
    }

    /// Validates a precomputed `[n_rows, hidden]` embedding slice at `p0` without mutating state.
    pub(crate) fn validate_embed_rows(
        &self,
        rows: &[f32],
        row_width: usize,
        p0: usize,
    ) -> Result<usize, EngError> {
        if !self.supports_embed_rows() {
            return Err(EngError::BadRequest(format!(
                "{}: precomputed embedding row feeds are not supported",
                self.family
            )));
        }
        if row_width != self.hidden {
            return Err(EngError::BadRequest(format!(
                "{}: embed row width {row_width} does not match hidden {}",
                self.family, self.hidden
            )));
        }
        if !rows.len().is_multiple_of(row_width) {
            return Err(EngError::BadRequest(format!(
                "{}: embed_rows length {} is not a multiple of hidden {}",
                self.family,
                rows.len(),
                self.hidden
            )));
        }
        if rows.is_empty() {
            return Ok(0);
        }
        if let Some((idx, &val)) = rows.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::BadRequest(format!(
                "{}: embed_rows contains non-finite value {val} at element {idx}",
                self.family
            )));
        }
        let total = rows.len() / row_width;
        let end = p0.checked_add(total).ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: position overflow in feed_embed_rows",
                self.family
            ))
        })?;
        if end > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: feed range {p0}..{end} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        Ok(total)
    }

    fn run_prepared_chunk(&mut self, n: usize, pos: usize) -> Result<(), EngError> {
        if n == 1 {
            self.pos_buf.write(0, &(pos as i32).to_le_bytes())?;
            self.kv_len_buf
                .write(0, &((pos + 1) as i32).to_le_bytes())?;
        }
        let _drv = self.derived.scope();
        if let Some(heat) = &self.moe_heat {
            heat.begin_step();
        }
        self.run_chunk_walk(n, pos)?;
        drop(_drv);
        self.frame.drain()?;
        self.check_status_words()?;
        if let Some(heat) = &self.moe_heat {
            heat.harvest_step(true)?;
        }
        self.derived.capture_sinks_if_needed(&self.state, pos, n)?;
        self.derived.fold_captured_q_grams()?;
        self.derived.seal_available(&self.ctx, &self.state, pos + n)
    }

    fn feed_embed_rows_validated(&mut self, rows: &[f32], p0: usize) -> Result<(), EngError> {
        self.derived.truncate_to_committed(p0);
        let chunk_elems = self
            .max_chunk
            .max(1)
            .checked_mul(self.hidden)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: chunk size overflow in feed_embed_rows",
                    self.family
                ))
            })?;
        let mut host_rows = Vec::new();
        let mut offset = 0usize;
        for chunk in rows.chunks(chunk_elems) {
            let n = chunk.len() / self.hidden;
            let pos = p0 + offset;
            if self.streams == 1 {
                self.write_input_rows(chunk, n)?;
            } else {
                host_rows.clear();
                host_rows.reserve(chunk.len() * self.streams);
                for row in chunk.chunks_exact(self.hidden) {
                    for _ in 0..self.streams {
                        host_rows.extend_from_slice(row);
                    }
                }
                self.write_input_rows(&host_rows, n)?;
            }
            self.run_prepared_chunk(n, pos)?;
            offset += n;
        }
        Ok(())
    }

    /// Feeds precomputed `[n_rows, hidden]` `f32` embedding rows starting at `p0`.
    ///
    /// Does not run the output head and does not apply `embed_norm_eps`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "exercised via MetalTokenStepper and direct runner tests (#174)"
        )
    )]
    pub(crate) fn feed_embed_rows(
        &mut self,
        rows: &[f32],
        row_width: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        if self.validate_embed_rows(rows, row_width, p0)? == 0 {
            return Ok(());
        }
        self.feed_embed_rows_validated(rows, p0)
    }

    /// Feeds `tokens` starting at `p0` through the trunk in chunks of at most `max_chunk`,
    /// advancing recurrent and KV cache state without running the output head.
    ///
    /// Expects contiguous prefix-preserved positions `0..p0`. Drops any derived KV pages covering
    /// rows at or past `p0` before feeding.
    pub(crate) fn feed_tokens(&mut self, tokens: &[u32], p0: usize) -> Result<(), EngError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let end = p0.checked_add(tokens.len()).ok_or_else(|| {
            EngError::BadRequest(format!("{}: position overflow in feed_tokens", self.family))
        })?;
        if end > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: feed range {p0}..{end} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        self.derived.truncate_to_committed(p0);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.max_chunk).min(tokens.len())];
            let pos = p0 + offset;
            let n = chunk.len();
            self.prepare_chunk_inputs(chunk)?;
            self.run_prepared_chunk(n, pos)?;
            offset += n;
        }
        Ok(())
    }

    fn ensure_tap_scratch(&mut self, slots: usize) -> Result<(), EngError> {
        let required = slots
            .checked_mul(self.max_chunk)
            .and_then(|v| v.checked_mul(self.hidden))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("metal tap scratch size overflow".to_owned()))?;
        let needs_alloc = self
            .tap_scratch
            .as_ref()
            .is_none_or(|buf| buf.bytes() < required);
        if needs_alloc {
            self.tap_scratch = Some(self.ctx.allocate(required)?);
        }
        Ok(())
    }

    fn encode_tap_slot(&self, dst_slot: usize, n: usize, final_norm: bool) -> Result<(), EngError> {
        let scratch = self
            .tap_scratch
            .as_ref()
            .expect("tap scratch allocated before encoding");
        let slot_stride = self.max_chunk * self.hidden * 4;
        let copy_bytes = n * self.hidden * 4;
        let dst = scratch.range(dst_slot * slot_stride, copy_bytes)?;
        let cur = self.core.cur.get();
        let src = if final_norm {
            self.core.normed.range(0, copy_bytes)?
        } else if let Some(ms) = &self.mixed_site {
            let row_stride = site::MIXED * self.hidden * 4;
            self.frame.borrow_mut().hc_mean_rows(HcMeanRowsCall {
                rows: n,
                streams: site::MIXED,
                dim: self.hidden,
                resid: self.core.resid[cur].range(0, n * row_stride)?,
                out: ms.branch.range(0, copy_bytes)?,
            })?;
            ms.branch.range(0, copy_bytes)?
        } else {
            self.core.resid[cur].range(0, copy_bytes)?
        };
        self.frame.borrow_mut().copy(&src, &dst)
    }

    fn encode_final_norm_rows(&self, n: usize) -> Result<(), EngError> {
        let copy_bytes = n * self.hidden * 4;
        let cur = self.core.cur.get();
        let x = if let Some(ms) = &self.mixed_site {
            let row_stride = site::MIXED * self.hidden * 4;
            self.frame.borrow_mut().hc_mean_rows(HcMeanRowsCall {
                rows: n,
                streams: site::MIXED,
                dim: self.hidden,
                resid: self.core.resid[cur].range(0, n * row_stride)?,
                out: ms.branch.range(0, copy_bytes)?,
            })?;
            ms.branch.range(0, copy_bytes)?
        } else {
            self.core.resid[cur].range(0, copy_bytes)?
        };
        let io = self.io(false);
        let norm_weight = io.raw("output_norm.weight")?;
        io.norm(
            n,
            crate::family::step::rows::Norm {
                d: self.hidden,
                eps: self.eps,
                x,
                delta: None,
                weight: <Metal as crate::family::step::rows::Device>::range_slice(
                    norm_weight,
                    0,
                    self.hidden * 4,
                )?,
            },
            self.core.normed.range(0, copy_bytes)?,
            self.core.normed_q8.range(0, q8(self.hidden, n))?,
        )
    }

    fn run_embed_chunk_tapped(
        &mut self,
        embed_rows: &[f32],
        n: usize,
        pos: usize,
        is_prefill: bool,
        taps: Option<&mut crate::family::speculate::taps::FeatureTapBuffer>,
    ) -> Result<(), EngError> {
        use crate::family::speculate::taps::FINAL_NORM_TAP_SENTINEL;
        use crate::family::step::walk::Visits as _;

        if self.streams != 1 || self.ngram.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: embed/tapped Metal runs do not support streams={} or n-gram PLE",
                self.family, self.streams
            )));
        }
        if n == 0 || n > self.max_chunk || embed_rows.len() != n * self.hidden {
            return Err(EngError::BadRequest(format!(
                "{}: invalid embed chunk n={n} max_chunk={} elems={} hidden={}",
                self.family,
                self.max_chunk,
                embed_rows.len(),
                self.hidden
            )));
        }
        let end = pos
            .checked_add(n)
            .ok_or_else(|| EngError::BadRequest(format!("{}: position overflow", self.family)))?;
        if end > self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: chunk range {pos}..{end} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        let spec = taps.as_ref().map(|t| t.spec().clone());
        if let Some(ref s) = spec {
            if s.per_tap_width != self.hidden {
                return Err(EngError::BadRequest(format!(
                    "{}: tap width {} does not match hidden {}",
                    self.family, s.per_tap_width, self.hidden
                )));
            }
            self.ensure_tap_scratch(s.visits.len())?;
        }
        if n == 1 {
            self.pos_buf.write(0, &(pos as i32).to_le_bytes())?;
            self.kv_len_buf
                .write(0, &((pos + 1) as i32).to_le_bytes())?;
        }
        let encode_res = (|| -> Result<(), EngError> {
            self.write_input_rows(embed_rows, n)?;
            let _drv = self.derived.scope();
            if let Some(heat) = &self.moe_heat {
                heat.begin_step();
            }
            if let Some(ref s) = spec {
                Walk(self).begin(n)?;
                let total = self.layers.len();
                for visit in 0..total {
                    walk::visits_in(&mut Walk(self), visit..visit + 1, n, pos, |_, _| Ok(()))?;
                    for (slot, &wanted) in s.visits.iter().enumerate() {
                        if wanted == visit {
                            self.encode_tap_slot(slot, n, false)?;
                        }
                    }
                }
            } else {
                walk::visits(&mut Walk(self), n, pos, |_, _| Ok(()))?;
            }
            drop(_drv);
            if let Some(ref s) = spec
                && s.wants_final_norm()
            {
                self.encode_final_norm_rows(n)?;
                for (slot, &wanted) in s.visits.iter().enumerate() {
                    if wanted == FINAL_NORM_TAP_SENTINEL {
                        self.encode_tap_slot(slot, n, true)?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(err) = encode_res {
            let _ = self.frame.drain();
            return Err(err);
        }
        self.drain_and_check()?;
        if let Some(heat) = &self.moe_heat {
            heat.harvest_step(is_prefill)?;
        }
        self.derived.capture_sinks_if_needed(&self.state, pos, n)?;
        self.derived.fold_captured_q_grams()?;
        self.derived
            .seal_available(&self.ctx, &self.state, pos + n)?;
        if let (Some(taps), Some(s)) = (taps, spec) {
            let scratch = self
                .tap_scratch
                .as_ref()
                .expect("tap scratch allocated before readback");
            let slot_stride = self.max_chunk * self.hidden * 4;
            let count = n * self.hidden;
            for (slot, &wanted) in s.visits.iter().enumerate() {
                if s.visits[..slot].contains(&wanted) {
                    continue;
                }
                let raw = scratch.read(slot * slot_stride, count * 4)?;
                let flat: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                taps.record_tap(wanted, &flat)?;
            }
        }
        Ok(())
    }

    fn encode_resid_tile_logits(&mut self, offset: usize, tile_n: usize) -> Result<(), EngError> {
        let logits_buf = self
            .tail
            .batch_logits()
            .expect("allocated batch logits scratch");
        let cur = self.core.cur.get();
        let x = if let Some(ms) = &self.mixed_site {
            let row_stride = site::MIXED * self.hidden * 4;
            self.frame.borrow_mut().hc_mean_rows(HcMeanRowsCall {
                rows: tile_n,
                streams: site::MIXED,
                dim: self.hidden,
                resid: self.core.resid[cur].range(offset * row_stride, tile_n * row_stride)?,
                out: ms.branch.range(0, tile_n * self.hidden * 4)?,
            })?;
            ms.branch.range(0, tile_n * self.hidden * 4)?
        } else {
            self.core.resid[cur].range(offset * self.hidden * 4, tile_n * self.hidden * 4)?
        };
        let normed_f32 = self.core.normed.range(0, tile_n * self.hidden * 4)?;
        let normed_q8 = self.core.normed_q8.range(0, q8(self.hidden, tile_n))?;
        let io = StepIo {
            family: self.family,
            ctx: &self.ctx,
            stream: &self.frame,
            weights: self.weights.as_ref(),
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact: false,
        };
        let norm_weight = io.raw("output_norm.weight")?;
        let head_weight = io.native("output.weight")?;
        io.norm(
            tile_n,
            crate::family::step::rows::Norm {
                d: self.hidden,
                eps: self.eps,
                x,
                delta: None,
                weight: <Metal as crate::family::step::rows::Device>::range_slice(
                    norm_weight,
                    0,
                    self.hidden * 4,
                )?,
            },
            normed_f32,
            normed_q8,
        )?;
        io.project(head_weight, self.core.normed_rows(), logits_buf, tile_n)?;
        if let Some(cap) = self.final_softcap {
            let range = logits_buf.range(0, tile_n * self.vocab * 4)?;
            <Metal as crate::family::step::rows::Device>::softcap_in_place(
                &io,
                range,
                tile_n * self.vocab,
                cap,
            )?;
        }
        Ok(())
    }

    fn project_resid_rows_logits(&mut self, n: usize) -> Result<Vec<Vec<f32>>, EngError> {
        let tile_cap = self.tail.ensure_row_score_batch(&self.ctx, self.vocab, n)?;
        let mut out = Vec::with_capacity(n);
        for offset in (0..n).step_by(tile_cap) {
            let tile_n = (n - offset).min(tile_cap);
            if let Err(err) = self.encode_resid_tile_logits(offset, tile_n) {
                let _ = self.frame.drain();
                return Err(err);
            }
            self.drain_and_check()?;
            let logits_buf = self
                .tail
                .batch_logits()
                .expect("allocated batch logits scratch");
            let flat = read_f32(logits_buf, tile_n * self.vocab)?;
            for (r, row) in flat.chunks_exact(self.vocab).enumerate() {
                if let Some((idx, &val)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(EngError::Backend {
                        operation: "metal verify logits",
                        message: format!(
                            "{}: non-finite logit {val} at row {} id {idx}",
                            self.family,
                            offset + r
                        ),
                    });
                }
                out.push(row.to_vec());
            }
        }
        Ok(out)
    }

    fn project_resid_rows_greedy(
        &mut self,
        n: usize,
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        if sampler_vocab == 0 || sampler_vocab > self.vocab {
            return Err(EngError::BadRequest(format!(
                "{}: greedy vocabulary {sampler_vocab} is outside 1..={}",
                self.family, self.vocab
            )));
        }
        let tile_cap = self.tail.ensure_row_score_batch(&self.ctx, self.vocab, n)?;
        let mut out = Vec::with_capacity(n);
        for offset in (0..n).step_by(tile_cap) {
            let tile_n = (n - offset).min(tile_cap);
            if let Err(err) = self.encode_resid_tile_logits(offset, tile_n) {
                let _ = self.frame.drain();
                return Err(err);
            }
            self.drain_and_check()?;
            for r in 0..tile_n {
                let logits_buf = self
                    .tail
                    .batch_logits()
                    .expect("allocated batch logits scratch");
                let row = logits_buf.range(r * self.vocab * 4, sampler_vocab * 4)?;
                let mut frame = self.frame.borrow_mut();
                self.tail.encode_argmax(&mut frame, row, sampler_vocab)?;
                drop(frame);
                self.drain_and_check()?;
                out.push(self.tail.read_argmax(sampler_vocab)?);
            }
        }
        Ok(out)
    }

    /// Enqueues one token at `pos` through the trunk and output head into `self.frame`,
    /// leaving the resulting row in `self.core.logits` without draining the command buffer.
    fn enqueue_decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        if pos >= self.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: decode position {pos} exceeds cache_rows {}",
                self.family, self.cache_rows
            )));
        }
        self.prepare_chunk_inputs(&[token])?;
        self.pos_buf.write(0, &(pos as i32).to_le_bytes())?;
        self.kv_len_buf
            .write(0, &((pos + 1) as i32).to_le_bytes())?;
        let _drv = self.derived.scope();
        if let Some(heat) = &self.moe_heat {
            heat.begin_step();
        }
        self.run_chunk_walk(1, pos)?;
        drop(_drv);
        let io = self.io(false);
        let cur = self.core.cur.get();
        if let Some(g) = &self.gated {
            let gated = self.gated_site()?;
            let weights = GatedWeights {
                dtype: g.head_dtype,
                norm: io.raw(&g.head_tensors[0])?,
                down: io.raw(&g.head_tensors[1])?,
                up: io.raw(&g.head_tensors[2])?,
                inject: None,
            };
            gated.read(&io, weights, &self.core.resid[cur], 1)?;
            io.project(
                io.native("output.weight")?,
                self.core.normed_rows(),
                &self.core.logits,
                1,
            )?;
            if let Some(cap) = self.final_softcap {
                let logits = self.core.logits.range(0, self.vocab * 4)?;
                Metal::softcap_in_place(&io, logits, self.vocab, cap)?;
            }
            return Ok(());
        }
        let x = if let Some(ms) = &self.mixed_site {
            site::hc_mean_row(&io, 0, self.hidden, &self.core.resid[cur], &ms.head)?;
            ms.head.range(0, self.hidden * 4)?
        } else {
            self.core.resid[cur].range(0, self.hidden * 4)?
        };
        let head = Head {
            norm: Some(io.raw("output_norm.weight")?),
            eps: self.eps,
            weight: HeadWeight::Native(io.native("output.weight")?),
            softcap: self.final_softcap,
            normed: self.core.normed_rows(),
            logits: &self.core.logits,
        };
        head.logits(&io, x)
    }

    fn drain_and_check(&self) -> Result<(), EngError> {
        self.frame.drain()?;
        self.check_status_words()
    }

    /// Runs one token at `pos` through the trunk and output head, returning the full logits row.
    pub(crate) fn decode_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        self.enqueue_decode_to_logits(token, pos)?;
        self.drain_and_check()?;
        if let Some(heat) = &self.moe_heat {
            heat.harvest_step(false)?;
        }
        self.derived.capture_sinks_if_needed(&self.state, pos, 1)?;
        self.derived
            .seal_available(&self.ctx, &self.state, pos + 1)?;
        let logits = read_f32(&self.core.logits, self.vocab)?;
        if let Some((idx, &val)) = logits.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::Backend {
                operation: "metal decode logits",
                message: format!("{}: non-finite logit {val} at id {idx}", self.family),
            });
        }
        Ok(logits)
    }

    /// Runs one decode step at `pos` and chains resident `argmax_f32` into the same Metal frame,
    /// reading back only the 8-byte `(best_id, status)` pair.
    pub(crate) fn decode_greedy_id(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
    ) -> Result<u32, EngError> {
        self.run_greedy_id_device(token, pos, vocab)?;
        self.tail.read_argmax(vocab)
    }

    fn run_tail_device(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
        encode: impl FnOnce(
            &crate::kernels::metal::MetalContext,
            &mut TailScratch,
            &mut crate::kernels::metal::Frame,
            crate::kernels::metal::DeviceRange<'_>,
        ) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        if vocab == 0 || vocab > self.vocab {
            return Err(EngError::BadRequest(format!(
                "{}: tail reduction vocabulary {vocab} is outside 1..={}",
                self.family, self.vocab
            )));
        }
        let step = (|| {
            self.enqueue_decode_to_logits(token, pos)?;
            let logits = self.core.logits.range(0, vocab * 4)?;
            encode(
                &self.ctx,
                &mut self.tail,
                &mut self.frame.borrow_mut(),
                logits,
            )
        })();
        if let Err(err) = step {
            let _ = self.frame.drain();
            return Err(err);
        }
        self.drain_and_check()?;
        if let Some(heat) = &self.moe_heat {
            heat.harvest_step(false)?;
        }
        self.derived.capture_sinks_if_needed(&self.state, pos, 1)?;
        self.derived.seal_available(&self.ctx, &self.state, pos + 1)
    }

    fn run_greedy_id_device(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
    ) -> Result<(), EngError> {
        self.run_tail_device(token, pos, vocab, |_ctx, tail, frame, logits| {
            tail.encode_argmax(frame, logits, vocab)
        })
    }

    /// Runs one decode step at `pos` and returns `(argmax_id, max_logit)` with lowest-id
    /// tie-breaking using resident `argmax_f32` (8 B pair + 4 B winning logit = 12 B readback).
    pub(crate) fn decode_greedy(&mut self, token: u32, pos: usize) -> Result<(u32, f32), EngError> {
        let best_id = self.decode_greedy_id(token, pos, self.vocab)?;
        let raw = self.core.logits.read(best_id as usize * 4, 4)?;
        let best_val = f32::from_le_bytes(raw[..4].try_into().map_err(|_| EngError::Backend {
            operation: "metal decode greedy",
            message: "short winning-logit read".to_owned(),
        })?);
        Ok((best_id, best_val))
    }

    fn run_compact_row_device(
        &mut self,
        token: u32,
        pos: usize,
        selected: u32,
        vocab: usize,
    ) -> Result<(), EngError> {
        self.run_tail_device(token, pos, vocab, |_ctx, tail, frame, logits| {
            tail.encode_row_score(frame, logits, selected, vocab)
        })
    }

    /// Feeds one chunk (`<= max_chunk`) through the trunk once, then projects the output head.
    /// Chains `row_score_batch_f32` in bounded tiles (up to `64 MiB` logits scratch, hitting Metal
    /// `MMA64X64` on `48..` rows) and returns `60 B/row`.
    fn run_compact_batch_chunk(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Vec<CompactRow>, EngError> {
        let n = inputs.len();
        if n == 0 || n > self.max_chunk || n != selected.len() {
            return Err(EngError::BadRequest(format!(
                "{}: invalid compact batch chunk len={n} selected={} max_chunk={}",
                self.family,
                selected.len(),
                self.max_chunk
            )));
        }
        if sampler_vocab < 2 || sampler_vocab > self.vocab {
            return Err(EngError::BadRequest(format!(
                "{}: compact batch sampler_vocab {sampler_vocab} is outside 2..={}",
                self.family, self.vocab
            )));
        }
        let tile_cap = self.tail.ensure_row_score_batch(&self.ctx, self.vocab, n)?;
        if self.gated.is_some() && n > tile_cap {
            return Err(EngError::BadRequest(format!(
                "{}: gated head compact batch requires single-tile chunk (n <= {tile_cap})",
                self.family
            )));
        }
        self.feed_tokens(inputs, pos)?;
        let cur = self.core.cur.get();
        let mut out = Vec::with_capacity(n);
        for offset in (0..n).step_by(tile_cap) {
            let tile_n = (n - offset).min(tile_cap);
            let step = (|| -> Result<(), EngError> {
                let logits_buf = self
                    .tail
                    .batch_logits()
                    .expect("allocated batch logits scratch");
                let x = if let Some(ms) = &self.mixed_site {
                    let row_stride = site::MIXED * self.hidden * 4;
                    self.frame.borrow_mut().hc_mean_rows(HcMeanRowsCall {
                        rows: tile_n,
                        streams: site::MIXED,
                        dim: self.hidden,
                        resid: self.core.resid[cur]
                            .range(offset * row_stride, tile_n * row_stride)?,
                        out: ms.branch.range(0, tile_n * self.hidden * 4)?,
                    })?;
                    ms.branch.range(0, tile_n * self.hidden * 4)?
                } else {
                    self.core.resid[cur]
                        .range(offset * self.hidden * 4, tile_n * self.hidden * 4)?
                };
                let normed_f32 = self.core.normed.range(0, tile_n * self.hidden * 4)?;
                let normed_q8 = self.core.normed_q8.range(0, q8(self.hidden, tile_n))?;
                {
                    let io = StepIo {
                        family: self.family,
                        ctx: &self.ctx,
                        stream: &self.frame,
                        weights: self.weights.as_ref(),
                        derived: None,
                        product_q8: &self.core.product_q8,
                        fixup: &self.core.fixup,
                        exact: false,
                    };
                    let head_weight = io.native("output.weight")?;
                    if let Some(g) = &self.gated {
                        let gated = self.gated_site()?;
                        let weights = GatedWeights {
                            dtype: g.head_dtype,
                            norm: io.raw(&g.head_tensors[0])?,
                            down: io.raw(&g.head_tensors[1])?,
                            up: io.raw(&g.head_tensors[2])?,
                            inject: None,
                        };
                        gated.read(&io, weights, &self.core.resid[cur], tile_n)?;
                    } else {
                        let norm_weight = io.raw("output_norm.weight")?;
                        io.norm(
                            tile_n,
                            crate::family::step::rows::Norm {
                                d: self.hidden,
                                eps: self.eps,
                                x,
                                delta: None,
                                weight: <Metal as crate::family::step::rows::Device>::range_slice(
                                    norm_weight,
                                    0,
                                    self.hidden * 4,
                                )?,
                            },
                            normed_f32,
                            normed_q8,
                        )?;
                    }
                    io.project(head_weight, self.core.normed_rows(), logits_buf, tile_n)?;
                }
                self.tail.encode_row_score_batch(
                    &mut self.frame.borrow_mut(),
                    &selected[offset..offset + tile_n],
                    sampler_vocab,
                    self.vocab,
                    self.final_softcap,
                )
            })();
            if let Err(err) = step {
                let _ = self.frame.drain();
                return Err(err);
            }
            self.drain_and_check()?;
            out.extend(self.tail.read_row_score_batch(tile_n, sampler_vocab)?);
        }
        Ok(out)
    }

    fn run_shortlist_device(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
        with_mass: bool,
        inv_temp: f32,
    ) -> Result<(), EngError> {
        self.run_tail_device(token, pos, vocab, |_ctx, tail, frame, logits| {
            tail.encode_shortlist(frame, logits, vocab, with_mass, inv_temp)
        })
    }

    fn run_shortlist_masked_device(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
        words: &[u32],
        with_mass: bool,
        inv_temp: f32,
    ) -> Result<(), EngError> {
        self.run_tail_device(token, pos, vocab, |ctx, tail, frame, logits| {
            tail.encode_shortlist_masked(ctx, frame, logits, words, vocab, with_mass, inv_temp)
        })
    }
}

impl super::tapped_spec::TappedStep for MetalStepRunner {
    const OPERATION: &'static str = "metal_spec_logits";

    fn target_embed_norm_eps(&self) -> Option<f32> {
        self.embed_norm_eps
    }

    fn swa_ring(&self) -> Option<crate::family::speculate::rollback::SwaRingSpec> {
        self.swa_ring_spec()
    }

    fn feed_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut crate::family::speculate::taps::FeatureTapBuffer,
    ) -> Result<(), EngError> {
        if embed_rows.is_empty() {
            return Ok(());
        }
        if !embed_rows.len().is_multiple_of(self.hidden) {
            return Err(EngError::BadRequest(format!(
                "{}: feed_tapped length {} is not a multiple of hidden {}",
                self.family,
                embed_rows.len(),
                self.hidden
            )));
        }
        self.derived.truncate_to_committed(pos);
        let chunk_elems = self.max_chunk * self.hidden;
        let mut cursor = pos;
        for chunk in embed_rows.chunks(chunk_elems) {
            let n = chunk.len() / self.hidden;
            taps.begin_chunk(n);
            self.run_embed_chunk_tapped(chunk, n, cursor, true, Some(taps))?;
            taps.finish_chunk(n)?;
            cursor += n;
        }
        Ok(())
    }

    fn decode_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut crate::family::speculate::taps::FeatureTapBuffer,
    ) -> Result<Vec<f32>, EngError> {
        taps.begin_chunk(1);
        self.run_embed_chunk_tapped(embed_row, 1, pos, false, Some(taps))?;
        let mut rows = self.project_resid_rows_logits(1)?;
        taps.finish_chunk(1)?;
        Ok(rows.pop().unwrap_or_default())
    }

    fn decode_greedy_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut crate::family::speculate::taps::FeatureTapBuffer,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        taps.begin_chunk(1);
        self.run_embed_chunk_tapped(embed_row, 1, pos, false, Some(taps))?;
        let picked = self.project_resid_rows_greedy(1, sampler_vocab)?;
        taps.finish_chunk(1)?;
        Ok(picked.into_iter().next())
    }

    fn verify_rows_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut crate::family::speculate::taps::FeatureTapBuffer,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        if embed_rows.is_empty() || !embed_rows.len().is_multiple_of(self.hidden) {
            return Err(EngError::BadRequest(format!(
                "{}: invalid verify_rows_tapped len {} for hidden {}",
                self.family,
                embed_rows.len(),
                self.hidden
            )));
        }
        let m = embed_rows.len() / self.hidden;
        if m > self.max_chunk {
            return Err(EngError::BadRequest(format!(
                "{}: verify window {m} exceeds max_chunk {}",
                self.family, self.max_chunk
            )));
        }
        taps.begin_chunk(m);
        self.run_embed_chunk_tapped(embed_rows, m, pos, false, Some(taps))?;
        self.project_resid_rows_logits(m)
    }

    fn verify_rows_greedy_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut crate::family::speculate::taps::FeatureTapBuffer,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        if embed_rows.is_empty() || !embed_rows.len().is_multiple_of(self.hidden) {
            return Err(EngError::BadRequest(format!(
                "{}: invalid verify_rows_greedy_tapped len {} for hidden {}",
                self.family,
                embed_rows.len(),
                self.hidden
            )));
        }
        let m = embed_rows.len() / self.hidden;
        if m > self.max_chunk {
            return Err(EngError::BadRequest(format!(
                "{}: verify window {m} exceeds max_chunk {}",
                self.family, self.max_chunk
            )));
        }
        taps.begin_chunk(m);
        self.run_embed_chunk_tapped(embed_rows, m, pos, false, Some(taps))?;
        self.project_resid_rows_greedy(m, sampler_vocab).map(Some)
    }

    fn has_verify_checkpoints(&self) -> bool {
        false
    }

    fn kv_dtype_label(&self) -> Option<String> {
        Some(self.kv_format_tag().to_owned())
    }

    fn restore_verify_checkpoint(&mut self, _kept_rows: usize) -> Result<(), EngError> {
        Ok(())
    }

    fn reset(&mut self) -> Result<(), EngError> {
        MetalStepRunner::reset(self)
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        MetalStepRunner::reset_running(self)
    }

    fn kept_bytes(&self) -> u64 {
        MetalStepRunner::kept_bytes(self)
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        MetalStepRunner::keep(self, rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        MetalStepRunner::put_back(self, kept)
    }
}

impl Model<Metal> for MetalStepRunner {
    fn family(&self) -> &'static str {
        self.family
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family,
            ctx: &self.ctx,
            stream: &self.frame,
            weights: self.weights.as_ref(),
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn forward_steer(&self, visit: usize) -> Option<(&str, f32)> {
        self.forward_steer.as_ref().and_then(|fs| fs.at(visit))
    }

    fn delta(&self) -> Result<(delta::Dims, Option<delta::ChannelRows<'_, Metal>>), EngError> {
        let dims = self.delta_dims.ok_or_else(|| {
            EngError::BadRequest(format!("{}: no delta dims configured", self.family))
        })?;
        let channel = self.channel_delta.as_ref().map(|c| delta::ChannelRows {
            low: &c.low,
            decay_in: &c.decay_in,
            decay: &c.decay,
            gate_in: &c.gate_in,
            beta: &c.beta,
            delta: &c.delta,
            strengths: &c.strengths,
        });
        Ok((dims, channel))
    }

    fn mixed_site(&self) -> Result<site::Mixed<'_, Metal>, EngError> {
        let Some(ms) = &self.mixed_site else {
            return Err(EngError::BadRequest(format!(
                "{}: no mixed residual site configured",
                self.family
            )));
        };
        Ok(site::Mixed {
            hidden: self.hidden,
            eps: ms.eps,
            magnitude: ms.magnitude,
            input: &ms.branch,
            post: &ms.post,
            comb: &ms.comb,
        })
    }

    fn latent(
        &self,
        slot: usize,
        _n: usize,
    ) -> Result<(attend::latent::Dims, attend::latent::LatentRows<'_, Metal>), EngError> {
        let Some(lat) = &self.latent else {
            return Err(EngError::BadRequest(format!(
                "{}: no latent attention scratch configured",
                self.family
            )));
        };
        let (wk_b, wv_b) = lat
            .slot_to_factor
            .get(slot)
            .and_then(|&idx| lat.factors.get(idx))
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: no latent factors for slot {slot}",
                    self.family
                ))
            })?;
        let d = lat.dims;
        let row = d.rank + d.rot_dims;
        Ok((
            d,
            attend::latent::LatentRows {
                input: self.core.normed_rows(),
                query_low: &lat.query_low,
                query_low_q8: &lat.query_low_q8,
                query: &lat.query,
                latent: &lat.latent,
                absorbed: &lat.absorbed,
                part: &lat.part,
                mixed: &lat.mixed,
                attended: &lat.attended,
                gate: &lat.gate,
                gated: Rows::both(&lat.gated_q8, &lat.gated),
                out: &self.core.mix_out,
                key_factor: wk_b.range(0, wk_b.bytes())?,
                value_factor: wv_b.range(0, wv_b.bytes())?,
                cache: self
                    .state
                    .key_buffer(slot)?
                    .range(0, self.cache_rows * row * 2)?,
                cells: self.cache_rows,
                step_pos: None,
            },
        ))
    }

    fn delta_heads_form(&self) -> delta::GdnHeadsForm {
        self.delta_heads_form
    }

    fn attend(
        &self,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, Metal>, At<'_, Metal>), EngError> {
        self.attend_slot(0, n, p0)
    }

    fn attend_slot(
        &self,
        slot: usize,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, Metal>, At<'_, Metal>), EngError> {
        let dims = self
            .attn_slot_dims
            .get(slot)
            .copied()
            .or(self.attn_dims)
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: no attention dims configured", self.family))
            })?;
        let use_swa = self.attn_slot_swa.get(slot).copied().unwrap_or(false);
        let inv_freq = if use_swa {
            self.inv_freq_swa.as_ref().unwrap_or(&self.inv_freq)
        } else {
            &self.inv_freq
        };
        let rows = AttendRows {
            input: self.core.normed_rows(),
            proj: &self.core.proj,
            query: &self.attn_query,
            attended: Rows::both(&self.core.read_q8, &self.core.read),
            part: &self.attn_part,
            inv_freq,
            indexer: self.indexer_scratch.as_ref().map(|s| attend::IndexerRows {
                queries: &s.queries,
                scores: &s.scores,
                chosen: &s.chosen,
            }),
            out: &self.core.mix_out,
            // `Metal` fuses Int8G32 writes into `cache.k`/`cache.v`, so `k_rows`/`v_rows` are unused placeholders.
            q8: (self.kv_format == KV_INT8_G32).then_some(attend::Q8Attend {
                k_rows: &self.attn_query,
                v_rows: &self.attn_query,
                k_format: KV_INT8_G32,
                v_format: KV_INT8_G32,
                k_hi_offset: 0,
                scales_offset: 0,
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: 0,
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                #[cfg(feature = "native-cuda")]
                dormant: None,
                #[cfg(feature = "native-cuda")]
                cow: None,
            }),
        };
        let at = if n > 1 {
            At::Chunk { p0, sm_count: 1 }
        } else {
            At::Row {
                pos: self.pos_buf.range(0, 4)?,
                kv_len: self.kv_len_buf.range(0, 4)?,
                status: self.attn_status.range(0, 4)?,
            }
        };
        Ok((dims, rows, at))
    }

    fn attend_window(&self, slot: usize) -> Option<usize> {
        self.attn_slot_window.get(slot).copied().flatten()
    }

    fn gated_site(&self) -> Result<Gated<'_, Metal>, EngError> {
        let Some(g) = &self.gated else {
            return Err(EngError::BadRequest(format!(
                "{}: no gated hyper-connection site configured",
                self.family
            )));
        };
        Ok(Gated {
            branches: g.branches,
            hidden: self.hidden,
            rank: g.rank,
            eps: self.eps,
            input: &self.core.normed,
            gate: &g.gate,
            normed: &g.normed,
            low: &g.low,
            mix: &g.mix,
        })
    }

    fn gated_dtype(&self, half: walk::Half) -> Result<HyperDtype, EngError> {
        let Some(g) = &self.gated else {
            return Err(EngError::BadRequest(format!(
                "{}: no gated hyper-connection site configured",
                self.family
            )));
        };
        Ok(g.half_dtypes[half as usize])
    }

    fn dense(&self, n: usize) -> Result<(Join, ffn::Scratch<'_, Metal>), EngError> {
        let Some(inner) = self.dense_ff else {
            return Err(EngError::BadRequest(format!(
                "{}: no dense FFN scratch configured",
                self.family
            )));
        };
        Ok((self.ffn_join, self.make_ffn_scratch(inner, n, "dense FFN")?))
    }

    fn observe_routed(&self, visit: usize, n: usize) -> Result<(), EngError> {
        let (Some(heat), Some((dims, scratch))) = (&self.moe_heat, &self.moe) else {
            return Ok(());
        };
        let byte_len = n
            .checked_mul(dims.used)
            .and_then(|v| v.checked_mul(size_of::<i32>()))
            .ok_or_else(|| {
                EngError::BadRequest("metal_moe_heat: id byte length overflow".to_owned())
            })?;
        let ids = scratch.ids.range(0, byte_len)?;
        let mut frame = self.frame.borrow_mut();
        heat.record_visit(&mut frame, visit, n, ids)
    }

    fn routed_opt(
        &self,
        n: usize,
    ) -> Result<
        (
            (moe::Dims, Join),
            &moe::Scratch<MetalBuffer>,
            Option<ffn::Scratch<'_, Metal>>,
        ),
        EngError,
    > {
        let Some((dims, scratch)) = &self.moe else {
            return Err(EngError::BadRequest(format!(
                "{}: no routed MoE scratch configured",
                self.family
            )));
        };
        let shared = self
            .shared_ff
            .map(|inner| self.make_ffn_scratch(inner, n, "shared MoE FFN"))
            .transpose()?;
        Ok(((*dims, self.ffn_join), scratch, shared))
    }
}

/// [`TokenStepper`] adapter over [`MetalStepRunner`] for the shared [`SerialDecode`] executor.
pub(crate) struct MetalTokenStepper {
    runner: MetalStepRunner,
    fed: usize,
    /// Counts sequences that started at position 0 and full clears after a failure.
    generation: u64,
    /// A step failed since the last full clear: what the KV planes hold is unknown.
    failed: bool,
}

impl MetalTokenStepper {
    pub(crate) fn new(runner: MetalStepRunner) -> Self {
        Self {
            runner,
            fed: 0,
            generation: 0,
            failed: false,
        }
    }

    pub(crate) fn runner(&self) -> &MetalStepRunner {
        &self.runner
    }

    pub(crate) fn runner_mut(&mut self) -> &mut MetalStepRunner {
        &mut self.runner
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    pub(crate) fn set_restored_pos(&mut self, fed: usize) {
        self.fed = fed;
        self.failed = false;
        self.generation = self.generation.saturating_add(1);
    }

    pub(crate) fn mark_failed_after_clear(&mut self) {
        self.fed = 0;
        self.failed = true;
        self.generation = self.generation.saturating_add(1);
    }

    pub(crate) fn swap_part_state(
        &mut self,
        state: &mut State<MetalBuffer>,
        restore: &mut Option<RowStreamingReassembler>,
        ngram: &mut Option<MetalNgramState>,
        fed: &mut usize,
        generation: &mut u64,
        failed: &mut bool,
    ) -> Result<(), EngError> {
        if let Err(err) = self.runner.swap_state(state, restore, ngram) {
            self.failed = true;
            *failed = true;
            return Err(err);
        }
        std::mem::swap(&mut self.fed, fed);
        std::mem::swap(&mut self.generation, generation);
        std::mem::swap(&mut self.failed, failed);
        Ok(())
    }

    fn begin(&mut self) {
        if self.fed == 0 {
            self.generation += 1;
        }
    }

    fn checked<T>(&mut self, result: Result<T, EngError>) -> Result<T, EngError> {
        self.failed |= result.is_err();
        result
    }
}

impl TokenStepper for MetalTokenStepper {
    const OPERATION: &'static str = "metal step";

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        use crate::kernels::metal::resident::{
            gdn_delta::gdn_tiled_enabled,
            gguf_matvec::{MatvecDecodeMode, prefill_mma_enabled},
        };
        let runner = &self.runner;
        Some(super::metal_serve::metal_numerical_terms(
            runner.weights_hex(),
            runner.snapshot_shape(),
            runner.max_chunk,
            prefill_mma_enabled(),
            crate::kernels::metal::dense_gemm_mma_enabled(),
            MatvecDecodeMode::from_env() == MatvecDecodeMode::Scalar,
            runner.delta_dims.is_some().then(gdn_tiled_enabled),
        ))
    }

    /// Apple Metal paths await verified Mac runtime qualification for output constraints.
    fn enforces_output_constraints(&self) -> bool {
        false
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.begin();
        let res = self.runner.feed_tokens(tokens, self.fed);
        self.checked(res)?;
        self.fed += tokens.len();
        Ok(())
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.runner.resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.runner.set_forward_steer_effort(effort)
    }

    fn supports_embed_rows(&self) -> bool {
        self.runner.supports_embed_rows()
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
        let total = self.runner.validate_embed_rows(rows, row_width, self.fed)?;
        if total == 0 {
            return Ok(());
        }
        self.begin();
        let res = self.runner.feed_embed_rows_validated(rows, self.fed);
        self.checked(res)?;
        self.fed += total;
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.begin();
        let res = self.runner.decode_logits(token, self.fed);
        let out = self.checked(res)?;
        self.fed += 1;
        Ok(out)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.runner.vocab >= 2
    }

    fn compact_batch_size(&self) -> usize {
        self.runner.max_chunk.max(1)
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        if sampler_vocab < 2 || sampler_vocab > self.runner.vocab {
            return Err(EngError::BadRequest(format!(
                "score: sampler vocabulary {sampler_vocab} is outside 2..={}",
                self.runner.vocab
            )));
        }
        crate::family::scoring::check_compact_batch_bounds(
            self.runner.family,
            self.fed,
            self.runner.cache_rows,
            self.runner.vocab,
            inputs,
        )?;
        let piece = self.compact_batch_size();
        crate::family::scoring::score_compact_chunks(
            self,
            inputs,
            selected,
            sampler_vocab,
            piece,
            |this, tok, sel| {
                this.compact_row(tok, sel, sampler_vocab)?.ok_or_else(|| {
                    EngError::BadRequest("score: metal single row unavailable".to_owned())
                })
            },
            |this, ic, sc| {
                this.begin();
                let res = this
                    .runner
                    .run_compact_batch_chunk(ic, sc, this.fed, sampler_vocab);
                let rows = this.checked(res)?;
                this.fed += ic.len();
                Ok(rows)
            },
        )
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        crate::family::scoring::check_compact_row_token(
            self.runner.vocab,
            sampler_vocab,
            selected,
        )?;
        if usize::try_from(token)
            .ok()
            .is_none_or(|token_idx| token_idx >= self.runner.vocab)
        {
            return Err(EngError::BadRequest(format!(
                "score: input token {token} is outside the {}-id vocabulary",
                self.runner.vocab
            )));
        }
        if self.fed >= self.runner.cache_rows {
            return Err(EngError::BadRequest(format!(
                "{}: decode position {} exceeds cache_rows {}",
                self.runner.family, self.fed, self.runner.cache_rows
            )));
        }
        self.begin();
        let stepped = self
            .runner
            .run_compact_row_device(token, self.fed, selected, sampler_vocab);
        self.checked(stepped)?;
        self.fed += 1;
        let row = self.runner.tail.read_row_score(sampler_vocab);
        self.checked(row).map(Some)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        if (1..=self.runner.vocab).contains(&sampler_vocab)
            && self.fed < self.runner.cache_rows
            && (token as usize) < self.runner.vocab
        {
            if sampler.can_take_device_greedy(true, false) {
                self.begin();
                let stepped = self
                    .runner
                    .run_greedy_id_device(token, self.fed, sampler_vocab);
                self.checked(stepped)?;
                self.fed += 1;
                let picked = self.runner.tail.read_argmax(sampler_vocab);
                let picked = self.checked(picked)?;
                let accepted = sampler.accept_device_greedy(picked);
                self.checked(accepted)?;
                return Ok(picked);
            }
            if sampler.is_grammar_mask_active() {
                if sampler.can_shortlist_sample_masked(true)
                    && let Some(mask) = sampler.next_grammar_bitmask()?
                    && mask.vocab >= sampler_vocab
                    && mask.has_any_allowed_in(sampler_vocab)
                    && mask.as_words().len() >= sampler_vocab.div_ceil(32)
                {
                    let open_draw = !sampler.is_greedy() && sampler.params().top_k() == 0;
                    let inv_temp = if open_draw {
                        (1.0 / sampler.params().temperature()) as f32
                    } else {
                        1.0
                    };
                    self.begin();
                    let stepped = self.runner.run_shortlist_masked_device(
                        token,
                        self.fed,
                        sampler_vocab,
                        mask.as_words(),
                        open_draw,
                        inv_temp,
                    );
                    self.checked(stepped)?;
                    self.fed += 1;
                    let picked = if open_draw {
                        let read = self.runner.tail.read_shortlist_with_mass(sampler_vocab);
                        let (candidates, mass) = self.checked(read)?;
                        let logits_buf = &self.runner.core.logits;
                        sampler.sample_open_shortlist_masked(
                            &candidates,
                            sampler_vocab,
                            mass,
                            &mask,
                            || read_f32(logits_buf, sampler_vocab),
                        )
                    } else {
                        let read = self.runner.tail.read_shortlist(sampler_vocab);
                        let candidates = self.checked(read)?;
                        sampler.sample_shortlist_masked(&candidates, sampler_vocab)
                    };
                    let picked = self.checked(picked)?;
                    let observed = sampler.observe_external_token(picked);
                    self.checked(observed)?;
                    return Ok(picked);
                }
            } else if sampler.can_take_device_shortlist(SHORTLIST_K as u32) {
                let open_draw = sampler.open_draw_on_device();
                let inv_temp = (1.0 / sampler.params().temperature()) as f32;
                self.begin();
                let stepped = self.runner.run_shortlist_device(
                    token,
                    self.fed,
                    sampler_vocab,
                    open_draw,
                    inv_temp,
                );
                self.checked(stepped)?;
                self.fed += 1;
                let picked = if open_draw {
                    let read = self.runner.tail.read_shortlist_with_mass(sampler_vocab);
                    let (candidates, mass) = self.checked(read)?;
                    let logits_buf = &self.runner.core.logits;
                    sampler.sample_open_shortlist(&candidates, sampler_vocab, mass, || {
                        read_f32(logits_buf, sampler_vocab)
                    })
                } else {
                    let read = self.runner.tail.read_shortlist(sampler_vocab);
                    let candidates = self.checked(read)?;
                    sampler.sample_shortlist(&candidates, sampler_vocab)
                };
                let picked = self.checked(picked)?;
                if sampler.is_constrained() {
                    let observed = sampler.observe_external_token(picked);
                    self.checked(observed)?;
                }
                return Ok(picked);
            }
        }
        let logits = self.logits(token)?;
        let drawn = sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab);
        self.checked(drawn)
    }

    fn fed(&self) -> usize {
        self.fed
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        Some(self.runner.max_chunk.max(1))
    }

    fn reset(&mut self) -> Result<(), EngError> {
        if self.failed {
            self.runner.reset()?;
            self.generation += 1;
            self.failed = false;
        } else {
            let cleared = self.runner.reset_running();
            self.checked(cleared)?;
        }
        self.fed = 0;
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.runner.kept_bytes())
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let kept = self.runner.keep(self.fed);
        if !matches!(kept, Err(EngError::MemoryPlan(_))) {
            return self.checked(kept);
        }
        kept
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let put = self.runner.put_back(kept);
        if !matches!(put, Err(EngError::MemoryPlan(_))) {
            self.checked(put)?;
        } else {
            put?;
        }
        self.fed = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn supports_full_snapshot(&self) -> bool {
        self.runner.supports_full_kv_snapshot()
    }

    fn supports_streaming_disk_io(&self) -> bool {
        self.runner.snapshot_shape.extra_fixed.is_none()
            && self
                .runner
                .snapshot_shape
                .visits
                .iter()
                .all(|v| v.indexer.is_none())
    }

    fn export_snapshot(&mut self) -> Result<Option<StateSnapshot>, EngError> {
        if !self.runner.supports_full_kv_snapshot() {
            return Ok(None);
        }
        let res = self.runner.export_snapshot(self.fed).map(Some);
        self.checked(res)
    }

    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        let fed = snap.fed();
        let res = self.runner.import_snapshot(snap);
        self.checked(res)?;
        self.fed = fed;
        self.generation += 1;
        self.failed = false;
        Ok(())
    }

    fn warm_kept_from_snapshot(&mut self, snap: StateSnapshot) -> Result<Kept, EngError> {
        self.runner.warm_kept_from_snapshot(&snap)
    }

    fn export_sparse_slot(
        &mut self,
        skip_prefix_rows: usize,
    ) -> Result<Option<SparseSlotParts>, EngError> {
        self.runner.export_sparse_slot(self.fed, skip_prefix_rows)
    }

    fn begin_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        let res = self.runner.begin_streaming_restore(positions);
        self.checked(res)
    }

    fn place_streaming_chunk(&mut self, slab_offset: usize, bytes: &[u8]) -> Result<(), EngError> {
        let res = self.runner.place_streaming_chunk(slab_offset, bytes);
        self.checked(res)
    }

    fn finish_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
        let res = self.runner.finish_streaming_restore(positions);
        self.checked(res)?;
        self.fed = positions;
        self.generation += 1;
        self.failed = false;
        Ok(())
    }

    fn kv_dtype_label(&self) -> Option<String> {
        Some(self.runner.kv_format_tag().to_owned())
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.runner.moe_heat_counts()
    }

    fn apply_cassette_op(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        let outcome = self.runner.apply_cassette_op(op);
        if outcome.invalidated {
            self.generation = self.generation.saturating_add(1);
        }
        outcome
    }

    fn abort_streaming_restore(&mut self) {
        self.runner.abort_streaming_restore();
        self.fed = 0;
        self.generation += 1;
        self.failed = false;
    }

    fn try_direct_streaming_restore(
        &mut self,
        positions: usize,
        read: &mut dyn FnMut(&mut [crate::family::kv_disk::SlabTarget<'_>]) -> Result<(), bool>,
    ) -> Result<bool, bool> {
        match self.runner.try_direct_streaming_restore(positions, read) {
            Ok(true) => {
                self.fed = positions;
                self.generation += 1;
                self.failed = false;
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(removed) => {
                self.fed = 0;
                self.generation += 1;
                self.failed = false;
                Err(removed)
            }
        }
    }
}

#[cfg(test)]
impl MetalStepRunner {
    pub(super) fn open_gguf_qwen(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
    ) -> Result<Self, EngError> {
        Self::open_gguf_qwen_with_kv_format(path, cache_rows, max_chunk, KvFormat::F16)
    }

    pub(super) fn open_gguf_qwen_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        kv_format: KvFormat,
    ) -> Result<Self, EngError> {
        Self::open_gguf_routed_with_kv_format(
            path,
            cache_rows,
            max_chunk,
            crate::family::qwen::recipe::ROUTED_EXPERTS,
            kv_format,
            crate::family::qwen::recipe::routed_experts_with_override,
        )
    }

    pub(super) fn open_gguf_muse(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
    ) -> Result<Self, EngError> {
        Self::open_gguf_muse_with_kv_format(path, cache_rows, max_chunk, KvFormat::F16)
    }

    pub(super) fn open_gguf_muse_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        kv_format: KvFormat,
    ) -> Result<Self, EngError> {
        Self::open_gguf_hybrid_with_kv_format(
            path,
            cache_rows,
            max_chunk,
            kv_format,
            crate::family::muse_glimmer::metal_serve::hybrid_spec_from_mapped,
        )
    }

    pub(super) fn open_gguf_flint_with_kv_format(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        kv_format: KvFormat,
    ) -> Result<Self, EngError> {
        Self::open_gguf_hybrid_with_kv_format(
            path,
            cache_rows,
            max_chunk,
            kv_format,
            crate::family::flint::metal_serve::hybrid_spec_from_mapped,
        )
    }
}

#[cfg(test)]
mod host_kv_format_tests {
    use super::*;

    #[test]
    fn resolve_metal_step_kv_format_defaults_f16_accepts_q8_and_rejects_others() {
        assert_eq!(resolve_metal_step_kv_format(None).unwrap(), KvFormat::F16);
        assert_eq!(
            resolve_metal_step_kv_format(Some("")).unwrap(),
            KvFormat::F16
        );
        assert_eq!(
            resolve_metal_step_kv_format(Some("f16")).unwrap(),
            KvFormat::F16
        );
        assert_eq!(
            resolve_metal_step_kv_format(Some("q8")).unwrap(),
            KV_INT8_G32
        );
        assert_eq!(
            resolve_metal_step_kv_format(Some("int8")).unwrap(),
            KV_INT8_G32
        );
        assert_eq!(
            resolve_metal_step_kv_format(Some("int8-g32")).unwrap(),
            KV_INT8_G32
        );
        assert_eq!(metal_kv_format_tag(KvFormat::F16), "f16");
        assert_eq!(metal_kv_format_tag(KV_INT8_G32), "int8-g32");
        for bad in ["int4", "f32", "bogus", "q8/f16"] {
            assert!(
                resolve_metal_step_kv_format(Some(bad)).is_err(),
                "expected refusal for {bad:?}"
            );
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kernels::metal::MetalQuantType;
    use std::io::Write;
    use std::time::Instant;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_str_array(buf: &mut Vec<u8>, k: &str, vals: &[String]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            write_gguf_str(buf, s);
        }
    }

    fn write_kv_bool_array(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    }

    fn make_quant_bytes(quant: MetalQuantType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let row_bytes = quant.row_bytes(cols).expect("valid cols");
        let mut st = seed;
        let mut next = || -> u8 {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 24) as u8
        };
        let mut out = vec![0u8; rows * row_bytes];
        let n_blk = cols / quant.block_size();
        let blk_bytes = quant.block_bytes();
        for r in 0..rows {
            for b in 0..n_blk {
                let off = r * row_bytes + b * blk_bytes;
                let blk = &mut out[off..off + blk_bytes];
                for byte in blk.iter_mut() {
                    *byte = next();
                }
                let d =
                    f16::from_f32((((r * 13 + b * 7 + seed as usize) % 19) as f32 - 9.0) * 0.004);
                let dmin =
                    f16::from_f32((((r * 11 + b * 5 + seed as usize) % 13) as f32 + 1.0) * 0.002);
                match quant {
                    MetalQuantType::Q80 | MetalQuantType::Q40 | MetalQuantType::Q50 => {
                        blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    }
                    MetalQuantType::Q4K | MetalQuantType::Q5K => {
                        blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                        blk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
                    }
                    MetalQuantType::Q6K => {
                        blk[208..210].copy_from_slice(&d.to_bits().to_le_bytes());
                    }
                    MetalQuantType::Mxfp4 => {
                        blk[0] = (120 + ((r * 13 + b * 7 + seed as usize) % 11)) as u8;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn write_synthetic_qwen35moe_gguf(path: &Path) {
        write_synthetic_qwen35moe_gguf_with_ctx(path, 1024);
    }

    pub(crate) fn write_synthetic_qwen35moe_gguf_with_ctx(path: &Path, ctx_len: u32) {
        let hidden = 256usize;
        let ff = 256usize;
        let vocab = 64usize;
        let experts = 4usize;
        let used = 2usize;
        let head_dim = 64usize;
        let hq = 4usize;
        let hkv = 2usize;
        let kh = 1usize;
        let vh = 2usize;
        let kd = 128usize;
        let conv_k = 4usize;
        let conv_dim = (2 * kh + vh) * kd;

        struct TensorSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let add_f32 = |ts: &mut Vec<TensorSpec>, name: String, dims: Vec<u64>, vals: &[f32]| {
            ts.push(TensorSpec {
                name,
                dims,
                ggml_type: 0, // F32
                data: f32_bytes(vals),
            });
        };
        let add_q = |ts: &mut Vec<TensorSpec>,
                     name: String,
                     dims: Vec<u64>,
                     quant: MetalQuantType,
                     seed: u64| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            let ggml_type = match quant {
                MetalQuantType::Q40 => 2,
                MetalQuantType::Q50 => 6,
                MetalQuantType::Q80 => 8,
                MetalQuantType::Q4K => 12,
                MetalQuantType::Q5K => 13,
                MetalQuantType::Q6K => 14,
                MetalQuantType::Mxfp4 => 39,
            };
            ts.push(TensorSpec {
                name,
                dims,
                ggml_type,
                data: make_quant_bytes(quant, rows, cols, seed),
            });
        };

        add_q(
            &mut tensors,
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            MetalQuantType::Q4K,
            11,
        );
        add_q(
            &mut tensors,
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            MetalQuantType::Q6K,
            12,
        );
        let ones_h: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
        add_f32(
            &mut tensors,
            "output_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );

        // blk.0: DeltaNet (split inputs) + Softmax MoE.
        add_f32(
            &mut tensors,
            "blk.0.attn_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );
        add_f32(
            &mut tensors,
            "blk.0.post_attention_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );
        add_q(
            &mut tensors,
            "blk.0.attn_qkv.weight".into(),
            vec![hidden as u64, conv_dim as u64],
            MetalQuantType::Q80,
            101,
        );
        add_q(
            &mut tensors,
            "blk.0.attn_gate.weight".into(),
            vec![hidden as u64, (vh * kd) as u64],
            MetalQuantType::Q80,
            102,
        );
        add_q(
            &mut tensors,
            "blk.0.ssm_beta.weight".into(),
            vec![hidden as u64, vh as u64],
            MetalQuantType::Q80,
            103,
        );
        add_q(
            &mut tensors,
            "blk.0.ssm_alpha.weight".into(),
            vec![hidden as u64, vh as u64],
            MetalQuantType::Q80,
            104,
        );
        add_q(
            &mut tensors,
            "blk.0.ssm_out.weight".into(),
            vec![(vh * kd) as u64, hidden as u64],
            MetalQuantType::Q80,
            105,
        );
        let conv_w: Vec<f32> = (0..conv_dim * conv_k)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.04)
            .collect();
        add_f32(
            &mut tensors,
            "blk.0.ssm_conv1d.weight".into(),
            vec![conv_k as u64, conv_dim as u64],
            &conv_w,
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_a".into(),
            vec![vh as u64],
            &[-0.45, -0.75],
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_dt.bias".into(),
            vec![vh as u64],
            &[0.15, -0.20],
        );
        let norm_kd: Vec<f32> = (0..kd).map(|i| 0.95 + (i % 5) as f32 * 0.02).collect();
        add_f32(
            &mut tensors,
            "blk.0.ssm_norm.weight".into(),
            vec![kd as u64],
            &norm_kd,
        );

        // blk.1: Rotary GQA + Softmax MoE.
        add_f32(
            &mut tensors,
            "blk.1.attn_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );
        add_f32(
            &mut tensors,
            "blk.1.post_attention_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );
        add_q(
            &mut tensors,
            "blk.1.attn_q.weight".into(),
            vec![hidden as u64, (hq * 2 * head_dim) as u64],
            MetalQuantType::Q80,
            201,
        );
        add_q(
            &mut tensors,
            "blk.1.attn_k.weight".into(),
            vec![hidden as u64, (hkv * head_dim) as u64],
            MetalQuantType::Q80,
            202,
        );
        add_q(
            &mut tensors,
            "blk.1.attn_v.weight".into(),
            vec![hidden as u64, (hkv * head_dim) as u64],
            MetalQuantType::Q80,
            203,
        );
        add_q(
            &mut tensors,
            "blk.1.attn_output.weight".into(),
            vec![(hq * head_dim) as u64, hidden as u64],
            MetalQuantType::Q80,
            204,
        );
        let qk_norm: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect();
        add_f32(
            &mut tensors,
            "blk.1.attn_q_norm.weight".into(),
            vec![head_dim as u64],
            &qk_norm,
        );
        add_f32(
            &mut tensors,
            "blk.1.attn_k_norm.weight".into(),
            vec![head_dim as u64],
            &qk_norm,
        );

        for (idx, stem) in ["blk.0", "blk.1"].into_iter().enumerate() {
            let base = 300 + (idx as u64) * 20;
            let router_w: Vec<f32> = (0..experts * hidden)
                .map(|i| (((i * 19 + idx * 13 + 5) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let sh_gate: Vec<f32> = (0..hidden)
                .map(|i| (((i * 17 + idx * 7 + 3) % 19) as f32 - 9.0) * 0.04)
                .collect();
            add_f32(
                &mut tensors,
                format!("{stem}.ffn_gate_inp.weight"),
                vec![hidden as u64, experts as u64],
                &router_w,
            );
            add_f32(
                &mut tensors,
                format!("{stem}.ffn_gate_inp_shexp.weight"),
                vec![hidden as u64],
                &sh_gate,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_gate_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                MetalQuantType::Q4K,
                base + 1,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_up_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                MetalQuantType::Q4K,
                base + 2,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_down_exps.weight"),
                vec![ff as u64, hidden as u64, experts as u64],
                MetalQuantType::Q4K,
                base + 3,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_gate_shexp.weight"),
                vec![hidden as u64, ff as u64],
                MetalQuantType::Q80,
                base + 4,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_up_shexp.weight"),
                vec![hidden as u64, ff as u64],
                MetalQuantType::Q80,
                base + 5,
            );
            add_q(
                &mut tensors,
                format!("{stem}.ffn_down_shexp.weight"),
                vec![ff as u64, hidden as u64],
                MetalQuantType::Q80,
                base + 6,
            );
        }

        let tokens: Vec<String> = (0..vocab).map(|i| format!("tok_{i}")).collect();
        let mut kv = Vec::new();
        let kv_count = 21u64;
        write_kv_str(&mut kv, "general.architecture", "qwen35moe");
        write_kv_u32(&mut kv, "general.alignment", 32);
        write_kv_u32(&mut kv, "general.file_type", 7);
        write_kv_u32(&mut kv, "qwen35moe.block_count", 2);
        write_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 2);
        write_kv_u32(&mut kv, "qwen35moe.context_length", ctx_len);
        write_kv_u32(&mut kv, "qwen35moe.embedding_length", hidden as u32);
        write_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", ff as u32);
        write_kv_u32(
            &mut kv,
            "qwen35moe.expert_shared_feed_forward_length",
            ff as u32,
        );
        write_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32);
        write_kv_u32(&mut kv, "qwen35moe.expert_used_count", used as u32);
        write_kv_u32(&mut kv, "qwen35moe.attention.head_count", hq as u32);
        write_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", hkv as u32);
        write_kv_u32(&mut kv, "qwen35moe.attention.key_length", head_dim as u32);
        write_kv_u32(&mut kv, "qwen35moe.attention.value_length", head_dim as u32);
        write_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_u32(&mut kv, "qwen35moe.ssm.group_count", kh as u32);
        write_kv_u32(&mut kv, "qwen35moe.ssm.state_size", kd as u32);
        write_kv_u32(&mut kv, "qwen35moe.ssm.time_step_rank", vh as u32);
        write_kv_u32(&mut kv, "qwen35moe.ssm.inner_size", (vh * kd) as u32);
        write_kv_u32(&mut kv, "qwen35moe.ssm.conv_kernel", conv_k as u32);
        // Add rope + tokens metadata (update kv_count below).
        let mut kv2 = kv;
        write_kv_u32(&mut kv2, "qwen35moe.rope.dimension_count", 32);
        write_kv_f32(&mut kv2, "qwen35moe.rope.freq_base", 10_000.0);
        write_kv_str_array(&mut kv2, "tokenizer.ggml.tokens", &tokens);
        let total_kv = kv_count + 3;

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&total_kv.to_le_bytes());
        header.extend_from_slice(&kv2);

        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            let padded = (t.data.len() as u64).next_multiple_of(32);
            data_off += padded;
        }
        let header_padded = header.len().next_multiple_of(32);
        header.resize(header_padded, 0);

        let mut file = std::fs::File::create(path).expect("create synthetic gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        // Pad to at least 2 pages so WeightMap::open maps whole pages cleanly.
        let min_len = 65_536usize;
        let cur_len = header.len() + data_off as usize;
        if cur_len < min_len {
            file.write_all(&vec![0u8; min_len - cur_len])
                .expect("write page pad");
        }
        file.flush().expect("flush synthetic gguf");
    }

    #[test]
    fn metal_runner_opens_synthetic_qwen_gguf_and_matches_decode_prefill() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen35moe.gguf");
        write_synthetic_qwen35moe_gguf(&path);

        let mut runner = MetalStepRunner::open_gguf_qwen(&path, 16, 4).expect("open_gguf_qwen");
        assert_eq!(runner.vocab(), 64);
        assert_eq!(runner.hidden(), 256);
        assert_eq!(runner.cache_rows(), 16);

        let prompt = [3u32, 17, 42, 9];
        // Path A: token-by-token sequential decode.
        let mut seq_last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            seq_last = runner.decode_logits(tok, pos).expect("seq decode");
        }

        // Path B: reset, chunk prefill first 3 tokens, decode 4th token via MetalTokenStepper.
        runner.reset().expect("reset");
        let mut stepper = MetalTokenStepper::new(runner);
        stepper.feed_rows(&prompt[..3]).expect("stepper feed_rows");
        assert_eq!(stepper.fed(), 3);
        let prefill_last = stepper.logits(prompt[3]).expect("stepper logits");
        assert_eq!(stepper.fed(), 4);

        let mut max_diff = 0.0f32;
        for (&a, &b) in prefill_last.iter().zip(&seq_last) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff <= 5e-4,
            "prefill+decode vs sequential decode max_diff={max_diff}"
        );
        stepper.reset().expect("stepper reset");
        assert_eq!(stepper.fed(), 0);

        // Resident tail-reduction parity on MetalTokenStepper: decode_greedy (8+4 B), compact_row
        // (60 B), greedy next_token (8 B after margin latch), bounded top_k=5 (176 B), and open
        // top_k=0 (240 B with mass certificate) must match host references on identical inputs.
        use crate::family::sampler::SamplingParams;
        use crate::family::scoring::{float_within, score_row};

        let vocab = stepper.runner.vocab();
        let host_logits = stepper.logits(prompt[0]).expect("host ref logits");
        let (host_best_id, host_best_val) = host_logits.iter().enumerate().fold(
            (0usize, f32::NEG_INFINITY),
            |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            },
        );
        stepper.reset().expect("reset greedy");
        let (gpu_best_id, gpu_best_val) = stepper
            .runner
            .decode_greedy(prompt[0], 0)
            .expect("decode_greedy");
        assert_eq!(gpu_best_id, host_best_id as u32);
        assert_eq!(gpu_best_val.to_bits(), host_best_val.to_bits());

        // compact_row (60 B) matches host score_row (and enables include_prompt_logprobs).
        assert!(stepper.supports_compact_scoring());
        stepper.reset().expect("reset compact");
        assert!(matches!(
            stepper.compact_row(prompt[0], vocab as u32, vocab),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(stepper.fed(), 0, "pre-step refusal must not advance fed");
        let got_score = stepper
            .compact_row(prompt[0], 7, vocab)
            .expect("compact_row ok")
            .expect("compact_row Some")
            .into_token_score(0, 7, 5)
            .expect("into_token_score");
        let want_score = score_row(0, &host_logits, vocab, 7, 5).expect("host score_row");
        assert_eq!(got_score.argmax, want_score.argmax);
        assert_eq!(got_score.runner_up, want_score.runner_up);
        assert!(float_within(got_score.logprob, want_score.logprob, 1e-5));
        assert!(float_within(got_score.entropy, want_score.entropy, 1e-5));
        assert!(float_within(got_score.margin, want_score.margin, 1e-5));
        assert_eq!(got_score.top_logprobs.len(), want_score.top_logprobs.len());
        for (g, w) in got_score.top_logprobs.iter().zip(&want_score.top_logprobs) {
            assert_eq!(g.token, w.token);
            assert!(float_within(g.logprob, w.logprob, 1e-5));
        }

        // Batched compact_rows_batch matches serial compact_row (including top entries, 1-token
        // tail, and strided sampler_vocab < vocab) and preserves KV/recurrent state.
        let mut tail_prompt = prompt.to_vec();
        tail_prompt.push(prompt[0]);
        let batch_selected: Vec<u32> = (0..tail_prompt.len())
            .map(|i| ((i * 7 + 3) % (vocab - 4)) as u32)
            .collect();
        for sv in [vocab, vocab - 4] {
            stepper.reset().expect("reset serial score ref");
            let serial_rows: Vec<CompactRow> = tail_prompt
                .iter()
                .zip(&batch_selected)
                .map(|(&tok, &sel)| {
                    stepper
                        .compact_row(tok, sel, sv)
                        .expect("serial compact_row ok")
                        .expect("serial compact_row Some")
                })
                .collect();
            let serial_next = stepper.logits(prompt[0]).expect("serial next logits");
            stepper.reset().expect("reset batch score");
            let batch_rows = stepper
                .compact_rows_batch(&tail_prompt, &batch_selected, sv)
                .expect("compact_rows_batch ok")
                .expect("compact_rows_batch Some");
            assert_eq!(batch_rows.len(), serial_rows.len());
            assert_eq!(stepper.fed(), tail_prompt.len());
            for (idx, (g, w)) in batch_rows.iter().zip(&serial_rows).enumerate() {
                assert_eq!(g.argmax, w.argmax, "sv={sv} batch argmax row {idx}");
                assert_eq!(
                    g.runner_up, w.runner_up,
                    "sv={sv} batch runner_up row {idx}"
                );
                assert!(float_within(g.selected_logprob, w.selected_logprob, 1e-4));
                assert!(float_within(g.entropy, w.entropy, 1e-4));
                assert!(float_within(g.margin, w.margin, 1e-4));
                assert_eq!(g.top.len(), w.top.len(), "sv={sv} batch top len row {idx}");
                for (gt, wt) in g.top.iter().zip(&w.top) {
                    assert_eq!(gt.token, wt.token, "sv={sv} batch top token row {idx}");
                    assert!(float_within(gt.logprob, wt.logprob, 1e-4));
                }
            }
            let batch_next = stepper.logits(prompt[0]).expect("batch next logits");
            let next_diff = batch_next
                .iter()
                .zip(&serial_next)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                next_diff <= 1e-3,
                "sv={sv} compact_rows_batch changed subsequent decode state: max_diff={next_diff}"
            );
        }

        // Greedy next_token latches margin on token 0, then runs 8 B device argmax on tokens 1..=2.
        let mut s_ref = Sampler::new(SamplingParams::greedy(), 17);
        let mut ref_seq = Vec::new();
        stepper.reset().expect("reset greedy ref");
        let mut ref_tok = prompt[0];
        for _ in 0..3 {
            let row = stepper.logits(ref_tok).expect("ref logits");
            ref_tok = sample_logits("cpu ref", &row, &mut s_ref, vocab).expect("ref greedy draw");
            ref_seq.push(ref_tok);
        }
        let mut s_gpu = Sampler::new(SamplingParams::greedy(), 17);
        let mut gpu_seq = Vec::new();
        stepper.reset().expect("reset greedy stepper");
        let mut gpu_tok = prompt[0];
        for _ in 0..3 {
            gpu_tok = stepper
                .next_token(gpu_tok, &mut s_gpu, vocab)
                .expect("gpu greedy next_token");
            gpu_seq.push(gpu_tok);
        }
        assert_eq!(gpu_seq, ref_seq);
        assert_eq!(s_gpu.first_top2_margin(), s_ref.first_top2_margin());

        // Verify exact parity for bounded top_k=5 (176 B), open top_k=0 (240 B), and top_k=21
        // host fallthrough (including RNG state equality and open_draws counter increment).
        for (top_k, expect_open_draw) in [(5, false), (0, true), (21, false)] {
            let params = SamplingParams::new(0.8, 1.0, top_k).expect("sampling params");
            stepper.reset().expect("reset sampled stepper");
            let mut s_dev = Sampler::new(params, 1234);
            let mut s_cpu = Sampler::new(params, 1234);
            let draws_before = crate::family::sampler::open_draws::counts().0;
            let dev_tok = stepper
                .next_token(prompt[0], &mut s_dev, vocab)
                .expect("device shortlist next_token");
            let draws_after = crate::family::sampler::open_draws::counts().0;
            if expect_open_draw {
                assert!(
                    draws_after > draws_before,
                    "top_k=0 must route through open_draws device shortlist"
                );
            }
            let cpu_tok =
                sample_logits("cpu ref", &host_logits, &mut s_cpu, vocab).expect("host ref draw");
            assert_eq!(dev_tok, cpu_tok, "params={params:?}");
            assert_eq!(
                s_dev.rng_state(),
                s_cpu.rng_state(),
                "rng params={params:?}"
            );
            assert_eq!(s_dev.first_top2_margin(), s_cpu.first_top2_margin());
        }
    }

    fn write_synthetic_mellum_gguf(path: &Path) {
        write_synthetic_mellum_gguf_with_arch_and_ctx(path, Some("mellum"), 1024);
    }

    fn write_synthetic_mellum_gguf_with_arch(path: &Path, arch: Option<&str>) {
        write_synthetic_mellum_gguf_with_arch_and_ctx(path, arch, 1024);
    }

    pub(crate) fn write_synthetic_mellum_gguf_with_arch_and_ctx(
        path: &Path,
        arch: Option<&str>,
        ctx_len: u32,
    ) {
        let hidden = 256usize;
        let ff = 256usize;
        let vocab = 64usize;
        let experts = 4usize;
        let used = 2usize;
        let head_dim = 128usize;
        let hq = 4usize;
        let hkv = 2usize;

        struct TensorSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let add_f32 = |ts: &mut Vec<TensorSpec>, name: String, dims: Vec<u64>, vals: &[f32]| {
            ts.push(TensorSpec {
                name,
                dims,
                ggml_type: 0,
                data: f32_bytes(vals),
            });
        };
        let add_q8 = |ts: &mut Vec<TensorSpec>, name: String, dims: Vec<u64>, seed: u64| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            ts.push(TensorSpec {
                name,
                dims,
                ggml_type: 8, // Q8_0
                data: make_quant_bytes(MetalQuantType::Q80, rows, cols, seed),
            });
        };

        add_q8(
            &mut tensors,
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            31,
        );
        add_q8(
            &mut tensors,
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            32,
        );
        let ones_h: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
        let qk_norm: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect();
        add_f32(
            &mut tensors,
            "output_norm.weight".into(),
            vec![hidden as u64],
            &ones_h,
        );

        for idx in 0..2usize {
            let stem = format!("blk.{idx}");
            let base = 400 + (idx as u64) * 20;
            add_f32(
                &mut tensors,
                format!("{stem}.attn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_f32(
                &mut tensors,
                format!("{stem}.ffn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.attn_q.weight"),
                vec![hidden as u64, (hq * head_dim) as u64],
                base + 1,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.attn_k.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 2,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.attn_v.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 3,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.attn_output.weight"),
                vec![(hq * head_dim) as u64, hidden as u64],
                base + 4,
            );
            add_f32(
                &mut tensors,
                format!("{stem}.attn_q_norm.weight"),
                vec![head_dim as u64],
                &qk_norm,
            );
            add_f32(
                &mut tensors,
                format!("{stem}.attn_k_norm.weight"),
                vec![head_dim as u64],
                &qk_norm,
            );
            let router_w: Vec<f32> = (0..experts * hidden)
                .map(|i| (((i * 19 + idx * 13 + 5) % 23) as f32 - 11.0) * 0.05)
                .collect();
            add_f32(
                &mut tensors,
                format!("{stem}.ffn_gate_inp.weight"),
                vec![hidden as u64, experts as u64],
                &router_w,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.ffn_gate_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                base + 5,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.ffn_up_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                base + 6,
            );
            add_q8(
                &mut tensors,
                format!("{stem}.ffn_down_exps.weight"),
                vec![ff as u64, hidden as u64, experts as u64],
                base + 7,
            );
        }

        let tokens: Vec<String> = (0..vocab).map(|i| format!("tok_{i}")).collect();
        let mut kv = Vec::new();
        let mut total_kv = 20u64;
        if let Some(arch) = arch {
            write_kv_str(&mut kv, "general.architecture", arch);
            total_kv += 1;
        }
        write_kv_u32(&mut kv, "general.alignment", 32);
        write_kv_u32(&mut kv, "mellum.block_count", 2);
        write_kv_u32(&mut kv, "mellum.context_length", ctx_len);
        write_kv_u32(&mut kv, "mellum.embedding_length", hidden as u32);
        write_kv_u32(&mut kv, "mellum.expert_feed_forward_length", ff as u32);
        write_kv_u32(&mut kv, "mellum.expert_count", experts as u32);
        write_kv_u32(&mut kv, "mellum.expert_used_count", used as u32);
        write_kv_u32(&mut kv, "mellum.attention.head_count", hq as u32);
        write_kv_u32(&mut kv, "mellum.attention.head_count_kv", hkv as u32);
        write_kv_u32(&mut kv, "mellum.attention.key_length", head_dim as u32);
        write_kv_u32(&mut kv, "mellum.attention.value_length", head_dim as u32);
        write_kv_f32(&mut kv, "mellum.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_u32(&mut kv, "mellum.attention.sliding_window", 3);
        // sliding_window_pattern: [true, false] (bool array elem_type = 7)
        write_gguf_str(&mut kv, "mellum.attention.sliding_window_pattern");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&7u32.to_le_bytes());
        kv.extend_from_slice(&2u64.to_le_bytes());
        kv.extend_from_slice(&[1u8, 0u8]);
        write_kv_str(&mut kv, "mellum.rope.scaling.type", "yarn");
        write_kv_f32(&mut kv, "mellum.rope.scaling.factor", 16.0);
        write_kv_u32(&mut kv, "mellum.rope.scaling.original_context_length", 64);
        write_kv_f32(&mut kv, "mellum.rope.freq_base", 500_000.0);
        write_kv_f32(&mut kv, "mellum.rope.freq_base_swa", 500_000.0);
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&total_kv.to_le_bytes());
        header.extend_from_slice(&kv);

        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            let padded = (t.data.len() as u64).next_multiple_of(32);
            data_off += padded;
        }
        let header_padded = header.len().next_multiple_of(32);
        header.resize(header_padded, 0);

        let mut file = std::fs::File::create(path).expect("create synthetic mellum gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        let min_len = 65_536usize;
        let cur_len = header.len() + data_off as usize;
        if cur_len < min_len {
            file.write_all(&vec![0u8; min_len - cur_len])
                .expect("write page pad");
        }
        file.flush().expect("flush synthetic mellum gguf");
    }

    #[test]
    fn metal_runner_opens_synthetic_mellum_gguf_and_matches_decode_prefill() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mellum.gguf");
        write_synthetic_mellum_gguf(&path);

        let mut runner = MetalStepRunner::open_gguf_mellum(&path, 16, 4).expect("open_gguf_mellum");
        assert_eq!(runner.vocab(), 64);
        assert_eq!(runner.hidden(), 256);
        assert_eq!(runner.cache_rows(), 16);

        // 6 tokens crosses the sliding window of 3 on layer 0 and tests full YaRN on layer 1.
        let prompt = [5u32, 12, 29, 44, 7, 19];
        let mut seq_last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            seq_last = runner.decode_logits(tok, pos).expect("mellum seq decode");
        }

        runner.reset().expect("reset");
        let mut stepper = MetalTokenStepper::new(runner);
        stepper.feed_rows(&prompt[..5]).expect("mellum feed_rows");
        assert_eq!(stepper.fed(), 5);
        let prefill_last = stepper.logits(prompt[5]).expect("mellum logits");
        assert_eq!(stepper.fed(), 6);

        let mut max_diff = 0.0f32;
        for (&a, &b) in prefill_last.iter().zip(&seq_last) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff <= 5e-4,
            "mellum prefill+decode vs sequential decode max_diff={max_diff}"
        );
    }

    #[test]
    fn open_gguf_mellum_rejects_wrong_and_missing_architecture() {
        let dir = tempfile::tempdir().expect("tempdir");

        let wrong_path = dir.path().join("wrong-arch.gguf");
        write_synthetic_mellum_gguf_with_arch(&wrong_path, Some("llama"));
        let err = match MetalStepRunner::open_gguf_mellum(&wrong_path, 16, 4) {
            Ok(_) => panic!("expected wrong architecture to be rejected"),
            Err(err) => err,
        };
        let EngError::Checkpoint(msg) = err else {
            panic!("expected EngError::Checkpoint, got {err:?}");
        };
        assert!(
            msg.contains("mellum:")
                && msg.contains("general.architecture")
                && msg.contains("\"llama\"")
                && msg.contains("\"mellum\""),
            "unexpected error message: {msg}"
        );

        let missing_path = dir.path().join("missing-arch.gguf");
        write_synthetic_mellum_gguf_with_arch(&missing_path, None);
        let err = match MetalStepRunner::open_gguf_mellum(&missing_path, 16, 4) {
            Ok(_) => panic!("expected missing architecture to be rejected"),
            Err(err) => err,
        };
        let EngError::Checkpoint(msg) = err else {
            panic!("expected EngError::Checkpoint, got {err:?}");
        };
        assert!(
            msg.contains("mellum:")
                && msg.contains("general.architecture")
                && msg.contains("missing"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn metal_token_stepper_warm_restore_matches_cold_and_enforces_generation() {
        use crate::family::executor::{ExecutorOps, SerialDecode};
        use crate::family::session::{DecodeSession, SaveKind};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen-reuse.gguf");
        write_synthetic_qwen35moe_gguf(&path);

        let runner = MetalStepRunner::open_gguf_qwen(&path, 16, 4).expect("open_gguf_qwen");
        let vocab = runner.vocab();
        let mut stepper = MetalTokenStepper::new(runner);
        assert!(stepper.kept_bytes().expect("kept_bytes") > 0);
        assert_eq!(stepper.kept_generation(), 0);

        // Cold reference: feed [1, 2, 3, 4], then [5, 6], then decode logits at token 7.
        let prefix = [1u32, 2, 3, 4];
        let suffix = [5u32, 6];
        let query = 7u32;
        stepper.feed_rows(&prefix).expect("cold prefix");
        assert_eq!(stepper.kept_generation(), 1);
        let kept = stepper.keep().expect("keep at pos 4");
        assert_eq!(kept.rows, 4);
        assert_eq!(kept.bytes(), stepper.kept_bytes().unwrap());

        stepper.feed_rows(&suffix).expect("cold suffix");
        let cold_logits = stepper.logits(query).expect("cold logits");
        assert_eq!(stepper.fed(), 7);
        assert_eq!(stepper.kept_generation(), 1);

        // Soft reset preserves KV cache and generation; put_back restores DeltaNet at pos 4.
        stepper.reset().expect("soft reset");
        assert_eq!(stepper.fed(), 0);
        assert_eq!(stepper.kept_generation(), 1, "soft reset keeps generation");

        let epoch_before = stepper.runner.state.epoch();
        stepper.put_back(&kept).expect("put_back at pos 4");
        assert_eq!(stepper.fed(), 4);
        assert_eq!(
            stepper.runner.state.epoch(),
            epoch_before + 1,
            "a Metal write-back advances the session-state epoch"
        );
        // Diverge after pos 4 first to prove suffix rows are cleanly overwritten on restore.
        stepper.feed_rows(&[31, 32, 33]).expect("divergent tail");
        stepper.reset().expect("reset after divergent tail");
        assert_eq!(stepper.kept_generation(), 1);
        stepper.put_back(&kept).expect("second put_back");
        assert_eq!(stepper.fed(), 4);
        stepper.feed_rows(&suffix).expect("warm suffix");
        let warm_logits = stepper.logits(query).expect("warm logits");
        assert_eq!(
            warm_logits, cold_logits,
            "warm restore + suffix must match uninterrupted cold logits bit-for-bit"
        );

        // Shape and depth refusals fail before mutating stepper state.
        let mut bad_depth = Kept {
            rows: 99,
            parts: kept.parts.clone(),
        };
        assert!(stepper.put_back(&bad_depth).is_err());
        bad_depth.rows = 4;
        bad_depth.parts[0].pop();
        assert!(stepper.put_back(&bad_depth).is_err());
        // Failure latches a full reset + generation bump on next reset.
        stepper.reset().expect("full reset after error");
        assert_eq!(stepper.kept_generation(), 2);

        // End-to-end SerialDecode::with_reuse save + restore round-trip on Metal.
        let mut exec =
            SerialDecode::new(stepper, vec![], vocab, 15).with_reuse(4, Some(64 << 20), |_| Ok(()));
        let mut session = DecodeSession::default();
        exec.prefill(&mut session, &prefix).expect("prefill prefix");
        assert!(
            exec.save_prefix(&session, &prefix, SaveKind::Tip)
                .expect("save prefix"),
            "lattice-aligned prefix saves on Metal"
        );
        exec.reset(&mut session).expect("session reset");
        let restored = exec
            .restore_prefix_under(&mut session, &[1, 2, 3, 4, 5, 6, 7], 7)
            .expect("restore prefix");
        assert_eq!(restored, 4, "restores 4-token prefix from Metal state");
        // Overwriting pos 0 with a different prompt bumps generation and invalidates old prefix.
        exec.reset(&mut session).expect("reset before unrelated");
        exec.prefill(&mut session, &[9, 10, 11, 12])
            .expect("unrelated prompt");
        exec.reset(&mut session).expect("reset after unrelated");
        assert_eq!(
            exec.restore_prefix_under(&mut session, &[1, 2, 3, 4, 5, 6, 7], 7)
                .expect("restore after overwrite"),
            0,
            "overwriting pos 0 invalidates prior kept generation"
        );
    }

    #[test]
    #[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
    fn metal_qwen36_35b_live_prefill_decode_and_timing() {
        let default_path = std::env::var("HOME")
            .map(|h| format!("{h}/fifi/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q4_K_M.gguf"))
            .unwrap_or_default();
        let path_str = std::env::var("METAL_Q36_GGUF").unwrap_or(default_path);
        let path = Path::new(&path_str);

        let t0 = Instant::now();
        let mut runner =
            MetalStepRunner::open_gguf_qwen(path, 2048, 16).expect("open Qwen3.6-35B-A3B on Metal");
        let load_s = t0.elapsed().as_secs_f64();
        println!(
            "loaded Qwen3.6-35B-A3B on Metal in {load_s:.2}s (vocab={}, hidden={}, cache_rows={})",
            runner.vocab(),
            runner.hidden(),
            runner.cache_rows()
        );

        // Prompt: "The capital of France is" in Qwen3.6 248k GGUF tokenizer IDs:
        // [760 ("The"), 6511 (" capital"), 314 (" of"), 9338 (" France"), 369 (" is")]
        // Expected next greedy token: 11751 (" Paris")
        let prompt = [760u32, 6511, 314, 9338, 369];

        // Warmup + prefill timing
        let t_prefill = Instant::now();
        runner
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("prefill prompt");
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::new();
        let mut tok = *prompt.last().unwrap();
        let mut pos = prompt.len() - 1;
        let t_first = Instant::now();
        let (first_id, first_logit) = runner.decode_greedy(tok, pos).expect("first decode");
        let first_ms = t_first.elapsed().as_secs_f64() * 1000.0;
        generated.push(first_id);
        tok = first_id;
        pos += 1;

        let decode_steps = 15usize;
        let t_dec = Instant::now();
        for _ in 0..decode_steps {
            let (next_id, _logit) = runner.decode_greedy(tok, pos).expect("decode step");
            generated.push(next_id);
            tok = next_id;
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let tok_per_s = (decode_steps as f64) / dec_s;
        println!(
            "METAL_Q36_LIVE prefill_ms={prefill_ms:.1} first_decode_ms={first_ms:.1} \
             first_id={first_id} first_logit={first_logit:.4} decode_tok_s={tok_per_s:.2} \
             generated_ids={generated:?}"
        );
        assert_eq!(
            first_id, 11751,
            "expected ' Paris' (11751) after 'The capital of France is', got {first_id}"
        );

        // Parity check: reset and decode the prompt token-by-token; compare logits at prompt end.
        runner.reset().expect("reset for parity");
        let mut seq_logits = Vec::new();
        for (p, &t) in prompt.iter().enumerate() {
            seq_logits = runner.decode_logits(t, p).expect("seq decode");
        }
        let (seq_best, _) =
            seq_logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
        println!("METAL_Q36_PARITY prefill_first_id={first_id} seq_first_id={seq_best}");
        assert_eq!(
            first_id as usize, seq_best,
            "prefill+decode top-1 must match token-by-token decode"
        );
    }

    fn verify_metal_streaming_disk_restart_and_fork(
        label: &'static str,
        open_runner: impl Fn() -> MetalStepRunner,
    ) {
        use crate::family::executor::{ExecutorOps, SerialDecode};
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
        use crate::family::step::state_disk::open_serial_disk_tier_framed_row_major;

        let dir = tempfile::tempdir().expect("tempdir");
        let kv_dir = dir.path().join("kv");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [0x21; 32],
            tokenizer_config_json: [0x22; 32],
            chat_template_jinja: [0x23; 32],
            generation_config_json: [0x24; 32],
        };
        let piece = 128usize;
        let frame_rows = 512usize;
        let context = 2048usize;

        let build_exec = || {
            let runner = open_runner();
            let vocab = runner.vocab();
            let tier = crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    open_serial_disk_tier_framed_row_major(
                        label,
                        label,
                        label,
                        "metal.apple-silicon",
                        Some(&kv_cfg),
                        true,
                        runner.weights_hex().to_owned(),
                        &text_id,
                        runner.snapshot_shape(),
                        context,
                        runner.position_encoding(),
                        piece,
                        format!("metal;kv=f16;prefill={piece}"),
                        frame_rows,
                        false,
                    )
                },
            )
            .expect("open disk tier")
            .expect("disk tier active");
            SerialDecode::new(MetalTokenStepper::new(runner), vec![], vocab, context)
                .with_reuse_limits(
                    piece,
                    Some(64 << 20),
                    |_| Ok(()),
                    StoreLimits {
                        roots: 0,
                        entries: 34,
                    },
                )
                .with_blocks_per_lineage()
                .with_disk_tier(tier)
        };

        // 1152-token base prefix (2 full 512-row frames + 128-row tail) and 1664-token extended
        // prefix (3 full 512-row frames + 128-row tail) with two distinct branch suffixes.
        let prefix_long: Vec<u32> = (0..1664).map(|i| ((i * 7 + 3) % 61) as u32 + 1).collect();
        let prefix_short = &prefix_long[..1152];
        let suffix_tip = [5u32, 19, 37, 11];
        let suffix_fork = [41u32, 23, 13, 29];

        let argmax = |v: &[f32]| -> u32 {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv { (i, x) } else { (bi, bv) }
                })
                .0 as u32
        };
        let decode_cont = |stepper: &mut MetalTokenStepper, mut logits: Vec<f32>| -> Vec<u32> {
            let mut out = Vec::with_capacity(4);
            for _ in 0..3 {
                let next = argmax(&logits);
                out.push(next);
                logits = stepper.logits(next).expect("continued decode logits");
            }
            out.push(argmax(&logits));
            out
        };

        // Process 1: cold compute, save periodic checkpoint at 1152 and tip at 1664 (incremental
        // frame reuse), capture reference greedy logits + continued generation for both tip and fork.
        let ((cold_tip_logits, cold_tip_gen), (cold_fork_logits, cold_fork_gen)) = {
            let mut exec1 = build_exec();
            let mut session = DecodeSession::default();
            exec1
                .prefill(&mut session, prefix_short)
                .expect("prefill short");
            assert!(
                exec1
                    .save_prefix(&session, prefix_short, SaveKind::Periodic)
                    .expect("save short")
            );
            exec1.background_drain();

            // Reference fork continuation from 1152.
            exec1
                .prefill(&mut session, &suffix_fork[..3])
                .expect("cold fork suffix");
            let fork_logits = exec1
                .step_mut()
                .logits(suffix_fork[3])
                .expect("cold fork logits");
            let fork_gen = decode_cont(exec1.step_mut(), fork_logits.clone());

            // Continue cleanly from 1152 -> 1664 and save incremental checkpoint.
            exec1.reset(&mut session).expect("reset before extend");
            let restored = exec1
                .restore_prefix_under(&mut session, &prefix_long, prefix_long.len())
                .expect("warm restore short");
            assert_eq!(restored, 1152);
            exec1
                .prefill(&mut session, &prefix_long[1152..])
                .expect("prefill extension");
            assert!(
                exec1
                    .save_prefix(&session, &prefix_long, SaveKind::Tip)
                    .expect("save long")
            );
            exec1.background_drain();

            exec1
                .prefill(&mut session, &suffix_tip[..3])
                .expect("cold tip suffix");
            let tip_logits = exec1
                .step_mut()
                .logits(suffix_tip[3])
                .expect("cold tip logits");
            let tip_gen = decode_cont(exec1.step_mut(), tip_logits.clone());
            ((tip_logits, tip_gen), (fork_logits, fork_gen))
        };

        // Process 2 (fresh runner + empty RAM store): streaming NVMe restore at 1664 and fork at 1152.
        let mut exec2 = build_exec();
        let mut session2 = DecodeSession::default();

        let mut tip_prompt = prefix_long.clone();
        tip_prompt.extend_from_slice(&suffix_tip);
        let t_restore_tip = Instant::now();
        let restored_tip = exec2
            .restore_prefix_under(&mut session2, &tip_prompt, tip_prompt.len())
            .expect("disk restore tip");
        let tip_restore_ms = t_restore_tip.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(restored_tip, 1664, "{label}: expected 1664 restored tokens");
        assert_eq!(
            exec2
                .prefix_report()
                .expect("prefix report")
                .tier
                .source
                .as_str(),
            "disk"
        );
        exec2
            .prefill(&mut session2, &suffix_tip[..3])
            .expect("warm tip suffix");
        let warm_tip_logits = exec2
            .step_mut()
            .logits(suffix_tip[3])
            .expect("warm tip logits");
        let tip_max_diff = cold_tip_logits
            .iter()
            .zip(&warm_tip_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            tip_max_diff, 0.0,
            "{label}: restart tip logits must match cold bit-for-bit"
        );
        let warm_tip_gen = decode_cont(exec2.step_mut(), warm_tip_logits);
        assert_eq!(
            warm_tip_gen, cold_tip_gen,
            "{label}: continued generation after tip restore must match cold"
        );

        exec2.reset(&mut session2).expect("reset before fork");
        let mut fork_prompt = prefix_short.to_vec();
        fork_prompt.extend_from_slice(&suffix_fork);
        let t_restore_fork = Instant::now();
        let restored_fork = exec2
            .restore_prefix_under(&mut session2, &fork_prompt, fork_prompt.len())
            .expect("disk restore fork");
        let fork_restore_ms = t_restore_fork.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            restored_fork, 1152,
            "{label}: expected 1152 restored fork tokens"
        );
        assert_eq!(
            exec2
                .prefix_report()
                .expect("prefix report")
                .tier
                .source
                .as_str(),
            "disk"
        );
        exec2
            .prefill(&mut session2, &suffix_fork[..3])
            .expect("warm fork suffix");
        let warm_fork_logits = exec2
            .step_mut()
            .logits(suffix_fork[3])
            .expect("warm fork logits");
        let fork_max_diff = cold_fork_logits
            .iter()
            .zip(&warm_fork_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            fork_max_diff, 0.0,
            "{label}: restart fork logits must match cold bit-for-bit"
        );
        let warm_fork_gen = decode_cont(exec2.step_mut(), warm_fork_logits);
        assert_eq!(
            warm_fork_gen, cold_fork_gen,
            "{label}: continued generation after fork restore must match cold"
        );
        eprintln!(
            "METAL_DISK_PARITY label={label} restored_tip={restored_tip} tip_restore_ms={tip_restore_ms:.2} tip_max_diff={tip_max_diff} restored_fork={restored_fork} fork_restore_ms={fork_restore_ms:.2} fork_max_diff={fork_max_diff}"
        );
    }

    #[test]
    #[ignore = "requires local Qwen3.6-35B-A3B-Q4_K_M.gguf on Apple Silicon"]
    fn metal_qwen36_35b_live_streaming_disk_restart_and_fork_parity() {
        let default_path = std::env::var("HOME")
            .map(|h| format!("{h}/fifi/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q4_K_M.gguf"))
            .unwrap_or_default();
        let path_str = std::env::var("METAL_Q36_GGUF").unwrap_or(default_path);
        let path = Path::new(&path_str);
        verify_metal_streaming_disk_restart_and_fork("qwen36_metal_live", || {
            MetalStepRunner::open_gguf_qwen(path, 2048, 128).expect("open Qwen3.6-35B-A3B on Metal")
        });
    }

    #[test]
    #[ignore = "requires local Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf on Apple Silicon"]
    fn metal_mellum21_12b_live_streaming_disk_restart_and_fork_parity() {
        let default_path = std::env::var("HOME")
            .map(|h| {
                format!(
                    "{h}/fifi/models/mellum2.1-12b-a2.5b-thinking/Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf"
                )
            })
            .unwrap_or_default();
        let path_str = std::env::var("METAL_MELLUM_GGUF").unwrap_or(default_path);
        let path = Path::new(&path_str);
        verify_metal_streaming_disk_restart_and_fork("mellum21_metal_live", || {
            MetalStepRunner::open_gguf_mellum(path, 2048, 128)
                .expect("open Mellum2.1-12B-A2.5B on Metal")
        });
    }

    #[test]
    fn metal_token_stepper_qwen_streaming_disk_restart_and_fork_parity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen-stream-disk.gguf");
        write_synthetic_qwen35moe_gguf(&path);
        verify_metal_streaming_disk_restart_and_fork("qwen36_metal_test", || {
            MetalStepRunner::open_gguf_qwen(&path, 2048, 128).expect("open_gguf_qwen")
        });
    }

    #[test]
    fn metal_token_stepper_mellum_streaming_disk_restart_and_fork_parity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mellum-stream-disk.gguf");
        write_synthetic_mellum_gguf(&path);
        verify_metal_streaming_disk_restart_and_fork("mellum_metal_test", || {
            MetalStepRunner::open_gguf_mellum(&path, 2048, 128).expect("open_gguf_mellum")
        });
    }

    #[test]
    fn metal_plane_ring_io_roundtrips_across_multiple_wraparounds() {
        let ctx = MetalContext::new().expect("MetalContext");
        let physical_rows = 11usize; // non-power-of-two modulo ring capacity
        let row_bytes = 64usize;
        let buf = ctx
            .allocate(physical_rows * row_bytes)
            .expect("allocate ring buffer");

        // Exercise linear and wrapped modulo-ring ranges across 4+ wraparounds.
        for &(first_pos, count) in &[
            (0usize, 11usize),
            (7, 9),   // wraps 7..11 + 0..5
            (11, 6),  // exact wrap boundary
            (19, 11), // second wraparound, full ring
            (31, 8),  // third wraparound, splits 9..11 + 0..6
            (47, 10), // fourth wraparound, splits 3..11 + 0..2
        ] {
            let mut expected = vec![0u8; count * row_bytes];
            for (i, b) in expected.iter_mut().enumerate() {
                *b = ((first_pos * 31 + i * 17 + count) & 0xff) as u8;
            }
            MetalStepRunner::write_plane_rows(
                &buf,
                physical_rows,
                true,
                first_pos,
                count,
                row_bytes,
                &expected,
            )
            .expect("write wrapped ring slice");
            let got = MetalStepRunner::read_plane_rows(
                &buf,
                physical_rows,
                true,
                first_pos,
                count,
                row_bytes,
            )
            .expect("read wrapped ring slice");
            assert_eq!(
                got, expected,
                "wrapped ring roundtrip mismatch at first_pos={first_pos}, count={count}"
            );
        }

        // Reject out-of-bounds row_count and mismatched payload lengths cleanly.
        assert!(
            MetalStepRunner::read_plane_rows(
                &buf,
                physical_rows,
                true,
                5,
                physical_rows + 1,
                row_bytes
            )
            .is_err()
        );
        assert!(
            MetalStepRunner::write_plane_rows(
                &buf,
                physical_rows,
                true,
                5,
                3,
                row_bytes,
                &[0u8; 10]
            )
            .is_err()
        );
    }

    #[test]
    fn metal_token_stepper_streaming_restore_corruption_is_atomic_and_leak_free() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen-atomic.gguf");
        write_synthetic_qwen35moe_gguf(&path);

        let runner = MetalStepRunner::open_gguf_qwen(&path, 2048, 128).expect("open_gguf_qwen");
        let mut stepper = MetalTokenStepper::new(runner);
        let baseline_live_bytes = stepper.runner.live_bytes();

        // Incomplete streaming restore must fail finish_streaming_restore and never become active.
        stepper
            .begin_streaming_restore(128)
            .expect("begin streaming restore");
        stepper
            .place_streaming_chunk(0, &[0u8; 64])
            .expect("partial chunk");
        assert!(
            stepper.finish_streaming_restore(128).is_err(),
            "incomplete streaming restore must be rejected"
        );
        stepper.abort_streaming_restore();
        assert_eq!(stepper.fed(), 0, "aborted restore must leave fed == 0");
        assert!(
            stepper.runner.streaming_restore.is_none(),
            "aborted restore must release staging state"
        );
        assert_eq!(
            stepper.runner.live_bytes(),
            baseline_live_bytes,
            "aborted restore must keep Metal allocations unchanged (0 drift)"
        );

        // Chunks arriving without an active begin must be rejected without mutating state.
        assert!(stepper.place_streaming_chunk(0, &[1u8; 16]).is_err());
        assert_eq!(stepper.fed(), 0);
        assert_eq!(stepper.runner.live_bytes(), baseline_live_bytes);
    }

    #[test]
    fn metal_step_runner_refuses_extra_fixed_and_qsa_indexers_fail_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen-fail-closed.gguf");
        write_synthetic_qwen35moe_gguf(&path);

        let mut runner = MetalStepRunner::open_gguf_qwen(&path, 2048, 128).expect("open_gguf_qwen");
        let baseline_live_bytes = runner.live_bytes();

        runner.snapshot_shape.extra_fixed = Some(64);
        assert!(matches!(
            runner.export_sparse_slot(128, 0),
            Err(EngError::BadRequest(ref msg)) if msg.contains("extra fixed")
        ));
        assert!(matches!(
            runner.begin_streaming_restore(128),
            Err(EngError::BadRequest(ref msg)) if msg.contains("extra fixed")
        ));
        assert_eq!(runner.live_bytes(), baseline_live_bytes);

        runner.snapshot_shape.extra_fixed = None;
        let orig_indexer = runner.snapshot_shape.visits[0].indexer;
        runner.snapshot_shape.visits[0].indexer =
            Some(crate::family::step::layout::QsaIndexerSpec::new(64, 32).expect("qsa spec"));
        assert!(matches!(
            runner.export_sparse_slot(128, 0),
            Err(EngError::BadRequest(ref msg)) if msg.contains("QSA indexers")
        ));
        assert!(matches!(
            runner.begin_streaming_restore(128),
            Err(EngError::BadRequest(ref msg)) if msg.contains("QSA indexers")
        ));
        runner.snapshot_shape.visits[0].indexer = orig_indexer;
        assert_eq!(runner.live_bytes(), baseline_live_bytes);
    }

    #[test]
    fn metal_token_stepper_streaming_lifecycle_tenant_cancel_reclaim_and_corrupt_fallback() {
        use crate::family::executor::{ExecutorOps, SerialDecode};
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
        use crate::family::step::state_disk::open_serial_disk_tier_framed_row_major;

        fn list_objects(root: &Path) -> std::collections::BTreeSet<std::path::PathBuf> {
            fn walk(dir: &Path, out: &mut std::collections::BTreeSet<std::path::PathBuf>) {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.is_dir() {
                            walk(&p, out);
                        } else {
                            out.insert(p);
                        }
                    }
                }
            }
            let mut out = std::collections::BTreeSet::new();
            walk(&root.join("objects"), &mut out);
            out
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen-lifecycle.gguf");
        write_synthetic_qwen35moe_gguf(&path);

        let kv_dir = dir.path().join("kv");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [0x31; 32],
            tokenizer_config_json: [0x32; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x34; 32],
        };
        let piece = 128usize;
        let frame_rows = 512usize;
        let context = 2048usize;

        let build_tight_ram_exec = || {
            let runner =
                MetalStepRunner::open_gguf_qwen(&path, context, piece).expect("open_gguf_qwen");
            let vocab = runner.vocab();
            let tier = crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    open_serial_disk_tier_framed_row_major(
                        "qwen36_lifecycle",
                        "qwen36_lifecycle",
                        "qwen36_lifecycle",
                        "metal.apple-silicon",
                        Some(&kv_cfg),
                        true,
                        runner.weights_hex().to_owned(),
                        &text_id,
                        runner.snapshot_shape(),
                        context,
                        runner.position_encoding(),
                        piece,
                        format!("metal;kv=f16;prefill={piece}"),
                        frame_rows,
                        false,
                    )
                },
            )
            .expect("open disk tier")
            .expect("disk tier active");
            // Tight RAM budget (1 byte): forces RAM snapshots to stay unkept/reclaimed while
            // streaming disk persistence still spills and restores cleanly.
            SerialDecode::new(MetalTokenStepper::new(runner), vec![], vocab, context)
                .with_reuse_limits(
                    piece,
                    Some(1),
                    |_| Ok(()),
                    StoreLimits {
                        roots: 0,
                        entries: 16,
                    },
                )
                .with_disk_tier(tier)
        };

        let prompt_long: Vec<u32> = (0..1664).map(|i| ((i * 11 + 5) % 59) as u32 + 1).collect();
        let tail = [9u32, 17, 29];

        let (cold_mid_logits, tip_exclusive_objects) = {
            let mut exec = build_tight_ram_exec();
            let mut session = DecodeSession::default();
            exec.set_tenant_scope(Some("tenant-a"));
            exec.prefill(&mut session, &prompt_long[..1152])
                .expect("prefill tenant-a 1152");
            assert!(
                exec.save_prefix(&session, &prompt_long[..1152], SaveKind::Periodic)
                    .expect("save tenant-a 1152")
            );
            exec.background_drain();
            let objs_mid = list_objects(&kv_dir);

            exec.prefill(&mut session, &tail[..2])
                .expect("cold mid suffix");
            let mid_logits = exec.step_mut().logits(tail[2]).expect("cold mid logits");

            // Switching to tenant-b isolates restored checkpoints while allowing independent spill.
            exec.reset(&mut session).expect("reset for tenant-b");
            exec.set_tenant_scope(Some("tenant-b"));
            assert_eq!(
                exec.restore_prefix_under(&mut session, &prompt_long, prompt_long.len())
                    .expect("tenant-b restore attempt"),
                0,
                "tenant-b must not restore tenant-a checkpoint"
            );
            exec.prefill(&mut session, &prompt_long[..1152])
                .expect("prefill tenant-b 1152");
            assert!(
                exec.save_prefix(&session, &prompt_long[..1152], SaveKind::Periodic)
                    .expect("tenant-b independent spill must succeed under tight RAM")
            );
            exec.background_drain();

            // Mid-stream abort/cancellation reclaims staging allocations cleanly with 0 Metal leak.
            exec.reset(&mut session).expect("reset before abort");
            let base_live = exec.step_mut().runner.live_bytes();
            exec.step_mut()
                .begin_streaming_restore(1152)
                .expect("begin cancel test");
            exec.step_mut()
                .place_streaming_chunk(0, &[0x5Au8; 64])
                .expect("partial chunk before cancel");
            exec.step_mut().abort_streaming_restore();
            assert_eq!(exec.step_mut().fed(), 0);
            assert!(exec.step_mut().runner.streaming_restore.is_none());
            assert_eq!(exec.step_mut().runner.live_bytes(), base_live);

            // Switch back to tenant-a, restore 1152 from disk, extend to 1664 Tip, and drain.
            exec.set_tenant_scope(Some("tenant-a"));
            let objs_before_tip = list_objects(&kv_dir);
            let _ = objs_mid;
            let restored = exec
                .restore_prefix_under(&mut session, &prompt_long, prompt_long.len())
                .expect("tenant-a restore 1152");
            assert_eq!(restored, 1152);
            exec.prefill(&mut session, &prompt_long[1152..])
                .expect("extend tenant-a 1664");
            assert!(
                exec.save_prefix(&session, &prompt_long, SaveKind::Tip)
                    .expect("save tenant-a 1664")
            );
            exec.background_drain();
            let objs_after_tip = list_objects(&kv_dir);
            let exclusive: Vec<std::path::PathBuf> = objs_after_tip
                .difference(&objs_before_tip)
                .cloned()
                .collect();
            assert!(
                !exclusive.is_empty(),
                "1664 tip must write at least one incremental object"
            );
            (mid_logits, exclusive)
        };

        // Corrupt an object exclusive to tenant-a's 1664 Tip; restart must fall back to valid 1152.
        use std::io::{Read, Seek, SeekFrom, Write};
        let target_obj = &tip_exclusive_objects[0];
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(target_obj)
            .expect("open tip object to corrupt");
        let len = f.metadata().expect("obj meta").len();
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(len / 2)).expect("seek mid");
        f.read_exact(&mut byte).expect("read mid");
        byte[0] ^= 0xFF;
        f.seek(SeekFrom::Start(len / 2)).expect("seek mid write");
        f.write_all(&byte).expect("corrupt byte");
        drop(f);

        let mut exec2 = build_tight_ram_exec();
        let base_live2 = exec2.step_mut().runner.live_bytes();
        let mut session2 = DecodeSession::default();
        exec2.set_tenant_scope(Some("tenant-a"));
        let mut query = prompt_long.clone();
        query.push(77);
        let restored = exec2
            .restore_prefix_under(&mut session2, &query, query.len())
            .expect("corrupt tip falls back to valid 1152");
        assert_eq!(
            restored, 1152,
            "corrupt 1664 tip must fall back cleanly to valid 1152 periodic block"
        );
        let stats = exec2.disk_tier_stats().expect("disk stats");
        assert!(stats.corrupt_rejects >= 1);
        assert!(stats.shortened_promotions >= 1);
        assert!(exec2.step_mut().runner.streaming_restore.is_none());
        assert_eq!(exec2.step_mut().runner.live_bytes(), base_live2);

        exec2
            .prefill(&mut session2, &tail[..2])
            .expect("warm mid suffix");
        let warm_mid_logits = exec2.step_mut().logits(tail[2]).expect("warm mid logits");
        let diff = cold_mid_logits
            .iter()
            .zip(&warm_mid_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(diff, 0.0, "fallback logits must match cold bit-for-bit");
    }

    fn write_synthetic_muse_gguf(path: &Path) {
        write_synthetic_muse_gguf_with_ctx(path, 64);
    }

    pub(crate) fn write_synthetic_muse_gguf_with_ctx(path: &Path, ctx_len: u32) {
        let hidden = 128usize;
        let ffn = 19_968usize;
        let vocab = 32usize;
        let head_dim = 128usize;
        let hq = 2usize;
        let hkv = 1usize;

        struct Tensor {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let tensors = std::cell::RefCell::new(Vec::new());
        let add_f32 = |name: String, dims: Vec<u64>, vals: &[f32]| {
            tensors.borrow_mut().push(Tensor {
                name,
                dims,
                ggml_type: 0,
                data: f32_bytes(vals),
            });
        };
        let add_q8 = |name: String, dims: Vec<u64>, seed: u64| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            tensors.borrow_mut().push(Tensor {
                name,
                dims,
                ggml_type: 8,
                data: make_quant_bytes(MetalQuantType::Q80, rows, cols, seed),
            });
        };
        add_q8(
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            11,
        );
        add_q8(
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            12,
        );
        let ones_h: Vec<f32> = vec![1.0; hidden];
        let ones_d: Vec<f32> = vec![1.0; head_dim];
        add_f32("output_norm.weight".into(), vec![hidden as u64], &ones_h);
        for idx in 0..2usize {
            let stem = format!("blk.{idx}");
            let base = 100 + idx as u64 * 20;
            add_f32(
                format!("{stem}.attn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_f32(
                format!("{stem}.ffn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_f32(
                format!("{stem}.post_attention_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_f32(
                format!("{stem}.post_ffw_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_q8(
                format!("{stem}.attn_q.weight"),
                vec![hidden as u64, (hq * head_dim) as u64],
                base + 1,
            );
            add_q8(
                format!("{stem}.attn_k.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 2,
            );
            add_q8(
                format!("{stem}.attn_v.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 3,
            );
            add_q8(
                format!("{stem}.attn_gate.weight"),
                vec![hidden as u64, (hq * head_dim) as u64],
                base + 4,
            );
            add_q8(
                format!("{stem}.attn_output.weight"),
                vec![(hq * head_dim) as u64, hidden as u64],
                base + 5,
            );
            add_f32(
                format!("{stem}.attn_q_norm.weight"),
                vec![head_dim as u64],
                &ones_d,
            );
            add_f32(
                format!("{stem}.attn_k_norm.weight"),
                vec![head_dim as u64],
                &ones_d,
            );
            add_q8(
                format!("{stem}.ffn_gate.weight"),
                vec![hidden as u64, ffn as u64],
                base + 6,
            );
            add_q8(
                format!("{stem}.ffn_up.weight"),
                vec![hidden as u64, ffn as u64],
                base + 7,
            );
            add_q8(
                format!("{stem}.ffn_down.weight"),
                vec![ffn as u64, hidden as u64],
                base + 8,
            );
        }

        let mut kv = Vec::new();
        let mut nkv = 0usize;
        macro_rules! kv_str {
            ($key:expr, $value:expr) => {{
                write_kv_str(&mut kv, $key, $value);
                nkv += 1;
            }};
        }
        macro_rules! kv_u32 {
            ($key:expr, $value:expr) => {{
                write_kv_u32(&mut kv, $key, $value);
                nkv += 1;
            }};
        }
        macro_rules! kv_f32 {
            ($key:expr, $value:expr) => {{
                write_kv_f32(&mut kv, $key, $value);
                nkv += 1;
            }};
        }
        kv_str!("general.architecture", "muse-glimmer");
        kv_u32!("muse-glimmer.block_count", 2);
        kv_u32!("muse-glimmer.embedding_length", hidden as u32);
        kv_u32!("muse-glimmer.feed_forward_length", ffn as u32);
        kv_u32!("muse-glimmer.attention.head_count", hq as u32);
        kv_u32!("muse-glimmer.attention.head_count_kv", hkv as u32);
        kv_u32!("muse-glimmer.attention.key_length", head_dim as u32);
        kv_u32!("muse-glimmer.attention.value_length", head_dim as u32);
        kv_f32!("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        kv_f32!("muse-glimmer.attention.post_norm_rms_epsilon", 1e-8);
        kv_f32!("muse-glimmer.rope.freq_base", 500_000.0);
        kv_f32!("muse-glimmer.rope.freq_base_swa", 500_000.0);
        kv_u32!("muse-glimmer.rope.dimension_count", head_dim as u32);
        kv_u32!("muse-glimmer.context_length", ctx_len);
        kv_u32!("muse-glimmer.attention.sliding_window", 8);
        write_gguf_str(&mut kv, "muse-glimmer.attention.sliding_window_pattern");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&7u32.to_le_bytes());
        kv.extend_from_slice(&2u64.to_le_bytes());
        kv.extend_from_slice(&[1u8, 0u8]);
        nkv += 1;
        kv_f32!("muse-glimmer.logit_scale", 4.0);
        kv_f32!("muse-glimmer.final_logit_softcapping", 1.0);
        let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
        nkv += 1;

        let tensors = tensors.into_inner();
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(nkv as u64).to_le_bytes());
        header.extend_from_slice(&kv);
        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            data_off += (t.data.len() as u64).next_multiple_of(32);
        }
        let header_padded = header.len().next_multiple_of(32);
        header.resize(header_padded, 0);
        let mut file = std::fs::File::create(path).expect("create synthetic Muse gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        let cur_len = header.len() + data_off as usize;
        if cur_len < 131_072 {
            file.write_all(&vec![0u8; 131_072 - cur_len])
                .expect("write page pad");
        }
        file.flush().expect("flush synthetic Muse gguf");
    }

    pub(crate) fn write_synthetic_flint_gguf_with_ctx(
        path: &Path,
        ctx_len: u32,
        sinks: Option<[f32; 2]>,
    ) {
        let (hidden, dense_ff, expert_ff, shared_ff) = (128usize, 256usize, 256usize, 256usize);
        let (vocab, head_dim, hq, hkv) = (32usize, 128usize, 2usize, 1usize);
        let (experts, used) = (4usize, 2usize);

        struct Tensor {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let tensors = std::cell::RefCell::new(Vec::new());
        let add_f32 = |name: String, dims: Vec<u64>, vals: &[f32]| {
            tensors.borrow_mut().push(Tensor {
                name,
                dims,
                ggml_type: 0,
                data: f32_bytes(vals),
            });
        };
        let add_q8 = |name: String, dims: Vec<u64>, seed: u64| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            tensors.borrow_mut().push(Tensor {
                name,
                dims,
                ggml_type: 8,
                data: make_quant_bytes(MetalQuantType::Q80, rows, cols, seed),
            });
        };

        add_q8(
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            11,
        );
        add_q8(
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            12,
        );
        let ones_h = vec![1.0f32; hidden];
        let qk_norm: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.03).collect();
        add_f32("output_norm.weight".into(), vec![hidden as u64], &ones_h);

        for idx in 0..2usize {
            let stem = format!("blk.{idx}");
            let base = 100 + idx as u64 * 20;
            add_f32(
                format!("{stem}.attn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_f32(
                format!("{stem}.ffn_norm.weight"),
                vec![hidden as u64],
                &ones_h,
            );
            add_q8(
                format!("{stem}.attn_q.weight"),
                vec![hidden as u64, (hq * head_dim) as u64],
                base + 1,
            );
            add_q8(
                format!("{stem}.attn_k.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 2,
            );
            add_q8(
                format!("{stem}.attn_v.weight"),
                vec![hidden as u64, (hkv * head_dim) as u64],
                base + 3,
            );
            add_q8(
                format!("{stem}.attn_output.weight"),
                vec![(hq * head_dim) as u64, hidden as u64],
                base + 4,
            );
            add_f32(
                format!("{stem}.attn_q_norm.weight"),
                vec![head_dim as u64],
                &qk_norm,
            );
            add_f32(
                format!("{stem}.attn_k_norm.weight"),
                vec![head_dim as u64],
                &qk_norm,
            );
            if let Some(sink_vals) = sinks {
                let vals = [
                    sink_vals[0] + idx as f32 * 0.5,
                    sink_vals[1] - idx as f32 * 0.25,
                ];
                add_f32(format!("{stem}.attn_sinks.weight"), vec![hq as u64], &vals);
            }
        }

        // blk.0: Forward::Dense SwiGLU FFN.
        add_q8(
            "blk.0.ffn_gate.weight".into(),
            vec![hidden as u64, dense_ff as u64],
            201,
        );
        add_q8(
            "blk.0.ffn_up.weight".into(),
            vec![hidden as u64, dense_ff as u64],
            202,
        );
        add_q8(
            "blk.0.ffn_down.weight".into(),
            vec![dense_ff as u64, hidden as u64],
            203,
        );

        // blk.1: Forward::Routed unbiased normalized Sigmoid MoE + ungated shared expert.
        let router_w: Vec<f32> = (0..experts * hidden)
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05)
            .collect();
        add_f32(
            "blk.1.ffn_gate_inp.weight".into(),
            vec![hidden as u64, experts as u64],
            &router_w,
        );
        for (off, tail) in ["gate", "up", "down"].into_iter().enumerate() {
            let dims = if tail == "down" {
                (
                    vec![expert_ff as u64, hidden as u64, experts as u64],
                    vec![shared_ff as u64, hidden as u64],
                )
            } else {
                (
                    vec![hidden as u64, expert_ff as u64, experts as u64],
                    vec![hidden as u64, shared_ff as u64],
                )
            };
            add_q8(
                format!("blk.1.ffn_{tail}_exps.weight"),
                dims.0,
                301 + off as u64,
            );
            add_q8(
                format!("blk.1.ffn_{tail}_shexp.weight"),
                dims.1,
                311 + off as u64,
            );
        }

        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "flint");
        write_kv_u32(&mut kv, "flint.block_count", 2);
        write_kv_u32(&mut kv, "flint.context_length", ctx_len);
        write_kv_u32(&mut kv, "flint.embedding_length", hidden as u32);
        write_kv_u32(&mut kv, "flint.feed_forward_length", dense_ff as u32);
        write_kv_u32(&mut kv, "flint.leading_dense_block_count", 1);
        write_kv_u32(&mut kv, "flint.attention.head_count", hq as u32);
        write_kv_u32(&mut kv, "flint.attention.head_count_kv", hkv as u32);
        write_kv_u32(&mut kv, "flint.attention.key_length", head_dim as u32);
        write_kv_u32(&mut kv, "flint.attention.value_length", head_dim as u32);
        write_kv_f32(&mut kv, "flint.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_u32(&mut kv, "flint.attention.sliding_window", 8);
        write_kv_f32(&mut kv, "flint.rope.freq_base", 10_000.0);
        write_kv_u32(&mut kv, "flint.expert_count", experts as u32);
        write_kv_u32(&mut kv, "flint.expert_used_count", used as u32);
        write_kv_u32(
            &mut kv,
            "flint.expert_feed_forward_length",
            expert_ff as u32,
        );
        write_kv_u32(
            &mut kv,
            "flint.expert_shared_feed_forward_length",
            shared_ff as u32,
        );
        write_kv_u32(&mut kv, "flint.expert_gating_func", 2);
        write_kv_u32(&mut kv, "flint.expert_weights_norm", 1);
        write_kv_bool_array(
            &mut kv,
            "flint.attention.sliding_window_pattern",
            &[false, true],
        );
        write_kv_bool_array(&mut kv, "flint.attention.rope_pattern", &[false, true]);
        let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
        let nkv = 22usize;

        let tensors = tensors.into_inner();
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(nkv as u64).to_le_bytes());
        header.extend_from_slice(&kv);
        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            data_off += (t.data.len() as u64).next_multiple_of(32);
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mut file = std::fs::File::create(path).expect("create synthetic Flint gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        let cur_len = header.len() + data_off as usize;
        if cur_len < 131_072 {
            file.write_all(&vec![0u8; 131_072 - cur_len])
                .expect("write page pad");
        }
        file.flush().expect("flush synthetic Flint gguf");
    }

    #[test]
    fn metal_runner_opens_synthetic_muse_gguf_and_matches_decode_prefill() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-muse.gguf");
        write_synthetic_muse_gguf(&path);

        let mut runner = MetalStepRunner::open_gguf_muse(&path, 64, 4).expect("open_gguf_muse");
        assert_eq!(runner.vocab(), 32);
        assert_eq!(runner.hidden(), 128);
        assert_eq!(runner.cache_rows(), 64);

        let prompt = [3u32, 17, 2, 9];
        let mut seq_last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            seq_last = runner.decode_logits(tok, pos).expect("seq decode");
        }
        assert_eq!(seq_last.len(), 32);
        for &logit in &seq_last {
            assert!(logit.is_finite(), "non-finite logit {logit}");
            assert!(logit.abs() <= 1.0 + 1e-4, "softcap missed: {logit}");
        }

        runner.reset().expect("reset");
        let mut stepper = MetalTokenStepper::new(runner);
        stepper.feed_rows(&prompt[..3]).expect("stepper feed_rows");
        let prefill_last = stepper.logits(prompt[3]).expect("stepper logits");
        let max_diff = prefill_last
            .iter()
            .zip(&seq_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "prefill+decode vs sequential decode max_diff={max_diff}"
        );
        stepper.reset().expect("stepper reset");
    }

    #[test]
    fn metal_token_stepper_direct_streaming_restore_ring_wrap_and_abort() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-muse-direct.gguf");
        write_synthetic_muse_gguf(&path);

        let runner = MetalStepRunner::open_gguf_muse(&path, 64, 4).expect("open_gguf_muse");
        let mut stepper = MetalTokenStepper::new(runner);
        let baseline_live_bytes = stepper.runner.live_bytes();

        // Window=8, slack=16 => physical_rows=24; positions=28 starts at 20 and wraps 4+4 rows.
        let positions = 28usize;
        let shape = stepper.runner.snapshot_shape().clone();
        let (total_bytes, fixed_bytes, planes) =
            crate::family::step::state_disk::plan_snapshot_slab(&shape, positions)
                .expect("plan slab");
        let mut saw_wrap = false;
        for span in &planes {
            let spec = stepper
                .runner
                .state
                .visit_spec(span.visit_slot)
                .expect("visit spec");
            let rows = (span.slab_end - span.slab_start) / span.row_bytes;
            if spec.sliding.is_some()
                && (span.first_logical_pos % spec.physical_rows) + rows > spec.physical_rows
            {
                saw_wrap = true;
            }
        }
        let mut slab: Vec<u8> = (0..total_bytes)
            .map(|i: usize| ((i.wrapping_mul(73) ^ (i >> 8).wrapping_mul(19)) & 0xFF) as u8)
            .collect();
        if fixed_bytes > 0 {
            for (i, b) in slab[..fixed_bytes].iter_mut().enumerate() {
                *b = ((i * 29 + 3) & 0xFF) as u8;
            }
        }

        // First confirm abort/error resets fed == 0 and preserves live_bytes.
        let err = stepper.try_direct_streaming_restore(positions, &mut |targets| {
            assert!(!targets.is_empty());
            Err(true)
        });
        assert_eq!(err, Err(true));
        assert_eq!(stepper.fed(), 0);
        assert_eq!(stepper.runner.live_bytes(), baseline_live_bytes);

        // Now restore the full slab directly into Metal unified-memory buffers and verify exact bytes.
        let ok = stepper.try_direct_streaming_restore(positions, &mut |targets| {
            for (slab_start, dst) in targets.iter_mut() {
                let len = dst.len();
                dst.copy_from_slice(&slab[*slab_start..*slab_start + len]);
            }
            Ok(())
        });
        assert_eq!(ok, Ok(true));
        assert_eq!(stepper.fed(), positions);
        assert_eq!(stepper.runner.live_bytes(), baseline_live_bytes);

        for span in &planes {
            let spec = stepper
                .runner
                .state
                .visit_spec(span.visit_slot)
                .expect("visit spec");
            let buf = if span.is_value {
                stepper
                    .runner
                    .state
                    .value_buffer(span.visit_slot)
                    .expect("value_buffer")
                    .expect("value plane present")
            } else {
                stepper
                    .runner
                    .state
                    .key_buffer(span.visit_slot)
                    .expect("key_buffer")
            };
            let rows = (span.slab_end - span.slab_start) / span.row_bytes;
            let got = MetalStepRunner::read_plane_rows(
                buf,
                spec.physical_rows,
                spec.sliding.is_some(),
                span.first_logical_pos,
                rows,
                span.row_bytes,
            )
            .expect("read_plane_rows");
            assert_eq!(got.as_slice(), &slab[span.slab_start..span.slab_end]);
        }
        assert!(saw_wrap, "expected sliding window wrap coverage");
        stepper.reset().expect("reset");
    }

    /// Compares legacy chunked `read_into` + `buf.write` against direct unified-memory
    /// `read_into_targets` into 32 separate 8 MiB `MTLResourceStorageModeShared` buffers (256 MiB).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn metal_direct_targets_vs_chunked_probe() {
        use crate::family::kv_disk::{
            CHUNK_BYTES, Capture, FamilyContract, KvDisk, LoadIdentity, ObjectRole, Push,
            SlabTarget, WriteEvent, WriteSpec, object_per_part,
        };
        const STRIPES: usize = 32;
        let stripe = CHUNK_BYTES;
        let ctx = MetalContext::new().expect("MetalContext");
        let mut metal_bufs: Vec<MetalBuffer> = (0..STRIPES)
            .map(|_| ctx.allocate(stripe).expect("alloc MetalBuffer"))
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let root_dir = dir.path().join("kv-metal-probe");
        let identity = LoadIdentity::unscoped(
            "metal-targets-probe",
            "tok",
            "tpl",
            "steps-fp16",
            "probe-32x8m",
            FamilyContract {
                adapter: "metal.probe",
                backend: "metal.apple-silicon",
                snapshot_schema: "probe.v1",
                payload_abi: "probe.payload.v1",
                position_policy: "absolute",
                render_mode: "chat",
            },
        );
        let (mut cache, _) = KvDisk::open(&root_dir, 2 << 30, &identity).expect("open KvDisk");
        let parts: Vec<Vec<u8>> = (0..STRIPES)
            .map(|s| {
                let mut v = vec![0u8; stripe];
                let seed = (s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
                for (i, w) in v.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let x = seed.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    *w = (x ^ (x >> 30)).to_le_bytes();
                }
                v
            })
            .collect();
        let lens = vec![stripe; STRIPES];
        let roles = vec![ObjectRole::Pages; STRIPES];
        let layout = object_per_part(&lens);
        let key: Vec<u32> = (0..crate::family::kv_disk::MIN_POSITIONS + 16)
            .map(|i| (12_000 + i) as u32)
            .collect();
        let job = cache
            .begin_write(WriteSpec {
                tokens: key.clone(),
                capture: Capture::Tip,
                object_bytes: vec![stripe as u64; STRIPES],
                object_roles: roles,
                reused_objects: Vec::new(),
            })
            .expect("begin_write");
        for part in &parts {
            let mut chunk = part.clone();
            loop {
                match cache.push(&job, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Push::Dead => panic!("writer stopped"),
                }
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        loop {
            if cache
                .poll()
                .into_iter()
                .any(|ev| matches!(ev, WriteEvent::Done { id, .. } if id == job.id()))
            {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "save timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut prompt = key.clone();
        prompt.extend_from_slice(&[7, 8, 9]);
        let cand = cache.lookup(&prompt).expect("entry exists");
        let obj_bytes = layout.object_bytes();
        for round in 0..4 {
            let t = std::time::Instant::now();
            let stats = cache
                .read(&cand, &prompt, &obj_bytes, &mut |obj, off, bytes| {
                    metal_bufs[obj].write(off as usize, bytes).map_err(|e| {
                        crate::family::expert_bank::disk_store::DiskMiss::Refused(format!("{e:?}"))
                    })
                })
                .expect("legacy Metal read_into");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if round == 0 {
                for (s, part) in parts.iter().enumerate() {
                    assert_eq!(metal_bufs[s].read(0, stripe).expect("readback"), *part);
                }
            }
            eprintln!(
                "metal legacy read_into+write warm {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
                stats.bytes as f64 / 1e3 / ms,
                stats.ms,
                stats.rings_used
            );
        }
        for round in 0..4 {
            let t = std::time::Instant::now();
            let mut targets: Vec<SlabTarget<'_>> = metal_bufs
                .iter_mut()
                .enumerate()
                .map(|(s, b)| {
                    (
                        s * stripe,
                        b.range_bytes_mut(0, stripe).expect("range_bytes_mut"),
                    )
                })
                .collect();
            let stats = cache
                .read_into_targets(&cand, &prompt, &layout, &mut targets)
                .expect("direct Metal read_into_targets");
            drop(targets);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if round == 0 {
                for (s, part) in parts.iter().enumerate() {
                    assert_eq!(metal_bufs[s].read(0, stripe).expect("readback"), *part);
                }
            }
            eprintln!(
                "metal direct read_into_targets warm {round}: {ms:.3} ms ({:.2} MB/s) inner_ms={:.3} rings={}",
                stats.bytes as f64 / 1e3 / ms,
                stats.ms,
                stats.rings_used
            );
        }
    }

    pub(crate) fn write_synthetic_mixed_latent_gguf(path: &Path) {
        let hidden = 64usize;
        let ff = 64usize;
        let moe_ff = 64usize;
        let vocab = 32usize;
        let experts = 4usize;
        let time_rank = 16usize;
        let heads = 8usize;
        let head_dim = 128usize;
        let delta_heads = 1usize;
        let delta_w = delta_heads * head_dim;
        let rank = 512usize;
        let rope = 64usize;
        let row = rank + rope;
        let q_lora = 64usize;
        let q_row = head_dim + rope;
        let attn_w = heads * head_dim;
        let conv_k = 4usize;

        struct TSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let mut tensors: Vec<TSpec> = Vec::new();
        let gen_f32 = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
                })
                .collect()
        };
        let add_f32 = |ts: &mut Vec<TSpec>, name: String, dims: Vec<u64>, vals: &[f32]| {
            ts.push(TSpec {
                name,
                dims,
                ggml_type: 0,
                data: f32_bytes(vals),
            });
        };
        let add_f16 = |ts: &mut Vec<TSpec>, name: String, dims: Vec<u64>, seed: u64, scale: f32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut bytes = Vec::with_capacity(n * 2);
            for v in gen_f32(n, seed, scale) {
                bytes.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            ts.push(TSpec {
                name,
                dims,
                ggml_type: 1,
                data: bytes,
            });
        };
        let add_q = |ts: &mut Vec<TSpec>,
                     name: String,
                     dims: Vec<u64>,
                     q: MetalQuantType,
                     gtype: u32,
                     seed: u64| {
            let cols = dims[0] as usize;
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            ts.push(TSpec {
                name,
                dims,
                ggml_type: gtype,
                data: make_quant_bytes(q, rows, cols, seed),
            });
        };

        add_q(
            &mut tensors,
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            MetalQuantType::Q80,
            8,
            10,
        );
        add_q(
            &mut tensors,
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            MetalQuantType::Q80,
            8,
            11,
        );
        add_f32(
            &mut tensors,
            "output_norm.weight".into(),
            vec![hidden as u64],
            &vec![1.0f32; hidden],
        );

        for layer in 0..2usize {
            let base = 100 + layer as u64 * 40;
            add_f32(
                &mut tensors,
                format!("blk.{layer}.attn_norm.weight"),
                vec![hidden as u64],
                &vec![1.0f32; hidden],
            );
            add_f32(
                &mut tensors,
                format!("blk.{layer}.ffn_norm.weight"),
                vec![hidden as u64],
                &vec![1.0f32; hidden],
            );
            for (idx, hname) in ["attn", "ffn"].iter().enumerate() {
                add_f16(
                    &mut tensors,
                    format!("blk.{layer}.hc_{hname}_fn.weight"),
                    vec![hidden as u64, 4, 17],
                    base + idx as u64,
                    0.08,
                );
                add_f32(
                    &mut tensors,
                    format!("blk.{layer}.hc_{hname}_base.weight"),
                    vec![17],
                    &gen_f32(17, base + 5 + idx as u64, 0.1),
                );
                add_f32(
                    &mut tensors,
                    format!("blk.{layer}.hc_{hname}_scale.weight"),
                    vec![4],
                    &[0.1, 0.1, 0.1, 0.0],
                );
            }
        }

        // Layer 0: channel-decay DeltaNet + dense SiTU FFN.
        for (i, t) in ["attn_q", "attn_k", "attn_v", "ssm_g"].iter().enumerate() {
            add_f16(
                &mut tensors,
                format!("blk.0.{t}.weight"),
                vec![hidden as u64, delta_w as u64],
                200 + i as u64,
                0.1,
            );
        }
        add_f16(
            &mut tensors,
            "blk.0.attn_output.weight".into(),
            vec![delta_w as u64, hidden as u64],
            210,
            0.1,
        );
        add_f16(
            &mut tensors,
            "blk.0.ssm_f_a.weight".into(),
            vec![hidden as u64, time_rank as u64],
            211,
            0.1,
        );
        add_f16(
            &mut tensors,
            "blk.0.ssm_f_b.weight".into(),
            vec![time_rank as u64, delta_w as u64],
            212,
            0.1,
        );
        add_f16(
            &mut tensors,
            "blk.0.ssm_beta.weight".into(),
            vec![hidden as u64, delta_heads as u64],
            213,
            0.1,
        );
        add_f16(
            &mut tensors,
            "blk.0.ssm_rda.weight".into(),
            vec![hidden as u64, delta_heads as u64],
            214,
            0.1,
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_conv1d.weight".into(),
            vec![conv_k as u64, (3 * delta_w) as u64],
            &gen_f32(3 * delta_w * conv_k, 215, 0.15),
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_a".into(),
            vec![delta_heads as u64],
            &[-0.5],
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_dt.bias".into(),
            vec![delta_w as u64],
            &gen_f32(delta_w, 216, 0.1),
        );
        add_f32(
            &mut tensors,
            "blk.0.ssm_norm.weight".into(),
            vec![head_dim as u64],
            &vec![1.0f32; head_dim],
        );
        for (i, t) in ["gate", "up", "down"].iter().enumerate() {
            let dims = if *t == "down" {
                vec![ff as u64, hidden as u64]
            } else {
                vec![hidden as u64, ff as u64]
            };
            add_f16(
                &mut tensors,
                format!("blk.0.ffn_{t}.weight"),
                dims,
                220 + i as u64,
                0.1,
            );
        }

        // Layer 1: absorbed MLA + routed MoE (Sigmoid/Device + Q5_0 down experts) + shared SiTU.
        add_f16(
            &mut tensors,
            "blk.1.attn_q_a.weight".into(),
            vec![hidden as u64, q_lora as u64],
            300,
            0.1,
        );
        add_f32(
            &mut tensors,
            "blk.1.attn_q_a_norm.weight".into(),
            vec![q_lora as u64],
            &vec![1.0f32; q_lora],
        );
        add_f16(
            &mut tensors,
            "blk.1.attn_q_b.weight".into(),
            vec![q_lora as u64, (heads * q_row) as u64],
            301,
            0.08,
        );
        add_f16(
            &mut tensors,
            "blk.1.attn_kv_a_mqa.weight".into(),
            vec![hidden as u64, row as u64],
            302,
            0.08,
        );
        add_f32(
            &mut tensors,
            "blk.1.attn_kv_a_norm.weight".into(),
            vec![rank as u64],
            &vec![1.0f32; rank],
        );
        add_f16(
            &mut tensors,
            "blk.1.attn_gate.weight".into(),
            vec![hidden as u64, attn_w as u64],
            303,
            0.08,
        );
        add_f16(
            &mut tensors,
            "blk.1.attn_output.weight".into(),
            vec![attn_w as u64, hidden as u64],
            304,
            0.08,
        );
        add_f32(
            &mut tensors,
            "blk.1.ffn_gate_inp.weight".into(),
            vec![hidden as u64, experts as u64],
            &gen_f32(experts * hidden, 310, 0.1),
        );
        add_f32(
            &mut tensors,
            "blk.1.exp_probs_b.bias".into(),
            vec![experts as u64],
            &[0.1, -0.05, 0.02, -0.01],
        );
        add_q(
            &mut tensors,
            "blk.1.ffn_gate_exps.weight".into(),
            vec![hidden as u64, moe_ff as u64, experts as u64],
            MetalQuantType::Q80,
            8,
            311,
        );
        add_q(
            &mut tensors,
            "blk.1.ffn_up_exps.weight".into(),
            vec![hidden as u64, moe_ff as u64, experts as u64],
            MetalQuantType::Q80,
            8,
            312,
        );
        add_q(
            &mut tensors,
            "blk.1.ffn_down_exps.weight".into(),
            vec![moe_ff as u64, hidden as u64, experts as u64],
            MetalQuantType::Q50,
            6,
            313,
        );
        for (i, t) in ["gate", "up", "down"].iter().enumerate() {
            let dims = if *t == "down" {
                vec![moe_ff as u64, hidden as u64]
            } else {
                vec![hidden as u64, moe_ff as u64]
            };
            add_f16(
                &mut tensors,
                format!("blk.1.ffn_{t}_shexp.weight"),
                dims,
                320 + i as u64,
                0.1,
            );
        }

        let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "mixed_latent_test");
        write_kv_u32(&mut kv, "general.alignment", 32);
        write_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&3u64.to_le_bytes());
        header.extend_from_slice(&kv);
        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            data_off += (t.data.len() as u64).next_multiple_of(32);
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mut file = std::fs::File::create(path).expect("create synthetic mixed-latent gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        file.flush().expect("flush synthetic mixed-latent gguf");
    }

    pub(crate) fn open_synthetic_mixed_latent_runner(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
    ) -> Result<MetalStepRunner, EngError> {
        open_synthetic_mixed_latent_runner_with_steer(path, cache_rows, max_chunk, None)
    }

    pub(crate) fn open_synthetic_mixed_latent_runner_with_steer(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
    ) -> Result<MetalStepRunner, EngError> {
        let context = cache_rows.max(32);
        let build = move |_p: &Path,
                          ctx: &MetalContext,
                          _w: &mut MetalWeights,
                          _c: usize,
                          _m: usize| {
            let gen_vec = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
                let mut s = seed;
                (0..len)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
                    })
                    .collect()
            };
            let site_for = |layer: usize| Site::Mixed {
                halves: ["attn", "ffn"].map(|h| {
                    ["fn", "base", "scale"].map(|t| format!("blk.{layer}.hc_{h}_{t}.weight"))
                }),
            };
            let layers = vec![
                Layer {
                    norms: [
                        Some("blk.0.attn_norm.weight".into()),
                        Some("blk.0.ffn_norm.weight".into()),
                    ],
                    site: site_for(0),
                    mixer: Mixer::Delta {
                        slot: 0,
                        names: Box::new(delta::DeltaNames {
                            rule: delta::RuleNames::Channels {
                                inputs: ["attn_q", "attn_k", "attn_v", "ssm_g"]
                                    .map(|t| format!("blk.0.{t}.weight")),
                                decay_a: "blk.0.ssm_f_a.weight".into(),
                                decay_b: "blk.0.ssm_f_b.weight".into(),
                                rank: 16,
                                beta: "blk.0.ssm_beta.weight".into(),
                                delta: "blk.0.ssm_rda.weight".into(),
                                lower_bound: -4.0,
                                norm_eps: 1e-5,
                            },
                            out: "blk.0.attn_output.weight".into(),
                            conv: "blk.0.ssm_conv1d.weight".into(),
                            a: "blk.0.ssm_a".into(),
                            dt_bias: "blk.0.ssm_dt.bias".into(),
                            norm: "blk.0.ssm_norm.weight".into(),
                        }),
                    },
                    forward: Forward::Dense(
                        ["gate", "up", "down"].map(|t| format!("blk.0.ffn_{t}.weight")),
                    ),
                },
                Layer {
                    norms: [
                        Some("blk.1.attn_norm.weight".into()),
                        Some("blk.1.ffn_norm.weight".into()),
                    ],
                    site: site_for(1),
                    mixer: Mixer::Attend {
                        slot: 0,
                        scoring: Scoring::Latent(Box::new(attend::latent::Names {
                            query_low: "blk.1.attn_q_a.weight".into(),
                            query_norm: "blk.1.attn_q_a_norm.weight".into(),
                            query: "blk.1.attn_q_b.weight".into(),
                            latent: "blk.1.attn_kv_a_mqa.weight".into(),
                            latent_norm: "blk.1.attn_kv_a_norm.weight".into(),
                            gate: "blk.1.attn_gate.weight".into(),
                            out: "blk.1.attn_output.weight".into(),
                        })),
                    },
                    forward: Forward::Routed(moe::Names {
                        router: "blk.1.ffn_gate_inp.weight".into(),
                        rule: moe::Router::Sigmoid {
                            bias: Some("blk.1.exp_probs_b.bias".into()),
                            rule: moe::SigmoidRule::Device,
                        },
                        stacks: ["gate", "up", "down"]
                            .map(|t| format!("blk.1.ffn_{t}_exps.weight")),
                        shared: ["gate", "up", "down"]
                            .map(|t| format!("blk.1.ffn_{t}_shexp.weight")),
                    }),
                },
            ];
            let wk_b = ctx.upload(&f32_bytes(&gen_vec(8 * 512 * 128, 500, 0.05)))?;
            let wv_b = ctx.upload(&f32_bytes(&gen_vec(8 * 128 * 512, 501, 0.05)))?;
            Ok(MixedLatentMetalSpec {
                family: "mixed_latent_test",
                hidden: 64,
                vocab: 32,
                context,
                eps: 1e-5,
                ffn_join: Join::Situ {
                    beta: 4.0,
                    linear_beta: 25.0,
                },
                forward_steer,
                layers,
                delta_dims: delta::Dims {
                    key_heads: 1,
                    key_dim: 128,
                    value_heads: 1,
                    value_dim: 128,
                    conv_kernel: 4,
                    conv_dim: 384,
                },
                channel_time_rank: 16,
                latent_dims: attend::latent::Dims {
                    heads: 8,
                    head_dim: 128,
                    key_dim: 128,
                    rank: 512,
                    rot_dims: 64,
                    query_rank: 64,
                    scale: (192.0f64).sqrt().recip() as f32,
                    eps: 1e-5,
                },
                slot_to_factor: vec![0],
                factors: vec![(wk_b, wv_b)],
                hc_eps: 1e-5,
                hc_magnitude: 2.0,
                moe: Some(moe::Dims {
                    hidden: 64,
                    inner: 64,
                    experts: 4,
                    used: 2,
                    gated_shared: false,
                }),
                dense_ff: Some(64),
                shared_ff: Some(64),
                max_ff: 64,
                position_encoding: PositionEncoding::rotary(64, 10_000.0, 1.0, 0, [0, 0, 0], None),
            })
        };
        MetalStepRunner::open_gguf_mixed_latent(path, cache_rows, max_chunk, build)
    }

    #[test]
    fn metal_runner_opens_synthetic_mixed_latent_gguf_and_matches_decode_prefill() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mixed-latent.gguf");
        write_synthetic_mixed_latent_gguf(&path);

        let mut runner =
            open_synthetic_mixed_latent_runner(&path, 16, 4).expect("open_gguf_mixed_latent");
        let vocab = runner.vocab();
        let prompt = [3u32, 11, 7];

        let dec0 = runner.decode_logits(prompt[0], 0).expect("seq dec0");
        let dec1 = runner.decode_logits(prompt[1], 1).expect("seq dec1");
        let dec2 = runner.decode_logits(prompt[2], 2).expect("seq dec2");
        let argmax = |v: &[f32]| -> u32 {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i as u32)
                .unwrap()
        };

        // 1. feed_tokens([t0, t1]) + decode_logits(t2) matches sequential decode.
        runner.reset().expect("reset prefill");
        runner.feed_tokens(&prompt[..2], 0).expect("feed_tokens");
        let kept = runner.keep(2).expect("keep at 2");
        let pre2 = runner
            .decode_logits(prompt[2], 2)
            .expect("decode after feed");
        let max_diff = pre2
            .iter()
            .zip(&dec2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "mixed-latent prefill+decode vs seq max_diff={max_diff}"
        );
        assert_eq!(argmax(&pre2), argmax(&dec2));

        // 1b. feed_embed_rows matches feed_tokens and guards invalid inputs without poisoning.
        assert!(runner.supports_embed_rows());
        let hidden = runner.hidden();
        let mut embed_rows = Vec::with_capacity(2 * hidden);
        for &tok in &prompt[..2] {
            embed_rows.extend_from_slice(&runner.embed_row_for_test(tok).expect("embed_row"));
        }
        runner.reset().expect("reset embed");
        runner
            .feed_embed_rows(&embed_rows, hidden, 0)
            .expect("feed_embed_rows");
        let emb2 = runner
            .decode_logits(prompt[2], 2)
            .expect("decode after embed");
        let emb_diff = emb2
            .iter()
            .zip(&pre2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            emb_diff <= 1e-6,
            "mixed-latent feed_embed_rows vs feed_tokens max_diff={emb_diff}"
        );
        assert_eq!(argmax(&emb2), argmax(&pre2));

        let mut stepper = MetalTokenStepper::new(runner);
        stepper.reset().expect("stepper reset");
        assert!(stepper.supports_embed_rows());
        assert!(stepper.feed_embed_rows(&[], hidden).is_ok());
        assert_eq!(stepper.fed(), 0);
        assert_eq!(stepper.generation, 0);
        assert!(!stepper.failed);
        let nan_row = vec![f32::NAN; hidden];
        for bad in [
            (&embed_rows[..hidden], hidden - 1),
            (&embed_rows[..hidden - 1], hidden),
            (nan_row.as_slice(), hidden),
        ] {
            assert!(
                matches!(
                    stepper.feed_embed_rows(bad.0, bad.1),
                    Err(EngError::BadRequest(_))
                ),
                "expected BadRequest for invalid embed input"
            );
            assert_eq!(stepper.fed(), 0);
            assert_eq!(stepper.generation, 0);
            assert!(!stepper.failed);
        }
        let oob = vec![0.0f32; 17 * hidden];
        assert!(matches!(
            stepper.feed_embed_rows(&oob, hidden),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(stepper.fed(), 0);
        assert_eq!(stepper.generation, 0);
        assert!(!stepper.failed);
        stepper
            .feed_embed_rows(&embed_rows, hidden)
            .expect("stepper feed_embed_rows after rejected calls");
        assert_eq!(stepper.fed(), 2);
        let step_emb2 = stepper.logits(prompt[2]).expect("stepper decode");
        assert_eq!(argmax(&step_emb2), argmax(&pre2));
        runner = stepper.runner;

        // 2. Greedy device argmax matches host argmax.
        runner.reset().expect("reset greedy");
        runner.feed_tokens(&prompt[..2], 0).expect("feed greedy");
        let greedy_id = runner
            .decode_greedy_id(prompt[2], 2, vocab)
            .expect("decode_greedy_id");
        assert_eq!(greedy_id, argmax(&dec2));

        // 3. Compact multi-row batch scoring (`hc_mean_rows` + batched head) matches sequential.
        runner.reset().expect("reset compact");
        let selected = [1u32, 2u32];
        let compact = runner
            .run_compact_batch_chunk(&prompt[..2], &selected, 0, vocab)
            .expect("compact batch");
        assert_eq!(compact.len(), 2);
        for (i, (c, d)) in compact.iter().zip([&dec0, &dec1]).enumerate() {
            let max_d = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_z = max_d + d.iter().map(|&v| (v - max_d).exp()).sum::<f32>().ln();
            let exp_lp = f64::from(d[selected[i] as usize] - log_z);
            assert!(
                (c.selected_logprob - exp_lp).abs() <= 1e-3,
                "compact row {i}: {} vs {exp_lp}",
                c.selected_logprob
            );
            assert_eq!(c.argmax, argmax(d));
        }

        // 4. keep/put_back running-state rewind preserves exact output.
        runner.reset_running().expect("reset_running");
        runner.put_back(&kept).expect("put_back at 2");
        let restored2 = runner.decode_logits(prompt[2], 2).expect("decode restored");
        let restore_diff = restored2
            .iter()
            .zip(&pre2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            restore_diff <= 1e-5,
            "mixed-latent put_back restore_diff={restore_diff}"
        );
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&y| (y as f64) * (y as f64))
            .sum::<f64>()
            .sqrt();
        dot / (na * nb)
    }

    #[test]
    fn synthetic_muse_and_routed_int8_g32_match_prefill_f16_and_disk_tier() {
        use crate::family::executor::ExecutorOps;
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
        use crate::family::step::metal_serve::{
            MetalDiskTierSpec, warm_and_build_metal_step_executor,
        };
        use crate::tokenizer::TokenizerIdentity;

        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Synthetic Muse-geometry (d=128, SWA RoPE + full NoPE + PostNorm + softcap).
        let muse_path = dir.path().join("tiny-muse-q8.gguf");
        write_synthetic_muse_gguf(&muse_path);
        let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 30) as u32).collect();

        let mut f16_muse =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, 64, 16, KvFormat::F16)
                .expect("open muse f16");
        let f16_bytes = f16_muse.live_bytes();
        f16_muse
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("f16 prefill");
        let f16_logits = f16_muse
            .decode_logits(*prompt.last().unwrap(), prompt.len() - 1)
            .expect("f16 logits");

        let mut q8_muse =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, 64, 16, KV_INT8_G32)
                .expect("open muse int8-g32");
        assert_eq!(q8_muse.kv_format(), KV_INT8_G32);
        assert_eq!(q8_muse.kv_format_tag(), "int8-g32");
        assert!(
            q8_muse.live_bytes() < f16_bytes,
            "expected Int8G32 live_bytes {} < F16 {}",
            q8_muse.live_bytes(),
            f16_bytes
        );

        let mut seq_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            seq_logits = q8_muse.decode_logits(tok, pos).expect("q8 seq decode");
        }
        q8_muse.reset().expect("reset");
        q8_muse
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("q8 chunked prefill");
        let q8_logits = q8_muse
            .decode_logits(*prompt.last().unwrap(), prompt.len() - 1)
            .expect("q8 prefill logits");
        let seq_vs_pf = seq_logits
            .iter()
            .zip(&q8_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            seq_vs_pf <= 5e-3,
            "muse Int8G32 prefill vs seq max_diff={seq_vs_pf}"
        );
        let cos = cosine_sim(&f16_logits, &q8_logits);
        assert!(cos >= 0.999, "muse Int8G32 vs F16 cosine={cos:.6}");
        drop(f16_muse);
        drop(q8_muse);

        // 2. Synthetic routed Qwen-geometry (d=256, gated + DeltaNet).
        let qwen_path = dir.path().join("tiny-qwen-q8.gguf");
        write_synthetic_qwen35moe_gguf(&qwen_path);
        let mut qwen_f16 =
            MetalStepRunner::open_gguf_qwen_with_kv_format(&qwen_path, 64, 16, KvFormat::F16)
                .expect("open qwen f16");
        let qwen_f16_bytes = qwen_f16.live_bytes();
        qwen_f16
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("qwen f16 prefill");
        let qwen_f16_logits = qwen_f16
            .decode_logits(*prompt.last().unwrap(), prompt.len() - 1)
            .expect("qwen f16 logits");

        let mut qwen_q8 =
            MetalStepRunner::open_gguf_qwen_with_kv_format(&qwen_path, 64, 16, KV_INT8_G32)
                .expect("open qwen int8-g32");
        assert!(
            qwen_q8.live_bytes() < qwen_f16_bytes,
            "expected routed Int8G32 live_bytes {} < F16 {}",
            qwen_q8.live_bytes(),
            qwen_f16_bytes
        );
        qwen_q8
            .feed_tokens(&prompt[..prompt.len() - 1], 0)
            .expect("qwen q8 prefill");
        let qwen_q8_logits = qwen_q8
            .decode_logits(*prompt.last().unwrap(), prompt.len() - 1)
            .expect("qwen q8 logits");
        let qwen_cos = cosine_sim(&qwen_f16_logits, &qwen_q8_logits);
        assert!(
            qwen_cos >= 0.999,
            "qwen Int8G32 vs F16 cosine={qwen_cos:.6}"
        );
        drop(qwen_f16);
        drop(qwen_q8);

        // 3. Framed row-major NVMe disk save/restore + cross-format fail-closed rejection.
        let disk_muse_path = dir.path().join("tiny-muse-disk-q8.gguf");
        let long_len = crate::family::kv_disk::MIN_POSITIONS + 16;
        let q8_ctx = (long_len + 64) as u32;
        write_synthetic_muse_gguf_with_ctx(&disk_muse_path, q8_ctx);
        let cache_dir = dir.path().join("kv-cache");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(cache_dir),
            quota_bytes: Some(256 << 20),
        };
        let text_id = TokenizerIdentity {
            tokenizer_json: [0x31; 32],
            tokenizer_config_json: [0x32; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x34; 32],
        };
        let long_prompt: Vec<u32> = (0..long_len).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let limits = StoreLimits {
            roots: 0,
            entries: 34,
        };
        let open_exec = |fmt: KvFormat| {
            let runner = MetalStepRunner::open_gguf_muse_with_kv_format(
                &disk_muse_path,
                q8_ctx as usize + 1,
                16,
                fmt,
            )
            .expect("open muse disk");
            crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    warm_and_build_metal_step_executor(
                        runner,
                        vec![],
                        32,
                        q8_ctx,
                        16,
                        Some(limits),
                        MetalDiskTierSpec {
                            label: "muse-q8-test",
                            family_dir: "muse_glimmer",
                            adapter: "metal-step-test",
                            kv_cache: Some(&kv_cfg),
                            text_identity: &text_id,
                            numeric_path: "metal;kv=f16;prefill=16".to_owned(),
                            default_on: false,
                        },
                    )
                },
            )
            .expect("build exec")
            .0
        };
        let tail_tok = 3u32;
        let decode_next = |step: &mut MetalTokenStepper| {
            step.feed(*long_prompt.last().unwrap()).expect("feed last");
            step.logits(tail_tok).expect("tail logits")
        };
        let mut exec_a = open_exec(KV_INT8_G32);
        let mut sess_a = DecodeSession::default();
        exec_a.reset(&mut sess_a).expect("reset a");
        exec_a
            .prefill(&mut sess_a, &long_prompt)
            .expect("prefill a");
        assert!(
            exec_a
                .save_prefix(&sess_a, &long_prompt, SaveKind::Tip)
                .expect("save tip")
        );
        exec_a.background_drain();
        let ref_logits = decode_next(exec_a.step_mut());
        drop(exec_a);

        let mut query_prompt = long_prompt.clone();
        query_prompt.push(tail_tok);

        let mut exec_b = open_exec(KV_INT8_G32);
        let mut sess_b = DecodeSession::default();
        let restored = exec_b
            .restore_prefix(&mut sess_b, &query_prompt)
            .expect("restore b");
        assert_eq!(restored, long_len);
        let disk_logits = decode_next(exec_b.step_mut());
        let max_abs = ref_logits
            .iter()
            .zip(&disk_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_abs, 0.0, "Int8G32 disk restore vs ref mismatch");
        drop(exec_b);

        // Fresh F16 executor must NOT hit the Int8G32 disk entry.
        let mut exec_c = open_exec(KvFormat::F16);
        let mut sess_c = DecodeSession::default();
        assert_eq!(
            exec_c
                .restore_prefix(&mut sess_c, &query_prompt)
                .expect("cross-format miss"),
            0
        );
    }

    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and MUSE_GLIMMER_TOKENIZER_DIR on Apple Silicon Metal"]
    fn real_gguf_muse_metal_int8_g32_qual_smoke() {
        use crate::family::executor::ExecutorOps;
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
        use crate::family::step::metal_serve::{
            MetalDiskTierSpec, warm_and_build_metal_step_executor,
        };
        use crate::tokenizer::TokenizerBundle;

        let gguf = std::path::PathBuf::from(
            std::env::var("MUSE_GLIMMER_GGUF_FILE").expect("MUSE_GLIMMER_GGUF_FILE"),
        );
        let tok_dir = std::path::PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").expect("MUSE_GLIMMER_TOKENIZER_DIR"),
        );
        let bundle = TokenizerBundle::load_observed(&tok_dir).expect("load tokenizer");
        let vocab = bundle.vocab_size() as usize;
        let text_id = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();

        // 1. 262K Int8G32 open + 1-token smoke.
        let t0 = std::time::Instant::now();
        let mut r262 =
            MetalStepRunner::open_gguf_muse_with_kv_format(&gguf, 262_145, 1024, KV_INT8_G32)
                .expect("open 262K Int8G32");
        let open_s = t0.elapsed().as_secs_f64();
        let live_262_mib = r262.live_bytes() as f64 / (1024.0 * 1024.0);
        let ws_mib =
            r262.recommended_max_working_set_size().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        let (tok0, _) = r262.decode_greedy(200_000, 0).expect("tok0");
        eprintln!(
            "MUSE_METAL_Q8_262K open_s={open_s:.2} live_mib={live_262_mib:.1} working_set_mib={ws_mib:.1} tok0={tok0}"
        );
        drop(r262);

        // 2. 32K SWA-wrap (2,560 tokens > 2,048) warm prefix reuse + fresh-executor disk restore.
        const CTX: u32 = 32_768;
        const CHUNK: usize = 256;
        const TURN1_TOKENS: usize = 2_560;
        const DECODE_STEPS: usize = 64;
        let mut turn1 = bundle
            .tokenizer()
            .encode("Review the following telemetry log and prepare a concise summary:\n")
            .expect("encode seed");
        let filler = bundle
            .tokenizer()
            .encode("Frame ok: latency 12.4 ms, active pages 256, ring aligned, checksum valid.\n")
            .expect("encode filler");
        while turn1.len() < TURN1_TOKENS {
            turn1.extend_from_slice(&filler);
        }
        turn1.truncate(TURN1_TOKENS);
        let tail_q = bundle
            .tokenizer()
            .encode("\nSummarize the key invariant in one short sentence.")
            .expect("encode tail");
        let mut full_prompt = turn1.clone();
        full_prompt.extend_from_slice(&tail_q);

        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join("kv-q8");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(cache_dir),
            quota_bytes: Some(8u64 << 30),
        };
        let limits = StoreLimits {
            roots: 0,
            entries: 34,
        };
        let argmax_low_id = |logits: &[f32]| -> u32 {
            let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i as u32
        };
        let open_exec = |fmt: KvFormat| {
            let runner = MetalStepRunner::open_gguf_muse_with_kv_format(
                &gguf,
                (CTX as usize) + 1,
                CHUNK,
                fmt,
            )
            .expect("open 32K Muse Metal");
            warm_and_build_metal_step_executor(
                runner,
                eos.clone(),
                vocab,
                CTX,
                CHUNK,
                Some(limits),
                MetalDiskTierSpec {
                    label: "muse-metal-q8-qual",
                    family_dir: "muse_glimmer",
                    adapter: "metal-step",
                    kv_cache: Some(&kv_cfg),
                    text_identity: &text_id,
                    numeric_path: format!("metal;kv=f16;prefill={CHUNK}"),
                    default_on: false,
                },
            )
            .expect("exec")
        };
        let decode_tail = |step: &mut MetalTokenStepper| {
            step.feed(turn1[TURN1_TOKENS - 1]).expect("pending");
            step.feed_rows(&tail_q[..tail_q.len() - 1]).expect("tail");
            let first = step.logits(*tail_q.last().unwrap()).expect("l0");
            let mut toks = vec![argmax_low_id(&first)];
            for _ in 1..DECODE_STEPS {
                let l = step.logits(*toks.last().unwrap()).expect("dec");
                toks.push(argmax_low_id(&l));
            }
            (first, toks)
        };
        let (mut exec_a, live_32, note_a) = open_exec(KV_INT8_G32);
        let mut st_a = DecodeSession::default();
        exec_a.reset(&mut st_a).expect("reset a");
        let tc = std::time::Instant::now();
        for start in (0..TURN1_TOKENS).step_by(CHUNK) {
            exec_a
                .prefill(&mut st_a, &turn1[start..start + CHUNK])
                .expect("cold prefill");
        }
        let cold_s = tc.elapsed().as_secs_f64();
        assert!(
            exec_a
                .save_prefix(&st_a, &turn1, SaveKind::Tip)
                .expect("save tip")
        );
        exec_a.background_drain();
        let td = std::time::Instant::now();
        let (ref_logits, q8_seq) = decode_tail(exec_a.step_mut());
        let dec_s = td.elapsed().as_secs_f64();

        let mut st_warm = DecodeSession::default();
        let tw = std::time::Instant::now();
        assert_eq!(
            exec_a
                .restore_prefix(&mut st_warm, &full_prompt)
                .expect("warm"),
            TURN1_TOKENS
        );
        let warm_ms = tw.elapsed().as_secs_f64() * 1e3;
        let (warm_logits, warm_toks) = decode_tail(exec_a.step_mut());
        let warm_max_abs = ref_logits
            .iter()
            .zip(&warm_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(warm_toks, q8_seq);
        drop(exec_a);

        let (mut exec_b, _, _) = open_exec(KV_INT8_G32);
        let mut st_disk = DecodeSession::default();
        let tr = std::time::Instant::now();
        assert_eq!(
            exec_b
                .restore_prefix(&mut st_disk, &full_prompt)
                .expect("disk"),
            TURN1_TOKENS
        );
        let disk_ms = tr.elapsed().as_secs_f64() * 1e3;
        let (disk_logits, disk_toks) = decode_tail(exec_b.step_mut());
        let disk_max_abs = ref_logits
            .iter()
            .zip(&disk_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(disk_toks, q8_seq);
        drop(exec_b);

        // Compare step-0 cosine and 64-token greedy agreement vs F16.
        let (mut exec_f16, _, _) = open_exec(KvFormat::F16);
        let mut st_f = DecodeSession::default();
        exec_f16.reset(&mut st_f).expect("reset f16");
        for start in (0..TURN1_TOKENS).step_by(CHUNK) {
            exec_f16
                .prefill(&mut st_f, &turn1[start..start + CHUNK])
                .expect("f16 prefill");
        }
        let (f16_logits, f16_seq) = decode_tail(exec_f16.step_mut());
        let cos0 = cosine_sim(&f16_logits, &ref_logits);
        let agree = q8_seq.iter().zip(&f16_seq).filter(|(a, b)| a == b).count();
        eprintln!(
            "MUSE_METAL_Q8_32K live_mib={:.1} cold_s={cold_s:.2} dec64_s={dec_s:.2} warm_ms={warm_ms:.2} warm_max_abs={warm_max_abs:.6} disk_ms={disk_ms:.2} disk_max_abs={disk_max_abs:.6} step0_cos={cos0:.6} f16_agree={agree}/{DECODE_STEPS}{note_a}",
            live_32 as f64 / (1024.0 * 1024.0)
        );
    }

    struct MemNgramSource {
        row_dim: usize,
        row_bytes: usize,
        vocab: usize,
        table: Vec<u8>,
    }

    impl NgramRowSource for MemNgramSource {
        fn row_dim(&self) -> usize {
            self.row_dim
        }

        fn row_bytes(&self) -> usize {
            self.row_bytes
        }

        fn plan(
            &self,
            history: &[u32],
            token: u32,
        ) -> Result<crate::family::step::input_rows::RowPlan, EngError> {
            let prev = history.last().copied().unwrap_or(0);
            let r0 = (token as u64) % (self.vocab as u64);
            let r1 =
                ((prev as u64).wrapping_mul(3).wrapping_add(token as u64)) % (self.vocab as u64);
            Ok(crate::family::step::input_rows::RowPlan {
                rows: vec![r0, r1],
                history: vec![token],
            })
        }

        fn read_rows(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<(), EngError> {
            for &r in rows {
                let off = (r as usize) * self.row_bytes;
                out.extend_from_slice(&self.table[off..off + self.row_bytes]);
            }
            Ok(())
        }
    }

    struct SyntheticQwen4Ref {
        hidden: usize,
        vocab: usize,
        branches: usize,
        rank: usize,
        eps: f32,
        key_heads: usize,
        key_dim: usize,
        value_heads: usize,
        value_dim: usize,
        conv_kernel: usize,
        experts: usize,
        used: usize,
        ff: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        rot_dims: usize,
        idx_heads: usize,
        idx_dim: usize,
        ratio: usize,
        budget: usize,
        ngram_embed: usize,
        ngram_row_dim: usize,
        ngram_row_bytes: usize,
        ngram_rows_per_token: usize,
        ngram_conv_k: usize,
        ngram_order: usize,
        ngram_scale: f32,
        hyper_bf16: bool,
        inv_freq: Vec<f32>,
        ple_table: Vec<u8>,
        tensors: std::collections::HashMap<String, Vec<f64>>,
    }

    struct RefState {
        conv_ring: Vec<f64>,
        rec: Vec<f64>,
        history: Vec<u32>,
        ple_ring: Vec<f64>,
        k_cache: Vec<Vec<f64>>,
        v_cache: Vec<Vec<f64>>,
        idx_ring: Vec<Vec<f64>>,
        idx_keys: Vec<Vec<f64>>,
    }

    impl SyntheticQwen4Ref {
        fn w(&self, name: &str) -> &[f64] {
            self.tensors
                .get(name)
                .unwrap_or_else(|| panic!("missing ref tensor {name}"))
        }

        fn shifted(&self, name: &str) -> Vec<f64> {
            self.w(name).iter().map(|&v| v - 1.0).collect()
        }

        fn matvec(&self, name: &str, x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
            let w = self.w(name);
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| a * b)
                        .sum()
                })
                .collect()
        }

        fn matvec_slice(w: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| a * b)
                        .sum()
                })
                .collect()
        }

        fn sigmoid(x: f64) -> f64 {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        }

        fn silu(x: f64) -> f64 {
            x * Self::sigmoid(x)
        }

        fn rms_plain(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
            let ss: f64 = x.iter().map(|&v| v * v).sum();
            let denom = (ss / x.len() as f64 + eps).sqrt();
            x.iter().zip(w).map(|(&v, &wi)| v * wi / denom).collect()
        }

        fn rms_zero_centered(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
            let ss: f64 = x.iter().map(|&v| v * v).sum();
            let denom = (ss / x.len() as f64 + eps).sqrt();
            x.iter()
                .zip(w)
                .map(|(&v, &wi)| v * (1.0 + wi) / denom)
                .collect()
        }

        fn rope(x: &mut [f64], inv_freq: &[f32], pos: usize) {
            let half = inv_freq.len();
            for j in 0..half {
                let (sn, cs) = (pos as f64 * f64::from(inv_freq[j])).sin_cos();
                let (a, b) = (x[j], x[j + half]);
                x[j] = a * cs - b * sn;
                x[j + half] = a * sn + b * cs;
            }
        }

        fn round_trip_int8g32(src: &[f64]) -> Vec<f64> {
            let mut out = vec![0.0f64; src.len()];
            for g in 0..(src.len() / 32) {
                let lo = g * 32;
                let amax = src[lo..lo + 32]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                let scale = f16::from_f32((amax as f32) / 127.0).to_f64();
                for (dst, &val) in out[lo..lo + 32].iter_mut().zip(&src[lo..lo + 32]) {
                    let q = if scale == 0.0 || !scale.is_finite() {
                        0.0f32
                    } else {
                        ((val as f32) / (scale as f32))
                            .round_ties_even()
                            .clamp(-127.0, 127.0)
                    };
                    *dst = f64::from(q) * scale;
                }
            }
            out
        }

        fn hyper_read(
            &self,
            resid: &[f64],
            norm: &str,
            down: &str,
            up: &str,
            inject: Option<&str>,
        ) -> (Vec<f64>, Option<Vec<f64>>) {
            let (b, h, r, w) = (
                self.branches,
                self.hidden,
                self.rank,
                self.branches * self.hidden,
            );
            let nw: Vec<f64> = self
                .w(norm)
                .iter()
                .map(|&v| {
                    let s = (v - 1.0) as f32;
                    if self.hyper_bf16 {
                        f64::from(bf16::from_f32(s).to_f32())
                    } else {
                        f64::from(f16::from_f32(s).to_f32())
                    }
                })
                .collect();
            let mut normed = vec![0.0f64; w];
            for s in 0..b {
                let off = s * h;
                normed[off..off + h].copy_from_slice(&Self::rms_zero_centered(
                    &resid[off..off + h],
                    &nw[off..off + h],
                    f64::from(self.eps),
                ));
            }
            let bf = b as f64;
            let down_raw = self.matvec(down, &normed, r, w);
            let low: Vec<f64> = down_raw.into_iter().map(|v| Self::silu(v / bf)).collect();
            let gate = inject.map(|inj| {
                self.matvec(inj, &normed, b, w)
                    .into_iter()
                    .map(|v| 2.0 * Self::sigmoid(v / bf))
                    .collect()
            });
            let mix = self.matvec(up, &low, w, r);
            let mixed: Vec<f64> = (0..h)
                .map(|d| {
                    (0..b)
                        .map(|s| Self::sigmoid(mix[s * h + d]) * normed[s * h + d])
                        .sum::<f64>()
                        / bf
                })
                .collect();
            (mixed, gate)
        }

        fn hyper_apply(&self, resid: &mut [f64], gate: &[f64], branch: &[f64]) {
            for s in 0..self.branches {
                for d in 0..self.hidden {
                    resid[s * self.hidden + d] += gate[s] * branch[d];
                }
            }
        }

        fn delta_step(&self, x: &[f64], conv_ring: &mut [f64], rec: &mut [f64]) -> Vec<f64> {
            let (kh, kd, vh, vd, ck) = (
                self.key_heads,
                self.key_dim,
                self.value_heads,
                self.value_dim,
                self.conv_kernel,
            );
            let q_dim = kh * kd;
            let v_dim = vh * vd;
            let conv_dim = 2 * q_dim + v_dim;
            let qkv_gate = self.matvec(
                "blk.0.attn_qkv_gate.weight",
                x,
                conv_dim + v_dim,
                self.hidden,
            );
            let ba = self.matvec("blk.0.ssm_beta_alpha.weight", x, 2 * vh, self.hidden);
            let taps = self.w("blk.0.ssm_conv1d.weight");
            let mut conv = vec![0.0f64; conv_dim];
            for c in 0..conv_dim {
                let mut acc = taps[c * ck + (ck - 1)] * qkv_gate[c];
                for k in 0..(ck - 1) {
                    acc += taps[c * ck + k] * conv_ring[c * (ck - 1) + k];
                }
                conv[c] = Self::silu(acc);
                conv_ring.copy_within((c * (ck - 1) + 1)..((c + 1) * (ck - 1)), c * (ck - 1));
                conv_ring[c * (ck - 1) + (ck - 2)] = qkv_gate[c];
            }
            let a_w = self.w("blk.0.ssm_a");
            let dt_b = self.w("blk.0.ssm_dt.bias");
            let norm_w = self.w("blk.0.ssm_norm.weight");
            let z = &qkv_gate[conv_dim..];
            let mut read = vec![0.0f64; v_dim];
            let inv_sqrt_d = 1.0 / (kd as f64).sqrt();
            for h in 0..vh {
                let k_head = h % kh;
                let q_raw = &conv[k_head * kd..(k_head + 1) * kd];
                let k_raw = &conv[q_dim + k_head * kd..q_dim + (k_head + 1) * kd];
                let v_raw = &conv[2 * q_dim + h * vd..2 * q_dim + (h + 1) * vd];
                let q_ss: f64 = q_raw.iter().map(|&u| u * u).sum();
                let k_ss: f64 = k_raw.iter().map(|&u| u * u).sum();
                let q_inv = 1.0 / (q_ss + f64::from(self.eps)).sqrt() * inv_sqrt_d;
                let k_inv = 1.0 / (k_ss + f64::from(self.eps)).sqrt();
                let sq: Vec<f64> = q_raw.iter().map(|&u| u * q_inv).collect();
                let sk: Vec<f64> = k_raw.iter().map(|&u| u * k_inv).collect();
                let alpha = ba[vh + h] + dt_b[h];
                let sp = if alpha > 20.0 {
                    alpha
                } else {
                    (1.0 + alpha.exp()).ln()
                };
                let decay = (sp * a_w[h]).exp();
                let beta = Self::sigmoid(ba[h]);
                let st = &mut rec[h * kd * vd..(h + 1) * kd * vd];
                let mut o = vec![0.0f64; vd];
                for j in 0..vd {
                    let mut pred = 0.0f64;
                    for i in 0..kd {
                        st[i * vd + j] *= decay;
                        pred += st[i * vd + j] * sk[i];
                    }
                    let delta = (v_raw[j] - pred) * beta;
                    let mut oj = 0.0f64;
                    for i in 0..kd {
                        st[i * vd + j] += sk[i] * delta;
                        oj += st[i * vd + j] * sq[i];
                    }
                    o[j] = oj;
                }
                let o_norm = Self::rms_plain(&o, norm_w, f64::from(self.eps));
                for j in 0..vd {
                    read[h * vd + j] = o_norm[j] * Self::sigmoid(z[h * vd + j]);
                }
            }
            self.matvec("blk.0.ssm_out.weight", &read, self.hidden, v_dim)
        }

        fn moe_step(&self, stem: &str, x: &[f64]) -> Vec<f64> {
            let logits = self.matvec(
                &format!("{stem}.ffn_gate_inp.weight"),
                x,
                self.experts,
                self.hidden,
            );
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let mut probs: Vec<(usize, f64)> = exps
                .into_iter()
                .enumerate()
                .map(|(i, e)| (i, e / sum_e))
                .collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let top_sum: f64 = probs[..self.used].iter().map(|p| p.1).sum();
            let g_exps = self.w(&format!("{stem}.ffn_gate_exps.weight"));
            let u_exps = self.w(&format!("{stem}.ffn_up_exps.weight"));
            let d_exps = self.w(&format!("{stem}.ffn_down_exps.weight"));
            let mut out = vec![0.0f64; self.hidden];
            for &(eid, raw_p) in &probs[..self.used] {
                let weight = raw_p / top_sum;
                let g_off = eid * self.ff * self.hidden;
                let d_off = eid * self.hidden * self.ff;
                let g = Self::matvec_slice(
                    &g_exps[g_off..g_off + self.ff * self.hidden],
                    x,
                    self.ff,
                    self.hidden,
                );
                let u = Self::matvec_slice(
                    &u_exps[g_off..g_off + self.ff * self.hidden],
                    x,
                    self.ff,
                    self.hidden,
                );
                let act: Vec<f64> = g
                    .into_iter()
                    .zip(u)
                    .map(|(gi, ui)| Self::silu(gi) * ui)
                    .collect();
                let down = Self::matvec_slice(
                    &d_exps[d_off..d_off + self.hidden * self.ff],
                    &act,
                    self.hidden,
                    self.ff,
                );
                for (dst, &d_val) in out.iter_mut().zip(&down) {
                    *dst += weight * d_val;
                }
            }
            let sg_w = self.w(&format!("{stem}.ffn_gate_inp_shexp.weight"));
            let sg_gate = Self::sigmoid(sg_w.iter().zip(x).map(|(&a, &b)| a * b).sum());
            let sg = self.matvec(
                &format!("{stem}.ffn_gate_shexp.weight"),
                x,
                self.ff,
                self.hidden,
            );
            let su = self.matvec(
                &format!("{stem}.ffn_up_shexp.weight"),
                x,
                self.ff,
                self.hidden,
            );
            let s_act: Vec<f64> = sg
                .into_iter()
                .zip(su)
                .map(|(gi, ui)| Self::silu(gi) * ui)
                .collect();
            let s_down = self.matvec(
                &format!("{stem}.ffn_down_shexp.weight"),
                &s_act,
                self.hidden,
                self.ff,
            );
            for (dst, &sd_val) in out.iter_mut().zip(&s_down) {
                *dst += sg_gate * sd_val;
            }
            out
        }

        fn ple_step(&self, tok: u32, history: &mut Vec<u32>, resid: &mut [f64], ring: &mut [f64]) {
            let prev = history.last().copied().unwrap_or(0);
            *history = vec![tok];
            let r0 = (tok as usize) % self.vocab;
            let r1 = (prev as usize * 3 + tok as usize) % self.vocab;
            let mut raw = Vec::with_capacity(self.ngram_rows_per_token * self.ngram_row_bytes);
            for r in [r0, r1] {
                let off = r * self.ngram_row_bytes;
                raw.extend_from_slice(&self.ple_table[off..off + self.ngram_row_bytes]);
            }
            let decoded: Vec<f64> = dequantize(crate::weights::GgufType::Iq4Nl, &raw)
                .expect("ref dequantize iq4_nl")
                .into_iter()
                .map(|v| f64::from(v) * f64::from(self.ngram_scale))
                .collect();
            let width = self.branches * self.hidden;
            let keys = self.matvec("blk.1.ple_key.weight", &decoded, width, self.ngram_embed);
            let val = self.matvec(
                "blk.1.ple_value.weight",
                &decoded,
                self.hidden,
                self.ngram_embed,
            );
            let nk = self.shifted("blk.1.ple_norm_key.weight");
            let nq = self.shifted("blk.1.ple_norm_query.weight");
            let nc = self.shifted("blk.1.ple_norm_conv.weight");
            let conv = self.w("blk.1.ple_conv1d.weight");
            let mut gated = vec![0.0f64; width];
            let mut normed = vec![0.0f64; width];
            for b in 0..self.branches {
                let (lo, hi) = (b * self.hidden, (b + 1) * self.hidden);
                let kn = Self::rms_zero_centered(&keys[lo..hi], &nk[lo..hi], f64::from(self.eps));
                let qn = Self::rms_zero_centered(&resid[lo..hi], &nq[lo..hi], f64::from(self.eps));
                let dot: f64 = kn.iter().zip(&qn).map(|(a, b)| a * b).sum();
                let d = dot / (self.hidden as f64).sqrt();
                let shaped = d.abs().max(1e-6).sqrt().copysign(d);
                let g = Self::sigmoid(shaped);
                for (dst, &v_i) in gated[lo..hi].iter_mut().zip(&val) {
                    *dst = g * v_i;
                }
                let ns = Self::rms_zero_centered(&gated[lo..hi], &nc[lo..hi], f64::from(self.eps));
                normed[lo..hi].copy_from_slice(&ns);
            }
            let taps = self.ngram_conv_k - 1;
            let stride = taps * self.ngram_order;
            for c in 0..width {
                let kw = &conv[c * self.ngram_conv_k..(c + 1) * self.ngram_conv_k];
                let slot = &mut ring[c * stride..(c + 1) * stride];
                let mut acc = kw[taps] * normed[c];
                for (k, &wk) in kw[..taps].iter().enumerate() {
                    acc += wk * slot[k * self.ngram_order];
                }
                resid[c] += gated[c] + acc * Self::sigmoid(acc);
                slot.copy_within(1..stride, 0);
                slot[stride - 1] = normed[c];
            }
        }

        fn sparse_attn_step(&self, x: &[f64], pos: usize, state: &mut RefState) -> Vec<f64> {
            let (hq, hkv, hd, ih, id) = (self.hq, self.hkv, self.hd, self.idx_heads, self.idx_dim);
            let qg = self.matvec("blk.1.attn_q.weight", x, 2 * hq * hd, self.hidden);
            let k_proj = self.matvec("blk.1.attn_k.weight", x, hkv * hd, self.hidden);
            let v_proj = self.matvec("blk.1.attn_v.weight", x, hkv * hd, self.hidden);
            let qn_w = self.w("blk.1.attn_q_norm.weight");
            let kn_w = self.w("blk.1.attn_k_norm.weight");
            let mut qs = Vec::with_capacity(hq);
            let mut gs = Vec::with_capacity(hq);
            for h in 0..hq {
                let off = h * 2 * hd;
                let mut qh = Self::rms_plain(&qg[off..off + hd], qn_w, f64::from(self.eps));
                Self::rope(&mut qh, &self.inv_freq, pos);
                qs.push(qh);
                gs.push(qg[off + hd..off + 2 * hd].to_vec());
            }
            for kh in 0..hkv {
                let off = kh * hd;
                let mut k_h = Self::rms_plain(&k_proj[off..off + hd], kn_w, f64::from(self.eps));
                Self::rope(&mut k_h, &self.inv_freq, pos);
                state.k_cache[pos][off..off + hd].copy_from_slice(&k_h);
                state.v_cache[pos][off..off + hd].copy_from_slice(&v_proj[off..off + hd]);
            }
            let iq_raw = self.matvec("blk.1.indexer.q_proj.weight", x, ih * id, self.hidden);
            let ik_raw = self.matvec("blk.1.indexer.k_proj.weight", x, id, self.hidden);
            let iqn_w = self.shifted("blk.1.indexer.q_norm.weight");
            let ikn_w = self.shifted("blk.1.indexer.k_norm.weight");
            state.idx_ring[pos % self.ratio] = ik_raw;
            if (pos + 1).is_multiple_of(self.ratio) {
                let mut pooled = vec![0.0f64; id];
                for row in state.idx_ring.iter().take(self.ratio) {
                    for (dst, &v_d) in pooled.iter_mut().zip(row) {
                        *dst += v_d / self.ratio as f64;
                    }
                }
                let mut kn = Self::rms_zero_centered(&pooled, &ikn_w, f64::from(self.eps));
                Self::rope(&mut kn, &self.inv_freq, (pos / self.ratio) * self.ratio);
                state.idx_keys.push(Self::round_trip_int8g32(&kn));
            }
            let complete = (pos + 1) / self.ratio;
            let budget_blocks = self.budget / self.ratio;
            let mut chosen: Vec<usize> = if complete <= budget_blocks {
                (0..complete).collect()
            } else {
                let mut q_idx = Vec::with_capacity(ih);
                for h in 0..ih {
                    let mut qh = Self::rms_zero_centered(
                        &iq_raw[h * id..(h + 1) * id],
                        &iqn_w,
                        f64::from(self.eps),
                    );
                    Self::rope(&mut qh, &self.inv_freq, pos);
                    q_idx.push(qh);
                }
                let scale = 1.0 / (id as f64).sqrt();
                let mut scored: Vec<(usize, f64)> = (0..complete)
                    .map(|b| {
                        let s: f64 = q_idx
                            .iter()
                            .map(|qh| {
                                qh.iter()
                                    .zip(&state.idx_keys[b])
                                    .map(|(&a, &c)| a * c)
                                    .sum::<f64>()
                                    .max(0.0)
                            })
                            .sum::<f64>()
                            * scale;
                        (b, s)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                let mut top: Vec<usize> = scored[..budget_blocks].iter().map(|s| s.0).collect();
                top.sort_unstable();
                top
            };
            let mut positions = Vec::new();
            for b in chosen.drain(..) {
                for r in 0..self.ratio {
                    positions.push(b * self.ratio + r);
                }
            }
            for p in (complete * self.ratio)..=pos {
                positions.push(p);
            }
            let scale = 1.0 / (hd as f64).sqrt();
            let group = hq / hkv;
            let mut attended = vec![0.0f64; hq * hd];
            for h in 0..hq {
                let kh = h / group;
                let scores: Vec<f64> = positions
                    .iter()
                    .map(|&p| {
                        qs[h]
                            .iter()
                            .zip(&state.k_cache[p][kh * hd..(kh + 1) * hd])
                            .map(|(&a, &c)| a * c)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for d in 0..hd {
                    let v: f64 = positions
                        .iter()
                        .zip(&exps)
                        .map(|(&p, &e)| (e / sum_e) * state.v_cache[p][kh * hd + d])
                        .sum();
                    attended[h * hd + d] = v * Self::sigmoid(gs[h][d]);
                }
            }
            self.matvec("blk.1.attn_output.weight", &attended, self.hidden, hq * hd)
        }

        fn step(&self, tok: u32, pos: usize, state: &mut RefState) -> Vec<f32> {
            let emb = &self.w("token_embd.weight")
                [(tok as usize) * self.hidden..(tok as usize + 1) * self.hidden];
            let mut resid = Vec::with_capacity(self.branches * self.hidden);
            for _ in 0..self.branches {
                resid.extend_from_slice(emb);
            }
            // blk.0: gated hyper + DeltaNet + routed MoE.
            let (x0, g0) = self.hyper_read(
                &resid,
                "blk.0.attn_hc_norm.weight",
                "blk.0.attn_hc_down.weight",
                "blk.0.attn_hc_up.weight",
                Some("blk.0.attn_hc_inject.weight"),
            );
            let d_out = self.delta_step(&x0, &mut state.conv_ring, &mut state.rec);
            self.hyper_apply(&mut resid, g0.as_deref().unwrap(), &d_out);
            let (x0f, g0f) = self.hyper_read(
                &resid,
                "blk.0.ffn_hc_norm.weight",
                "blk.0.ffn_hc_down.weight",
                "blk.0.ffn_hc_up.weight",
                Some("blk.0.ffn_hc_inject.weight"),
            );
            let m0 = self.moe_step("blk.0", &x0f);
            self.hyper_apply(&mut resid, g0f.as_deref().unwrap(), &m0);
            // PLE n-gram block before layer 1.
            self.ple_step(tok, &mut state.history, &mut resid, &mut state.ple_ring);
            // blk.1: gated hyper + QSA sparse attention + routed MoE.
            let (x1, g1) = self.hyper_read(
                &resid,
                "blk.1.attn_hc_norm.weight",
                "blk.1.attn_hc_down.weight",
                "blk.1.attn_hc_up.weight",
                Some("blk.1.attn_hc_inject.weight"),
            );
            let a_out = self.sparse_attn_step(&x1, pos, state);
            self.hyper_apply(&mut resid, g1.as_deref().unwrap(), &a_out);
            let (x1f, g1f) = self.hyper_read(
                &resid,
                "blk.1.ffn_hc_norm.weight",
                "blk.1.ffn_hc_down.weight",
                "blk.1.ffn_hc_up.weight",
                Some("blk.1.ffn_hc_inject.weight"),
            );
            let m1 = self.moe_step("blk.1", &x1f);
            self.hyper_apply(&mut resid, g1f.as_deref().unwrap(), &m1);
            // Gated head.
            let (head_x, _) = self.hyper_read(
                &resid,
                "output_hc_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
                None,
            );
            self.matvec("output.weight", &head_x, self.vocab, self.hidden)
                .into_iter()
                .map(|v| v as f32)
                .collect()
        }
    }

    fn write_synthetic_qwen4_gguf(path: &Path) -> SyntheticQwen4Ref {
        write_synthetic_qwen4_gguf_with_hyper(path, false)
    }

    fn write_synthetic_qwen4_gguf_with_hyper(path: &Path, use_bf16: bool) -> SyntheticQwen4Ref {
        use crate::weights::GgufType;

        struct TensorSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }

        let (hidden, vocab, branches, rank, eps) = (64usize, 32usize, 4usize, 16usize, 1e-6f32);
        let width = branches * hidden;
        let (key_heads, key_dim, value_heads, value_dim, conv_kernel) =
            (1usize, 128usize, 2usize, 128usize, 4usize);
        let conv_dim = 2 * key_heads * key_dim + value_heads * value_dim;
        let (experts, used, ff) = (4usize, 2usize, 64usize);
        let (hq, hkv, hd, rot_dims, freq_base) =
            (4usize, 2usize, 256usize, 64usize, 1_000_000.0f32);
        let (idx_heads, idx_dim, ratio, budget) = (2usize, 64usize, 4usize, 4usize);
        let (ngram_row_dim, ngram_row_bytes, ngram_rows_per_token, ngram_conv_k, ngram_order) =
            (160usize, 90usize, 2usize, 4usize, 2usize);
        let ngram_embed = ngram_rows_per_token * ngram_row_dim;
        let ngram_scale = 0.5f32;
        let inv_freq: Vec<f32> = (0..rot_dims / 2)
            .map(|i| f64::from(freq_base).powf(-(2.0 * i as f64) / rot_dims as f64) as f32)
            .collect();

        let mut st = 0x5e20_0001u32;
        let mut next_f32 = |amp: f32| -> f32 {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 16) as f32 / 32767.5 - 1.0) * amp
        };
        struct Builder {
            tensors: Vec<TensorSpec>,
            refs: std::collections::HashMap<String, Vec<f64>>,
        }
        impl Builder {
            fn add_f32(&mut self, name: &str, dims: Vec<u64>, vals: Vec<f32>) {
                self.refs.insert(
                    name.to_owned(),
                    vals.iter().map(|&v| f64::from(v)).collect(),
                );
                self.tensors.push(TensorSpec {
                    name: name.to_owned(),
                    dims,
                    ggml_type: 0,
                    data: f32_bytes(&vals),
                });
            }
            fn add_f16(&mut self, name: &str, dims: Vec<u64>, vals: Vec<f32>) {
                let bytes = encode_f16_le(&vals);
                let dec: Vec<f64> = vals
                    .iter()
                    .map(|&v| f64::from(f16::from_f32(v).to_f32()))
                    .collect();
                self.refs.insert(name.to_owned(), dec);
                self.tensors.push(TensorSpec {
                    name: name.to_owned(),
                    dims,
                    ggml_type: 1,
                    data: bytes,
                });
            }
            fn add_hyper(&mut self, use_bf16: bool, name: &str, dims: Vec<u64>, vals: Vec<f32>) {
                if use_bf16 {
                    let bytes = encode_bf16_le(&vals);
                    let dec: Vec<f64> = vals
                        .iter()
                        .map(|&v| f64::from(bf16::from_f32(v).to_f32()))
                        .collect();
                    self.refs.insert(name.to_owned(), dec);
                    self.tensors.push(TensorSpec {
                        name: name.to_owned(),
                        dims,
                        ggml_type: 30, // GgufType::Bf16
                        data: bytes,
                    });
                } else {
                    self.add_f16(name, dims, vals);
                }
            }
            fn add_q80(&mut self, name: &str, dims: Vec<u64>, seed: u64) {
                let cols = dims[0] as usize;
                let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
                let data = make_quant_bytes(MetalQuantType::Q80, rows, cols, seed);
                let dec: Vec<f64> = dequantize(GgufType::Q80, &data)
                    .expect("dequantize q80")
                    .into_iter()
                    .map(f64::from)
                    .collect();
                self.refs.insert(name.to_owned(), dec);
                self.tensors.push(TensorSpec {
                    name: name.to_owned(),
                    dims,
                    ggml_type: 8,
                    data,
                });
            }
        }
        let mut b = Builder {
            tensors: Vec::new(),
            refs: std::collections::HashMap::new(),
        };

        b.add_q80("token_embd.weight", vec![hidden as u64, vocab as u64], 11);
        b.add_q80("output.weight", vec![hidden as u64, vocab as u64], 12);
        let one_plus_f16 = |n: usize, nf: &mut dyn FnMut(f32) -> f32| -> Vec<f32> {
            (0..n).map(|_| 1.0 + nf(0.15)).collect()
        };
        b.add_hyper(
            use_bf16,
            "output_hc_norm.weight",
            vec![width as u64],
            one_plus_f16(width, &mut next_f32),
        );
        b.add_hyper(
            use_bf16,
            "output_hc_down.weight",
            vec![width as u64, rank as u64],
            (0..rank * width).map(|_| next_f32(0.08)).collect(),
        );
        b.add_hyper(
            use_bf16,
            "output_hc_up.weight",
            vec![rank as u64, width as u64],
            (0..rank * width).map(|_| next_f32(0.08)).collect(),
        );

        for stem in ["blk.0", "blk.1"] {
            for half in ["attn", "ffn"] {
                b.add_hyper(
                    use_bf16,
                    &format!("{stem}.{half}_hc_norm.weight"),
                    vec![width as u64],
                    one_plus_f16(width, &mut next_f32),
                );
                b.add_hyper(
                    use_bf16,
                    &format!("{stem}.{half}_hc_down.weight"),
                    vec![width as u64, rank as u64],
                    (0..rank * width).map(|_| next_f32(0.08)).collect(),
                );
                b.add_hyper(
                    use_bf16,
                    &format!("{stem}.{half}_hc_up.weight"),
                    vec![rank as u64, width as u64],
                    (0..rank * width).map(|_| next_f32(0.08)).collect(),
                );
                b.add_hyper(
                    use_bf16,
                    &format!("{stem}.{half}_hc_inject.weight"),
                    vec![width as u64, branches as u64],
                    (0..branches * width).map(|_| next_f32(0.08)).collect(),
                );
            }
        }

        // blk.0: DeltaNet (fused inputs).
        b.add_q80(
            "blk.0.attn_qkv_gate.weight",
            vec![hidden as u64, (conv_dim + value_heads * value_dim) as u64],
            101,
        );
        b.add_q80(
            "blk.0.ssm_beta_alpha.weight",
            vec![hidden as u64, (2 * value_heads) as u64],
            102,
        );
        b.add_q80(
            "blk.0.ssm_out.weight",
            vec![(value_heads * value_dim) as u64, hidden as u64],
            103,
        );
        b.add_f32(
            "blk.0.ssm_conv1d.weight",
            vec![conv_kernel as u64, conv_dim as u64],
            (0..conv_dim * conv_kernel)
                .map(|_| next_f32(0.08))
                .collect(),
        );
        b.add_f32("blk.0.ssm_a", vec![value_heads as u64], vec![-0.45, -0.75]);
        b.add_f32(
            "blk.0.ssm_dt.bias",
            vec![value_heads as u64],
            vec![0.15, -0.20],
        );
        b.add_f32(
            "blk.0.ssm_norm.weight",
            vec![value_dim as u64],
            (0..value_dim).map(|_| 0.95 + next_f32(0.1)).collect(),
        );

        // blk.1: QSA sparse attention.
        b.add_q80(
            "blk.1.attn_q.weight",
            vec![hidden as u64, (2 * hq * hd) as u64],
            201,
        );
        b.add_q80(
            "blk.1.attn_k.weight",
            vec![hidden as u64, (hkv * hd) as u64],
            202,
        );
        b.add_q80(
            "blk.1.attn_v.weight",
            vec![hidden as u64, (hkv * hd) as u64],
            203,
        );
        b.add_q80(
            "blk.1.attn_output.weight",
            vec![(hq * hd) as u64, hidden as u64],
            204,
        );
        b.add_f32(
            "blk.1.attn_q_norm.weight",
            vec![hd as u64],
            (0..hd).map(|_| 0.95 + next_f32(0.1)).collect(),
        );
        b.add_f32(
            "blk.1.attn_k_norm.weight",
            vec![hd as u64],
            (0..hd).map(|_| 0.95 + next_f32(0.1)).collect(),
        );
        b.add_f16(
            "blk.1.indexer.q_proj.weight",
            vec![hidden as u64, (idx_heads * idx_dim) as u64],
            (0..idx_heads * idx_dim * hidden)
                .map(|_| next_f32(0.08))
                .collect(),
        );
        b.add_f16(
            "blk.1.indexer.k_proj.weight",
            vec![hidden as u64, idx_dim as u64],
            (0..idx_dim * hidden).map(|_| next_f32(0.08)).collect(),
        );
        b.add_f32(
            "blk.1.indexer.q_norm.weight",
            vec![idx_dim as u64],
            (0..idx_dim).map(|_| 1.0 + next_f32(0.12)).collect(),
        );
        b.add_f32(
            "blk.1.indexer.k_norm.weight",
            vec![idx_dim as u64],
            (0..idx_dim).map(|_| 1.0 + next_f32(0.12)).collect(),
        );

        // PLE IQ4_NL table (excluded from WeightMap) + blk.1 PLE weights.
        let mut ple_table = Vec::with_capacity(vocab * ngram_row_bytes);
        for _ in 0..(vocab * ngram_row_dim / 32) {
            let d = 0.04 + next_f32(0.03).abs();
            ple_table.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for _ in 0..16 {
                let lo = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let hi = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                ple_table.push(lo | (hi << 4));
            }
        }
        b.tensors.push(TensorSpec {
            name: "per_layer_token_embd.weight".to_owned(),
            dims: vec![ngram_row_dim as u64, vocab as u64],
            ggml_type: GgufType::Iq4Nl.id(),
            data: ple_table.clone(),
        });
        b.add_f16(
            "blk.1.ple_key.weight",
            vec![ngram_embed as u64, width as u64],
            (0..width * ngram_embed).map(|_| next_f32(0.06)).collect(),
        );
        b.add_f16(
            "blk.1.ple_value.weight",
            vec![ngram_embed as u64, hidden as u64],
            (0..hidden * ngram_embed).map(|_| next_f32(0.06)).collect(),
        );
        b.add_f32(
            "blk.1.ple_norm_key.weight",
            vec![width as u64],
            (0..width).map(|_| 1.0 + next_f32(0.15)).collect(),
        );
        b.add_f32(
            "blk.1.ple_norm_query.weight",
            vec![width as u64],
            (0..width).map(|_| 1.0 + next_f32(0.15)).collect(),
        );
        b.add_f32(
            "blk.1.ple_norm_conv.weight",
            vec![width as u64],
            (0..width).map(|_| 1.0 + next_f32(0.15)).collect(),
        );
        b.add_f32(
            "blk.1.ple_conv1d.weight",
            vec![ngram_conv_k as u64, width as u64],
            (0..width * ngram_conv_k).map(|_| next_f32(0.25)).collect(),
        );

        for (idx, stem) in ["blk.0", "blk.1"].into_iter().enumerate() {
            let base = 300 + (idx as u64) * 20;
            b.add_f32(
                &format!("{stem}.ffn_gate_inp.weight"),
                vec![hidden as u64, experts as u64],
                (0..experts * hidden).map(|_| next_f32(0.08)).collect(),
            );
            b.add_f32(
                &format!("{stem}.ffn_gate_inp_shexp.weight"),
                vec![hidden as u64],
                (0..hidden).map(|_| next_f32(0.08)).collect(),
            );
            b.add_q80(
                &format!("{stem}.ffn_gate_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                base + 1,
            );
            b.add_q80(
                &format!("{stem}.ffn_up_exps.weight"),
                vec![hidden as u64, ff as u64, experts as u64],
                base + 2,
            );
            b.add_q80(
                &format!("{stem}.ffn_down_exps.weight"),
                vec![ff as u64, hidden as u64, experts as u64],
                base + 3,
            );
            b.add_q80(
                &format!("{stem}.ffn_gate_shexp.weight"),
                vec![hidden as u64, ff as u64],
                base + 4,
            );
            b.add_q80(
                &format!("{stem}.ffn_up_shexp.weight"),
                vec![hidden as u64, ff as u64],
                base + 5,
            );
            b.add_q80(
                &format!("{stem}.ffn_down_shexp.weight"),
                vec![ff as u64, hidden as u64],
                base + 6,
            );
        }

        let Builder { tensors, refs } = b;
        let mut kv = Vec::new();
        write_kv_str(&mut kv, "general.architecture", "qwen4exp");
        write_kv_u32(&mut kv, "general.alignment", 32);
        write_kv_u32(&mut kv, "qwen4exp.block_count", 2);
        write_kv_u32(&mut kv, "qwen4exp.context_length", 32);
        write_kv_u32(&mut kv, "qwen4exp.embedding_length", hidden as u32);
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&5u64.to_le_bytes());
        header.extend_from_slice(&kv);
        let mut data_off = 0u64;
        for t in &tensors {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&data_off.to_le_bytes());
            data_off += (t.data.len() as u64).next_multiple_of(32);
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mut file = std::fs::File::create(path).expect("create synthetic qwen4 gguf");
        file.write_all(&header).expect("write header");
        for t in &tensors {
            file.write_all(&t.data).expect("write tensor");
            let pad = t.data.len().next_multiple_of(32) - t.data.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        let min_len = 65_536usize;
        let cur_len = header.len() + data_off as usize;
        if cur_len < min_len {
            file.write_all(&vec![0u8; min_len - cur_len])
                .expect("write page pad");
        }
        file.flush().expect("flush synthetic qwen4 gguf");

        SyntheticQwen4Ref {
            hidden,
            vocab,
            branches,
            rank,
            eps,
            key_heads,
            key_dim,
            value_heads,
            value_dim,
            conv_kernel,
            experts,
            used,
            ff,
            hq,
            hkv,
            hd,
            rot_dims,
            idx_heads,
            idx_dim,
            ratio,
            budget,
            ngram_embed,
            ngram_row_dim,
            ngram_row_bytes,
            ngram_rows_per_token,
            ngram_conv_k,
            ngram_order,
            ngram_scale,
            hyper_bf16: use_bf16,
            inv_freq,
            ple_table,
            tensors: refs,
        }
    }

    pub(crate) fn open_synthetic_gated_sparse_runner(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        use_bf16: bool,
        with_ngram: bool,
    ) -> (MetalStepRunner, usize) {
        open_synthetic_gated_sparse_runner_with_ngram_layer(
            path,
            cache_rows,
            max_chunk,
            use_bf16,
            with_ngram.then_some(1),
        )
    }

    pub(crate) fn open_synthetic_gated_sparse_runner_with_ngram_layer(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        use_bf16: bool,
        ngram_layer: Option<usize>,
    ) -> (MetalStepRunner, usize) {
        let r = write_synthetic_qwen4_gguf_with_hyper(path, use_bf16);
        let vocab = r.vocab;
        let runner =
            open_synthetic_qwen4_runner_opt(path, &r, cache_rows, max_chunk, use_bf16, ngram_layer);
        (runner, vocab)
    }

    fn open_synthetic_qwen4_runner(
        path: &Path,
        r: &SyntheticQwen4Ref,
        cache_rows: usize,
        max_chunk: usize,
        use_bf16: bool,
    ) -> MetalStepRunner {
        open_synthetic_qwen4_runner_opt(path, r, cache_rows, max_chunk, use_bf16, Some(1))
    }

    fn open_synthetic_qwen4_runner_opt(
        path: &Path,
        r: &SyntheticQwen4Ref,
        cache_rows: usize,
        max_chunk: usize,
        use_bf16: bool,
        ngram_layer: Option<usize>,
    ) -> MetalStepRunner {
        let ple_table = r.ple_table.clone();
        let hyper_dtype = if use_bf16 {
            HyperDtype::Bf16
        } else {
            HyperDtype::F16
        };
        MetalStepRunner::open_gguf_gated_sparse(path, cache_rows, max_chunk, |_| {
            let hc_halves = |stem: &str| {
                [
                    [
                        format!("{stem}.attn_hc_norm.weight"),
                        format!("{stem}.attn_hc_down.weight"),
                        format!("{stem}.attn_hc_up.weight"),
                        format!("{stem}.attn_hc_inject.weight"),
                    ],
                    [
                        format!("{stem}.ffn_hc_norm.weight"),
                        format!("{stem}.ffn_hc_down.weight"),
                        format!("{stem}.ffn_hc_up.weight"),
                        format!("{stem}.ffn_hc_inject.weight"),
                    ],
                ]
            };
            let moe_names = |stem: &str| {
                Forward::Routed(moe::Names {
                    router: format!("{stem}.ffn_gate_inp.weight"),
                    rule: moe::Router::Softmax {
                        shared_gate: format!("{stem}.ffn_gate_inp_shexp.weight"),
                    },
                    stacks: [
                        format!("{stem}.ffn_gate_exps.weight"),
                        format!("{stem}.ffn_up_exps.weight"),
                        format!("{stem}.ffn_down_exps.weight"),
                    ],
                    shared: [
                        format!("{stem}.ffn_gate_shexp.weight"),
                        format!("{stem}.ffn_up_shexp.weight"),
                        format!("{stem}.ffn_down_shexp.weight"),
                    ],
                })
            };
            let idx_geom = crate::family::spec::IndexerGeometry {
                heads: r.idx_heads as u32,
                key_heads: 1,
                head_dim: r.idx_dim as u32,
                ratio: r.ratio as u32,
                budget: r.budget as u32,
            };
            let layers = vec![
                Layer {
                    norms: [None, None],
                    site: Site::Gated {
                        halves: hc_halves("blk.0"),
                    },
                    mixer: Mixer::Delta {
                        names: Box::new(delta::DeltaNames::fused("blk.0")),
                        slot: 0,
                    },
                    forward: moe_names("blk.0"),
                },
                Layer {
                    norms: [None, None],
                    site: Site::Gated {
                        halves: hc_halves("blk.1"),
                    },
                    mixer: Mixer::Attend {
                        scoring: Scoring::Sparse {
                            attend: Box::new(Scoring::Rotary {
                                stem: "blk.1".to_owned(),
                                gate: None,
                                norms: true,
                                sinks: None,
                            }),
                            indexer: Box::new(crate::family::step::indexer::Indexer {
                                names: crate::family::step::indexer::IndexerNames {
                                    query: "blk.1.indexer.q_proj.weight".to_owned(),
                                    key: "blk.1.indexer.k_proj.weight".to_owned(),
                                    q_norm: "blk.1.indexer.q_norm.weight".to_owned(),
                                    k_norm: "blk.1.indexer.k_norm.weight".to_owned(),
                                },
                                geometry: idx_geom,
                            }),
                        },
                        slot: 0,
                    },
                    forward: moe_names("blk.1"),
                },
            ];
            let mut gamma_hyper = vec!["output_hc_norm.weight".to_owned()];
            for stem in ["blk.0", "blk.1"] {
                for half in ["attn", "ffn"] {
                    gamma_hyper.push(format!("{stem}.{half}_hc_norm.weight"));
                }
            }
            let (gamma_one_plus_w_f16, gamma_one_plus_w_bf16) = if use_bf16 {
                (Vec::new(), gamma_hyper)
            } else {
                (gamma_hyper, Vec::new())
            };
            let gamma_f32 = vec![
                "blk.1.indexer.q_norm.weight".to_owned(),
                "blk.1.indexer.k_norm.weight".to_owned(),
                "blk.1.ple_norm_key.weight".to_owned(),
                "blk.1.ple_norm_query.weight".to_owned(),
                "blk.1.ple_norm_conv.weight".to_owned(),
            ];
            Ok(GatedSparseModelSpec {
                family: "qwen4exp-test",
                layers,
                hidden: r.hidden,
                vocab: r.vocab,
                eps: r.eps,
                delta_dims: Some(delta::Dims {
                    key_heads: r.key_heads,
                    key_dim: r.key_dim,
                    value_heads: r.value_heads,
                    value_dim: r.value_dim,
                    conv_kernel: r.conv_kernel,
                    conv_dim: 2 * r.key_heads * r.key_dim + r.value_heads * r.value_dim,
                }),
                delta_heads_form: delta::GdnHeadsForm::AddEpsSigmoid,
                attn_dims: attend::Dims {
                    heads: r.hq,
                    kv_heads: r.hkv,
                    head_dim: r.hd,
                    rot_dims: r.rot_dims,
                    freq_base: 1_000_000.0,
                    eps: r.eps,
                    scale: 1.0 / (r.hd as f32).sqrt(),
                    row_splits: 4,
                },
                moe_dims: Some((r.experts, r.used, r.ff, r.ff)),
                inv_freqs: r.inv_freq.clone(),
                position_encoding: PositionEncoding::Rotary {
                    rot_dims: r.rot_dims,
                    freq_base_bits: 1_000_000.0f32.to_bits(),
                    scaling_factor_bits: 1.0f32.to_bits(),
                    original_context: cache_rows,
                    sections: [0, 0, 0],
                    local_freq_base_bits: None,
                },
                gated: GatedSiteSpec {
                    branches: r.branches,
                    rank: r.rank,
                    head_tensors: [
                        "output_hc_norm.weight".to_owned(),
                        "output_hc_down.weight".to_owned(),
                        "output_hc_up.weight".to_owned(),
                    ],
                    head_dtype: hyper_dtype,
                    half_dtypes: [hyper_dtype, hyper_dtype],
                },
                sparse: SparseIndexerSpec {
                    dims: attend::IndexerDims::new(
                        r.idx_heads as u32,
                        r.idx_dim as u32,
                        r.ratio as u32,
                        r.budget as u32,
                        r.rot_dims as u32,
                        1_000_000.0,
                        r.eps,
                    )?,
                    format: QsaIndexFormat::Int8G32,
                },
                ngram: ngram_layer.map(|layer| NgramSpec {
                    layer,
                    branches: r.branches,
                    hidden: r.hidden,
                    embed: r.ngram_embed,
                    rows_per_token: r.ngram_rows_per_token,
                    row_dim: r.ngram_row_dim,
                    row_bytes: r.ngram_row_bytes,
                    conv_kernel: r.ngram_conv_k,
                    ngram: r.ngram_order,
                    eps: r.eps,
                    scale: r.ngram_scale,
                    dtype: DenseDtype::F16,
                    key: "blk.1.ple_key.weight".to_owned(),
                    value: "blk.1.ple_value.weight".to_owned(),
                    norm_key: "blk.1.ple_norm_key.weight".to_owned(),
                    norm_query: "blk.1.ple_norm_query.weight".to_owned(),
                    norm_conv: "blk.1.ple_norm_conv.weight".to_owned(),
                    conv: "blk.1.ple_conv1d.weight".to_owned(),
                    source: Box::new(MemNgramSource {
                        row_dim: r.ngram_row_dim,
                        row_bytes: r.ngram_row_bytes,
                        vocab: r.vocab,
                        table: ple_table,
                    }),
                }),
                exclude_tensors: vec!["per_layer_token_embd.weight".to_owned()],
                gamma_one_plus_w_f16,
                gamma_one_plus_w_bf16,
                gamma_one_plus_w_f32: gamma_f32,
                f16_cast_raw: Vec::new(),
                raw_overrides: Vec::new(),
            })
        })
        .expect("open_gguf_gated_sparse")
    }

    #[test]
    fn metal_step_runner_qwen4_bf16_hyper_matches_host_reference() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen4-bf16.gguf");
        let r = write_synthetic_qwen4_gguf_with_hyper(&path, true);
        let (cache_rows, max_chunk) = (32usize, 8usize);
        let mut runner = open_synthetic_qwen4_runner(&path, &r, cache_rows, max_chunk, true);
        let tokens = [1u32, 2, 3, 4];
        let conv_dim = 2 * r.key_heads * r.key_dim + r.value_heads * r.value_dim;
        let ple_ring_len = crate::family::step::input_rows::ring_len(
            r.branches * r.hidden,
            r.ngram_conv_k,
            r.ngram_order,
        )
        .expect("ple ring_len");
        let mut ref_state = RefState {
            conv_ring: vec![0.0f64; conv_dim * (r.conv_kernel - 1)],
            rec: vec![0.0f64; r.value_heads * r.key_dim * r.value_dim],
            history: Vec::new(),
            ple_ring: vec![0.0f64; ple_ring_len],
            k_cache: vec![vec![0.0f64; r.hkv * r.hd]; cache_rows],
            v_cache: vec![vec![0.0f64; r.hkv * r.hd]; cache_rows],
            idx_ring: vec![vec![0.0f64; r.idx_dim]; r.ratio],
            idx_keys: Vec::new(),
        };
        for (pos, &tok) in tokens.iter().enumerate() {
            let got = runner.decode_logits(tok, pos).expect("decode_logits");
            let want = r.step(tok, pos, &mut ref_state);
            let mut max_abs = 0.0f32;
            let mut max_mag = 0.0f32;
            for (&g, &w) in got.iter().zip(&want) {
                assert!(g.is_finite(), "non-finite logit at pos {pos}");
                max_abs = max_abs.max((g - w).abs());
                max_mag = max_mag.max(g.abs());
            }
            assert!(max_mag > 1e-4, "trivial logits at pos {pos}: {max_mag}");
            assert!(
                max_abs <= 1e-2,
                "bf16 hyper pos {pos} decode max_abs={max_abs} > 1e-2"
            );
        }
    }

    #[test]
    fn stage_converted_weights_splits_fused_q8_0_raw_overrides() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fused-hc.gguf");
        // 2D Q8_0 matrix: k=32 (1 block per row), out_rows=3 (2 down + 1 inject).
        let mut q8_data = Vec::new();
        for row in 0..3u8 {
            q8_data.extend_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
            q8_data.extend_from_slice(&[(row + 1) as i8 as u8; 32]);
        }
        let mut header = b"GGUF".to_vec();
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&1u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        let name = "blk.0.hc_attn_down_inject.weight";
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&32u64.to_le_bytes());
        header.extend_from_slice(&3u64.to_le_bytes());
        header.extend_from_slice(&crate::weights::GgufType::Q80.id().to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        let data_start = (header.len() + 31) & !31;
        header.resize(data_start, 0);
        header.extend_from_slice(&q8_data);
        // Metal mapped weight buffers require at least one 16 KiB Apple silicon page.
        header.resize(header.len().max(16_384), 0);
        std::fs::write(&path, &header).expect("write gguf");

        let ctx = MetalContext::new().expect("metal ctx");
        let map = WeightMap::open_excluding(&ctx, &path, 1 << 20, &[]).expect("open map");
        let overrides = super::super::gated_cuda_load::plan_fused_down_inject_entries(
            name,
            crate::weights::GgufType::Q80,
            2,
            1,
            "blk.0.hc_attn_down_inject.weight::down",
            "blk.0.hc_attn_down_inject.weight::inject",
        )
        .expect("plan fused");
        let make_spec = |raw_overrides| GatedSparseModelSpec {
            family: "override-test",
            layers: Vec::new(),
            hidden: 32,
            vocab: 32,
            eps: 1e-6,
            delta_dims: None,
            delta_heads_form: delta::GdnHeadsForm::default(),
            attn_dims: attend::Dims {
                heads: 1,
                kv_heads: 1,
                head_dim: 32,
                rot_dims: 0,
                freq_base: 10_000.0,
                eps: 1e-6,
                scale: 1.0,
                row_splits: 1,
            },
            moe_dims: None,
            inv_freqs: Vec::new(),
            position_encoding: PositionEncoding::None,
            gated: GatedSiteSpec {
                branches: 1,
                rank: 2,
                head_tensors: [String::new(), String::new(), String::new()],
                head_dtype: HyperDtype::Q80AndF16,
                half_dtypes: [HyperDtype::Q80AndF16, HyperDtype::Q80AndF16],
            },
            sparse: SparseIndexerSpec {
                dims: attend::IndexerDims::new(1, 32, 1, 1, 16, 10_000.0, 1e-6).expect("idx"),
                format: QsaIndexFormat::Int8G32,
            },
            ngram: None,
            exclude_tensors: Vec::new(),
            gamma_one_plus_w_f16: Vec::new(),
            gamma_one_plus_w_bf16: Vec::new(),
            gamma_one_plus_w_f32: Vec::new(),
            f16_cast_raw: Vec::new(),
            raw_overrides,
        };
        let staged =
            stage_converted_weights(&ctx, &map, &make_spec(overrides.clone())).expect("stage");
        assert_eq!(staged.len(), 2);
        assert_eq!(staged[0].0, "blk.0.hc_attn_down_inject.weight::down");
        assert_eq!(staged[0].1.read(0, 68).expect("read down"), q8_data[..68]);
        assert_eq!(staged[1].0, "blk.0.hc_attn_down_inject.weight::inject");
        let inj_raw = staged[1].1.read(0, 64).expect("read inject");
        let inj_vals: Vec<f32> = inj_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect();
        assert_eq!(inj_vals, vec![3.0; 32]);

        let mut dup = overrides;
        dup.push(dup[0].clone());
        let err = match stage_converted_weights(&ctx, &map, &make_spec(dup)) {
            Err(e) => e,
            Ok(_) => panic!("duplicate override target must fail closed"),
        };
        assert!(matches!(err, EngError::BadRequest(ref msg) if msg.contains("duplicate")));
    }

    #[test]
    fn metal_step_runner_qwen4_gated_sparse_ngram_matches_host_reference() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-qwen4.gguf");
        let r = write_synthetic_qwen4_gguf(&path);
        let (cache_rows, max_chunk) = (32usize, 8usize);
        let mut runner = open_synthetic_qwen4_runner(&path, &r, cache_rows, max_chunk, false);

        // Fail-closed lifecycle checks for PLE n-gram and QSA sparse state.
        assert!(!runner.supports_embed_rows());
        assert!(matches!(
            runner.feed_embed_rows(&vec![0.0f32; runner.hidden()], runner.hidden(), 0),
            Err(EngError::BadRequest(ref msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            runner.export_sparse_slot(4, 0),
            Err(EngError::BadRequest(ref msg)) if msg.contains("extra fixed")
        ));
        assert!(matches!(
            runner.begin_streaming_restore(4),
            Err(EngError::BadRequest(ref msg)) if msg.contains("extra fixed")
        ));

        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let conv_dim = 2 * r.key_heads * r.key_dim + r.value_heads * r.value_dim;
        let ple_ring_len = crate::family::step::input_rows::ring_len(
            r.branches * r.hidden,
            r.ngram_conv_k,
            r.ngram_order,
        )
        .expect("ple ring_len");
        let mut ref_state = RefState {
            conv_ring: vec![0.0f64; conv_dim * (r.conv_kernel - 1)],
            rec: vec![0.0f64; r.value_heads * r.key_dim * r.value_dim],
            history: Vec::new(),
            ple_ring: vec![0.0f64; ple_ring_len],
            k_cache: vec![vec![0.0f64; r.hkv * r.hd]; cache_rows],
            v_cache: vec![vec![0.0f64; r.hkv * r.hd]; cache_rows],
            idx_ring: vec![vec![0.0f64; r.idx_dim]; r.ratio],
            idx_keys: Vec::new(),
        };
        let mut seq_last = Vec::new();
        let mut kept_at_4 = None;
        let mut snap_at_4 = None;

        for (pos, &tok) in tokens.iter().enumerate() {
            let got = runner.decode_logits(tok, pos).expect("decode_logits");
            let want = r.step(tok, pos, &mut ref_state);
            let mut max_abs = 0.0f32;
            let mut max_mag = 0.0f32;
            for (&g, &w) in got.iter().zip(&want) {
                assert!(g.is_finite(), "non-finite logit at pos {pos}");
                max_abs = max_abs.max((g - w).abs());
                max_mag = max_mag.max(g.abs());
            }
            assert!(max_mag > 1e-4, "trivial logits at pos {pos}: {max_mag}");
            assert!(max_abs <= 5e-3, "pos {pos} decode max_abs={max_abs} > 5e-3");
            if pos == 3 {
                let kept = runner.keep(4).expect("keep at 4");
                assert_eq!(kept.bytes(), runner.kept_bytes());
                kept_at_4 = Some(kept);
                let snap = runner.export_snapshot(4).expect("export_snapshot at 4");
                assert_eq!(snap.shape(), runner.snapshot_shape());
                snap_at_4 = Some(snap);
            }
            if pos + 1 == tokens.len() {
                seq_last = got;
            }
        }

        // Fail-closed negative put_back checks leave live state untouched.
        let kept_at_4 = kept_at_4.expect("kept_at_4 captured");
        let clone_kept = |k: &Kept| Kept {
            rows: k.rows,
            parts: k.parts.clone(),
        };
        let empty_kept = Kept {
            rows: 4,
            parts: Vec::new(),
        };
        assert!(runner.put_back(&empty_kept).is_err());
        let mut trunc_kept = clone_kept(&kept_at_4);
        trunc_kept.parts.last_mut().expect("ng part").pop();
        assert!(runner.put_back(&trunc_kept).is_err());
        let mut bad_hist = clone_kept(&kept_at_4);
        bad_hist.parts.last_mut().expect("ng part")[..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(runner.put_back(&bad_hist).is_err());
        let mut nan_ring = clone_kept(&kept_at_4);
        let hdr = crate::family::step::snapshot::HOST_PLE_HEADER_BYTES;
        nan_ring.parts.last_mut().expect("ng part")[hdr..hdr + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(runner.put_back(&nan_ring).is_err());
        let mut inf_ring = clone_kept(&kept_at_4);
        inf_ring.parts.last_mut().expect("ng part")[hdr..hdr + 4]
            .copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(runner.put_back(&inf_ring).is_err());
        let mut over_rows = clone_kept(&kept_at_4);
        over_rows.rows = cache_rows + 1;
        assert!(runner.put_back(&over_rows).is_err());
        assert!(runner.keep(cache_rows + 1).is_err());

        // Restore kept state at pos 4 and verify replay through pos 9 matches sequential decode.
        runner.put_back(&kept_at_4).expect("put_back kept_at_4");
        for (pos, &tok) in tokens.iter().enumerate().skip(4) {
            let got = runner.decode_logits(tok, pos).expect("replay decode");
            if pos + 1 == tokens.len() {
                let replay_diff = got
                    .iter()
                    .zip(&seq_last)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    replay_diff <= 1e-5,
                    "keep/put_back replay max_abs={replay_diff} > 1e-5"
                );
            }
        }

        runner.reset().expect("reset");
        runner.feed_tokens(&tokens[..9], 0).expect("feed_tokens");
        let prefill_last = runner
            .decode_logits(tokens[9], 9)
            .expect("decode_logits after prefill");
        let prefill_diff = prefill_last
            .iter()
            .zip(&seq_last)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            prefill_diff <= 2e-3,
            "prefill+decode vs sequential decode max_abs={prefill_diff} > 2e-3"
        );

        // Full StateSnapshot export/import + warm_kept_from_snapshot parity and fail-closed checks.
        assert!(runner.supports_full_kv_snapshot());
        let snap_at_4 = snap_at_4.expect("snap_at_4 captured");
        let tail_len = crate::family::step::snapshot::host_ple_tail_bytes(ple_ring_len)
            .expect("host_ple_tail_bytes");
        let extra_off = snap_at_4.shape().ring.unwrap_or(0)
            + snap_at_4.shape().record.unwrap_or(0)
            + snap_at_4.shape().extra_fixed.unwrap_or(0)
            - tail_len;
        let make_bad = |off: usize, val: &[u8]| {
            let mut bytes = snap_at_4.buffer().to_vec();
            bytes[off..off + val.len()].copy_from_slice(val);
            StateSnapshot::from_parts(snap_at_4.shape().clone(), snap_at_4.fed(), bytes)
                .expect("bad snap")
        };
        let mut no_extra_shape = snap_at_4.shape().clone();
        no_extra_shape.extra_fixed = None;
        let no_extra_bytes = vec![0u8; no_extra_shape.bytes(snap_at_4.fed()).expect("bytes")];
        let missing_extra =
            StateSnapshot::from_parts(no_extra_shape, snap_at_4.fed(), no_extra_bytes)
                .expect("shape");
        assert!(runner.import_snapshot(&missing_extra).is_err());
        let mut short_shape = snap_at_4.shape().clone();
        short_shape.extra_fixed = Some(tail_len.saturating_sub(1));
        let short_bytes = vec![0u8; short_shape.bytes(snap_at_4.fed()).expect("bytes")];
        let short_extra =
            StateSnapshot::from_parts(short_shape, snap_at_4.fed(), short_bytes).expect("shape");
        assert!(runner.import_snapshot(&short_extra).is_err());
        let bad_snap_hist = make_bad(extra_off, &3u32.to_le_bytes());
        let bad_snap_nan = make_bad(extra_off + hdr, &f32::NAN.to_le_bytes());
        let bad_snap_inf = make_bad(extra_off + hdr, &f32::INFINITY.to_le_bytes());
        for bad in [&bad_snap_hist, &bad_snap_nan, &bad_snap_inf] {
            assert!(runner.import_snapshot(bad).is_err());
            assert!(runner.warm_kept_from_snapshot(bad).is_err());
        }
        let warmed = runner
            .warm_kept_from_snapshot(&snap_at_4)
            .expect("warm_kept_from_snapshot");
        assert_eq!(warmed.parts.len(), runner.state.running().count() + 1);
        assert_eq!(warmed.bytes(), runner.kept_bytes());
        runner.reset().expect("reset before import_snapshot");
        runner
            .import_snapshot(&snap_at_4)
            .expect("import_snapshot at 4");
        for (pos, &tok) in tokens.iter().enumerate().skip(4) {
            let got = runner.decode_logits(tok, pos).expect("snap replay");
            if pos + 1 == tokens.len() {
                let diff = got
                    .iter()
                    .zip(&seq_last)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff <= 1e-5, "import_snapshot replay max_abs={diff} > 1e-5");
            }
        }
        runner.put_back(&warmed).expect("put_back warmed");
        for (pos, &tok) in tokens.iter().enumerate().skip(4) {
            let got = runner.decode_logits(tok, pos).expect("warmed replay");
            if pos + 1 == tokens.len() {
                let diff = got
                    .iter()
                    .zip(&seq_last)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff <= 1e-5, "warmed replay max_abs={diff} > 1e-5");
            }
        }
        let stepper = MetalTokenStepper::new(runner);
        assert!(stepper.supports_full_snapshot());
        assert!(!stepper.supports_streaming_disk_io());
    }

    #[test]
    fn metal_runner_cassette_swap_diverges_logits_and_reverts_bit_exact() {
        use crate::family::step::cassette;
        use sha2::{Digest, Sha256};
        use std::sync::{Arc, Mutex};

        let sha_hex = |data: &[u8]| -> String {
            Sha256::digest(data)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mixed-latent-cassette.gguf");
        write_synthetic_mixed_latent_gguf(&path);
        let file_bytes = std::fs::read(&path).expect("read synthetic gguf");
        let mut cur = std::io::Cursor::new(&file_bytes);
        let hdr = crate::weights::GgufHeader::parse(&mut cur, file_bytes.len() as u64, 1 << 20)
            .expect("parse header");
        let tensor_name = "blk.1.ffn_down_exps.weight";
        let meta = hdr.tensor(tensor_name).expect("down exps meta");
        let experts = 4usize;
        let slot_len = (meta.byte_len() as usize) / experts;
        assert_eq!(slot_len * experts, meta.byte_len() as usize);
        assert_eq!(slot_len % 22, 0, "Q5_0 block stride");

        let mut runner = open_synthetic_mixed_latent_runner(&path, 16, 4).expect("open runner");
        let base_logits = runner.decode_logits(3, 0).expect("base logits");
        assert_eq!(runner.weights.cassette_copy_bytes(), 0);

        let w = runner
            .weights
            .native("mixed_latent_test", tensor_name)
            .expect("native down exps");
        let orig_all = runner
            .weights
            .weight_range(w)
            .expect("range")
            .read()
            .expect("read");
        let mut payload = Vec::new();
        let mut entries = Vec::with_capacity(experts);
        for slot in 0..experts {
            let orig = &orig_all[slot * slot_len..(slot + 1) * slot_len];
            let mut patched = orig.to_vec();
            for blk in patched.as_chunks_mut::<22>().0 {
                for b in &mut blk[6..22] {
                    *b ^= 0xff;
                }
            }
            let orig_off = payload.len() as u64;
            payload.extend_from_slice(orig);
            let new_off = payload.len() as u64;
            payload.extend_from_slice(&patched);
            entries.push(cassette::CassetteEntry {
                layer: 1,
                slot,
                tensor: tensor_name.to_owned(),
                tensor_type: "Q5_0".to_owned(),
                abs_offset: meta.abs_offset() + (slot * slot_len) as u64,
                byte_len: slot_len,
                orig_sha256: sha_hex(orig),
                new_sha256: sha_hex(&patched),
                orig_payload_offset: orig_off,
                new_payload_offset: new_off,
            });
        }
        let manifest = cassette::CassetteManifest {
            schema: 1,
            kind: "patch".to_owned(),
            arch: "mixed_latent_test".to_owned(),
            source_file_size: file_bytes.len() as u64,
            expert_count: experts,
            payload_file: "p.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries,
        };
        let bundle = cassette::CassetteBundle::from_parts(manifest, payload).expect("bundle");
        let reg = Arc::new(Mutex::new(cassette::CassetteRegistry::default()));
        reg.lock()
            .unwrap()
            .register("c1", bundle)
            .expect("register");

        let select = cassette::CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("c1".to_owned()),
        };
        let applied = runner.apply_cassette_op(&select);
        assert!(applied.result.is_ok(), "apply failed: {:?}", applied.result);
        assert!(applied.invalidated && applied.active_after);
        assert_eq!(
            runner.weights.cassette_copy_bytes(),
            meta.byte_len(),
            "only patched tensor copied"
        );
        runner.reset().expect("reset swapped");
        let swapped_logits = runner.decode_logits(3, 0).expect("swapped logits");
        assert!(swapped_logits.iter().all(|v| v.is_finite()));
        let max_swap_diff = swapped_logits
            .iter()
            .zip(&base_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_swap_diff > 1e-4,
            "expected quantized MoE swap divergence, got {max_swap_diff}"
        );

        let revert = cassette::CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        };
        let reverted = runner.apply_cassette_op(&revert);
        assert!(
            reverted.result.is_ok(),
            "revert failed: {:?}",
            reverted.result
        );
        assert!(reverted.invalidated && !reverted.active_after);
        assert_eq!(runner.weights.cassette_copy_bytes(), 0);
        runner.reset().expect("reset reverted");
        let reverted_logits = runner.decode_logits(3, 0).expect("reverted logits");
        assert_eq!(
            reverted_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "revert must restore exact logits bit-for-bit"
        );
    }

    #[test]
    fn metal_step_runner_moe_heat_counts_track_prefill_and_decode_and_stay_off_by_default() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mixed-latent-heat.gguf");
        write_synthetic_mixed_latent_gguf(&path);
        let mut runner = open_synthetic_mixed_latent_runner(&path, 16, 4).expect("open runner");
        assert!(runner.moe_heat_counts().is_none());

        runner
            .enable_moe_heat_for_test(crate::family::mem::moe_heat::MoeHeatConfig::default())
            .expect("enable moe heat");
        let prefill_tokens = [1u32, 2, 3];
        runner.feed_tokens(&prefill_tokens, 0).expect("prefill");
        let _ = runner.decode_logits(4, 3).expect("decode 1");
        let _ = runner.decode_logits(5, 4).expect("decode 2");

        let snap = runner.moe_heat_counts().expect("moe heat snapshot");
        assert_eq!(snap.layer_map, vec![1]);
        assert_eq!(snap.experts_per_layer, 4);
        assert_eq!(snap.prefill_counts.iter().sum::<u64>(), 6);
        assert_eq!(snap.decode_counts.iter().sum::<u64>(), 4);

        let stepper = MetalTokenStepper::new(runner);
        let forwarded = TokenStepper::moe_heat_counts(&stepper).expect("stepper snapshot");
        assert_eq!(forwarded.layer_map, snap.layer_map);
        assert_eq!(forwarded.prefill_counts, snap.prefill_counts);
        assert_eq!(forwarded.decode_counts, snap.decode_counts);
    }

    fn synthetic_gen_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
            })
            .collect()
    }

    fn synthetic_mixed_latent_layer(layer: usize) -> Layer {
        let site = Site::Mixed {
            halves: ["attn", "ffn"]
                .map(|h| ["fn", "base", "scale"].map(|t| format!("blk.{layer}.hc_{h}_{t}.weight"))),
        };
        let norms = [
            Some(format!("blk.{layer}.attn_norm.weight")),
            Some(format!("blk.{layer}.ffn_norm.weight")),
        ];
        if layer == 0 {
            return Layer {
                norms,
                site,
                mixer: Mixer::Delta {
                    slot: 0,
                    names: Box::new(delta::DeltaNames {
                        rule: delta::RuleNames::Channels {
                            inputs: ["attn_q", "attn_k", "attn_v", "ssm_g"]
                                .map(|t| format!("blk.0.{t}.weight")),
                            decay_a: "blk.0.ssm_f_a.weight".into(),
                            decay_b: "blk.0.ssm_f_b.weight".into(),
                            rank: 16,
                            beta: "blk.0.ssm_beta.weight".into(),
                            delta: "blk.0.ssm_rda.weight".into(),
                            lower_bound: -4.0,
                            norm_eps: 1e-5,
                        },
                        out: "blk.0.attn_output.weight".into(),
                        conv: "blk.0.ssm_conv1d.weight".into(),
                        a: "blk.0.ssm_a".into(),
                        dt_bias: "blk.0.ssm_dt.bias".into(),
                        norm: "blk.0.ssm_norm.weight".into(),
                    }),
                },
                forward: Forward::Dense(
                    ["gate", "up", "down"].map(|t| format!("blk.0.ffn_{t}.weight")),
                ),
            };
        }
        Layer {
            norms,
            site,
            mixer: Mixer::Attend {
                slot: 0,
                scoring: Scoring::Latent(Box::new(attend::latent::Names {
                    query_low: "blk.1.attn_q_a.weight".into(),
                    query_norm: "blk.1.attn_q_a_norm.weight".into(),
                    query: "blk.1.attn_q_b.weight".into(),
                    latent: "blk.1.attn_kv_a_mqa.weight".into(),
                    latent_norm: "blk.1.attn_kv_a_norm.weight".into(),
                    gate: "blk.1.attn_gate.weight".into(),
                    out: "blk.1.attn_output.weight".into(),
                })),
            },
            forward: Forward::Routed(moe::Names {
                router: "blk.1.ffn_gate_inp.weight".into(),
                rule: moe::Router::Sigmoid {
                    bias: Some("blk.1.exp_probs_b.bias".into()),
                    rule: moe::SigmoidRule::Device,
                },
                stacks: ["gate", "up", "down"].map(|t| format!("blk.1.ffn_{t}_exps.weight")),
                shared: ["gate", "up", "down"].map(|t| format!("blk.1.ffn_{t}_shexp.weight")),
            }),
        }
    }

    fn append_f32_tensor_to_gguf(src: &Path, dst: &Path, name: &str, dims: &[u64], values: &[f32]) {
        let raw = std::fs::read(src).expect("read source gguf");
        let hdr = GgufHeader::parse(
            &mut std::io::Cursor::new(&raw),
            raw.len() as u64,
            GGUF_MAX_HEADER_BYTES,
        )
        .expect("parse source gguf header");
        let align = hdr.alignment() as usize;
        let data = &raw[hdr.data_start() as usize..];
        let padded_data_len = data.len().next_multiple_of(align);
        let new_tensor_off = padded_data_len as u64;

        let mut header = raw[..hdr.header_len() as usize].to_vec();
        let next_count = hdr.tensors().len() as u64 + 1;
        header[8..16].copy_from_slice(&next_count.to_le_bytes());
        write_gguf_str(&mut header, name);
        header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&new_tensor_off.to_le_bytes());
        header.resize(header.len().next_multiple_of(align), 0);

        let payload = f32_bytes(values);
        let payload_pad = payload.len().next_multiple_of(align) - payload.len();
        let mut out = std::fs::File::create(dst).expect("create destination gguf");
        out.write_all(&header).expect("write header");
        out.write_all(data).expect("write existing data");
        if padded_data_len > data.len() {
            out.write_all(&vec![0u8; padded_data_len - data.len()])
                .expect("pad existing data");
        }
        out.write_all(&payload).expect("write appended tensor");
        if payload_pad > 0 {
            out.write_all(&vec![0u8; payload_pad])
                .expect("pad appended tensor");
        }
        out.flush().expect("flush destination gguf");
    }

    fn open_synthetic_mixed_latent_runner_with(
        path: &Path,
        cache_rows: usize,
        max_chunk: usize,
        layers: Vec<Layer>,
        slot_to_factor: Vec<usize>,
        forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
    ) -> Result<MetalStepRunner, EngError> {
        let context = cache_rows.max(32);
        let build = move |_p: &Path,
                          ctx: &MetalContext,
                          _w: &mut MetalWeights,
                          _c: usize,
                          _m: usize| {
            let wk_b = ctx.upload(&f32_bytes(&synthetic_gen_f32(8 * 512 * 128, 500, 0.05)))?;
            let wv_b = ctx.upload(&f32_bytes(&synthetic_gen_f32(8 * 128 * 512, 501, 0.05)))?;
            Ok(MixedLatentMetalSpec {
                family: "mixed_latent_test",
                hidden: 64,
                vocab: 32,
                context,
                eps: 1e-5,
                ffn_join: Join::Situ {
                    beta: 4.0,
                    linear_beta: 25.0,
                },
                forward_steer,
                layers,
                delta_dims: delta::Dims {
                    key_heads: 1,
                    key_dim: 128,
                    value_heads: 1,
                    value_dim: 128,
                    conv_kernel: 4,
                    conv_dim: 384,
                },
                channel_time_rank: 16,
                latent_dims: attend::latent::Dims {
                    heads: 8,
                    head_dim: 128,
                    key_dim: 128,
                    rank: 512,
                    rot_dims: 64,
                    query_rank: 64,
                    scale: (192.0f64).sqrt().recip() as f32,
                    eps: 1e-5,
                },
                slot_to_factor,
                factors: vec![(wk_b, wv_b)],
                hc_eps: 1e-5,
                hc_magnitude: 2.0,
                moe: Some(moe::Dims {
                    hidden: 64,
                    inner: 64,
                    experts: 4,
                    used: 2,
                    gated_shared: false,
                }),
                dense_ff: Some(64),
                shared_ff: Some(64),
                max_ff: 64,
                position_encoding: PositionEncoding::rotary(64, 10_000.0, 1.0, 0, [0, 0, 0], None),
            })
        };
        MetalStepRunner::open_gguf_mixed_latent(path, cache_rows, max_chunk, build)
    }

    #[test]
    fn metal_runner_mixed_latent_forward_steer_effort_presets_and_batched_window() {
        use crate::tokenizer::ReasoningEffort;

        let dir = tempfile::tempdir().expect("tempdir");
        let base_path = dir.path().join("tiny-mixed-latent-base.gguf");
        let steer_path = dir.path().join("tiny-mixed-latent-steer.gguf");
        write_synthetic_mixed_latent_gguf(&base_path);
        let steer_vals = synthetic_gen_f32(64, 701, 0.5);
        append_f32_tensor_to_gguf(
            &base_path,
            &steer_path,
            "blk.1.ffn_effort_steer.weight",
            &[64],
            &steer_vals,
        );

        let cfg = crate::family::step::recipe::ForwardSteerConfig::with_presets(
            vec![None, Some("blk.1.ffn_effort_steer.weight".to_owned())],
            0.1,
            vec![
                ("low".to_owned(), 0.35),
                ("high".to_owned(), 0.1),
                ("max".to_owned(), 0.0),
            ],
        );
        let mut unsteered = open_synthetic_mixed_latent_runner_with(
            &steer_path,
            16,
            4,
            vec![
                synthetic_mixed_latent_layer(0),
                synthetic_mixed_latent_layer(1),
            ],
            vec![0],
            None,
        )
        .expect("open unsteered");
        let mut steered = open_synthetic_mixed_latent_runner_with(
            &steer_path,
            16,
            4,
            vec![
                synthetic_mixed_latent_layer(0),
                synthetic_mixed_latent_layer(1),
            ],
            vec![0],
            Some(cfg),
        )
        .expect("open steered");

        assert!(unsteered.default_forward_steer_scale().is_none());
        assert_eq!(steered.default_forward_steer_scale(), Some(0.1));
        assert!(steered.supports_batched_window());
        assert!(steered.parts_share_forward_steer([Some(0.1)], false));

        assert_eq!(
            steered.resolve_forward_steer_effort(None).expect("default"),
            Some((0.1, true))
        );
        assert_eq!(
            steered
                .resolve_forward_steer_effort(Some(ReasoningEffort::Low))
                .expect("low"),
            Some((0.35, false))
        );
        assert_eq!(
            steered
                .resolve_forward_steer_effort(Some(ReasoningEffort::High))
                .expect("high"),
            Some((0.1, true))
        );
        assert_eq!(
            steered
                .resolve_forward_steer_effort(Some(ReasoningEffort::Max))
                .expect("max"),
            Some((0.0, false))
        );
        assert_eq!(
            steered
                .resolve_forward_steer_effort(Some(ReasoningEffort::None))
                .expect("none"),
            Some((0.0, false))
        );
        assert!(matches!(
            steered.resolve_forward_steer_effort(Some(ReasoningEffort::Minimal)),
            Err(EngError::BadRequest(_))
        ));

        let prompt = [3u32, 11, 7];
        let run_with_effort = |r: &mut MetalStepRunner, eff: Option<ReasoningEffort>| -> Vec<f32> {
            r.set_forward_steer_effort(eff).expect("set effort");
            r.reset().expect("reset");
            r.feed_tokens(&prompt[..2], 0).expect("feed");
            r.decode_logits(prompt[2], 2).expect("decode")
        };

        let base_logits = run_with_effort(&mut unsteered, None);
        let zero_logits = run_with_effort(&mut steered, Some(ReasoningEffort::Max));
        let high_logits = run_with_effort(&mut steered, Some(ReasoningEffort::High));
        let low_logits = run_with_effort(&mut steered, Some(ReasoningEffort::Low));
        for (a, b) in zero_logits.iter().zip(&base_logits) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let high_shift = max_diff(&high_logits, &zero_logits);
        let low_shift = max_diff(&low_logits, &zero_logits);
        let pair_shift = max_diff(&low_logits, &high_logits);
        assert!(
            high_shift > 1e-4,
            "expected high steering shift, got {high_shift}"
        );
        assert!(
            low_shift > 1e-4,
            "expected low steering shift, got {low_shift}"
        );
        assert!(
            pair_shift > 1e-4,
            "expected low vs high steering shift, got {pair_shift}"
        );
    }

    #[test]
    fn metal_runner_mixed_latent_two_pass_loop_shares_factors_and_keeps_distinct_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-mixed-latent-loop.gguf");
        write_synthetic_mixed_latent_gguf(&path);

        let visits =
            crate::family::step::recipe::looped_visits(2, 0..=1, 2).expect("looped visits");
        let factor_map = crate::family::step::recipe::attention_slots(&visits, &[1]);
        assert_eq!(factor_map, vec![0, 0]);
        let mut layers: Vec<Layer> = visits
            .iter()
            .map(|v| synthetic_mixed_latent_layer(v.layer))
            .collect();
        crate::family::step::recipe::number_slots(&mut layers);

        let mut runner =
            open_synthetic_mixed_latent_runner_with(&path, 16, 4, layers, factor_map, None)
                .expect("open 2-pass mixed-latent");
        assert_eq!(runner.trunk_visits(), 4);
        assert_eq!(runner.state.recurrent_slots(), 2);
        assert_eq!(runner.state.attention_slots(), 2);

        let prompt = [3u32, 11, 7];
        let argmax = |v: &[f32]| -> u32 {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i as u32)
                .unwrap()
        };

        let _ = runner.decode_logits(prompt[0], 0).expect("seq dec0");
        let _ = runner.decode_logits(prompt[1], 1).expect("seq dec1");
        let dec2 = runner.decode_logits(prompt[2], 2).expect("seq dec2");

        runner.reset().expect("reset prefill");
        runner.feed_tokens(&prompt[..2], 0).expect("feed_tokens");
        let kept = runner.keep(2).expect("keep at 2");
        assert_eq!(kept.parts.len(), 2, "expected ring + record buffers");
        for (idx, part) in kept.parts.iter().enumerate() {
            assert!(
                part.len().is_multiple_of(2),
                "part {idx} must split across 2 passes"
            );
            let half = part.len() / 2;
            assert_ne!(
                &part[..half],
                &part[half..],
                "pass 0 and pass 1 state in part {idx} must diverge"
            );
        }
        let kv0_buf = runner.state.key_buffer(0).expect("kv0");
        let kv1_buf = runner.state.key_buffer(1).expect("kv1");
        assert_eq!(kv0_buf.bytes(), kv1_buf.bytes());
        let kv0 = kv0_buf.read(0, kv0_buf.bytes()).expect("read kv0");
        let kv1 = kv1_buf.read(0, kv1_buf.bytes()).expect("read kv1");
        assert_ne!(kv0, kv1, "pass 0 and pass 1 latent KV planes must diverge");

        let pre2 = runner
            .decode_logits(prompt[2], 2)
            .expect("decode after feed");
        let pf_diff = pre2
            .iter()
            .zip(&dec2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            pf_diff <= 1e-3,
            "2-pass prefill+decode vs seq max_diff={pf_diff}"
        );
        assert_eq!(argmax(&pre2), argmax(&dec2));

        let _ = runner.decode_logits(5, 3).expect("advance 3");
        let _ = runner.decode_logits(9, 4).expect("advance 4");
        let advanced = runner.keep(5).expect("keep at 5");
        for (idx, (before, after)) in kept.parts.iter().zip(&advanced.parts).enumerate() {
            let half = before.len() / 2;
            assert_ne!(
                &before[..half],
                &after[..half],
                "pass 0 state in part {idx} should advance"
            );
            assert_ne!(
                &before[half..],
                &after[half..],
                "pass 1 state in part {idx} should advance"
            );
        }

        runner.reset_running().expect("reset_running");
        runner.put_back(&kept).expect("put_back at 2");
        let roundtrip = runner.keep(2).expect("keep after put_back");
        assert_eq!(
            roundtrip.parts, kept.parts,
            "put_back must restore both passes independently"
        );
        let restored2 = runner.decode_logits(prompt[2], 2).expect("decode restored");
        let restore_diff = restored2
            .iter()
            .zip(&pre2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            restore_diff <= 1e-5,
            "2-pass put_back restore_diff={restore_diff}"
        );
        assert_eq!(argmax(&restored2), argmax(&pre2));
    }
}
