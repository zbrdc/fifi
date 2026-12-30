//! Model-agnostic Metal resident step runner for hybrid recurrent/sparse-attention models.
//!
//! Composes existing Metal kernels (`gguf_matvec`, `dense_gemv`, `gdp_dsa`, `qsa_select`,
//! `block_ops`, `hyper`, `router`, `tail_reduce`) with zero new shaders.
//! Enforces `check_metal_working_set_admission` before allocating KV caches, recurrent state, or
//! scratch buffers so models exceeding `recommendedMaxWorkingSetSize` fail closed.

use std::collections::HashMap;
use std::path::Path;

use crate::EngError;
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, check_compact_row_token};
use crate::family::session::{Kept, TokenStepper, sample_logits};
use crate::family::step::metal_serve::check_metal_working_set_admission;
use crate::kernels::metal::resident::block_ops::{
    ClampedRelu2Call, HcBroadcastCall, HcStaticReadCall, LayerNormCall, RmsPlainCall,
    SigmoidBiasRouteCall, VecAddCall, WeightedSumRowsCall,
};
use crate::kernels::metal::resident::dense_gemv::DenseGemvShape;
use crate::kernels::metal::resident::gdp_dsa::{DsaAppendScoreCall, DsaGqaCall, GdpStepCall};
use crate::kernels::metal::resident::gguf_matvec::{GgufExpertMatvecCall, GgufMatvecCall};
use crate::kernels::metal::resident::hyper::{HyperMixApplyCall, HyperShape};
use crate::kernels::metal::resident::matvec_expert::ExpertMatvecCall;
use crate::kernels::metal::resident::qsa_select::{QsaSelectCall, QsaSelectShape};
use crate::kernels::metal::resident::router::{RouterLogitsCall, RouterShape};
use crate::kernels::metal::resident::tail_reduce::TailScratch;
use crate::kernels::metal::{
    DenseGemvCall, DeviceBuffer, DeviceRange, Frame, MetalContext, MetalWeight,
    MetalWeightEncoding, MetalWeights, WeightMap,
};
use crate::weights::{GgufLimits, GgufWeights};

const F32: usize = size_of::<f32>();
const I32: usize = size_of::<i32>();

/// Tensor names of one Gated DeltaProduct (GDP) mixer layer.
#[derive(Clone, Debug)]
pub(crate) struct GdpNames {
    pub(crate) q: String,
    pub(crate) k: String,
    pub(crate) v: String,
    pub(crate) out: String,
    pub(crate) gate: String,
    pub(crate) alpha: String,
    pub(crate) beta: String,
    pub(crate) conv: String,
    pub(crate) a: String,
    pub(crate) dt_bias: String,
    pub(crate) norm: String,
}

/// Tensor names of one DSA sparse-attention mixer layer.
#[derive(Clone, Debug)]
pub(crate) struct DsaNames {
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

/// Mixer descriptor for one block in [`HybridMetalStepSpec`].
#[derive(Clone, Debug)]
pub(crate) enum HybridMixerSpec {
    Gdp(GdpNames),
    Dsa(DsaNames),
}

/// Tensor names of one dense ungated feed-forward layer.
#[derive(Clone, Debug)]
pub(crate) struct DenseFfnNames {
    pub(crate) norm: String,
    pub(crate) read: String,
    pub(crate) mix: String,
    pub(crate) write: String,
    pub(crate) up: String,
    pub(crate) down: String,
}

/// Tensor names of one latent ungated MoE layer with pre-attention shortcut read.
#[derive(Clone, Debug)]
pub(crate) struct LatentMoeNames {
    pub(crate) norm: String,
    pub(crate) read: String,
    pub(crate) mix: String,
    pub(crate) write: String,
    pub(crate) shortcut_read: String,
    pub(crate) shortcut_norm: String,
    pub(crate) gate: String,
    pub(crate) exp_bias: String,
    pub(crate) latent_down: String,
    pub(crate) latent_up: String,
    pub(crate) routed_norm: String,
    pub(crate) shared_up: String,
    pub(crate) shared_down: String,
    pub(crate) exp_up: String,
    pub(crate) exp_down: String,
}

/// Feed-forward descriptor for one block in [`HybridMetalStepSpec`].
#[derive(Clone, Debug)]
pub(crate) enum HybridFfnSpec {
    None,
    Dense(DenseFfnNames),
    LatentMoe(Box<LatentMoeNames>),
}

/// One decoder block descriptor for [`HybridMetalStepSpec`].
#[derive(Clone, Debug)]
pub(crate) struct HybridBlockSpec {
    pub(crate) attn_norm: String,
    pub(crate) attn_read: String,
    pub(crate) attn_mix: String,
    pub(crate) attn_write: String,
    pub(crate) mixer: HybridMixerSpec,
    pub(crate) ffn: HybridFfnSpec,
}

/// Model-agnostic geometry and tensor descriptors for [`MetalHybridStep`].
#[derive(Clone, Debug)]
pub(crate) struct HybridMetalStepSpec {
    pub(crate) family: &'static str,
    pub(crate) dim: usize,
    pub(crate) dense_ff: usize,
    pub(crate) expert_ff: usize,
    pub(crate) latent: usize,
    pub(crate) vocab: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) kv_heads: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) routed_scale: f32,
    pub(crate) router_bias_on_logits: bool,
    pub(crate) eps: f32,
    pub(crate) dsa_eps: f32,
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_head_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) qk_heads: usize,
    pub(crate) qk_head_dim: usize,
    pub(crate) v_heads: usize,
    pub(crate) v_head_dim: usize,
    pub(crate) householders: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) hyper: usize,
    pub(crate) activation_clamp: f32,
    pub(crate) decay_min: Option<f32>,
    pub(crate) token_embd: String,
    pub(crate) head_read: String,
    pub(crate) output_norm: String,
    pub(crate) output: String,
    pub(crate) blocks: Vec<HybridBlockSpec>,
}

impl HybridMetalStepSpec {
    pub(crate) fn q_dim(&self) -> usize {
        self.qk_heads * self.qk_head_dim
    }

    pub(crate) fn k_dim(&self) -> usize {
        self.q_dim() * self.householders
    }

    pub(crate) fn v_dim(&self) -> usize {
        self.v_heads * self.v_head_dim * self.householders
    }

    pub(crate) fn inner(&self) -> usize {
        self.v_heads * self.v_head_dim
    }

    pub(crate) fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }

    /// Estimates `(kv_bytes, state_and_scratch_bytes)` in F32 for Metal working-set admission.
    pub(crate) fn estimate_runtime_bytes(
        &self,
        cache_rows: usize,
        max_piece: usize,
    ) -> (usize, usize) {
        let kv_w = self.kv_heads.saturating_mul(self.head_dim);
        let sp_blocks = self
            .blocks
            .iter()
            .filter(|b| matches!(b.mixer, HybridMixerSpec::Dsa(_)))
            .count();
        let gdp_blocks = self
            .blocks
            .iter()
            .filter(|b| matches!(b.mixer, HybridMixerSpec::Gdp(_)))
            .count();
        let kv_bytes = sp_blocks
            .saturating_mul(cache_rows)
            .saturating_mul(kv_w.saturating_mul(2).saturating_add(self.dsa_head_dim))
            .saturating_mul(F32);
        let gdp_bytes = gdp_blocks
            .saturating_mul(
                self.conv_dim()
                    .saturating_mul(self.conv_kernel.saturating_sub(1))
                    .saturating_add(self.inner().saturating_mul(self.qk_head_dim)),
            )
            .saturating_mul(F32);
        let wide_work = max_piece
            .saturating_mul(
                self.dense_ff
                    .max(self.expert_ff)
                    .saturating_mul(6)
                    .saturating_add(self.conv_dim().saturating_mul(3))
                    .saturating_add(self.hyper.saturating_mul(self.dim).saturating_mul(2))
                    .saturating_add(self.vocab),
            )
            .saturating_mul(F32);
        let score_work = cache_rows.saturating_mul(F32);
        (
            kv_bytes,
            gdp_bytes
                .saturating_add(wide_work)
                .saturating_add(score_work),
        )
    }
}

struct DerivedNames {
    attn_mix_t: String,
    attn_write: String,
    ffn_mix_t: Option<String>,
    ffn_write: Option<String>,
}

struct BlockRuntime {
    spec: HybridBlockSpec,
    mixer_slot: usize,
    derived: DerivedNames,
}

struct SparseCache {
    keys: DeviceBuffer,
    values: DeviceBuffer,
    idx_keys: DeviceBuffer,
}

struct Scratch {
    emb_out: DeviceBuffer,
    resid: [DeviceBuffer; 2],
    normed: DeviceBuffer,
    shortcut: DeviceBuffer,
    branch: DeviceBuffer,
    delta_q: DeviceBuffer,
    delta_k: DeviceBuffer,
    delta_v: DeviceBuffer,
    delta_raw: DeviceBuffer,
    delta_mixed: DeviceBuffer,
    delta_alpha: DeviceBuffer,
    delta_beta: DeviceBuffer,
    delta_gate: DeviceBuffer,
    delta_read: DeviceBuffer,
    dsa_q: DeviceBuffer,
    dsa_k: DeviceBuffer,
    dsa_v: DeviceBuffer,
    dsa_q_in: DeviceBuffer,
    dsa_q_idx: DeviceBuffer,
    dsa_w_idx: DeviceBuffer,
    dsa_k_raw: DeviceBuffer,
    dsa_k_idx: DeviceBuffer,
    dsa_att: DeviceBuffer,
    dsa_scores: DeviceBuffer,
    dsa_selected: DeviceBuffer,
    dense_up: DeviceBuffer,
    dense_act: DeviceBuffer,
    router_logits: DeviceBuffer,
    router_ids: DeviceBuffer,
    router_weights: DeviceBuffer,
    latent: DeviceBuffer,
    routed_out: DeviceBuffer,
    routed_normed: DeviceBuffer,
    routed_up: DeviceBuffer,
    shared_up: DeviceBuffer,
    shared_act: DeviceBuffer,
    shared_out: DeviceBuffer,
    exp_up_out: DeviceBuffer,
    exp_act: DeviceBuffer,
    exp_slot_out: DeviceBuffer,
    logits: DeviceBuffer,
}

/// Shared native Metal runner for hybrid GDP + DSA + static-hyper + latent-MoE GGUF checkpoints.
pub(crate) struct MetalHybridStep {
    spec: HybridMetalStepSpec,
    limit: usize,
    max_piece: usize,
    pos: usize,
    generation: u64,
    ctx: MetalContext,
    weights: MetalWeights,
    moe_heat: Option<super::metal_moe_heat::MetalMoeHeat>,
    derived: HashMap<String, DeviceBuffer>,
    tail: TailScratch,
    blocks: Vec<BlockRuntime>,
    gdp_rings: Vec<DeviceBuffer>,
    gdp_records: Vec<DeviceBuffer>,
    sparse_caches: Vec<SparseCache>,
    sc: Scratch,
}

fn alloc_f32(
    ctx: &MetalContext,
    label: &str,
    a: usize,
    b: usize,
) -> Result<DeviceBuffer, EngError> {
    let bytes = a
        .checked_mul(b)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::MemoryPlan(format!("metal hybrid: {label} bytes overflow")))?;
    ctx.allocate(bytes.max(F32))
}

fn alloc_i32(
    ctx: &MetalContext,
    label: &str,
    a: usize,
    b: usize,
) -> Result<DeviceBuffer, EngError> {
    let bytes = a
        .checked_mul(b)
        .and_then(|v| v.checked_mul(I32))
        .ok_or_else(|| EngError::MemoryPlan(format!("metal hybrid: {label} bytes overflow")))?;
    ctx.allocate(bytes.max(I32))
}

fn read_f32_vec(
    weights: &MetalWeights,
    family: &str,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>, EngError> {
    let raw = weights.raw(family, name)?.read()?;
    if raw.len() != expected * F32 {
        return Err(EngError::Checkpoint(format!(
            "{family}: tensor {name} has {} bytes, expected {}",
            raw.len(),
            expected * F32
        )));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn broadcast_f32(vals: &[f32], rows: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * rows * F32);
    for _ in 0..rows {
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn transpose_mix(mix: &[f32], hyper: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; hyper * hyper];
    for dst in 0..hyper {
        for src in 0..hyper {
            out[src * hyper + dst] = mix[dst * hyper + src];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn upload_hyper_pair(
    ctx: &MetalContext,
    weights: &MetalWeights,
    derived: &mut HashMap<String, DeviceBuffer>,
    family: &str,
    mix_name: &str,
    write_name: &str,
    hyper: usize,
    max_piece: usize,
    key_prefix: &str,
) -> Result<(String, String), EngError> {
    let mix = read_f32_vec(weights, family, mix_name, hyper * hyper)?;
    let write = read_f32_vec(weights, family, write_name, hyper)?;
    let mix_key = format!("{key_prefix}.mix_t");
    let write_key = format!("{key_prefix}.write_bcast");
    derived.insert(
        mix_key.clone(),
        ctx.upload(&broadcast_f32(&transpose_mix(&mix, hyper), max_piece))?,
    );
    derived.insert(
        write_key.clone(),
        ctx.upload(&broadcast_f32(&write, max_piece))?,
    );
    Ok((mix_key, write_key))
}

fn validate_attention_dims(spec: &HybridMetalStepSpec) -> Result<(), EngError> {
    let invalid = spec.heads == 0
        || spec.kv_heads == 0
        || !spec.heads.is_multiple_of(spec.kv_heads)
        || spec.head_dim == 0
        || spec.qk_heads == 0
        || spec.qk_heads != spec.v_heads
        || spec.qk_head_dim == 0
        || spec.v_head_dim == 0
        || spec.dsa_heads == 0
        || spec.dsa_head_dim == 0;
    if invalid {
        return Err(EngError::BadRequest(format!(
            "{}: invalid Metal hybrid attention geometry",
            spec.family
        )));
    }
    Ok(())
}

fn validate_core_dims(spec: &HybridMetalStepSpec) -> Result<(), EngError> {
    if spec.dim == 0
        || spec.vocab == 0
        || !spec.eps.is_finite()
        || spec.eps <= 0.0
        || !spec.dsa_eps.is_finite()
        || spec.dsa_eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "{}: invalid Metal hybrid core geometry",
            spec.family
        )));
    }
    validate_attention_dims(spec)
}

fn validate_bounds(
    spec: &HybridMetalStepSpec,
    limit: usize,
    max_piece: usize,
) -> Result<(), EngError> {
    if limit == 0 || limit > 1_048_576 || max_piece == 0 || max_piece > 16 {
        return Err(EngError::BadRequest(format!(
            "{}: invalid Metal hybrid limit={limit} or max_piece={max_piece}",
            spec.family
        )));
    }
    if spec.conv_kernel != 4
        || !(1..=8).contains(&spec.householders)
        || !(1..=16).contains(&spec.hyper)
    {
        return Err(EngError::BadRequest(format!(
            "{}: unsupported Metal hybrid conv_kernel/householders/hyper",
            spec.family
        )));
    }
    if spec.dsa_topk == 0
        || spec.dsa_topk > 4_096
        || spec.dsa_topk > limit
        || spec.experts == 0
        || spec.experts > 512
        || spec.top_k == 0
        || spec.top_k > 32
        || spec.top_k > spec.experts
    {
        return Err(EngError::BadRequest(format!(
            "{}: invalid Metal hybrid sparse or expert bounds",
            spec.family
        )));
    }
    Ok(())
}

fn validate_spec(
    spec: &HybridMetalStepSpec,
    limit: usize,
    max_piece: usize,
) -> Result<(), EngError> {
    validate_core_dims(spec)?;
    validate_bounds(spec, limit, max_piece)
}

fn project_matrix<'a>(
    frame: &mut Frame,
    weights: &'a MetalWeights,
    family: &str,
    name: &str,
    m: usize,
    x: DeviceRange<'a>,
    y: DeviceRange<'a>,
) -> Result<(), EngError> {
    if let Ok(weight) = weights.native(family, name) {
        let shape = DenseGemvShape::packed(m, weight.n_rows(), weight.k());
        let w_range = weights.weight_range(weight)?;
        return match weight.encoding() {
            MetalWeightEncoding::Dense(dtype) => frame.dense_gemv(DenseGemvCall {
                dtype,
                shape,
                w: w_range,
                x,
                y,
            }),
            MetalWeightEncoding::Quant(quant) => frame.gguf_matvec(GgufMatvecCall {
                shape,
                quant,
                w: w_range,
                x,
                y,
            }),
        };
    }
    let w_range = weights.raw(family, name)?;
    let total_elems = w_range.bytes() / F32;
    let cols = x.bytes() / (m * F32);
    if cols == 0 || !total_elems.is_multiple_of(cols) {
        return Err(EngError::Checkpoint(format!(
            "{family}: raw F32 matrix {name} shape does not match input cols={cols}"
        )));
    }
    let rows = total_elems / cols;
    frame.router_logits_rows(RouterLogitsCall {
        shape: RouterShape {
            m,
            hidden: cols,
            n_expert: rows,
            top_k: 1,
        },
        x,
        w: w_range,
        logits: y,
    })
}

#[allow(clippy::too_many_arguments)]
fn expert_matvec<'a>(
    frame: &mut Frame,
    weights: &'a MetalWeights,
    weight: &'a MetalWeight,
    ids: DeviceRange<'a>,
    x: DeviceRange<'a>,
    x_per_slot: bool,
    y: DeviceRange<'a>,
    rows: usize,
    k: usize,
    n_expert: usize,
    n_used: usize,
) -> Result<(), EngError> {
    let w_stack = weights.weight_range(weight)?;
    match weight.encoding() {
        MetalWeightEncoding::Dense(dtype) => frame.matvec_expert(ExpertMatvecCall {
            dtype,
            w_stack,
            ids,
            x,
            x_per_slot,
            y,
            y_slot_stride: rows,
            k,
            rows,
            n_expert,
            n_used,
        }),
        MetalWeightEncoding::Quant(quant) => frame.gguf_matvec_expert(GgufExpertMatvecCall {
            quant,
            w_stack,
            ids,
            x,
            x_per_slot,
            y,
            y_slot_stride: rows,
            k,
            rows,
            n_expert,
            n_used,
        }),
    }
}

fn raw_range<'a>(buf: &'a DeviceBuffer, len_bytes: usize) -> Result<DeviceRange<'a>, EngError> {
    buf.range(0, len_bytes)
}

fn state_bytes_for(spec: &HybridMetalStepSpec, positions: usize) -> u64 {
    let kv_row = spec.kv_heads.saturating_mul(spec.head_dim);
    let gdp_one = spec
        .conv_dim()
        .saturating_mul(spec.conv_kernel.saturating_sub(1))
        .saturating_add(spec.inner().saturating_mul(spec.qk_head_dim)) as u64;
    let sparse_one = kv_row.saturating_mul(2).saturating_add(spec.dsa_head_dim) as u64;
    let pos = u64::try_from(positions).unwrap_or(u64::MAX);
    spec.blocks
        .iter()
        .map(|b| match b.mixer {
            HybridMixerSpec::Gdp(_) => gdp_one,
            HybridMixerSpec::Dsa(_) => sparse_one.saturating_mul(pos),
        })
        .fold(0u64, u64::saturating_add)
        .saturating_mul(F32 as u64)
}

impl MetalHybridStep {
    /// Opens a GGUF checkpoint into a resident Metal hybrid runner after checking working-set admission.
    pub(crate) fn open_gguf(
        gguf_path: &Path,
        max_header_bytes: u64,
        spec: HybridMetalStepSpec,
        limit: usize,
        max_piece: usize,
    ) -> Result<Self, EngError> {
        validate_spec(&spec, limit, max_piece)?;
        let ctx = MetalContext::new()?;
        let pre_weights = GgufWeights::open_any_type(
            gguf_path,
            GgufLimits {
                max_header_bytes,
                max_tensor_bytes: 1 << 40,
            },
            None,
        )?;
        let header_bytes: u64 = pre_weights
            .header()
            .tensors()
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.byte_len()));
        let weights_bytes = usize::try_from(header_bytes).unwrap_or(usize::MAX);
        let (kv_bytes, state_and_scratch) = spec.estimate_runtime_bytes(limit, max_piece);
        check_metal_working_set_admission(
            spec.family,
            weights_bytes,
            kv_bytes,
            state_and_scratch,
            limit,
            ctx.recommended_max_working_set_size()?,
        )?;
        drop(pre_weights);
        let map = WeightMap::open(&ctx, gguf_path, max_header_bytes)?;
        let weights = MetalWeights::from_map(map);
        let tail = TailScratch::new(&ctx)?;

        let mut derived = HashMap::new();
        let mut blocks = Vec::with_capacity(spec.blocks.len());
        let mut gdp_count = 0usize;
        let mut sp_count = 0usize;
        for (idx, block) in spec.blocks.iter().enumerate() {
            let (attn_mix_t, attn_write) = upload_hyper_pair(
                &ctx,
                &weights,
                &mut derived,
                spec.family,
                &block.attn_mix,
                &block.attn_write,
                spec.hyper,
                max_piece,
                &format!("blk.{idx}.attn"),
            )?;
            let mixer_slot = match &block.mixer {
                HybridMixerSpec::Gdp(_) => {
                    let slot = gdp_count;
                    gdp_count += 1;
                    slot
                }
                HybridMixerSpec::Dsa(_) => {
                    let slot = sp_count;
                    sp_count += 1;
                    slot
                }
            };
            let (ffn_mix_t, ffn_write) = match &block.ffn {
                HybridFfnSpec::None => (None, None),
                HybridFfnSpec::Dense(d) => {
                    let (mt, wt) = upload_hyper_pair(
                        &ctx,
                        &weights,
                        &mut derived,
                        spec.family,
                        &d.mix,
                        &d.write,
                        spec.hyper,
                        max_piece,
                        &format!("blk.{idx}.ffn"),
                    )?;
                    (Some(mt), Some(wt))
                }
                HybridFfnSpec::LatentMoe(m) => {
                    let (mt, wt) = upload_hyper_pair(
                        &ctx,
                        &weights,
                        &mut derived,
                        spec.family,
                        &m.mix,
                        &m.write,
                        spec.hyper,
                        max_piece,
                        &format!("blk.{idx}.ffn"),
                    )?;
                    (Some(mt), Some(wt))
                }
            };
            blocks.push(BlockRuntime {
                spec: block.clone(),
                mixer_slot,
                derived: DerivedNames {
                    attn_mix_t,
                    attn_write,
                    ffn_mix_t,
                    ffn_write,
                },
            });
        }

        let sc = allocate_scratch(&ctx, &spec, limit, max_piece)?;
        let conv_dim = spec.conv_dim();
        let inner = spec.inner();
        let kv_w = spec.kv_heads * spec.head_dim;
        let mut gdp_rings = Vec::with_capacity(gdp_count);
        let mut gdp_records = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            let ring = alloc_f32(&ctx, "gdp_ring", conv_dim, spec.conv_kernel - 1)?;
            let rec = alloc_f32(&ctx, "gdp_rec", inner, spec.qk_head_dim)?;
            gdp_rings.push(ring);
            gdp_records.push(rec);
        }
        let mut sparse_caches = Vec::with_capacity(sp_count);
        for _ in 0..sp_count {
            sparse_caches.push(SparseCache {
                keys: alloc_f32(&ctx, "dsa_keys", limit, kv_w)?,
                values: alloc_f32(&ctx, "dsa_values", limit, kv_w)?,
                idx_keys: alloc_f32(&ctx, "dsa_idx_keys", limit, spec.dsa_head_dim)?,
            });
        }
        let (block_to_routed, layer_map) = hybrid_moe_block_map(&spec.blocks);
        let moe_heat = super::metal_moe_heat::MetalMoeHeat::from_env_for_blocks(
            &ctx,
            block_to_routed,
            layer_map,
            spec.experts,
            spec.top_k,
            max_piece,
        )?;
        Ok(Self {
            spec,
            limit,
            max_piece,
            pos: 0,
            generation: 1,
            ctx,
            weights,
            moe_heat,
            derived,
            tail,
            blocks,
            gdp_rings,
            gdp_records,
            sparse_caches,
            sc,
        })
    }

    #[cfg(test)]
    pub(crate) fn weights(&self) -> &MetalWeights {
        &self.weights
    }

    #[cfg(test)]
    pub(crate) fn enable_moe_heat_for_test(
        &mut self,
        cfg: crate::family::mem::moe_heat::MoeHeatConfig,
    ) -> Result<(), EngError> {
        let (block_to_routed, layer_map) = hybrid_moe_block_map(
            &self
                .blocks
                .iter()
                .map(|b| b.spec.clone())
                .collect::<Vec<_>>(),
        );
        self.moe_heat = super::metal_moe_heat::MetalMoeHeat::from_block_map_with_config(
            &self.ctx,
            block_to_routed,
            layer_map,
            self.spec.experts,
            self.spec.top_k,
            self.max_piece,
            cfg,
        )?;
        Ok(())
    }

    fn embed_tokens(&self, frame: &mut Frame, tokens: &[u32], cur: usize) -> Result<(), EngError> {
        let n = tokens.len();
        let dim = self.spec.dim;
        let mut bytes = Vec::with_capacity(n * dim * F32);
        for &tok in tokens {
            let row = self.weights.dequantize_row(
                self.spec.family,
                &self.spec.token_embd,
                tok as usize,
            )?;
            if row.len() != dim {
                return Err(EngError::Checkpoint(format!(
                    "{}: embedding row has {} values, expected {dim}",
                    self.spec.family,
                    row.len()
                )));
            }
            for v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.sc.emb_out.write(0, &bytes)?;
        frame.hc_broadcast(HcBroadcastCall {
            rows: n,
            streams: self.spec.hyper,
            dim,
            src: raw_range(&self.sc.emb_out, n * dim * F32)?,
            dst: raw_range(&self.sc.resid[cur], n * self.spec.hyper * dim * F32)?,
        })
    }

    fn run_gdp_block(
        &self,
        frame: &mut Frame,
        names: &GdpNames,
        slot: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let s = &self.spec;
        let family = s.family;
        let (q_dim, k_dim, v_dim) = (s.q_dim(), s.k_dim(), s.v_dim());
        let (conv_dim, inner) = (s.conv_dim(), s.inner());
        let beta_dim = s.qk_heads * s.householders;
        let x_all = raw_range(&self.sc.normed, n * s.dim * F32)?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.q,
            n,
            x_all,
            raw_range(&self.sc.delta_q, n * q_dim * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.k,
            n,
            x_all,
            raw_range(&self.sc.delta_k, n * k_dim * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.v,
            n,
            x_all,
            raw_range(&self.sc.delta_v, n * v_dim * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.alpha,
            n,
            x_all,
            raw_range(&self.sc.delta_alpha, n * s.qk_heads * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.beta,
            n,
            x_all,
            raw_range(&self.sc.delta_beta, n * beta_dim * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.gate,
            n,
            x_all,
            raw_range(&self.sc.delta_gate, n * inner * F32)?,
        )?;

        let conv_w = self.weights.raw(family, &names.conv)?;
        let a_w = self.weights.raw(family, &names.a)?;
        let dt_bias = self.weights.raw(family, &names.dt_bias)?;
        let norm_w = self.weights.raw(family, &names.norm)?;
        let conv_state = raw_range(&self.gdp_rings[slot], self.gdp_rings[slot].bytes())?;
        let rec_state = raw_range(&self.gdp_records[slot], self.gdp_records[slot].bytes())?;
        for r in 0..n {
            let raw_off = r * conv_dim * F32;
            let q_src = self.sc.delta_q.range(r * q_dim * F32, q_dim * F32)?;
            let k_src = self.sc.delta_k.range(r * k_dim * F32, k_dim * F32)?;
            let v_src = self.sc.delta_v.range(r * v_dim * F32, v_dim * F32)?;
            frame.copy(&q_src, &self.sc.delta_raw.range(raw_off, q_dim * F32)?)?;
            frame.copy(
                &k_src,
                &self
                    .sc
                    .delta_raw
                    .range(raw_off + q_dim * F32, k_dim * F32)?,
            )?;
            frame.copy(
                &v_src,
                &self
                    .sc
                    .delta_raw
                    .range(raw_off + (q_dim + k_dim) * F32, v_dim * F32)?,
            )?;
            frame.gdp_step(GdpStepCall {
                qk_heads: s.qk_heads,
                d: s.qk_head_dim,
                v_heads: s.v_heads,
                dv: s.v_head_dim,
                conv_kernel: s.conv_kernel,
                householders: s.householders,
                eps: s.eps,
                decay_min: s.decay_min,
                raw: self.sc.delta_raw.range(raw_off, conv_dim * F32)?,
                alpha: self
                    .sc
                    .delta_alpha
                    .range(r * s.qk_heads * F32, s.qk_heads * F32)?,
                beta_logits: self
                    .sc
                    .delta_beta
                    .range(r * beta_dim * F32, beta_dim * F32)?,
                gate: self.sc.delta_gate.range(r * inner * F32, inner * F32)?,
                conv_w,
                a_w,
                dt_bias,
                norm_w,
                conv_state,
                rec_state,
                out: self.sc.delta_read.range(r * inner * F32, inner * F32)?,
                mixed: self.sc.delta_mixed.range(raw_off, conv_dim * F32)?,
            })?;
        }
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.out,
            n,
            raw_range(&self.sc.delta_read, n * inner * F32)?,
            raw_range(&self.sc.branch, n * s.dim * F32)?,
        )
    }

    fn run_dsa_block(
        &self,
        frame: &mut Frame,
        names: &DsaNames,
        slot: usize,
        n: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        let s = &self.spec;
        let family = s.family;
        let q_w = s.heads * s.head_dim;
        let kv_w = s.kv_heads * s.head_dim;
        let idx_q_w = s.dsa_heads * s.dsa_head_dim;
        let x_all = raw_range(&self.sc.normed, n * s.dim * F32)?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.q,
            n,
            x_all,
            raw_range(&self.sc.dsa_q, n * q_w * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.k,
            n,
            x_all,
            raw_range(&self.sc.dsa_k, n * kv_w * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.v,
            n,
            x_all,
            raw_range(&self.sc.dsa_v, n * kv_w * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.idx_proj,
            n,
            x_all,
            raw_range(&self.sc.dsa_w_idx, n * s.dsa_heads * F32)?,
        )?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.idx_k,
            n,
            x_all,
            raw_range(&self.sc.dsa_k_raw, n * s.dsa_head_dim * F32)?,
        )?;

        frame.layer_norm_rows(LayerNormCall {
            rows: n,
            dim: s.dim,
            eps: s.dsa_eps,
            x: x_all,
            w: self.weights.raw(family, &names.idx_q_norm_w)?,
            b: self.weights.raw(family, &names.idx_q_norm_b)?,
            out: raw_range(&self.sc.dsa_q_in, n * s.dim * F32)?,
        })?;
        frame.layer_norm_rows(LayerNormCall {
            rows: n,
            dim: s.dsa_head_dim,
            eps: s.dsa_eps,
            x: raw_range(&self.sc.dsa_k_raw, n * s.dsa_head_dim * F32)?,
            w: self.weights.raw(family, &names.idx_k_norm_w)?,
            b: self.weights.raw(family, &names.idx_k_norm_b)?,
            out: raw_range(&self.sc.dsa_k_idx, n * s.dsa_head_dim * F32)?,
        })?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.idx_q_b,
            n,
            raw_range(&self.sc.dsa_q_in, n * s.dim * F32)?,
            raw_range(&self.sc.dsa_q_idx, n * idx_q_w * F32)?,
        )?;

        let cache = &self.sparse_caches[slot];
        let k_cache = raw_range(&cache.keys, self.limit * kv_w * F32)?;
        let v_cache = raw_range(&cache.values, self.limit * kv_w * F32)?;
        let idx_cache = raw_range(&cache.idx_keys, self.limit * s.dsa_head_dim * F32)?;
        let scores_full = raw_range(&self.sc.dsa_scores, self.limit * F32)?;
        let selected = raw_range(&self.sc.dsa_selected, s.dsa_topk * I32)?;
        let attn_scale = 1.0f32 / (s.head_dim as f32).sqrt();
        let weight_scale = 1.0f32 / (idx_q_w as f32).sqrt();

        for r in 0..n {
            let pos = p0 + r;
            frame.dsa_append_score(DsaAppendScoreCall {
                pos,
                max_ctx: self.limit,
                kv_heads: s.kv_heads,
                hd: s.head_dim,
                dsa_heads: s.dsa_heads,
                dsa_hd: s.dsa_head_dim,
                dsa_topk: s.dsa_topk,
                weight_scale,
                k: self.sc.dsa_k.range(r * kv_w * F32, kv_w * F32)?,
                v: self.sc.dsa_v.range(r * kv_w * F32, kv_w * F32)?,
                q_idx: self.sc.dsa_q_idx.range(r * idx_q_w * F32, idx_q_w * F32)?,
                w_idx: self
                    .sc
                    .dsa_w_idx
                    .range(r * s.dsa_heads * F32, s.dsa_heads * F32)?,
                k_idx: self
                    .sc
                    .dsa_k_idx
                    .range(r * s.dsa_head_dim * F32, s.dsa_head_dim * F32)?,
                k_cache,
                v_cache,
                idx_cache,
                scores: scores_full,
            })?;
            if pos + 1 > s.dsa_topk {
                frame.qsa_select_signed(QsaSelectCall {
                    shape: QsaSelectShape {
                        m: 1,
                        ratio: 1,
                        cap_blocks: pos + 1,
                        budget_blocks: s.dsa_topk,
                    },
                    pos0: i32::try_from(pos).map_err(|_| {
                        EngError::BadRequest(format!(
                            "{}: position {pos} exceeds i32::MAX",
                            s.family
                        ))
                    })?,
                    scores: self.sc.dsa_scores.range(0, (pos + 1) * F32)?,
                    blocks: selected,
                    pos: None,
                    status: None,
                })?;
            }
            frame.dsa_gqa(DsaGqaCall {
                pos,
                max_ctx: self.limit,
                heads: s.heads,
                kv_heads: s.kv_heads,
                hd: s.head_dim,
                dsa_topk: s.dsa_topk,
                attn_scale,
                q: self.sc.dsa_q.range(r * q_w * F32, q_w * F32)?,
                k_cache,
                v_cache,
                selected,
                out: self.sc.dsa_att.range(r * q_w * F32, q_w * F32)?,
            })?;
        }
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.out,
            n,
            raw_range(&self.sc.dsa_att, n * q_w * F32)?,
            raw_range(&self.sc.branch, n * s.dim * F32)?,
        )
    }

    fn run_dense_ffn(
        &self,
        frame: &mut Frame,
        names: &DenseFfnNames,
        derived: &DerivedNames,
        cur: usize,
        n: usize,
    ) -> Result<usize, EngError> {
        let s = &self.spec;
        let family = s.family;
        let x_all = raw_range(&self.sc.normed, n * s.dim * F32)?;
        frame.hc_static_read_rows(HcStaticReadCall {
            rows: n,
            hyper: s.hyper,
            dim: s.dim,
            eps: s.eps,
            streams: raw_range(&self.sc.resid[cur], n * s.hyper * s.dim * F32)?,
            read_w: self.weights.raw(family, &names.read)?,
            norm_w: Some(self.weights.raw(family, &names.norm)?),
            out: x_all,
        })?;
        let up_bytes = n * s.dense_ff * F32;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.up,
            n,
            x_all,
            raw_range(&self.sc.dense_up, up_bytes)?,
        )?;
        frame.clamped_relu2(ClampedRelu2Call {
            count: n * s.dense_ff,
            clamp: s.activation_clamp,
            x: raw_range(&self.sc.dense_up, up_bytes)?,
            out: raw_range(&self.sc.dense_act, up_bytes)?,
        })?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.down,
            n,
            raw_range(&self.sc.dense_act, up_bytes)?,
            raw_range(&self.sc.branch, n * s.dim * F32)?,
        )?;
        self.apply_hyper(
            frame,
            derived.ffn_mix_t.as_deref(),
            derived.ffn_write.as_deref(),
            cur,
            n,
        )
    }

    fn run_moe_ffn(
        &self,
        frame: &mut Frame,
        block_idx: usize,
        names: &LatentMoeNames,
        derived: &DerivedNames,
        cur: usize,
        n: usize,
    ) -> Result<usize, EngError> {
        let s = &self.spec;
        let family = s.family;
        let x_all = raw_range(&self.sc.normed, n * s.dim * F32)?;
        let sc_all = raw_range(&self.sc.shortcut, n * s.dim * F32)?;
        frame.hc_static_read_rows(HcStaticReadCall {
            rows: n,
            hyper: s.hyper,
            dim: s.dim,
            eps: s.eps,
            streams: raw_range(&self.sc.resid[cur], n * s.hyper * s.dim * F32)?,
            read_w: self.weights.raw(family, &names.read)?,
            norm_w: Some(self.weights.raw(family, &names.norm)?),
            out: x_all,
        })?;
        frame.router_logits_rows(RouterLogitsCall {
            shape: RouterShape {
                m: n,
                hidden: s.dim,
                n_expert: s.experts,
                top_k: s.top_k,
            },
            x: sc_all,
            w: self.weights.raw(family, &names.gate)?,
            logits: raw_range(&self.sc.router_logits, n * s.experts * F32)?,
        })?;
        frame.sigmoid_bias_route_rows(SigmoidBiasRouteCall {
            rows: n,
            experts: s.experts,
            top_k: s.top_k,
            bias_on_logits: s.router_bias_on_logits,
            routed_scale: s.routed_scale,
            logits: raw_range(&self.sc.router_logits, n * s.experts * F32)?,
            bias: self.weights.raw(family, &names.exp_bias)?,
            out_ids: raw_range(&self.sc.router_ids, n * s.top_k * I32)?,
            out_weights: raw_range(&self.sc.router_weights, n * s.top_k * F32)?,
        })?;
        if let Some(heat) = &self.moe_heat {
            heat.record_visit(
                frame,
                block_idx,
                n,
                self.sc.router_ids.range(0, n * s.top_k * I32)?,
            )?;
        }
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.latent_down,
            n,
            sc_all,
            raw_range(&self.sc.latent, n * s.latent * F32)?,
        )?;
        let exp_up_w = self.weights.native(family, &names.exp_up)?;
        let exp_down_w = self.weights.native(family, &names.exp_down)?;
        for r in 0..n {
            let ids_r = self.sc.router_ids.range(r * s.top_k * I32, s.top_k * I32)?;
            let w_r = self
                .sc
                .router_weights
                .range(r * s.top_k * F32, s.top_k * F32)?;
            let lat_r = self.sc.latent.range(r * s.latent * F32, s.latent * F32)?;
            let up_r = raw_range(&self.sc.exp_up_out, s.top_k * s.expert_ff * F32)?;
            let act_r = raw_range(&self.sc.exp_act, s.top_k * s.expert_ff * F32)?;
            let slot_r = raw_range(&self.sc.exp_slot_out, s.top_k * s.latent * F32)?;
            expert_matvec(
                frame,
                &self.weights,
                exp_up_w,
                ids_r,
                lat_r,
                false,
                up_r,
                s.expert_ff,
                s.latent,
                s.experts,
                s.top_k,
            )?;
            frame.clamped_relu2(ClampedRelu2Call {
                count: s.top_k * s.expert_ff,
                clamp: s.activation_clamp,
                x: up_r,
                out: act_r,
            })?;
            expert_matvec(
                frame,
                &self.weights,
                exp_down_w,
                ids_r,
                act_r,
                true,
                slot_r,
                s.latent,
                s.expert_ff,
                s.experts,
                s.top_k,
            )?;
            frame.weighted_sum_rows(WeightedSumRowsCall {
                count: s.top_k,
                dim: s.latent,
                rows: slot_r,
                weights: w_r,
                out: self
                    .sc
                    .routed_out
                    .range(r * s.latent * F32, s.latent * F32)?,
            })?;
        }
        frame.rms_plain_rows(RmsPlainCall {
            rows: n,
            dim: s.latent,
            eps: s.eps,
            x: raw_range(&self.sc.routed_out, n * s.latent * F32)?,
            w: self.weights.raw(family, &names.routed_norm)?,
            out: raw_range(&self.sc.routed_normed, n * s.latent * F32)?,
        })?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.latent_up,
            n,
            raw_range(&self.sc.routed_normed, n * s.latent * F32)?,
            raw_range(&self.sc.routed_up, n * s.dim * F32)?,
        )?;
        let sh_up_bytes = n * s.expert_ff * F32;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.shared_up,
            n,
            x_all,
            raw_range(&self.sc.shared_up, sh_up_bytes)?,
        )?;
        frame.clamped_relu2(ClampedRelu2Call {
            count: n * s.expert_ff,
            clamp: s.activation_clamp,
            x: raw_range(&self.sc.shared_up, sh_up_bytes)?,
            out: raw_range(&self.sc.shared_act, sh_up_bytes)?,
        })?;
        project_matrix(
            frame,
            &self.weights,
            family,
            &names.shared_down,
            n,
            raw_range(&self.sc.shared_act, sh_up_bytes)?,
            raw_range(&self.sc.shared_out, n * s.dim * F32)?,
        )?;
        frame.vec_add(VecAddCall {
            count: n * s.dim,
            a: raw_range(&self.sc.shared_out, n * s.dim * F32)?,
            b: raw_range(&self.sc.routed_up, n * s.dim * F32)?,
            out: raw_range(&self.sc.branch, n * s.dim * F32)?,
        })?;
        self.apply_hyper(
            frame,
            derived.ffn_mix_t.as_deref(),
            derived.ffn_write.as_deref(),
            cur,
            n,
        )
    }

    fn apply_hyper(
        &self,
        frame: &mut Frame,
        mix_key: Option<&str>,
        write_key: Option<&str>,
        cur: usize,
        n: usize,
    ) -> Result<usize, EngError> {
        let s = &self.spec;
        let mix_name = mix_key.ok_or_else(|| EngError::Checkpoint("missing hyper mix_t".into()))?;
        let write_name =
            write_key.ok_or_else(|| EngError::Checkpoint("missing hyper write".into()))?;
        let mix = self
            .derived
            .get(mix_name)
            .ok_or_else(|| EngError::Checkpoint("missing hyper mix buffer".into()))?;
        let write = self
            .derived
            .get(write_name)
            .ok_or_else(|| EngError::Checkpoint("missing hyper write buffer".into()))?;
        let next = cur ^ 1;
        let width = s.hyper * s.dim;
        frame.hyper_mix_apply(HyperMixApplyCall {
            shape: HyperShape {
                m: n,
                branches: s.hyper,
                hidden: s.dim,
                rank: 1,
            },
            x: raw_range(&self.sc.resid[cur], n * width * F32)?,
            out: raw_range(&self.sc.resid[next], n * width * F32)?,
            mix: raw_range(mix, n * s.hyper * s.hyper * F32)?,
            gate: raw_range(write, n * s.hyper * F32)?,
            block: raw_range(&self.sc.branch, n * s.dim * F32)?,
        })?;
        Ok(next)
    }

    fn run_piece_to_logits(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), EngError> {
        let n = tokens.len();
        if n == 0 || n > self.max_piece {
            return Err(EngError::BadRequest(format!(
                "{}: piece size {n} outside 1..={}",
                self.spec.family, self.max_piece
            )));
        }
        let end_pos = self.pos.checked_add(n).ok_or_else(|| {
            EngError::BadRequest(format!("{}: position overflow", self.spec.family))
        })?;
        if end_pos > self.limit {
            return Err(EngError::BadRequest(format!(
                "{}: position {} exceeds limit {}",
                self.spec.family,
                end_pos - 1,
                self.limit
            )));
        }
        for &tok in tokens {
            if tok as usize >= self.spec.vocab {
                return Err(EngError::BadRequest(format!(
                    "{}: token {tok} outside vocab {}",
                    self.spec.family, self.spec.vocab
                )));
            }
        }
        let p0 = self.pos;
        let mut frame = self.ctx.frame();
        let mut cur = 0usize;
        self.embed_tokens(&mut frame, tokens, cur)?;
        if let Some(heat) = &self.moe_heat {
            heat.begin_step();
        }
        let s = &self.spec;
        for (block_idx, block) in self.blocks.iter().enumerate() {
            frame.hc_static_read_rows(HcStaticReadCall {
                rows: n,
                hyper: s.hyper,
                dim: s.dim,
                eps: s.eps,
                streams: raw_range(&self.sc.resid[cur], n * s.hyper * s.dim * F32)?,
                read_w: self.weights.raw(s.family, &block.spec.attn_read)?,
                norm_w: Some(self.weights.raw(s.family, &block.spec.attn_norm)?),
                out: raw_range(&self.sc.normed, n * s.dim * F32)?,
            })?;
            if let HybridFfnSpec::LatentMoe(m) = &block.spec.ffn {
                frame.hc_static_read_rows(HcStaticReadCall {
                    rows: n,
                    hyper: s.hyper,
                    dim: s.dim,
                    eps: s.eps,
                    streams: raw_range(&self.sc.resid[cur], n * s.hyper * s.dim * F32)?,
                    read_w: self.weights.raw(s.family, &m.shortcut_read)?,
                    norm_w: Some(self.weights.raw(s.family, &m.shortcut_norm)?),
                    out: raw_range(&self.sc.shortcut, n * s.dim * F32)?,
                })?;
            }
            match &block.spec.mixer {
                HybridMixerSpec::Gdp(g) => {
                    self.run_gdp_block(&mut frame, g, block.mixer_slot, n)?
                }
                HybridMixerSpec::Dsa(d) => {
                    self.run_dsa_block(&mut frame, d, block.mixer_slot, n, p0)?
                }
            }
            cur = self.apply_hyper(
                &mut frame,
                Some(&block.derived.attn_mix_t),
                Some(&block.derived.attn_write),
                cur,
                n,
            )?;
            cur = match &block.spec.ffn {
                HybridFfnSpec::None => cur,
                HybridFfnSpec::Dense(d) => {
                    self.run_dense_ffn(&mut frame, d, &block.derived, cur, n)?
                }
                HybridFfnSpec::LatentMoe(m) => {
                    self.run_moe_ffn(&mut frame, block_idx, m, &block.derived, cur, n)?
                }
            };
        }
        if want_logits {
            let row_width_bytes = s.hyper * s.dim * F32;
            let last_off = (n - 1) * row_width_bytes;
            frame.hc_static_read_rows(HcStaticReadCall {
                rows: 1,
                hyper: s.hyper,
                dim: s.dim,
                eps: s.eps,
                streams: self.sc.resid[cur].range(last_off, row_width_bytes)?,
                read_w: self.weights.raw(s.family, &s.head_read)?,
                norm_w: Some(self.weights.raw(s.family, &s.output_norm)?),
                out: raw_range(&self.sc.normed, s.dim * F32)?,
            })?;
            project_matrix(
                &mut frame,
                &self.weights,
                s.family,
                &s.output,
                1,
                raw_range(&self.sc.normed, s.dim * F32)?,
                raw_range(&self.sc.logits, s.vocab * F32)?,
            )?;
        }
        frame.drain()?;
        if let Some(heat) = &self.moe_heat {
            heat.harvest_step(!want_logits || n > 1)?;
        }
        self.pos = end_pos;
        Ok(())
    }

    fn read_logits_checked(&self) -> Result<Vec<f32>, EngError> {
        let raw = self.sc.logits.read(0, self.spec.vocab * F32)?;
        let logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(EngError::Checkpoint(format!(
                "{}: Metal hybrid forward produced non-finite logits",
                self.spec.family
            )));
        }
        Ok(logits)
    }
}

fn allocate_scratch(
    ctx: &MetalContext,
    spec: &HybridMetalStepSpec,
    limit: usize,
    max_piece: usize,
) -> Result<Scratch, EngError> {
    let q_w = spec.heads * spec.head_dim;
    let kv_w = spec.kv_heads * spec.head_dim;
    let idx_q_w = spec.dsa_heads * spec.dsa_head_dim;
    let inner = spec.inner();
    let conv_dim = spec.conv_dim();
    Ok(Scratch {
        emb_out: alloc_f32(ctx, "emb_out", max_piece, spec.dim)?,
        resid: [
            alloc_f32(ctx, "resid0", max_piece, spec.hyper * spec.dim)?,
            alloc_f32(ctx, "resid1", max_piece, spec.hyper * spec.dim)?,
        ],
        normed: alloc_f32(ctx, "normed", max_piece, spec.dim)?,
        shortcut: alloc_f32(ctx, "shortcut", max_piece, spec.dim)?,
        branch: alloc_f32(ctx, "branch", max_piece, spec.dim)?,
        delta_q: alloc_f32(ctx, "delta_q", max_piece, spec.q_dim())?,
        delta_k: alloc_f32(ctx, "delta_k", max_piece, spec.k_dim())?,
        delta_v: alloc_f32(ctx, "delta_v", max_piece, spec.v_dim())?,
        delta_raw: alloc_f32(ctx, "delta_raw", max_piece, conv_dim)?,
        delta_mixed: alloc_f32(ctx, "delta_mixed", max_piece, conv_dim)?,
        delta_alpha: alloc_f32(ctx, "delta_alpha", max_piece, spec.qk_heads)?,
        delta_beta: alloc_f32(
            ctx,
            "delta_beta",
            max_piece,
            spec.qk_heads * spec.householders,
        )?,
        delta_gate: alloc_f32(ctx, "delta_gate", max_piece, inner)?,
        delta_read: alloc_f32(ctx, "delta_read", max_piece, inner)?,
        dsa_q: alloc_f32(ctx, "dsa_q", max_piece, q_w)?,
        dsa_k: alloc_f32(ctx, "dsa_k", max_piece, kv_w)?,
        dsa_v: alloc_f32(ctx, "dsa_v", max_piece, kv_w)?,
        dsa_q_in: alloc_f32(ctx, "dsa_q_in", max_piece, spec.dim)?,
        dsa_q_idx: alloc_f32(ctx, "dsa_q_idx", max_piece, idx_q_w)?,
        dsa_w_idx: alloc_f32(ctx, "dsa_w_idx", max_piece, spec.dsa_heads)?,
        dsa_k_raw: alloc_f32(ctx, "dsa_k_raw", max_piece, spec.dsa_head_dim)?,
        dsa_k_idx: alloc_f32(ctx, "dsa_k_idx", max_piece, spec.dsa_head_dim)?,
        dsa_att: alloc_f32(ctx, "dsa_att", max_piece, q_w)?,
        dsa_scores: alloc_f32(ctx, "dsa_scores", 1, limit)?,
        dsa_selected: alloc_i32(ctx, "dsa_selected", 1, spec.dsa_topk)?,
        dense_up: alloc_f32(ctx, "dense_up", max_piece, spec.dense_ff)?,
        dense_act: alloc_f32(ctx, "dense_act", max_piece, spec.dense_ff)?,
        router_logits: alloc_f32(ctx, "router_logits", max_piece, spec.experts)?,
        router_ids: alloc_i32(ctx, "router_ids", max_piece, spec.top_k)?,
        router_weights: alloc_f32(ctx, "router_weights", max_piece, spec.top_k)?,
        latent: alloc_f32(ctx, "latent", max_piece, spec.latent)?,
        routed_out: alloc_f32(ctx, "routed_out", max_piece, spec.latent)?,
        routed_normed: alloc_f32(ctx, "routed_normed", max_piece, spec.latent)?,
        routed_up: alloc_f32(ctx, "routed_up", max_piece, spec.dim)?,
        shared_up: alloc_f32(ctx, "shared_up", max_piece, spec.expert_ff)?,
        shared_act: alloc_f32(ctx, "shared_act", max_piece, spec.expert_ff)?,
        shared_out: alloc_f32(ctx, "shared_out", max_piece, spec.dim)?,
        exp_up_out: alloc_f32(ctx, "exp_up_out", spec.top_k, spec.expert_ff)?,
        exp_act: alloc_f32(ctx, "exp_act", spec.top_k, spec.expert_ff)?,
        exp_slot_out: alloc_f32(ctx, "exp_slot_out", spec.top_k, spec.latent)?,
        logits: alloc_f32(ctx, "logits", 1, spec.vocab)?,
    })
}

fn hybrid_moe_block_map(blocks: &[HybridBlockSpec]) -> (Vec<Option<usize>>, Vec<usize>) {
    let mut block_to_routed = Vec::with_capacity(blocks.len());
    let mut layer_map = Vec::new();
    for (idx, block) in blocks.iter().enumerate() {
        if matches!(block.ffn, HybridFfnSpec::LatentMoe(_)) {
            block_to_routed.push(Some(layer_map.len()));
            layer_map.push(idx);
        } else {
            block_to_routed.push(None);
        }
    }
    (block_to_routed, layer_map)
}

impl TokenStepper for MetalHybridStep {
    const OPERATION: &'static str = "metal_hybrid_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.run_piece_to_logits(&[token], false)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        for chunk in tokens.chunks(self.max_piece) {
            self.run_piece_to_logits(chunk, false)?;
        }
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.run_piece_to_logits(&[token], true)?;
        self.read_logits_checked()
    }

    fn supports_compact_scoring(&self) -> bool {
        true
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        check_compact_row_token(self.spec.vocab, sampler_vocab, selected)?;
        self.run_piece_to_logits(&[token], true)?;
        let mut frame = self.ctx.frame();
        self.tail.encode_row_score(
            &mut frame,
            raw_range(&self.sc.logits, sampler_vocab * F32)?,
            selected,
            sampler_vocab,
        )?;
        frame.drain()?;
        self.tail.read_row_score(sampler_vocab).map(Some)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let vocab = self.spec.vocab;
        self.run_piece_to_logits(&[token], true)?;
        if (1..=vocab).contains(&sampler_vocab)
            && sampler.can_take_device_greedy_vocab(sampler_vocab, vocab)
        {
            let mut frame = self.ctx.frame();
            self.tail.encode_argmax(
                &mut frame,
                raw_range(&self.sc.logits, sampler_vocab * F32)?,
                sampler_vocab,
            )?;
            frame.drain()?;
            let id = self.tail.read_argmax(sampler_vocab)?;
            sampler.accept_device_greedy(id)?;
            return Ok(id);
        }
        let logits = self.read_logits_checked()?;
        sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) -> Result<(), EngError> {
        if !self.gdp_rings.is_empty() || !self.gdp_records.is_empty() {
            let mut frame = self.ctx.frame();
            for ring in &self.gdp_rings {
                ring.zero_at(&mut frame, 0, ring.bytes())?;
            }
            for rec in &self.gdp_records {
                rec.zero_at(&mut frame, 0, rec.bytes())?;
            }
            frame.drain()?;
        }
        self.pos = 0;
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(state_bytes_for(&self.spec, self.pos))
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        true
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let total = usize::try_from(state_bytes_for(&self.spec, self.pos))
            .map_err(|_| EngError::MemoryPlan("metal hybrid: kept state size overflow".into()))?;
        let mut part = crate::alloc_zeroed_bytes("metal hybrid kept state", total)?;
        let mut cursor = 0usize;
        let mut read_buf = |buf: &DeviceBuffer, bytes: usize| -> Result<(), EngError> {
            if bytes == 0 {
                return Ok(());
            }
            let end = cursor
                .checked_add(bytes)
                .filter(|&e| e <= part.len())
                .ok_or_else(|| {
                    EngError::MemoryPlan("metal hybrid: kept state plane exceeds total".into())
                })?;
            let chunk = buf.read(0, bytes)?;
            part[cursor..end].copy_from_slice(&chunk);
            cursor = end;
            Ok(())
        };
        for ring in &self.gdp_rings {
            read_buf(ring, ring.bytes())?;
        }
        for rec in &self.gdp_records {
            read_buf(rec, rec.bytes())?;
        }
        let kv_row = self.spec.kv_heads * self.spec.head_dim * F32;
        let idx_row = self.spec.dsa_head_dim * F32;
        for c in &self.sparse_caches {
            read_buf(&c.keys, self.pos * kv_row)?;
            read_buf(&c.values, self.pos * kv_row)?;
            read_buf(&c.idx_keys, self.pos * idx_row)?;
        }
        if cursor != total {
            return Err(EngError::Checkpoint(format!(
                "{}: kept state wrote {cursor} bytes, expected {total}",
                self.spec.family
            )));
        }
        Ok(Kept {
            rows: self.pos,
            parts: vec![part],
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        if kept.rows > self.limit {
            return Err(EngError::Checkpoint(format!(
                "{}: kept position {} exceeds limit {}",
                self.spec.family, kept.rows, self.limit
            )));
        }
        let want = usize::try_from(state_bytes_for(&self.spec, kept.rows))
            .map_err(|_| EngError::Checkpoint("metal hybrid: kept state size overflow".into()))?;
        let flat = kept.contiguous_bytes(self.spec.family, want)?;
        let mut off = 0usize;
        let mut write_buf = |buf: &DeviceBuffer, bytes: usize| -> Result<(), EngError> {
            if bytes == 0 {
                return Ok(());
            }
            buf.write(0, &flat[off..off + bytes])?;
            off += bytes;
            Ok(())
        };
        for ring in &self.gdp_rings {
            write_buf(ring, ring.bytes())?;
        }
        for rec in &self.gdp_records {
            write_buf(rec, rec.bytes())?;
        }
        let kv_row = self.spec.kv_heads * self.spec.head_dim * F32;
        let idx_row = self.spec.dsa_head_dim * F32;
        for c in &self.sparse_caches {
            write_buf(&c.keys, kept.rows * kv_row)?;
            write_buf(&c.values, kept.rows * kv_row)?;
            write_buf(&c.idx_keys, kept.rows * idx_row)?;
        }
        self.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.moe_heat
            .as_ref()
            .and_then(super::metal_moe_heat::MetalMoeHeat::counts_snapshot)
    }

    fn apply_cassette_op(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        let has_moe = self
            .blocks
            .iter()
            .any(|b| matches!(b.spec.ffn, HybridFfnSpec::LatentMoe(_)));
        if !has_moe {
            return super::cassette::unsupported_outcome();
        }
        let outcome = super::metal_moe_heat::apply_metal_weights_cassette(
            &self.ctx,
            &mut self.weights,
            self.spec.experts,
            op,
        );
        if outcome.invalidated {
            self.generation = self.generation.saturating_add(1);
        }
        outcome
    }
}
