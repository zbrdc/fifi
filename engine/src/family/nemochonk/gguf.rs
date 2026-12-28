//! Header-only validation for the separate AtomicChat NemoChonk GGUF conversion.
//!
//! This is deliberately not the consolidated-checkpoint loader and not an execution path. The
//! shared GGUF reader checks file structure and split ownership. This module checks the converted
//! model's exact geometry and inventory. Family checks read small metadata arrays on demand. The
//! shared header parser streams larger arrays without retaining them. No tensor payload is read.
//! The pinned header capture measured U32 architecture scalars, F32 floats, I32 geometry/tokenizer
//! arrays, and U16/U16/I32 shard-1 split fields. The checks below reject substitutions of those
//! representations, while the shared reader checks split values across shards.

use std::collections::BTreeMap;
use std::path::Path;

use crate::EngError;
use crate::family::nemochonk::{
    ARCHITECTURE, BlockSpec, DsaSharing, FfnKind, MixerKind, preview_blocks,
};
use crate::weights::{GgufHeader, GgufLimits, GgufType, GgufWeights, MetaValue, SplitInfo};

/// The conversion README's text-only per-sequence documentation value.
/// This is not a Fifi qualification and does not limit conversation history.
pub const DOCUMENTED_GGUF_SEQUENCE_TOKENS: u64 = 2_048;
const DECLARED_PREVIEW_CONTEXT_TOKENS: u64 = 1_048_576;
const LIMITS: GgufLimits = GgufLimits {
    // The captured first-shard header is about 19 MB; leave room for metadata
    // without permitting an unbounded allocation.
    max_header_bytes: 64 << 20,
    // No tensor is allocated by this validator. The shared parser still checks
    // every encoded range and size with checked arithmetic.
    max_tensor_bytes: u64::MAX,
};

/// One checked stored tensor. Offsets are relative to its own shard's data section.
/// `shard` is zero-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorFact {
    pub shard: usize,
    pub dims: Vec<u64>,
    pub storage: GgufType,
    pub byte_len: u64,
    pub data_offset: u64,
}

trait HeaderRangeReader {
    fn read_header_range(&self, offset: u64, buf: &mut [u8]) -> Result<(), EngError>;
}

impl HeaderRangeReader for GgufWeights {
    fn read_header_range(&self, offset: u64, buf: &mut [u8]) -> Result<(), EngError> {
        GgufWeights::read_header_range(self, offset, buf)
    }
}

/// A checked GGUF header and tensor inventory. The open file handles are intentionally dropped
/// before this value is returned.
#[derive(Debug)]
pub struct GgufManifest {
    pub tensors: BTreeMap<String, GgufTensorFact>,
    pub payload_bytes: u64,
    pub declared_context_tokens: u64,
    pub documented_sequence_tokens: u64,
    shard_count: usize,
    split: Option<SplitInfo>,
    header_sha256: [u8; 32],
}

impl GgufManifest {
    /// Opens the pinned two-shard MXFP4_MOE conversion through Fifi's shared
    /// local-storage, split, header-hash, and bounds checks.
    pub fn open(path: &Path, header_sha256: Option<&str>) -> Result<Self, EngError> {
        let geometry = preview_geometry()?;
        Self::open_split_with_geometry(path, &geometry, header_sha256, 2)
    }

    /// Opens a single-shard or split NemoChonk GGUF conversion and derives geometry from header metadata.
    pub fn open_any(path: &Path, header_sha256: Option<&str>) -> Result<Self, EngError> {
        let weights = GgufWeights::open_any_type(path, LIMITS, header_sha256)?;
        let geometry = general_geometry_from_weights(&weights)?;
        let manifest = Self::build_manifest(&weights, &geometry, ValidationMode::General)?;
        check_general_split(&manifest)?;
        Ok(manifest)
    }

    fn open_split_with_geometry(
        path: &Path,
        geometry: &GgufGeometry,
        header_sha256: Option<&str>,
        expected_shards: usize,
    ) -> Result<Self, EngError> {
        let manifest = Self::open_with_geometry(path, geometry, header_sha256)?;
        let split = manifest
            .split
            .ok_or_else(|| reject("the preview conversion must be a split GGUF set"))?;
        if manifest.shard_count != expected_shards
            || split.count != expected_shards as u64
            || split.no != 0
            || split.tensors_count != Some(manifest.tensors.len() as u64)
        {
            return Err(reject(
                "the preview conversion has the wrong shard count or does not declare their total tensor count",
            ));
        }
        Ok(manifest)
    }

    fn open_with_geometry(
        path: &Path,
        geometry: &GgufGeometry,
        header_sha256: Option<&str>,
    ) -> Result<Self, EngError> {
        Self::open_with_limits(path, geometry, header_sha256, LIMITS)
    }

    fn open_with_limits(
        path: &Path,
        geometry: &GgufGeometry,
        header_sha256: Option<&str>,
        limits: GgufLimits,
    ) -> Result<Self, EngError> {
        let weights = GgufWeights::open_any_type(path, limits, header_sha256)?;
        Self::build_manifest(&weights, geometry, ValidationMode::StrictPreview)
    }

    fn build_manifest(
        weights: &GgufWeights,
        geometry: &GgufGeometry,
        mode: ValidationMode,
    ) -> Result<Self, EngError> {
        let header = weights.header();
        check_metadata_mode(weights, header, geometry, mode)?;
        let tensors = check_inventory_mode(header, geometry, mode)?;
        let payload_bytes = tensors.values().try_fold(0u64, |total, tensor| {
            total
                .checked_add(tensor.byte_len)
                .ok_or_else(|| reject("tensor payload byte count overflows u64"))
        })?;
        Ok(Self {
            tensors,
            payload_bytes,
            declared_context_tokens: geometry.context,
            documented_sequence_tokens: geometry.documented_sequence_tokens,
            shard_count: weights.paths().len(),
            split: header.split(),
            header_sha256: header.header_sha256(),
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorFact> {
        self.tensors.get(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn shard_count(&self) -> usize {
        self.shard_count
    }

    pub fn header_sha256(&self) -> [u8; 32] {
        self.header_sha256
    }
}

#[derive(Debug, Clone)]
struct GgufGeometry {
    name: &'static str,
    blocks: Vec<BlockSpec>,
    dim: u64,
    dense_ff: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    vocab: u64,
    context: u64,
    documented_sequence_tokens: u64,
    experts: u64,
    top_k: u64,
    expert_ff: u64,
    latent: u64,
    shared_experts: u64,
    routed_scale: f64,
    norm_eps: f64,
    rope_theta: f64,
    dsa_heads: u64,
    dsa_head_dim: u64,
    dsa_topk: u64,
    dsa_norm_eps: f64,
    qk_heads: u64,
    v_heads: u64,
    qk_head_dim: u64,
    v_head_dim: u64,
    dt_rank: u64,
    conv_kernel: u64,
    householders: u64,
    hyper: u64,
    tokenizer_merges: u64,
}

fn preview_geometry() -> Result<GgufGeometry, EngError> {
    Ok(GgufGeometry {
        name: "NemoChonk Nano 95B A7B Preview",
        blocks: preview_blocks()?,
        dim: 3_072,
        dense_ff: 12_288,
        heads: 16,
        kv_heads: 1,
        head_dim: 256,
        vocab: 262_144,
        context: DECLARED_PREVIEW_CONTEXT_TOKENS,
        documented_sequence_tokens: DOCUMENTED_GGUF_SEQUENCE_TOKENS,
        experts: 512,
        top_k: 10,
        expert_ff: 4_096,
        latent: 768,
        shared_experts: 1,
        routed_scale: 3.16,
        norm_eps: 1.0e-5,
        rope_theta: 10_000.0,
        dsa_heads: 4,
        dsa_head_dim: 128,
        dsa_topk: 2_048,
        dsa_norm_eps: 1.0e-6,
        qk_heads: 24,
        v_heads: 24,
        qk_head_dim: 128,
        v_head_dim: 64,
        dt_rank: 24,
        conv_kernel: 4,
        householders: 3,
        hyper: 3,
        tokenizer_merges: 532_391,
    })
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    dims: Vec<u64>,
    ty: GgufType,
}

fn stored_byte_len(dims: &[u64], ty: GgufType) -> Result<u64, EngError> {
    if dims.len() != 4 || dims.contains(&0) || !dims[0].is_multiple_of(ty.block_elems()) {
        return Err(reject(format!(
            "invalid stored tensor geometry {dims:?} for {}",
            ty.name()
        )));
    }
    let rows = dims[1..].iter().try_fold(1u64, |total, &dim| {
        total
            .checked_mul(dim)
            .ok_or_else(|| reject("tensor row count overflows u64"))
    })?;
    (dims[0] / ty.block_elems())
        .checked_mul(rows)
        .and_then(|blocks| blocks.checked_mul(ty.block_bytes()))
        .ok_or_else(|| reject("tensor byte length overflows u64"))
}

fn add(
    map: &mut BTreeMap<String, ExpectedTensor>,
    name: String,
    dims: &[u64],
    ty: GgufType,
) -> Result<(), EngError> {
    stored_byte_len(dims, ty)?;
    if map
        .insert(
            name.clone(),
            ExpectedTensor {
                dims: dims.to_vec(),
                ty,
            },
        )
        .is_some()
    {
        return Err(reject(format!("duplicate expected tensor {name}")));
    }
    Ok(())
}

fn add_specs(
    map: &mut BTreeMap<String, ExpectedTensor>,
    prefix: &str,
    specs: &[(&str, [u64; 4], GgufType)],
) -> Result<(), EngError> {
    for &(name, dims, ty) in specs {
        let full = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}.{name}")
        };
        add(map, full, &dims, ty)?;
    }
    Ok(())
}

/// Builds the converted inventory in GGUF dimension order (the contiguous row length is first). The
/// block sequence comes from the same hybrid descriptor as the consolidated loader. No
/// dense-attention substitution is permitted for a GDP or sparse-attention block.
fn expected_inventory(g: &GgufGeometry) -> Result<BTreeMap<String, ExpectedTensor>, EngError> {
    use GgufType::{F16, F32, Mxfp4, Q80};
    let mut map = BTreeMap::new();
    let (d, h, v, d_ff, e_ff, l, e) = (
        g.dim,
        g.hyper,
        g.vocab,
        g.dense_ff,
        g.expert_ff,
        g.latent,
        g.experts,
    );
    add_specs(
        &mut map,
        "",
        &[
            ("token_embd.weight", [d, v, 1, 1], Q80),
            ("output.weight", [d, v, 1, 1], Q80),
            ("output_norm.weight", [d, 1, 1, 1], F32),
            ("hc_head_read.weight", [h, 1, 1, 1], F32),
        ],
    )?;
    for (index, block) in g.blocks.iter().enumerate() {
        let p = format!("blk.{index}");
        add_specs(
            &mut map,
            &p,
            &[
                ("attn_norm.weight", [d, 1, 1, 1], F32),
                ("hc_attn_mix.weight", [h, h, 1, 1], F16),
                ("hc_attn_read.weight", [h, 1, 1, 1], F32),
                ("hc_attn_write.weight", [h, 1, 1, 1], F32),
            ],
        )?;
        match block.mixer {
            MixerKind::Gdp => {
                let (k, vh) = (g.qk_heads * g.qk_head_dim * 3, g.v_heads * g.v_head_dim * 3);
                let inner = g.v_heads * g.v_head_dim;
                let (qkh, sb, dt, ck) = (
                    g.qk_heads,
                    g.qk_heads * g.householders,
                    g.dt_rank,
                    g.conv_kernel,
                );
                add_specs(
                    &mut map,
                    &p,
                    &[
                        ("attn_q.weight", [d, d, 1, 1], Q80),
                        ("attn_k.weight", [d, k, 1, 1], Q80),
                        ("attn_v.weight", [d, vh, 1, 1], Q80),
                        ("attn_output.weight", [inner, d, 1, 1], Q80),
                        ("attn_gate.weight", [d, inner, 1, 1], Q80),
                        ("ssm_alpha.weight", [d, qkh, 1, 1], Q80),
                        ("ssm_beta.weight", [d, sb, 1, 1], Q80),
                        ("ssm_a.weight", [qkh, 1, 1, 1], F32),
                        ("ssm_dt.bias", [dt, 1, 1, 1], F32),
                        ("ssm_norm.weight", [inner, 1, 1, 1], F32),
                        ("ssm_conv1d.weight", [ck, d + k + vh, 1, 1], F32),
                    ],
                )?;
            }
            MixerKind::SparseAttention => {
                let (q, kv, dh, dd) = (
                    g.heads * g.head_dim,
                    g.kv_heads * g.head_dim,
                    g.dsa_heads,
                    g.dsa_head_dim,
                );
                add_specs(
                    &mut map,
                    &p,
                    &[
                        ("attn_q.weight", [d, q, 1, 1], Q80),
                        ("attn_k.weight", [d, kv, 1, 1], Q80),
                        ("attn_v.weight", [d, kv, 1, 1], Q80),
                        ("attn_output.weight", [q, d, 1, 1], Q80),
                    ],
                )?;
                if block.has_own_indexer() {
                    add_specs(
                        &mut map,
                        &p,
                        &[
                            ("indexer.attn_k.weight", [d, dd, 1, 1], Q80),
                            ("indexer.attn_q_b.weight", [d, dh * dd, 1, 1], Q80),
                            ("indexer.proj.weight", [d, dh, 1, 1], Q80),
                            ("indexer.k_norm.weight", [dd, 1, 1, 1], F32),
                            ("indexer.k_norm.bias", [dd, 1, 1, 1], F32),
                            ("indexer.q_norm.weight", [d, 1, 1, 1], F32),
                            ("indexer.q_norm.bias", [d, 1, 1, 1], F32),
                        ],
                    )?;
                }
            }
        }
        match block.ffn {
            FfnKind::None => continue,
            FfnKind::Dense => add_specs(
                &mut map,
                &p,
                &[
                    ("ffn_norm.weight", [d, 1, 1, 1], F32),
                    ("ffn_down.weight", [d_ff, d, 1, 1], Q80),
                    ("ffn_up.weight", [d, d_ff, 1, 1], Q80),
                ],
            )?,
            FfnKind::Moe => add_specs(
                &mut map,
                &p,
                &[
                    ("ffn_norm.weight", [d, 1, 1, 1], F32),
                    ("exp_probs_b.bias", [e, 1, 1, 1], F32),
                    ("ffn_down_exps.weight", [e_ff, l, e, 1], Mxfp4),
                    ("ffn_up_exps.weight", [l, e_ff, e, 1], Mxfp4),
                    ("ffn_down_shexp.weight", [e_ff, d, 1, 1], Q80),
                    ("ffn_up_shexp.weight", [d, e_ff, 1, 1], Q80),
                    ("ffn_gate_inp.weight", [d, e, 1, 1], F32),
                    ("ffn_latent_down.weight", [d, l, 1, 1], Q80),
                    ("ffn_latent_up.weight", [l, d, 1, 1], Q80),
                    ("ffn_pre_exp_norm.weight", [d, 1, 1, 1], F32),
                    ("ffn_routed_norm.weight", [l, 1, 1, 1], F32),
                    ("hc_moe_read.weight", [h, 1, 1, 1], F32),
                ],
            )?,
        }
        add_specs(
            &mut map,
            &p,
            &[
                ("hc_ffn_mix.weight", [h, h, 1, 1], F16),
                ("hc_ffn_read.weight", [h, 1, 1, 1], F32),
                ("hc_ffn_write.weight", [h, 1, 1, 1], F32),
            ],
        )?;
    }
    Ok(map)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidationMode {
    StrictPreview,
    General,
}

fn general_dtype_ok(want: GgufType, found: GgufType) -> bool {
    match want {
        GgufType::F32 => found == GgufType::F32,
        GgufType::F16 => found.is_plain_float(),
        GgufType::Q80 | GgufType::Mxfp4 => found.is_plain_float() || found.has_native_kernel(),
        _ => found == want,
    }
}

fn check_general_split(m: &GgufManifest) -> Result<(), EngError> {
    let Some(s) = m.split else {
        return (m.shard_count == 1)
            .then_some(())
            .ok_or_else(|| reject("multi-shard GGUF requires split metadata"));
    };
    if s.count == 0 || m.shard_count as u64 != s.count || s.no != 0 {
        return Err(reject(
            "GGUF split shard count or index does not match opened shards",
        ));
    }
    if (s.count > 1 || s.tensors_count.is_some()) && s.tensors_count != Some(m.tensors.len() as u64)
    {
        return Err(reject(
            "GGUF split.tensors.count does not match total tensor count",
        ));
    }
    Ok(())
}

fn general_geometry_from_weights(weights: &GgufWeights) -> Result<GgufGeometry, EngError> {
    let header = weights.header();
    crate::family::gguf_model::expect_architecture(header, ARCHITECTURE, reject)?;
    for (k, want) in [
        ("general.type", Scalar::Text("model")),
        ("general.quantization_version", Scalar::UInt(2)),
    ] {
        check_scalar(header, k, want)?;
    }
    if !matches!(header.meta("general.name"), Some(MetaValue::String(s)) if !s.is_empty())
        || !matches!(header.meta("general.file_type"), Some(MetaValue::U32(_)))
    {
        return Err(reject("general.name or general.file_type is invalid"));
    }
    let merges = match header.meta("tokenizer.ggml.merges") {
        Some(MetaValue::Array(a)) if a.elem_type == 8 && a.len > 0 => a.len,
        _ => {
            return Err(reject(
                "tokenizer.ggml.merges must be a non-empty string array",
            ));
        }
    };
    let geo = super::weights::geometry_from_header(weights)?;
    if geo.top_k > geo.experts {
        return Err(reject("expert_used_count exceeds expert_count"));
    }
    let Some(MetaValue::F32(rope)) = header.meta("nemochonk.rope.freq_base") else {
        return Err(reject("nemochonk.rope.freq_base is missing"));
    };
    let rope_theta = f64::from(*rope);
    let mut latest_full = None;
    let blocks = geo
        .blocks
        .iter()
        .enumerate()
        .map(|(i, plan)| {
            let (dsa, dsa_source) = match plan.mixer {
                MixerKind::Gdp => (DsaSharing::Off, None),
                MixerKind::SparseAttention
                    if header
                        .tensor(&format!("blk.{i}.indexer.attn_k.weight"))
                        .is_some() =>
                {
                    latest_full = Some(i);
                    (DsaSharing::Full, None)
                }
                MixerKind::SparseAttention => {
                    let src = latest_full.ok_or_else(|| {
                        reject(format!("sparse block {i} lacks a preceding full indexer"))
                    })?;
                    (DsaSharing::Shared, Some(src))
                }
            };
            let has_ffn = plan.ffn != FfnKind::None;
            Ok(BlockSpec {
                block: i,
                mixer_sublayer: i * 2,
                ffn_sublayer: has_ffn.then_some(i * 2 + 1),
                mixer_tensor_layer: i * 2,
                ffn_tensor_layer: has_ffn.then_some(i * 2),
                mixer: plan.mixer,
                ffn: plan.ffn,
                dsa,
                dsa_source,
            })
        })
        .collect::<Result<Vec<_>, EngError>>()?;
    Ok(GgufGeometry {
        name: "",
        blocks,
        dim: geo.dim as u64,
        dense_ff: geo.dense_ff as u64,
        heads: geo.heads as u64,
        kv_heads: geo.kv_heads as u64,
        head_dim: geo.head_dim as u64,
        vocab: geo.vocab as u64,
        context: geo.context as u64,
        documented_sequence_tokens: DOCUMENTED_GGUF_SEQUENCE_TOKENS,
        experts: geo.experts as u64,
        top_k: geo.top_k as u64,
        expert_ff: geo.expert_ff as u64,
        latent: geo.latent as u64,
        shared_experts: 1,
        routed_scale: f64::from(geo.routed_scale),
        norm_eps: f64::from(geo.eps),
        rope_theta,
        dsa_heads: geo.dsa_heads as u64,
        dsa_head_dim: geo.dsa_head_dim as u64,
        dsa_topk: geo.dsa_topk as u64,
        dsa_norm_eps: f64::from(geo.dsa_eps),
        qk_heads: geo.qk_heads as u64,
        v_heads: geo.v_heads as u64,
        qk_head_dim: geo.qk_head_dim as u64,
        v_head_dim: geo.v_head_dim as u64,
        dt_rank: geo.v_heads as u64,
        conv_kernel: super::weights::CONV_KERNEL as u64,
        householders: super::weights::HOUSEHOLDERS as u64,
        hyper: geo.hyper as u64,
        tokenizer_merges: merges,
    })
}

fn check_inventory_mode(
    header: &GgufHeader,
    geometry: &GgufGeometry,
    mode: ValidationMode,
) -> Result<BTreeMap<String, GgufTensorFact>, EngError> {
    let expected = expected_inventory(geometry)?;
    let mut facts = BTreeMap::new();
    for tensor in header.tensors() {
        let name = tensor.name();
        let want = expected.get(name).ok_or_else(|| {
            reject(format!(
                "tensor {name} is not in the NemoChonk GGUF inventory"
            ))
        })?;
        if tensor.dims() != want.dims {
            return Err(reject(format!(
                "tensor {name} has dims {:?}, expected {:?}",
                tensor.dims(),
                want.dims
            )));
        }
        let ty_ok = match mode {
            ValidationMode::StrictPreview => tensor.ggml_type() == want.ty,
            ValidationMode::General => general_dtype_ok(want.ty, tensor.ggml_type()),
        };
        if !ty_ok {
            return Err(reject(format!(
                "tensor {name} has type {}, expected {}",
                tensor.ggml_type().name(),
                want.ty.name()
            )));
        }
        let byte_len = stored_byte_len(tensor.dims(), tensor.ggml_type())?;
        if tensor.byte_len() != byte_len {
            return Err(reject(format!(
                "tensor {name} has encoded length {}, expected {byte_len}",
                tensor.byte_len()
            )));
        }
        facts.insert(
            name.to_owned(),
            GgufTensorFact {
                shard: tensor.shard(),
                dims: tensor.dims().to_vec(),
                storage: tensor.ggml_type(),
                byte_len,
                data_offset: tensor.data_offset(),
            },
        );
    }
    for name in expected.keys() {
        if !facts.contains_key(name) {
            return Err(reject(format!("tensor {name} is missing")));
        }
    }
    Ok(facts)
}

#[derive(Debug, Clone, Copy)]
enum Scalar {
    UInt(u64),
    Float(f64),
    Bool(bool),
    Text(&'static str),
}

const TOKENIZER_SCALARS: &[(&str, Scalar)] = &[
    ("tokenizer.ggml.model", Scalar::Text("gpt2")),
    ("tokenizer.ggml.pre", Scalar::Text("tekken-num3")),
    ("tokenizer.ggml.bos_token_id", Scalar::UInt(1)),
    ("tokenizer.ggml.eos_token_id", Scalar::UInt(2)),
    ("tokenizer.ggml.unknown_token_id", Scalar::UInt(0)),
    ("tokenizer.ggml.padding_token_id", Scalar::UInt(11)),
    ("tokenizer.ggml.add_bos_token", Scalar::Bool(true)),
    ("tokenizer.ggml.add_eos_token", Scalar::Bool(false)),
];

fn expected_scalars(geometry: &GgufGeometry) -> Vec<(&'static str, Scalar)> {
    use Scalar::*;
    let mut out = vec![
        ("general.architecture", Text(ARCHITECTURE)),
        ("general.type", Text("model")),
        ("general.name", Text(geometry.name)),
        ("general.file_type", UInt(38)),
        ("general.quantization_version", UInt(2)),
        ("nemochonk.block_count", UInt(geometry.blocks.len() as u64)),
        ("nemochonk.context_length", UInt(geometry.context)),
        ("nemochonk.embedding_length", UInt(geometry.dim)),
        ("nemochonk.attention.head_count", UInt(geometry.heads)),
        ("nemochonk.rope.freq_base", Float(geometry.rope_theta)),
        (
            "nemochonk.attention.layer_norm_rms_epsilon",
            Float(geometry.norm_eps),
        ),
        ("nemochonk.attention.key_length", UInt(geometry.head_dim)),
        ("nemochonk.attention.value_length", UInt(geometry.head_dim)),
        ("nemochonk.expert_count", UInt(geometry.experts)),
        ("nemochonk.expert_used_count", UInt(geometry.top_k)),
        (
            "nemochonk.expert_shared_count",
            UInt(geometry.shared_experts),
        ),
        (
            "nemochonk.expert_weights_scale",
            Float(geometry.routed_scale),
        ),
        ("nemochonk.expert_weights_norm", Bool(true)),
        ("nemochonk.expert_gating_func", UInt(2)),
        ("nemochonk.moe_latent_size", UInt(geometry.latent)),
        (
            "nemochonk.attention.indexer.head_count",
            UInt(geometry.dsa_heads),
        ),
        (
            "nemochonk.attention.indexer.key_length",
            UInt(geometry.dsa_head_dim),
        ),
        ("nemochonk.attention.indexer.top_k", UInt(geometry.dsa_topk)),
        (
            "nemochonk.attention.layer_norm_epsilon",
            Float(geometry.dsa_norm_eps),
        ),
        ("nemochonk.ssm.conv_kernel", UInt(geometry.conv_kernel)),
        ("nemochonk.ssm.group_count", UInt(geometry.qk_heads)),
        ("nemochonk.ssm.state_size", UInt(geometry.qk_head_dim)),
        ("nemochonk.ssm.time_step_rank", UInt(geometry.dt_rank)),
        (
            "nemochonk.ssm.inner_size",
            UInt(geometry.v_heads * geometry.v_head_dim),
        ),
        ("nemochonk.router_bias_space", Text("score")),
        ("nemochonk.hyper_connection.count", UInt(geometry.hyper)),
        ("nemochonk.vocab_size", UInt(geometry.vocab)),
    ];
    out.extend_from_slice(TOKENIZER_SCALARS);
    out
}

fn expected_arrays(g: &GgufGeometry) -> [(&'static str, Vec<u64>); 3] {
    let col = |f: &dyn Fn(&BlockSpec) -> u64| g.blocks.iter().map(f).collect();
    [
        (
            "nemochonk.feed_forward_length",
            col(&|b| {
                if b.ffn == FfnKind::Dense {
                    g.dense_ff
                } else {
                    0
                }
            }),
        ),
        (
            "nemochonk.expert_feed_forward_length",
            col(&|b| {
                if b.ffn == FfnKind::Moe {
                    g.expert_ff
                } else {
                    0
                }
            }),
        ),
        (
            "nemochonk.attention.head_count_kv",
            col(&|b| {
                if b.mixer == MixerKind::SparseAttention {
                    g.kv_heads
                } else {
                    0
                }
            }),
        ),
    ]
}

fn check_metadata_mode<R: HeaderRangeReader + ?Sized>(
    reader: &R,
    header: &GgufHeader,
    geometry: &GgufGeometry,
    mode: ValidationMode,
) -> Result<(), EngError> {
    for (key, _) in header.metadata() {
        if !known_metadata(key) {
            return Err(reject(format!("unsupported metadata key {key}")));
        }
    }
    let strict = mode == ValidationMode::StrictPreview;
    if strict {
        for (key, want) in expected_scalars(geometry) {
            check_scalar(header, key, want)?;
        }
        for (key, want) in expected_arrays(geometry) {
            check_int_array(reader, header, key, &want)?;
        }
    } else {
        for &(key, want) in TOKENIZER_SCALARS {
            check_scalar(header, key, want)?;
        }
    }
    check_descriptive_metadata(header)?;
    if let Some(value) = header.meta("nemochonk.ssm.decay_min")
        && !matches!(value, MetaValue::F32(v) if v.is_finite())
    {
        return Err(reject("nemochonk.ssm.decay_min is not a finite f32"));
    }
    check_split_types_mode(header, mode)?;
    for (k, t, n) in [
        ("tokenizer.ggml.tokens", 8, geometry.vocab),
        ("tokenizer.ggml.token_type", 5, geometry.vocab),
        ("tokenizer.ggml.merges", 8, geometry.tokenizer_merges),
    ] {
        check_array_shape(header, k, t, n)?;
    }
    let scores = "tokenizer.ggml.scores";
    if strict {
        check_array_shape(header, scores, 5, geometry.vocab)?;
    } else if check_array_shape(header, scores, 5, geometry.vocab).is_err()
        && check_array_shape(header, scores, 6, geometry.vocab).is_err()
    {
        return Err(reject(
            "metadata key tokenizer.ggml.scores must be I32 or F32 of length vocab",
        ));
    }
    Ok(())
}

fn check_descriptive_metadata(header: &GgufHeader) -> Result<(), EngError> {
    for key in [
        "general.size_label",
        "general.license",
        "general.license.name",
        "general.license.link",
        "tokenizer.chat_template",
    ] {
        if !matches!(header.meta(key), None | Some(MetaValue::String(_))) {
            return Err(reject(format!("metadata key {key} is not a string")));
        }
    }
    for key in ["general.tags", "general.languages"] {
        if let Some(v) = header.meta(key)
            && !matches!(v, MetaValue::Array(a) if a.elem_type == 8)
        {
            return Err(reject(format!("metadata key {key} must be a string array")));
        }
    }
    Ok(())
}

fn check_split_types_mode(header: &GgufHeader, mode: ValidationMode) -> Result<(), EngError> {
    use MetaValue::*;
    let general = mode == ValidationMode::General;
    for (key, is_count) in [
        ("split.no", false),
        ("split.count", false),
        ("split.tensors.count", true),
    ] {
        let Some(value) = header.meta(key) else {
            continue;
        };
        let ok = matches!(
            (general, is_count, value),
            (false, false, U16(_))
                | (false, true, I32(_))
                | (true, false, U16(_) | U32(_))
                | (true, true, U16(_) | I32(_) | U32(_) | U64(_))
        );
        if !ok {
            return Err(reject(format!(
                "metadata key {key} has a substituted split integer representation"
            )));
        }
    }
    Ok(())
}

fn check_scalar(header: &GgufHeader, key: &str, want: Scalar) -> Result<(), EngError> {
    let value = header
        .meta(key)
        .ok_or_else(|| reject(format!("metadata key {key} is missing")))?;
    let ok = match (value, want) {
        (MetaValue::U32(f), Scalar::UInt(w)) => u64::from(*f) == w,
        (MetaValue::F32(f), Scalar::Float(w)) => {
            f.is_finite() && f64::from(*f) == f64::from(w as f32)
        }
        (MetaValue::Bool(f), Scalar::Bool(w)) => *f == w,
        (MetaValue::String(f), Scalar::Text(w)) => f == w,
        _ => false,
    };
    ok.then_some(()).ok_or_else(|| {
        reject(format!(
            "metadata key {key} has an unsupported value or type"
        ))
    })
}

fn check_array_shape(
    header: &GgufHeader,
    key: &str,
    elem_type: u32,
    len: u64,
) -> Result<(), EngError> {
    match header.meta(key) {
        Some(MetaValue::Array(a)) if a.elem_type == elem_type && a.len == len => Ok(()),
        Some(MetaValue::Array(a)) => Err(reject(format!(
            "metadata key {key} has type {} and len {}, expected {elem_type} and {len}",
            a.elem_type, a.len
        ))),
        Some(_) => Err(reject(format!("metadata key {key} is not an array"))),
        None => Err(reject(format!("metadata key {key} is missing"))),
    }
}

/// Reads a fixed-width I32 geometry array and verifies every element matches `want`.
fn check_int_array<R: HeaderRangeReader + ?Sized>(
    reader: &R,
    header: &GgufHeader,
    key: &str,
    want: &[u64],
) -> Result<(), EngError> {
    let Some(MetaValue::Array(array)) = header.meta(key) else {
        return Err(reject(format!(
            "metadata key {key} is missing or not an array"
        )));
    };
    if array.elem_type != 5 || array.len != want.len() as u64 {
        return Err(reject(format!(
            "metadata key {key} has type {} and {} elements, expected I32 (5) and {}",
            array.elem_type,
            array.len,
            want.len()
        )));
    }
    let expected = (want.len() as u64)
        .checked_mul(4)
        .ok_or_else(|| reject(format!("metadata key {key} byte length overflows")))?;
    let actual = array
        .byte_range
        .end
        .checked_sub(array.byte_range.start)
        .ok_or_else(|| reject(format!("metadata key {key} has an invalid byte range")))?;
    if actual != expected {
        return Err(reject(format!(
            "metadata key {key} has {actual} encoded bytes, expected {expected}"
        )));
    }
    let byte_len = usize::try_from(actual)
        .map_err(|_| reject(format!("metadata key {key} is too large for this host")))?;
    let mut bytes = crate::alloc_zeroed_bytes(key, byte_len)?;
    reader.read_header_range(array.byte_range.start, &mut bytes)?;
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let signed = u32::from_le_bytes(*chunk) as i32;
        if signed < 0 || signed as u64 != want[index] {
            return Err(reject(format!(
                "metadata key {key} is {signed} at index {index}, expected {}",
                want[index]
            )));
        }
    }
    Ok(())
}

/// Metadata accepted in the pinned conversion. Optional descriptive fields
/// are allowed, but unknown architecture/feature keys are not silently ignored.
fn known_metadata(key: &str) -> bool {
    matches!(
        key,
        "general.architecture"
            | "general.type"
            | "general.name"
            | "general.size_label"
            | "general.license"
            | "general.license.name"
            | "general.license.link"
            | "general.tags"
            | "general.languages"
            | "general.alignment"
            | "general.quantization_version"
            | "general.file_type"
            | "nemochonk.block_count"
            | "nemochonk.context_length"
            | "nemochonk.embedding_length"
            | "nemochonk.feed_forward_length"
            | "nemochonk.attention.head_count"
            | "nemochonk.attention.head_count_kv"
            | "nemochonk.rope.freq_base"
            | "nemochonk.attention.layer_norm_rms_epsilon"
            | "nemochonk.attention.key_length"
            | "nemochonk.attention.value_length"
            | "nemochonk.expert_count"
            | "nemochonk.expert_used_count"
            | "nemochonk.expert_shared_count"
            | "nemochonk.expert_feed_forward_length"
            | "nemochonk.expert_weights_scale"
            | "nemochonk.expert_weights_norm"
            | "nemochonk.expert_gating_func"
            | "nemochonk.moe_latent_size"
            | "nemochonk.attention.indexer.head_count"
            | "nemochonk.attention.indexer.key_length"
            | "nemochonk.attention.indexer.top_k"
            | "nemochonk.attention.layer_norm_epsilon"
            | "nemochonk.ssm.conv_kernel"
            | "nemochonk.ssm.group_count"
            | "nemochonk.ssm.state_size"
            | "nemochonk.ssm.time_step_rank"
            | "nemochonk.ssm.inner_size"
            | "nemochonk.ssm.decay_min"
            | "nemochonk.router_bias_space"
            | "nemochonk.hyper_connection.count"
            | "nemochonk.vocab_size"
            | "tokenizer.ggml.model"
            | "tokenizer.ggml.pre"
            | "tokenizer.ggml.merges"
            | "tokenizer.ggml.bos_token_id"
            | "tokenizer.ggml.eos_token_id"
            | "tokenizer.ggml.unknown_token_id"
            | "tokenizer.ggml.padding_token_id"
            | "tokenizer.ggml.tokens"
            | "tokenizer.ggml.scores"
            | "tokenizer.ggml.token_type"
            | "tokenizer.ggml.add_bos_token"
            | "tokenizer.ggml.add_eos_token"
            | "tokenizer.chat_template"
            | "split.no"
            | "split.tensors.count"
            | "split.count"
    )
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("nemochonk gguf: {}", message.into()))
}

#[cfg(test)]
fn check_inventory(
    header: &GgufHeader,
    geometry: &GgufGeometry,
) -> Result<BTreeMap<String, GgufTensorFact>, EngError> {
    check_inventory_mode(header, geometry, ValidationMode::StrictPreview)
}

#[cfg(test)]
fn check_metadata<R: HeaderRangeReader + ?Sized>(
    reader: &R,
    header: &GgufHeader,
    geometry: &GgufGeometry,
) -> Result<(), EngError> {
    check_metadata_mode(reader, header, geometry, ValidationMode::StrictPreview)
}

#[cfg(test)]
fn check_split_types(header: &GgufHeader) -> Result<(), EngError> {
    check_split_types_mode(header, ValidationMode::StrictPreview)
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod general_tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::fs;

    fn w_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[derive(Clone)]
    enum Val {
        U16(u16),
        U32(u32),
        U64(u64),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(&'static str),
        I32s(Vec<i32>),
        F32s(Vec<f32>),
        Strs(Vec<String>),
    }

    fn w_kv(out: &mut Vec<u8>, key: &str, val: &Val) {
        w_str(out, key);
        match val {
            Val::U16(v) => {
                out.extend_from_slice(&2u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Val::U32(v) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Val::U64(v) => {
                out.extend_from_slice(&10u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Val::I32(v) => {
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Val::F32(v) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Val::Bool(v) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            Val::Str(v) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                w_str(out, v);
            }
            Val::I32s(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Val::F32s(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Val::Strs(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    w_str(out, v);
                }
            }
        }
    }

    fn write_shard(
        path: &Path,
        kvs: &[(&str, Val)],
        tensors: &[(String, Vec<u64>, GgufType)],
    ) -> [u8; 32] {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            w_kv(&mut hdr, k, v);
        }
        let mut offset = 0u64;
        for (name, dims, ty) in tensors {
            w_str(&mut hdr, name);
            out_u32(&mut hdr, dims.len() as u32);
            for d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            out_u32(&mut hdr, ty.id());
            hdr.extend_from_slice(&offset.to_le_bytes());
            offset = offset
                .checked_add(stored_byte_len(dims, *ty).unwrap())
                .unwrap()
                .div_ceil(32)
                * 32;
        }
        let digest: [u8; 32] = Sha256::digest(&hdr).into();
        let pad = (hdr.len() as u64).div_ceil(32) * 32 - hdr.len() as u64;
        hdr.resize(hdr.len() + pad as usize, 0);
        hdr.resize(hdr.len() + offset as usize, 0);
        fs::write(path, hdr).unwrap();
        digest
    }

    fn out_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn non_preview_geometry(shared_block: bool) -> GgufGeometry {
        let mut blocks = vec![
            BlockSpec {
                block: 0,
                mixer_sublayer: 0,
                ffn_sublayer: Some(1),
                mixer_tensor_layer: 0,
                ffn_tensor_layer: Some(0),
                mixer: MixerKind::SparseAttention,
                ffn: FfnKind::Dense,
                dsa: DsaSharing::Full,
                dsa_source: None,
            },
            BlockSpec {
                block: 1,
                mixer_sublayer: 2,
                ffn_sublayer: Some(3),
                mixer_tensor_layer: 2,
                ffn_tensor_layer: Some(2),
                mixer: MixerKind::Gdp,
                ffn: FfnKind::Moe,
                dsa: DsaSharing::Off,
                dsa_source: None,
            },
        ];
        if shared_block {
            blocks.push(BlockSpec {
                block: 2,
                mixer_sublayer: 4,
                ffn_sublayer: Some(5),
                mixer_tensor_layer: 4,
                ffn_tensor_layer: Some(4),
                mixer: MixerKind::SparseAttention,
                ffn: FfnKind::Moe,
                dsa: DsaSharing::Shared,
                dsa_source: Some(0),
            });
        }
        GgufGeometry {
            name: "NemoChonk Flash 422B Custom",
            blocks,
            dim: 256,
            dense_ff: 64,
            heads: 2,
            kv_heads: 1,
            head_dim: 32,
            vocab: 32,
            context: 131_072,
            documented_sequence_tokens: DOCUMENTED_GGUF_SEQUENCE_TOKENS,
            experts: 2,
            top_k: 1,
            expert_ff: 64,
            latent: 64,
            shared_experts: 1,
            routed_scale: 2.5,
            norm_eps: 1.0e-5,
            rope_theta: 1_000_000.0,
            dsa_heads: 2,
            dsa_head_dim: 32,
            dsa_topk: 16,
            dsa_norm_eps: 1.0e-6,
            qk_heads: 2,
            v_heads: 2,
            qk_head_dim: 32,
            v_head_dim: 32,
            dt_rank: 2,
            conv_kernel: 4,
            householders: 3,
            hyper: 2,
            tokenizer_merges: 3,
        }
    }

    fn base_kvs(g: &GgufGeometry, router_space: &'static str) -> Vec<(&'static str, Val)> {
        let dense: Vec<i32> = g
            .blocks
            .iter()
            .map(|b| {
                if b.ffn == FfnKind::Dense {
                    g.dense_ff as i32
                } else {
                    0
                }
            })
            .collect();
        let exps: Vec<i32> = g
            .blocks
            .iter()
            .map(|b| {
                if b.ffn == FfnKind::Moe {
                    g.expert_ff as i32
                } else {
                    0
                }
            })
            .collect();
        let kvs: Vec<i32> = g
            .blocks
            .iter()
            .map(|b| {
                if b.mixer == MixerKind::SparseAttention {
                    g.kv_heads as i32
                } else {
                    0
                }
            })
            .collect();
        vec![
            ("general.architecture", Val::Str(ARCHITECTURE)),
            ("general.type", Val::Str("model")),
            ("general.name", Val::Str(g.name)),
            ("general.file_type", Val::U32(12)),
            ("general.quantization_version", Val::U32(2)),
            ("nemochonk.block_count", Val::U32(g.blocks.len() as u32)),
            ("nemochonk.context_length", Val::U32(g.context as u32)),
            ("nemochonk.embedding_length", Val::U32(g.dim as u32)),
            ("nemochonk.attention.head_count", Val::U32(g.heads as u32)),
            ("nemochonk.rope.freq_base", Val::F32(g.rope_theta as f32)),
            (
                "nemochonk.attention.layer_norm_rms_epsilon",
                Val::F32(g.norm_eps as f32),
            ),
            (
                "nemochonk.attention.key_length",
                Val::U32(g.head_dim as u32),
            ),
            (
                "nemochonk.attention.value_length",
                Val::U32(g.head_dim as u32),
            ),
            ("nemochonk.expert_count", Val::U32(g.experts as u32)),
            ("nemochonk.expert_used_count", Val::U32(g.top_k as u32)),
            ("nemochonk.expert_shared_count", Val::U32(1)),
            (
                "nemochonk.expert_weights_scale",
                Val::F32(g.routed_scale as f32),
            ),
            ("nemochonk.expert_weights_norm", Val::Bool(true)),
            ("nemochonk.expert_gating_func", Val::U32(2)),
            ("nemochonk.moe_latent_size", Val::U32(g.latent as u32)),
            (
                "nemochonk.attention.indexer.head_count",
                Val::U32(g.dsa_heads as u32),
            ),
            (
                "nemochonk.attention.indexer.key_length",
                Val::U32(g.dsa_head_dim as u32),
            ),
            (
                "nemochonk.attention.indexer.top_k",
                Val::U32(g.dsa_topk as u32),
            ),
            (
                "nemochonk.attention.layer_norm_epsilon",
                Val::F32(g.dsa_norm_eps as f32),
            ),
            ("nemochonk.ssm.conv_kernel", Val::U32(4)),
            ("nemochonk.ssm.group_count", Val::U32(g.qk_heads as u32)),
            ("nemochonk.ssm.state_size", Val::U32(g.qk_head_dim as u32)),
            ("nemochonk.ssm.time_step_rank", Val::U32(g.dt_rank as u32)),
            (
                "nemochonk.ssm.inner_size",
                Val::U32((g.v_heads * g.v_head_dim) as u32),
            ),
            ("nemochonk.router_bias_space", Val::Str(router_space)),
            ("nemochonk.hyper_connection.count", Val::U32(g.hyper as u32)),
            ("nemochonk.vocab_size", Val::U32(g.vocab as u32)),
            ("nemochonk.feed_forward_length", Val::I32s(dense)),
            ("nemochonk.expert_feed_forward_length", Val::I32s(exps)),
            ("nemochonk.attention.head_count_kv", Val::I32s(kvs)),
            ("tokenizer.ggml.model", Val::Str("gpt2")),
            ("tokenizer.ggml.pre", Val::Str("tekken-num3")),
            ("tokenizer.ggml.bos_token_id", Val::U32(1)),
            ("tokenizer.ggml.eos_token_id", Val::U32(2)),
            ("tokenizer.ggml.unknown_token_id", Val::U32(0)),
            ("tokenizer.ggml.padding_token_id", Val::U32(11)),
            ("tokenizer.ggml.add_bos_token", Val::Bool(true)),
            ("tokenizer.ggml.add_eos_token", Val::Bool(false)),
            (
                "tokenizer.ggml.tokens",
                Val::Strs((0..g.vocab).map(|i| format!("t{i}")).collect()),
            ),
            (
                "tokenizer.ggml.scores",
                Val::F32s(vec![0.0; g.vocab as usize]),
            ),
            (
                "tokenizer.ggml.token_type",
                Val::I32s(vec![1; g.vocab as usize]),
            ),
            (
                "tokenizer.ggml.merges",
                Val::Strs((0..g.tokenizer_merges).map(|i| format!("a b{i}")).collect()),
            ),
        ]
    }

    fn mixed_tensors(g: &GgufGeometry) -> Vec<(String, Vec<u64>, GgufType)> {
        expected_inventory(g)
            .unwrap()
            .into_iter()
            .map(|(name, spec)| {
                let ty = if name == "token_embd.weight" || name == "blk.0.attn_q.weight" {
                    GgufType::Q4K
                } else if name.ends_with("hc_attn_mix.weight") {
                    GgufType::Bf16
                } else {
                    spec.ty
                };
                (name, spec.dims, ty)
            })
            .collect()
    }

    #[test]
    fn open_any_accepts_single_shard_non_preview_gguf() {
        let g = non_preview_geometry(false);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single.gguf");
        let tensors = mixed_tensors(&g);
        let digest = write_shard(&path, &base_kvs(&g, "logit"), &tensors);
        let manifest = GgufManifest::open_any(&path, None).unwrap();
        assert_eq!(manifest.shard_count(), 1);
        assert_eq!(manifest.tensor_count(), tensors.len());
        assert_eq!(manifest.header_sha256(), digest);
        assert_eq!(manifest.declared_context_tokens, 131_072);
        assert!(GgufManifest::open(&path, None).is_err());
    }

    #[test]
    fn open_any_accepts_three_shard_flash_style_with_shared_dsa_and_mixed_quants() {
        let g = non_preview_geometry(true);
        let dir = tempfile::tempdir().unwrap();
        let tensors = mixed_tensors(&g);
        let third = tensors.len() / 3;
        let parts = [
            &tensors[..third],
            &tensors[third..third * 2],
            &tensors[third * 2..],
        ];
        let mut first_kvs = base_kvs(&g, "score");
        first_kvs.extend([
            ("split.no", Val::U32(0)),
            ("split.count", Val::U32(3)),
            ("split.tensors.count", Val::U64(tensors.len() as u64)),
        ]);
        let p0 = dir.path().join("flash-00001-of-00003.gguf");
        let digest = write_shard(&p0, &first_kvs, parts[0]);
        for (idx, &part) in parts.iter().enumerate().skip(1) {
            let kvs = [
                ("split.no", Val::U32(idx as u32)),
                ("split.count", Val::U32(3)),
                ("split.tensors.count", Val::U64(tensors.len() as u64)),
            ];
            write_shard(
                &dir.path()
                    .join(format!("flash-0000{}-of-00003.gguf", idx + 1)),
                &kvs,
                part,
            );
        }
        let manifest = GgufManifest::open_any(&p0, None).unwrap();
        assert_eq!(manifest.shard_count(), 3);
        assert_eq!(manifest.tensor_count(), tensors.len());
        assert_eq!(manifest.header_sha256(), digest);
        let want_bytes: u64 = tensors
            .iter()
            .map(|(_, d, ty)| stored_byte_len(d, *ty).unwrap())
            .sum();
        assert_eq!(manifest.payload_bytes, want_bytes);
        assert_eq!(
            manifest.tensor("token_embd.weight").unwrap().storage,
            GgufType::Q4K
        );
        assert!(manifest.tensor("blk.2.indexer.attn_k.weight").is_none());
    }

    fn expect_err(result: Result<GgufManifest, EngError>, needle: &str) {
        let err = result.expect_err("expected rejection");
        let msg = err.describe();
        assert!(
            msg.contains(needle),
            "error {msg:?} does not contain {needle:?}"
        );
    }

    #[test]
    fn open_any_rejects_invalid_splits_missing_indexer_bad_dtypes_and_unknown_meta() {
        let g = non_preview_geometry(true);
        let tensors = mixed_tensors(&g);
        let mid = tensors.len() / 2;

        // Missing split.tensors.count on a 2-shard set fails closed.
        let dir = tempfile::tempdir().unwrap();
        let mut k0 = base_kvs(&g, "score");
        k0.extend([("split.no", Val::U16(0)), ("split.count", Val::U16(2))]);
        let p0 = dir.path().join("bad-00001-of-00002.gguf");
        write_shard(&p0, &k0, &tensors[..mid]);
        write_shard(
            &dir.path().join("bad-00002-of-00002.gguf"),
            &[("split.no", Val::U16(1)), ("split.count", Val::U16(2))],
            &tensors[mid..],
        );
        expect_err(GgufManifest::open_any(&p0, None), "split.tensors.count");

        // Sparse block 0 missing its indexer fails closed.
        let dir = tempfile::tempdir().unwrap();
        let no_idx: Vec<_> = tensors
            .iter()
            .filter(|(n, _, _)| !n.starts_with("blk.0.indexer."))
            .cloned()
            .collect();
        let p = dir.path().join("no_idx.gguf");
        write_shard(&p, &base_kvs(&g, "score"), &no_idx);
        expect_err(GgufManifest::open_any(&p, None), "preceding full indexer");

        // Unknown metadata key fails closed.
        let dir = tempfile::tempdir().unwrap();
        let mut unk = base_kvs(&g, "score");
        unk.push(("nemochonk.unknown_flag", Val::Bool(true)));
        let p = dir.path().join("unk.gguf");
        write_shard(&p, &unk, &tensors);
        expect_err(GgufManifest::open_any(&p, None), "unsupported metadata key");

        // Non-F32 norm weight fails closed.
        let dir = tempfile::tempdir().unwrap();
        let mut bad_norm = tensors.clone();
        bad_norm
            .iter_mut()
            .find(|(n, _, _)| n == "output_norm.weight")
            .unwrap()
            .2 = GgufType::F16;
        let p = dir.path().join("bad_norm.gguf");
        write_shard(&p, &base_kvs(&g, "score"), &bad_norm);
        expect_err(
            GgufManifest::open_any(&p, None),
            "has type F16, expected F32",
        );

        // Wrong tensor dims fails closed.
        let dir = tempfile::tempdir().unwrap();
        let mut bad_dim = tensors.clone();
        bad_dim
            .iter_mut()
            .find(|(n, _, _)| n == "output_norm.weight")
            .unwrap()
            .1 = vec![128, 1, 1, 1];
        let p = dir.path().join("bad_dim.gguf");
        write_shard(&p, &base_kvs(&g, "score"), &bad_dim);
        expect_err(GgufManifest::open_any(&p, None), "has dims [128, 1, 1, 1]");

        // Extra tensor and missing tensor fail closed.
        let dir = tempfile::tempdir().unwrap();
        let mut extra = tensors.clone();
        extra.push((
            "blk.99.extra.weight".into(),
            vec![32, 1, 1, 1],
            GgufType::F32,
        ));
        let p = dir.path().join("extra.gguf");
        write_shard(&p, &base_kvs(&g, "score"), &extra);
        expect_err(
            GgufManifest::open_any(&p, None),
            "not in the NemoChonk GGUF inventory",
        );

        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("missing.gguf");
        write_shard(&p, &base_kvs(&g, "score"), &tensors[..tensors.len() - 1]);
        expect_err(GgufManifest::open_any(&p, None), "is missing");

        // Single-shard with wrong split.count fails closed.
        let dir = tempfile::tempdir().unwrap();
        let mut bad_split = base_kvs(&g, "score");
        bad_split.extend([
            ("split.no", Val::U16(0)),
            ("split.count", Val::U16(3)),
            ("split.tensors.count", Val::I32(tensors.len() as i32)),
        ]);
        let p = dir.path().join("bad_split.gguf");
        write_shard(&p, &bad_split, &tensors);
        expect_err(GgufManifest::open_any(&p, None), "split");
    }
}
