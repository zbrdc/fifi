//! Header-only validation for the separate AtomicChat NemoChonk GGUF conversion.
//!
//! This is deliberately not the consolidated-checkpoint loader and not an
//! execution path. The shared GGUF reader checks file structure and split
//! ownership; this module checks the converted model's exact geometry and
//! inventory. Family checks read small metadata arrays on demand; the shared
//! header parser streams larger arrays without retaining them. No tensor
//! payload is read. The pinned header capture measured U32 architecture
//! scalars, F32 floats, I32 geometry/tokenizer arrays, and U16/U16/I32
//! shard-1 split fields; the checks below reject substitutions of those
//! representations, while the shared reader checks split values across shards.

use std::collections::BTreeMap;
use std::path::Path;

use crate::EngError;
use crate::family::nemochonk::{ARCHITECTURE, BlockSpec, FfnKind, MixerKind, preview_blocks};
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

/// One validated stored tensor. Offsets are relative to its own shard's data
/// section; `shard` is zero-based.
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

/// A validated GGUF header and tensor inventory. The open file handles are
/// intentionally dropped before this value is returned.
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
        let header = weights.header();
        check_metadata(&weights, header, geometry)?;
        let tensors = check_inventory(header, geometry)?;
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

/// Builds the converted inventory in GGUF dimension order (the contiguous
/// row length is first). The block sequence comes from the same hybrid
/// descriptor as the consolidated loader; no dense-attention substitution is
/// permitted for a GDP or sparse-attention block.
fn expected_inventory(
    geometry: &GgufGeometry,
) -> Result<BTreeMap<String, ExpectedTensor>, EngError> {
    let mut map = BTreeMap::new();
    let d = geometry.dim;
    let hyper = geometry.hyper;
    add(
        &mut map,
        "token_embd.weight".into(),
        &[d, geometry.vocab, 1, 1],
        GgufType::Q80,
    )?;
    add(
        &mut map,
        "output.weight".into(),
        &[d, geometry.vocab, 1, 1],
        GgufType::Q80,
    )?;
    add(
        &mut map,
        "output_norm.weight".into(),
        &[d, 1, 1, 1],
        GgufType::F32,
    )?;
    add(
        &mut map,
        "hc_head_read.weight".into(),
        &[hyper, 1, 1, 1],
        GgufType::F32,
    )?;

    for (index, block) in geometry.blocks.iter().enumerate() {
        let p = format!("blk.{index}");
        add(
            &mut map,
            format!("{p}.attn_norm.weight"),
            &[d, 1, 1, 1],
            GgufType::F32,
        )?;
        add(
            &mut map,
            format!("{p}.hc_attn_mix.weight"),
            &[hyper, hyper, 1, 1],
            GgufType::F16,
        )?;
        add(
            &mut map,
            format!("{p}.hc_attn_read.weight"),
            &[hyper, 1, 1, 1],
            GgufType::F32,
        )?;
        add(
            &mut map,
            format!("{p}.hc_attn_write.weight"),
            &[hyper, 1, 1, 1],
            GgufType::F32,
        )?;
        match block.mixer {
            MixerKind::Gdp => {
                let k = geometry.qk_heads * geometry.qk_head_dim * 3;
                let v = geometry.v_heads * geometry.v_head_dim * 3;
                let inner = geometry.v_heads * geometry.v_head_dim;
                for (suffix, dims) in [
                    ("attn_q.weight", vec![d, d, 1, 1]),
                    ("attn_k.weight", vec![d, k, 1, 1]),
                    ("attn_v.weight", vec![d, v, 1, 1]),
                    ("attn_output.weight", vec![inner, d, 1, 1]),
                    ("attn_gate.weight", vec![d, inner, 1, 1]),
                    ("ssm_alpha.weight", vec![d, geometry.qk_heads, 1, 1]),
                    (
                        "ssm_beta.weight",
                        vec![d, geometry.qk_heads * geometry.householders, 1, 1],
                    ),
                ] {
                    add(&mut map, format!("{p}.{suffix}"), &dims, GgufType::Q80)?;
                }
                add(
                    &mut map,
                    format!("{p}.ssm_a.weight"),
                    &[geometry.qk_heads, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ssm_dt.bias"),
                    &[geometry.dt_rank, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ssm_norm.weight"),
                    &[inner, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ssm_conv1d.weight"),
                    &[geometry.conv_kernel, d + k + v, 1, 1],
                    GgufType::F32,
                )?;
            }
            MixerKind::SparseAttention => {
                let q = geometry.heads * geometry.head_dim;
                let kv = geometry.kv_heads * geometry.head_dim;
                for (suffix, dims) in [
                    ("attn_q.weight", vec![d, q, 1, 1]),
                    ("attn_k.weight", vec![d, kv, 1, 1]),
                    ("attn_v.weight", vec![d, kv, 1, 1]),
                    ("attn_output.weight", vec![q, d, 1, 1]),
                ] {
                    add(&mut map, format!("{p}.{suffix}"), &dims, GgufType::Q80)?;
                }
                if block.has_own_indexer() {
                    for (suffix, dims) in [
                        (
                            "indexer.attn_k.weight",
                            vec![d, geometry.dsa_head_dim, 1, 1],
                        ),
                        (
                            "indexer.attn_q_b.weight",
                            vec![d, geometry.dsa_heads * geometry.dsa_head_dim, 1, 1],
                        ),
                        ("indexer.proj.weight", vec![d, geometry.dsa_heads, 1, 1]),
                    ] {
                        add(&mut map, format!("{p}.{suffix}"), &dims, GgufType::Q80)?;
                    }
                    for suffix in ["indexer.k_norm.weight", "indexer.k_norm.bias"] {
                        add(
                            &mut map,
                            format!("{p}.{suffix}"),
                            &[geometry.dsa_head_dim, 1, 1, 1],
                            GgufType::F32,
                        )?;
                    }
                    for suffix in ["indexer.q_norm.weight", "indexer.q_norm.bias"] {
                        add(
                            &mut map,
                            format!("{p}.{suffix}"),
                            &[d, 1, 1, 1],
                            GgufType::F32,
                        )?;
                    }
                }
            }
        }
        match block.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                add(
                    &mut map,
                    format!("{p}.ffn_norm.weight"),
                    &[d, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_down.weight"),
                    &[geometry.dense_ff, d, 1, 1],
                    GgufType::Q80,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_up.weight"),
                    &[d, geometry.dense_ff, 1, 1],
                    GgufType::Q80,
                )?;
                add_ffn_connection(&mut map, &p, hyper)?;
            }
            FfnKind::Moe => {
                add(
                    &mut map,
                    format!("{p}.ffn_norm.weight"),
                    &[d, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.exp_probs_b.bias"),
                    &[geometry.experts, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_down_exps.weight"),
                    &[geometry.expert_ff, geometry.latent, geometry.experts, 1],
                    GgufType::Mxfp4,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_up_exps.weight"),
                    &[geometry.latent, geometry.expert_ff, geometry.experts, 1],
                    GgufType::Mxfp4,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_down_shexp.weight"),
                    &[geometry.expert_ff, d, 1, 1],
                    GgufType::Q80,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_up_shexp.weight"),
                    &[d, geometry.expert_ff, 1, 1],
                    GgufType::Q80,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_gate_inp.weight"),
                    &[d, geometry.experts, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_latent_down.weight"),
                    &[d, geometry.latent, 1, 1],
                    GgufType::Q80,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_latent_up.weight"),
                    &[geometry.latent, d, 1, 1],
                    GgufType::Q80,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_pre_exp_norm.weight"),
                    &[d, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.ffn_routed_norm.weight"),
                    &[geometry.latent, 1, 1, 1],
                    GgufType::F32,
                )?;
                add(
                    &mut map,
                    format!("{p}.hc_moe_read.weight"),
                    &[hyper, 1, 1, 1],
                    GgufType::F32,
                )?;
                add_ffn_connection(&mut map, &p, hyper)?;
            }
        }
    }
    Ok(map)
}

fn add_ffn_connection(
    map: &mut BTreeMap<String, ExpectedTensor>,
    prefix: &str,
    hyper: u64,
) -> Result<(), EngError> {
    add(
        map,
        format!("{prefix}.hc_ffn_mix.weight"),
        &[hyper, hyper, 1, 1],
        GgufType::F16,
    )?;
    add(
        map,
        format!("{prefix}.hc_ffn_read.weight"),
        &[hyper, 1, 1, 1],
        GgufType::F32,
    )?;
    add(
        map,
        format!("{prefix}.hc_ffn_write.weight"),
        &[hyper, 1, 1, 1],
        GgufType::F32,
    )
}

fn check_inventory(
    header: &GgufHeader,
    geometry: &GgufGeometry,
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
        if tensor.ggml_type() != want.ty {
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
    if facts.len() != expected.len() {
        return Err(reject(format!(
            "tensor inventory has {} entries, expected {}",
            facts.len(),
            expected.len()
        )));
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

fn expected_scalars(geometry: &GgufGeometry) -> Vec<(&'static str, Scalar)> {
    vec![
        ("general.architecture", Scalar::Text(ARCHITECTURE)),
        ("general.type", Scalar::Text("model")),
        ("general.name", Scalar::Text(geometry.name)),
        ("general.file_type", Scalar::UInt(38)),
        ("general.quantization_version", Scalar::UInt(2)),
        (
            "nemochonk.block_count",
            Scalar::UInt(geometry.blocks.len() as u64),
        ),
        ("nemochonk.context_length", Scalar::UInt(geometry.context)),
        ("nemochonk.embedding_length", Scalar::UInt(geometry.dim)),
        (
            "nemochonk.attention.head_count",
            Scalar::UInt(geometry.heads),
        ),
        (
            "nemochonk.rope.freq_base",
            Scalar::Float(geometry.rope_theta),
        ),
        (
            "nemochonk.attention.layer_norm_rms_epsilon",
            Scalar::Float(geometry.norm_eps),
        ),
        (
            "nemochonk.attention.key_length",
            Scalar::UInt(geometry.head_dim),
        ),
        (
            "nemochonk.attention.value_length",
            Scalar::UInt(geometry.head_dim),
        ),
        ("nemochonk.expert_count", Scalar::UInt(geometry.experts)),
        ("nemochonk.expert_used_count", Scalar::UInt(geometry.top_k)),
        (
            "nemochonk.expert_shared_count",
            Scalar::UInt(geometry.shared_experts),
        ),
        (
            "nemochonk.expert_weights_scale",
            Scalar::Float(geometry.routed_scale),
        ),
        ("nemochonk.expert_weights_norm", Scalar::Bool(true)),
        ("nemochonk.expert_gating_func", Scalar::UInt(2)),
        ("nemochonk.moe_latent_size", Scalar::UInt(geometry.latent)),
        (
            "nemochonk.attention.indexer.head_count",
            Scalar::UInt(geometry.dsa_heads),
        ),
        (
            "nemochonk.attention.indexer.key_length",
            Scalar::UInt(geometry.dsa_head_dim),
        ),
        (
            "nemochonk.attention.indexer.top_k",
            Scalar::UInt(geometry.dsa_topk),
        ),
        (
            "nemochonk.attention.layer_norm_epsilon",
            Scalar::Float(geometry.dsa_norm_eps),
        ),
        (
            "nemochonk.ssm.conv_kernel",
            Scalar::UInt(geometry.conv_kernel),
        ),
        ("nemochonk.ssm.group_count", Scalar::UInt(geometry.qk_heads)),
        (
            "nemochonk.ssm.state_size",
            Scalar::UInt(geometry.qk_head_dim),
        ),
        (
            "nemochonk.ssm.time_step_rank",
            Scalar::UInt(geometry.dt_rank),
        ),
        (
            "nemochonk.ssm.inner_size",
            Scalar::UInt(geometry.v_heads * geometry.v_head_dim),
        ),
        ("nemochonk.router_bias_space", Scalar::Text("score")),
        (
            "nemochonk.hyper_connection.count",
            Scalar::UInt(geometry.hyper),
        ),
        ("nemochonk.vocab_size", Scalar::UInt(geometry.vocab)),
        ("tokenizer.ggml.model", Scalar::Text("gpt2")),
        ("tokenizer.ggml.pre", Scalar::Text("tekken-num3")),
        ("tokenizer.ggml.bos_token_id", Scalar::UInt(1)),
        ("tokenizer.ggml.eos_token_id", Scalar::UInt(2)),
        ("tokenizer.ggml.unknown_token_id", Scalar::UInt(0)),
        ("tokenizer.ggml.padding_token_id", Scalar::UInt(11)),
        ("tokenizer.ggml.add_bos_token", Scalar::Bool(true)),
        ("tokenizer.ggml.add_eos_token", Scalar::Bool(false)),
    ]
}

fn expected_arrays(geometry: &GgufGeometry) -> [(&'static str, Vec<u64>); 3] {
    let dense = geometry
        .blocks
        .iter()
        .map(|block| {
            if block.ffn == FfnKind::Dense {
                geometry.dense_ff
            } else {
                0
            }
        })
        .collect();
    let expert = geometry
        .blocks
        .iter()
        .map(|block| {
            if block.ffn == FfnKind::Moe {
                geometry.expert_ff
            } else {
                0
            }
        })
        .collect();
    let kv = geometry
        .blocks
        .iter()
        .map(|block| {
            if block.mixer == MixerKind::SparseAttention {
                geometry.kv_heads
            } else {
                0
            }
        })
        .collect();
    [
        ("nemochonk.feed_forward_length", dense),
        ("nemochonk.expert_feed_forward_length", expert),
        ("nemochonk.attention.head_count_kv", kv),
    ]
}

fn check_metadata<R: HeaderRangeReader + ?Sized>(
    reader: &R,
    header: &GgufHeader,
    geometry: &GgufGeometry,
) -> Result<(), EngError> {
    for (key, _) in header.metadata() {
        if !known_metadata(key) {
            return Err(reject(format!("unsupported metadata key {key}")));
        }
    }
    for (key, want) in expected_scalars(geometry) {
        check_scalar(header, key, want)?;
    }
    for (key, want) in expected_arrays(geometry) {
        check_int_array(reader, header, key, &want)?;
    }
    check_descriptive_metadata(header)?;
    if let Some(value) = header.meta("nemochonk.ssm.decay_min") {
        match value {
            MetaValue::F32(value) if value.is_finite() => {}
            _ => return Err(reject("nemochonk.ssm.decay_min is not a finite f32")),
        }
    }
    check_split_types(header)?;
    for (key, elem_type, len) in [
        ("tokenizer.ggml.tokens", 8, geometry.vocab),
        ("tokenizer.ggml.scores", 5, geometry.vocab),
        ("tokenizer.ggml.token_type", 5, geometry.vocab),
        ("tokenizer.ggml.merges", 8, geometry.tokenizer_merges),
    ] {
        check_array_shape(header, key, elem_type, len)?;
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
        match header.meta(key) {
            None | Some(MetaValue::String(_)) => {}
            Some(_) => return Err(reject(format!("metadata key {key} is not a string"))),
        }
    }
    for key in ["general.tags", "general.languages"] {
        match header.meta(key) {
            None => {}
            Some(MetaValue::Array(array)) if array.elem_type == 8 => {}
            Some(MetaValue::Array(array)) => {
                return Err(reject(format!(
                    "metadata key {key} has element type {}, expected string elements",
                    array.elem_type
                )));
            }
            Some(_) => return Err(reject(format!("metadata key {key} is not an array"))),
        }
    }
    Ok(())
}

fn check_split_types(header: &GgufHeader) -> Result<(), EngError> {
    for (key, expected) in [
        ("split.no", 2),
        ("split.count", 2),
        ("split.tensors.count", 5),
    ] {
        let Some(value) = header.meta(key) else {
            continue;
        };
        let matches = matches!(
            (value, expected),
            (MetaValue::U16(_), 2) | (MetaValue::I32(_), 5)
        );
        if !matches {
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
    let matches = match (value, want) {
        (MetaValue::U32(found), Scalar::UInt(want)) => u64::from(*found) == want,
        (MetaValue::F32(found), Scalar::Float(want)) => {
            found.is_finite() && f64::from(*found) == f64::from(want as f32)
        }
        (MetaValue::Bool(found), Scalar::Bool(want)) => *found == want,
        (MetaValue::String(found), Scalar::Text(want)) => found == want,
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(reject(format!(
            "metadata key {key} has an unsupported value or type"
        )))
    }
}

fn check_array_shape(
    header: &GgufHeader,
    key: &str,
    elem_type: u32,
    len: u64,
) -> Result<(), EngError> {
    match header.meta(key) {
        Some(MetaValue::Array(array)) if array.elem_type == elem_type && array.len == len => Ok(()),
        Some(MetaValue::Array(array)) => Err(reject(format!(
            "metadata key {key} has element type {} and length {}, expected type {elem_type} and length {len}",
            array.elem_type, array.len
        ))),
        Some(_) => Err(reject(format!("metadata key {key} is not an array"))),
        None => Err(reject(format!("metadata key {key} is missing"))),
    }
}

/// Reads only a small, fixed-width I32 array. The pinned conversion uses
/// signed 32-bit elements for all three geometry arrays; negative values and
/// every other element representation fail closed.
fn check_int_array<R: HeaderRangeReader + ?Sized>(
    reader: &R,
    header: &GgufHeader,
    key: &str,
    want: &[u64],
) -> Result<(), EngError> {
    let array = match header.meta(key) {
        Some(MetaValue::Array(array)) => array,
        Some(_) => return Err(reject(format!("metadata key {key} is not an array"))),
        None => return Err(reject(format!("metadata key {key} is missing"))),
    };
    if array.elem_type != 5 {
        return Err(reject(format!(
            "metadata key {key} has element type {}, expected I32 (5)",
            array.elem_type
        )));
    }
    if array.len != want.len() as u64 {
        return Err(reject(format!(
            "metadata key {key} has {} elements, expected {}",
            array.len,
            want.len()
        )));
    }
    let expected_bytes = (want.len() as u64)
        .checked_mul(4)
        .ok_or_else(|| reject(format!("metadata key {key} byte length overflows")))?;
    let actual_bytes = array
        .byte_range
        .end
        .checked_sub(array.byte_range.start)
        .ok_or_else(|| reject(format!("metadata key {key} has an invalid byte range")))?;
    if actual_bytes != expected_bytes {
        return Err(reject(format!(
            "metadata key {key} has {actual_bytes} encoded bytes, expected {expected_bytes}"
        )));
    }
    let byte_len = usize::try_from(actual_bytes)
        .map_err(|_| reject(format!("metadata key {key} is too large for this host")))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|error| EngError::MemoryPlan(format!("read metadata array {key}: {error}")))?;
    bytes.resize(byte_len, 0);
    reader.read_header_range(array.byte_range.start, &mut bytes)?;
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let raw = u32::from_le_bytes(*chunk);
        let signed = raw as i32;
        if signed < 0 {
            return Err(reject(format!(
                "metadata key {key} contains a negative value"
            )));
        }
        let found = signed as u64;
        if found != want[index] {
            return Err(reject(format!(
                "metadata key {key} is {found} at index {index}, expected {}",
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
pub(crate) mod tests;
