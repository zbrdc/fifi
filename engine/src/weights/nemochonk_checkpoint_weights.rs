//! Typed NemoChonk weights from the consolidated safetensors checkpoint.
//!
//! This maps the checkpoint's tensor names and wide-residual logits onto the
//! same typed `Weights` structure the GGUF path uses. Matrices stay in the
//! checkpoint; only small vectors are read eagerly through the ranged shard
//! reader.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::{
    EngError,
    family::{
        nemochonk::{
            FfnKind, MixerKind, ModelConfig, preview_blocks,
            weights::{
                BlockPlan, CONV_KERNEL, DenseFfn, FfnWeights, GdpWeights, Geometry, HOUSEHOLDERS,
                IndexerWeights, Layer, MixerWeights, MoeFfn, SparseWeights, Weights,
                WideConnection,
            },
        },
        project::{
            checkpoint::{RowPermutation, permuted_row},
            nemo::{CheckpointExpertIndex, NemoExpertIndex, NemoMatrix},
        },
        sigmoid,
    },
    weights::nemochonk_checkpoint::{CheckpointManifest, StorageClass},
};

const VECTOR_MAX_BYTES: u64 = 16 << 20;

type TensorRef = NemoMatrix;

pub(crate) fn geometry_from_config(config: &ModelConfig) -> Result<Geometry, EngError> {
    if config.moe.shared_experts != 1 {
        return Err(reject(format!(
            "shared_experts {} is unsupported",
            config.moe.shared_experts
        )));
    }
    if config.gdp.householders != HOUSEHOLDERS {
        return Err(reject(format!(
            "householders {} is unsupported",
            config.gdp.householders
        )));
    }
    if config.gdp.conv_kernel_size != CONV_KERNEL {
        return Err(reject(format!(
            "conv kernel {} is unsupported",
            config.gdp.conv_kernel_size
        )));
    }
    if !matches!(config.moe.router_bias_space.as_str(), "score" | "logit") {
        return Err(reject(format!(
            "router_bias_space {:?} is not score or logit",
            config.moe.router_bias_space
        )));
    }
    if config.blocks.is_empty()
        || config.blocks.len() > 512
        || config.dim == 0
        || config.vocab_size == 0
        || config.moe.experts == 0
        || config.moe.top_k == 0
        || config.moe.top_k > config.moe.experts
        || config.moe.latent_dim == 0
        || config.hidden_dim == 0
        || config.moe.expert_hidden_dim == 0
        || config.gdp.qk_heads == 0
        || config.gdp.qk_head_dim == 0
        || config.gdp.v_heads == 0
        || config.gdp.v_head_dim == 0
        || config.heads == 0
        || config.kv_heads == 0
        || config.head_dim == 0
    {
        return Err(reject("invalid hidden, vocabulary or expert geometry"));
    }
    if !config.heads.is_multiple_of(config.kv_heads)
        || config.gdp.qk_heads != config.gdp.v_heads
        || config
            .gdp
            .v_heads
            .checked_mul(config.gdp.v_head_dim)
            .is_none()
    {
        return Err(reject("geometry dimensions do not divide"));
    }
    if config.dim > 65_536
        || config.vocab_size > 4_194_304
        || config.moe.experts > 65_536
        || config.moe.latent_dim > 65_536
        || config.hidden_dim > 262_144
        || config.moe.expert_hidden_dim > 262_144
        || config.heads > 1_024
        || config.head_dim > 8_192
        || config.kv_heads > 1_024
        || config.dsa.heads > 1_024
        || config.dsa.head_dim > 8_192
        || config.gdp.qk_heads > 1_024
        || config.gdp.qk_head_dim > 8_192
        || config.gdp.v_heads > 1_024
        || config.gdp.v_head_dim > 8_192
        || config.residual.residuals > 128
    {
        return Err(reject("model geometry exceeds the supported host bounds"));
    }
    let blocks: Vec<BlockPlan> = config
        .blocks
        .iter()
        .map(|block| BlockPlan {
            mixer: block.mixer,
            ffn: block.ffn,
        })
        .collect();
    if !blocks.iter().any(|b| b.mixer == MixerKind::SparseAttention) {
        return Err(reject(
            "the architecture requires at least one sparse-attention block",
        ));
    }
    if !blocks.iter().any(|b| b.ffn == FfnKind::Dense) {
        return Err(reject(
            "the architecture requires at least one dense FFN block",
        ));
    }
    if !blocks.iter().any(|b| b.ffn == FfnKind::Moe) {
        return Err(reject("the architecture requires at least one MoE block"));
    }
    let geometry = Geometry {
        dim: config.dim,
        dense_ff: config.hidden_dim,
        expert_ff: config.moe.expert_hidden_dim,
        latent: config.moe.latent_dim,
        vocab: config.vocab_size,
        context: config.max_positions,
        heads: config.heads,
        head_dim: config.head_dim,
        kv_heads: config.kv_heads,
        experts: config.moe.experts,
        top_k: config.moe.top_k,
        routed_scale: config.moe.routed_scale as f32,
        eps: config.norm_eps as f32,
        dsa_eps: config.dsa.norm_eps as f32,
        dsa_heads: config.dsa.heads,
        dsa_head_dim: config.dsa.head_dim,
        dsa_topk: config.dsa.topk,
        qk_heads: config.gdp.qk_heads,
        qk_head_dim: config.gdp.qk_head_dim,
        v_heads: config.gdp.v_heads,
        v_head_dim: config.gdp.v_head_dim,
        hyper: config.residual.residuals,
        router_bias_on_logits: config.moe.router_bias_space == "logit",
        decay_min: config.gdp.decay_lower_bound.map(|v| v as f32),
        blocks,
    };
    if geometry.preview_like() {
        let preview = preview_blocks()?;
        if preview.len() != config.blocks.len()
            || preview.iter().zip(&config.blocks).any(|(spec, block)| {
                spec.mixer != block.mixer
                    || spec.ffn != block.ffn
                    || spec.mixer_tensor_layer != block.mixer_tensor_layer
                    || spec.ffn_tensor_layer != block.ffn_tensor_layer
            })
        {
            return Err(reject(
                "block plan differs from the preview architecture descriptor",
            ));
        }
    }
    Ok(geometry)
}

/// Validates the checkpoint geometry and supported indexer layout without
/// reading any tensor payload or small vector.
pub(crate) fn geometry_from_manifest(manifest: &CheckpointManifest) -> Result<Geometry, EngError> {
    let geometry = geometry_from_config(&manifest.config)?;
    if manifest
        .config
        .blocks
        .iter()
        .any(|block| block.mixer == MixerKind::SparseAttention && !block.has_own_indexer())
    {
        return Err(reject(
            "shared or disabled DSA indexers are not supported by the checkpoint backend",
        ));
    }
    Ok(geometry)
}

pub(crate) fn open(manifest: CheckpointManifest) -> Result<Weights, EngError> {
    let config = manifest.config.clone();
    let geometry = geometry_from_manifest(&manifest)?;
    let manifest = Arc::new(Mutex::new(manifest));
    let max_forget = config.residual.retention_max_forget as f32;
    let token_embd = matrix(
        &manifest,
        "tok_embeddings.weight".into(),
        geometry.vocab,
        geometry.dim,
        None,
    )?;
    let output = matrix(
        &manifest,
        "output.weight".into(),
        geometry.vocab,
        geometry.dim,
        None,
    )?;
    let output_norm = vector_f32(&manifest, "norm.weight", geometry.dim)?;
    let head_read = sigmoid_vector(
        &manifest,
        "wide_residual_readout.read_logit",
        geometry.hyper,
    )?;

    let mut layers = Vec::with_capacity(geometry.blocks.len());
    let mut moe_blocks = Vec::new();
    let mut moe_layers = Vec::new();
    for (block, spec) in config.blocks.iter().enumerate() {
        let mixer_prefix = format!("layers.{}", spec.mixer_tensor_layer);
        let attn_norm = vector_f32(
            &manifest,
            &format!("{mixer_prefix}.attention_norm.weight"),
            geometry.dim,
        )?;
        let attn_connection = connection(
            &manifest,
            &format!("{mixer_prefix}.attention_connection"),
            max_forget,
            geometry.hyper,
        )?;
        let mixer = match spec.mixer {
            MixerKind::Gdp => {
                MixerWeights::Gdp(gdp_weights(&manifest, &config, &geometry, &mixer_prefix)?)
            }
            MixerKind::SparseAttention => {
                MixerWeights::Sparse(sparse_weights(&manifest, &geometry, &mixer_prefix)?)
            }
        };
        let (ffn_norm, shortcut, ffn_connection, ffn) = match spec.ffn {
            FfnKind::None => (None, None, None, FfnWeights::None),
            FfnKind::Dense => {
                let ffn_layer = spec
                    .ffn_tensor_layer
                    .ok_or_else(|| reject("dense FFN has no tensor sublayer"))?;
                let p = format!("layers.{ffn_layer}");
                let norm = vector_f32(&manifest, &format!("{p}.ffn_norm.weight"), geometry.dim)?;
                let connection = connection(
                    &manifest,
                    &format!("{p}.ffn_connection"),
                    max_forget,
                    geometry.hyper,
                )?;
                let up = matrix(
                    &manifest,
                    format!("{p}.ffn.ffn.w1.weight"),
                    geometry.dense_ff,
                    geometry.dim,
                    None,
                )?;
                let down = matrix(
                    &manifest,
                    format!("{p}.ffn.ffn.w2.weight"),
                    geometry.dim,
                    geometry.dense_ff,
                    None,
                )?;
                (
                    Some(norm),
                    None,
                    Some(connection),
                    FfnWeights::Dense(Box::new(DenseFfn { up, down })),
                )
            }
            FfnKind::Moe => {
                let slot = moe_blocks.len();
                moe_blocks.push(block);
                moe_layers.push(spec.mixer_tensor_layer);
                let p = &mixer_prefix;
                let norm = vector_f32(&manifest, &format!("{p}.ffn_norm.weight"), geometry.dim)?;
                let shortcut = (
                    sigmoid_vector(
                        &manifest,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        geometry.hyper,
                    )?,
                    vector_f32(
                        &manifest,
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                        geometry.dim,
                    )?,
                );
                let connection = connection(
                    &manifest,
                    &format!("{p}.ffn_connection"),
                    max_forget,
                    geometry.hyper,
                )?;
                let gate = matrix(
                    &manifest,
                    format!("{p}.gate.weight"),
                    geometry.experts,
                    geometry.dim,
                    None,
                )?;
                let exp_bias =
                    vector_f32(&manifest, &format!("{p}.router_biases"), geometry.experts)?;
                let latent_down = matrix(
                    &manifest,
                    format!("{p}.routed_expert_down_proj.weight"),
                    geometry.latent,
                    geometry.dim,
                    None,
                )?;
                let latent_up = matrix(
                    &manifest,
                    format!("{p}.routed_expert_up_proj.weight"),
                    geometry.dim,
                    geometry.latent,
                    None,
                )?;
                let routed_norm = vector_f32(
                    &manifest,
                    &format!("{p}.routed_expert_norm.weight"),
                    geometry.latent,
                )?;
                let shared_up = matrix(
                    &manifest,
                    format!("{p}.shared_experts.w1.weight"),
                    geometry.expert_ff,
                    geometry.dim,
                    None,
                )?;
                let shared_down = matrix(
                    &manifest,
                    format!("{p}.shared_experts.w2.weight"),
                    geometry.dim,
                    geometry.expert_ff,
                    None,
                )?;
                (
                    Some(norm),
                    Some(shortcut),
                    Some(connection),
                    FfnWeights::Moe(Box::new(MoeFfn {
                        gate,
                        exp_bias,
                        latent_down,
                        latent_up,
                        routed_norm,
                        shared_up,
                        shared_down,
                        expert_slot: slot,
                    })),
                )
            }
        };
        layers.push(Layer {
            attn_connection,
            attn_norm,
            mixer,
            ffn_norm,
            shortcut,
            ffn_connection,
            ffn,
        });
    }
    if moe_blocks.is_empty() {
        return Err(reject("the architecture requires at least one MoE block"));
    }
    let expert_index = CheckpointExpertIndex::new(
        Arc::clone(&manifest),
        &moe_layers,
        geometry.experts,
        (geometry.latent, geometry.expert_ff),
    )?;
    Ok(Weights::from_checkpoint(
        manifest,
        geometry,
        layers,
        token_embd,
        output_norm,
        head_read,
        output,
        NemoExpertIndex::Checkpoint(expert_index),
        moe_blocks,
    ))
}

fn gdp_weights(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    config: &ModelConfig,
    geometry: &Geometry,
    p: &str,
) -> Result<GdpWeights, EngError> {
    let d = geometry.dim;
    let q_dim = geometry.q_dim();
    let k_dim = geometry.k_dim();
    let v_dim = geometry.v_dim();
    let inner = geometry.inner();
    let k_perm = RowPermutation {
        groups: geometry.qk_heads,
        updates: HOUSEHOLDERS,
        width: geometry.qk_head_dim,
    };
    let v_perm = RowPermutation {
        groups: geometry.v_heads,
        updates: HOUSEHOLDERS,
        width: geometry.v_head_dim,
    };
    let beta_perm = RowPermutation {
        groups: geometry.qk_heads,
        updates: HOUSEHOLDERS,
        width: 1,
    };
    let q = matrix(manifest, format!("{p}.attention.wq.weight"), q_dim, d, None)?;
    let k = matrix(
        manifest,
        format!("{p}.attention.wk.weight"),
        k_dim,
        d,
        Some(k_perm),
    )?;
    let v = matrix(
        manifest,
        format!("{p}.attention.wv.weight"),
        v_dim,
        d,
        Some(v_perm),
    )?;
    let output = matrix(manifest, format!("{p}.attention.wo.weight"), d, inner, None)?;
    let gate = matrix(
        manifest,
        format!("{p}.attention.wo_gate.weight"),
        inner,
        d,
        None,
    )?;
    let alpha = matrix(
        manifest,
        format!("{p}.attention.w_decay.weight"),
        geometry.qk_heads,
        d,
        None,
    )?;
    let beta = matrix(
        manifest,
        format!("{p}.attention.w_beta.weight"),
        geometry.v_heads * HOUSEHOLDERS,
        d,
        Some(beta_perm),
    )?;
    let a = vector_f32(
        manifest,
        &format!("{p}.attention.decay.A_log"),
        geometry.qk_heads,
    )?
    .into_iter()
    .map(|value| -value.exp())
    .collect();
    let dt_bias = vector_f32(
        manifest,
        &format!("{p}.attention.decay.dt_bias"),
        geometry.v_heads,
    )?;
    let norm = vector_f32(manifest, &format!("{p}.attention.o_norm.weight"), inner)?;
    let taps = config.gdp.conv_kernel_size;
    let q_conv = read_conv(
        manifest,
        &format!("{p}.attention.q_conv1d.weight"),
        q_dim,
        taps,
        None,
    )?;
    let k_conv = read_conv(
        manifest,
        &format!("{p}.attention.k_conv1d.weight"),
        k_dim,
        taps,
        Some(k_perm),
    )?;
    let v_conv = read_conv(
        manifest,
        &format!("{p}.attention.v_conv1d.weight"),
        v_dim,
        taps,
        Some(v_perm),
    )?;
    let mut conv = Vec::with_capacity(geometry.conv_dim() * taps);
    conv.extend_from_slice(&q_conv);
    conv.extend_from_slice(&k_conv);
    conv.extend_from_slice(&v_conv);
    Ok(GdpWeights {
        q,
        k,
        v,
        output,
        gate,
        alpha,
        beta,
        a,
        dt_bias,
        norm,
        conv,
    })
}

fn sparse_weights(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    geometry: &Geometry,
    p: &str,
) -> Result<SparseWeights, EngError> {
    let d = geometry.dim;
    let q_dim = geometry.heads * geometry.head_dim;
    let kv_dim = geometry.kv_heads * geometry.head_dim;
    let q = matrix(manifest, format!("{p}.attention.wq.weight"), q_dim, d, None)?;
    let k = matrix(
        manifest,
        format!("{p}.attention.wk.weight"),
        kv_dim,
        d,
        None,
    )?;
    let v = matrix(
        manifest,
        format!("{p}.attention.wv.weight"),
        kv_dim,
        d,
        None,
    )?;
    let output = matrix(manifest, format!("{p}.attention.wo.weight"), d, q_dim, None)?;
    let iq = geometry.dsa_heads * geometry.dsa_head_dim;
    let indexer = IndexerWeights {
        attn_k: matrix(
            manifest,
            format!("{p}.attention.indexer.wk.weight"),
            geometry.dsa_head_dim,
            d,
            None,
        )?,
        attn_q_b: matrix(
            manifest,
            format!("{p}.attention.indexer.wq_b.weight"),
            iq,
            d,
            None,
        )?,
        proj: matrix(
            manifest,
            format!("{p}.attention.indexer.weights_proj.weight"),
            geometry.dsa_heads,
            d,
            None,
        )?,
        q_norm_weight: vector_f32(
            manifest,
            &format!("{p}.attention.indexer.q_input_norm.weight"),
            d,
        )?,
        q_norm_bias: vector_f32(
            manifest,
            &format!("{p}.attention.indexer.q_input_norm.bias"),
            d,
        )?,
        k_norm_weight: vector_f32(
            manifest,
            &format!("{p}.attention.indexer.k_norm.weight"),
            geometry.dsa_head_dim,
        )?,
        k_norm_bias: vector_f32(
            manifest,
            &format!("{p}.attention.indexer.k_norm.bias"),
            geometry.dsa_head_dim,
        )?,
    };
    Ok(SparseWeights {
        q,
        k,
        v,
        output,
        indexer,
    })
}

fn matrix(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    name: String,
    rows: usize,
    cols: usize,
    permute: Option<RowPermutation>,
) -> Result<TensorRef, EngError> {
    NemoMatrix::checkpoint_auto(Arc::clone(manifest), name, rows, cols, permute)
}

fn connection(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    p: &str,
    max_forget: f32,
    hyper: usize,
) -> Result<WideConnection, EngError> {
    let read = sigmoid_vector(manifest, &format!("{p}.reader.read_logit"), hyper)?;
    let write = sigmoid_vector(manifest, &format!("{p}.writer.write_logit"), hyper)?
        .into_iter()
        .map(|value| 2.0 * value)
        .collect();
    let retention = vector_f32(
        manifest,
        &format!("{p}.writer.discount.retention_logit"),
        hyper,
    )?;
    let mut mix = vec![0.0f32; hyper * hyper];
    for (index, &logit) in retention.iter().enumerate() {
        mix[index * hyper + index] = 1.0 - max_forget * sigmoid(-logit);
    }
    Ok(WideConnection { mix, read, write })
}

fn sigmoid_vector(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, EngError> {
    Ok(vector_f32(manifest, name, len)?
        .into_iter()
        .map(sigmoid)
        .collect())
}

fn vector_f32(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, EngError> {
    read_f32(manifest, name, &[len])
}

fn read_conv(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    name: &str,
    rows: usize,
    taps: usize,
    permute: Option<RowPermutation>,
) -> Result<Vec<f32>, EngError> {
    let values = read_f32(manifest, name, &[rows, taps])?;
    let Some(perm) = permute else {
        return Ok(values);
    };
    let mut reordered = vec![0.0f32; values.len()];
    for source in 0..rows {
        let target = permuted_row(perm, source);
        reordered[target * taps..(target + 1) * taps]
            .copy_from_slice(&values[source * taps..(source + 1) * taps]);
    }
    Ok(reordered)
}

fn read_f32(
    manifest: &Arc<Mutex<CheckpointManifest>>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, EngError> {
    let dims: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| reject(format!("tensor {name} shape overflows")))?;
    let mut guard = lock(manifest)?;
    let fact = guard
        .tensor(name)
        .ok_or_else(|| reject(format!("tensor {name} is missing")))?
        .clone();
    if fact.shape != dims {
        return Err(reject(format!(
            "tensor {name} has shape {:?}, expected {dims:?}",
            fact.shape
        )));
    }
    if fact.byte_len > VECTOR_MAX_BYTES {
        return Err(EngError::MemoryPlan(format!(
            "tensor {name} is {} bytes, vector limit is {VECTOR_MAX_BYTES}",
            fact.byte_len
        )));
    }
    let bytes = guard.read_tensor(name)?;
    let values = match fact.storage {
        StorageClass::Bf16 if bytes.len() == count * 2 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect(),
        StorageClass::F32 if bytes.len() == count * 4 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        _ => {
            return Err(reject(format!(
                "tensor {name} cannot be read as {} values from {:?}",
                count, fact.storage
            )));
        }
    };
    Ok(values)
}

fn lock<'a>(
    manifest: &'a Arc<Mutex<CheckpointManifest>>,
) -> Result<MutexGuard<'a, CheckpointManifest>, EngError> {
    manifest
        .lock()
        .map_err(|_| reject("manifest lock poisoned"))
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("nemochonk checkpoint: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs, path::Path};

    use serde_json::{Value, json};

    use super::*;
    use crate::{
        family::{
            nemochonk::weights::{FfnWeights, MixerWeights},
            project::Projector,
            sigmoid,
        },
        weights::nemochonk_checkpoint::{CheckpointManifest, expected_for_tests},
    };

    const PATTERN: &str = concat!("M", "-M*E");
    const SHARING: &str = "off,off,off,full,off";

    fn tiny_config() -> Value {
        json!({
            "dim": 32, "n_layers": 5, "head_dim": 32, "hidden_dim": 64,
            "n_heads": 1, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 16, "tied_embeddings": false,
            "max_position_embeddings": 32, "hybrid_layer_pattern": PATTERN,
            "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
            "dsa": {"topk": 2, "n_heads": 1, "head_dim": 2, "rope_head_dim": 0,
                "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-6,
                "sharing": SHARING, "fp8_indexer": true, "fp8_kv_cache": true},
            "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "num_experts": 2, "num_experts_per_tok": 1,
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 64, "num_shared_experts": 1,
                "expert_latent_dim": 32, "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
                "router_bias_space": "score"},
            "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 16,
                "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
            "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3",
                "qdynamic_act": true, "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true,
                "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": false,
                "qformat_act": "fp8_e4m3", "quantize_attn_projections": true,
                "quantize_indexer_q_projection": true},
            "converted": {"PackMxfp4RoutedExperts": true},
            "residual": {"residual_discount": null, "wide_residual": {
                "num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1}}},
            "vision_encoder": null, "mtp": null
        })
    }

    fn dtype_name(storage: StorageClass) -> &'static str {
        match storage {
            StorageClass::Bf16 => "BF16",
            StorageClass::F32 => "F32",
            StorageClass::Fp8E4m3 => "F8_E4M3",
            StorageClass::PackedMxfp4 | StorageClass::PackedMxfp4Scale => "U8",
        }
    }

    fn width(storage: StorageClass) -> usize {
        match storage {
            StorageClass::Bf16 => 2,
            StorageClass::F32 => 4,
            StorageClass::Fp8E4m3 | StorageClass::PackedMxfp4 | StorageClass::PackedMxfp4Scale => 1,
        }
    }

    fn bf16_word(value: f32) -> [u8; 2] {
        ((value.to_bits() >> 16) as u16).to_le_bytes()
    }

    fn set_bf16(payloads: &mut HashMap<String, Vec<u8>>, name: &str, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &value in values {
            bytes.extend_from_slice(&bf16_word(value));
        }
        payloads.insert(name.to_owned(), bytes);
    }

    fn set_f32(payloads: &mut HashMap<String, Vec<u8>>, name: &str, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        payloads.insert(name.to_owned(), bytes);
    }

    fn write_checkpoint(directory: &Path, payloads: &HashMap<String, Vec<u8>>) {
        let value = tiny_config();
        let config = ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
        let expected = expected_for_tests(&config).unwrap();
        fs::write(
            directory.join("params.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        let mut routes = serde_json::Map::new();
        for (name, expectation) in &expected {
            let len =
                expectation.shape.iter().product::<u64>() as usize * width(expectation.storage);
            let bytes = payloads
                .get(name)
                .cloned()
                .unwrap_or_else(|| vec![0u8; len]);
            assert_eq!(bytes.len(), len, "{name}");
            let start = payload.len();
            payload.extend_from_slice(&bytes);
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype_name(expectation.storage),
                    "shape": &expectation.shape,
                    "data_offsets": [start, payload.len()],
                }),
            );
            routes.insert(name.clone(), json!("tiny.safetensors"));
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut shard = Vec::new();
        shard.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        shard.extend_from_slice(&header_bytes);
        shard.extend_from_slice(&payload);
        fs::write(directory.join("tiny.safetensors"), shard).unwrap();
        fs::write(
            directory.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "metadata": {"total_size": payload.len()},
                "weight_map": routes,
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn fixture_payloads() -> HashMap<String, Vec<u8>> {
        let mut payloads = HashMap::new();
        // Wide residual read/write/retention and head read logits.
        set_bf16(
            &mut payloads,
            "layers.0.attention_connection.reader.read_logit",
            &[0.0, 1.0, -1.0],
        );
        set_bf16(
            &mut payloads,
            "layers.0.attention_connection.writer.write_logit",
            &[0.0, 0.0, 0.0],
        );
        set_bf16(
            &mut payloads,
            "layers.0.attention_connection.writer.discount.retention_logit",
            &[0.0, 0.0, 0.0],
        );
        set_bf16(
            &mut payloads,
            "layers.3.shortcut_moe_reader.read_logit",
            &[0.0, 0.0, 0.0],
        );
        set_bf16(
            &mut payloads,
            "wide_residual_readout.read_logit",
            &[0.0, 0.0, 0.0],
        );
        // GDP A_log converts to -exp(x).
        set_bf16(&mut payloads, "layers.0.attention.decay.A_log", &[0.0, 0.0]);
        // Unscaled BF16 projection (no qscale_weight tensor exists).
        let mut decay = vec![0.0f32; 2 * 32];
        decay[0] = 3.0;
        set_bf16(&mut payloads, "layers.0.attention.w_decay.weight", &decay);
        // K/V conv reorder: source layout [head][update][d] -> [update][head][d].
        let mut k_conv = vec![0.0f32; 96 * 4];
        k_conv[50 * 4 + 1] = 9.0; // head 1, update 0, d 2, tap 1 -> row 18
        set_bf16(&mut payloads, "layers.0.attention.k_conv1d.weight", &k_conv);
        let mut v_conv = vec![0.0f32; 96 * 4];
        v_conv[17 * 4 + 1] = 5.0; // head 0, update 1, d 1 -> row 33
        set_bf16(&mut payloads, "layers.0.attention.v_conv1d.weight", &v_conv);
        let mut q_conv = vec![0.0f32; 32 * 4];
        q_conv[3 * 4 + 2] = 7.0;
        set_bf16(&mut payloads, "layers.0.attention.q_conv1d.weight", &q_conv);
        let mut beta = vec![0.0f32; 6 * 32];
        beta[0] = 1.0; // head 0, update 0 -> target 0
        beta[3 * 32] = 3.0; // head 1, update 0 -> target 1
        beta[4 * 32] = 4.0; // head 1, update 1 -> target 3
        set_bf16(&mut payloads, "layers.0.attention.w_beta.weight", &beta);
        // Sparse trunk MXFP8: raw / qscale quantized to E4M3FN then multiplied back.
        let mut wq = vec![0.0f32; 32 * 32];
        wq[0] = 2.2; // /1 -> 2.25
        wq[32 + 1] = 4.0; // row 1 col 1, /2 -> 2.0*2 = 4.0
        wq[64] = 0.6; // row 2 col 0, /0.25 -> 2.5*0.25 = 0.625
        set_bf16(&mut payloads, "layers.3.attention.wq.weight", &wq);
        let mut wq_scale = vec![1.0f32; 32];
        wq_scale[1] = 2.0;
        wq_scale[2] = 0.25;
        set_f32(
            &mut payloads,
            "layers.3.attention.wq.qscale_weight",
            &wq_scale,
        );
        // MXFP4 expert: interleaved low/high nibbles per byte, UE8M0 scale 127/128.
        let mut w1 = vec![0u8; 64 * 16];
        w1[0] = 0x21; // 0.5, 1.0
        w1[1] = 0x03; // 1.5, 0.0
        w1[16] = 0x01; // row 1: 0.5 * 2.0 = 1.0
        payloads.insert("layers.3.experts.0.w1.weight".into(), w1);
        let mut w1_scale = vec![0u8; 64];
        w1_scale[0] = 127;
        w1_scale[1] = 128;
        payloads.insert("layers.3.experts.0.w1.weight_scale".into(), w1_scale);
        let mut w2 = vec![0u8; 32 * 32];
        w2[0] = 0x11; // 0.5, 0.5
        payloads.insert("layers.3.experts.0.w2.weight".into(), w2);
        let mut w2_scale = vec![0u8; 32 * 2];
        w2_scale[0] = 127;
        payloads.insert("layers.3.experts.0.w2.weight_scale".into(), w2_scale);
        payloads
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-5,
                "index {index}: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn checkpoint_weights_map_shapes_residuals_conv_and_projections() {
        let directory = tempfile::tempdir().unwrap();
        write_checkpoint(directory.path(), &fixture_payloads());
        let manifest = CheckpointManifest::open(directory.path()).unwrap();
        let weights = open(manifest).expect("typed checkpoint weights");
        assert_eq!(weights.geometry().blocks.len(), 3);
        assert!(matches!(weights.layers()[0].mixer, MixerWeights::Gdp(_)));
        assert!(matches!(weights.layers()[1].ffn, FfnWeights::None));
        assert!(matches!(weights.layers()[2].mixer, MixerWeights::Sparse(_)));
        assert!(matches!(weights.layers()[2].ffn, FfnWeights::Moe(_)));
        let connection = &weights.layers()[0].attn_connection;
        assert_close(
            &connection.read,
            &[sigmoid(0.0), sigmoid(1.0), sigmoid(-1.0)],
        );
        assert_close(&connection.write, &[1.0, 1.0, 1.0]);
        for out in 0..3 {
            for input in 0..3 {
                let want = if out == input { 0.95 } else { 0.0 };
                assert!((connection.mix[out * 3 + input] - want).abs() < 1e-6);
            }
        }
        let shortcut = weights.layers()[2].shortcut.as_ref().unwrap();
        assert_close(&shortcut.0, &[0.5, 0.5, 0.5]);
        assert_close(weights.head_read(), &[0.5, 0.5, 0.5]);
        let MixerWeights::Gdp(gdp) = &weights.layers()[0].mixer else {
            unreachable!()
        };
        assert_close(&gdp.a, &[-1.0, -1.0]);
        let q_dim = weights.geometry().q_dim();
        let k_dim = weights.geometry().k_dim();
        assert!((gdp.conv[3 * 4 + 2] - 7.0).abs() < 1e-6);
        assert!((gdp.conv[(q_dim + 18) * 4 + 1] - 9.0).abs() < 1e-6);
        assert!((gdp.conv[(q_dim + k_dim + 33) * 4 + 1] - 5.0).abs() < 1e-6);
        let mut projector = weights.projector();
        let mut x = vec![0.0f32; 32];
        x[0] = 1.0;
        let decay = projector.linear(&gdp.alpha, &x).unwrap();
        assert_close(&decay, &[3.0, 0.0]);
        let mut x2 = x.clone();
        x2[1] = 0.0;
        let beta = projector.linear(&gdp.beta, &x2).unwrap();
        assert_close(&beta, &[1.0, 3.0, 0.0, 4.0, 0.0, 0.0]);
        let MixerWeights::Sparse(sparse) = &weights.layers()[2].mixer else {
            unreachable!()
        };
        let mut x3 = vec![0.0f32; 32];
        x3[0] = 1.0;
        x3[1] = 1.0;
        let wq = projector.linear(&sparse.q, &x3).unwrap();
        assert_close(&wq[..4], &[2.25, 4.0, 0.625, 0.0]);
        let slices = weights.expert_index().slices(0, 0).unwrap();
        let mut expert_x = vec![0.0f32; 32];
        expert_x[0] = 1.0;
        expert_x[1] = 1.0;
        expert_x[2] = 1.0;
        let up = projector
            .expert_slice_linear(&slices.up, 64, 32, &expert_x)
            .unwrap();
        assert_close(&up[..2], &[3.0, 1.0]);
        let mut down_x = vec![0.0f32; 64];
        down_x[0] = 1.0;
        down_x[1] = 1.0;
        let down = projector
            .expert_slice_linear(&slices.down, 32, 64, &down_x)
            .unwrap();
        assert_close(&down[..2], &[1.0, 0.0]);
    }

    #[test]
    fn checkpoint_projection_refuses_non_power_of_two_qscale() {
        let directory = tempfile::tempdir().unwrap();
        let mut payloads = fixture_payloads();
        let mut scales = vec![1.0f32; 32];
        scales[3] = 3.0;
        set_f32(
            &mut payloads,
            "layers.3.attention.wq.qscale_weight",
            &scales,
        );
        write_checkpoint(directory.path(), &payloads);
        let manifest = CheckpointManifest::open(directory.path()).unwrap();
        let weights = open(manifest).expect("open does not read scales");
        let MixerWeights::Sparse(sparse) = &weights.layers()[2].mixer else {
            unreachable!()
        };
        let mut x = vec![0.0f32; 32];
        x[3] = 1.0;
        let error = weights.projector().linear(&sparse.q, &x).unwrap_err();
        assert!(error.describe().contains("qscale"), "{}", error.describe());
    }
}
