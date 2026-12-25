//! Header-only validation of the consolidated NemoChonk checkpoint.
//!
//! Opening a manifest reads JSON and safetensors headers, never weight payloads.
//! Payload access remains ranged and explicit through the shared shard reader.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use crate::family::nemochonk::{
    FfnKind, MixerKind, ModelConfig, MtpConfig, PARAMS_JSON_MAX_BYTES, VisionConfig,
};
use crate::{
    EngError, checkpoint_json::UniqueValue, weights::safetensors_shards::SafetensorsShardReader,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageClass {
    Bf16,
    F32,
    Fp8E4m3,
    PackedMxfp4,
    PackedMxfp4Scale,
}

impl StorageClass {
    fn stored_dtype(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::Fp8E4m3 => "F8_E4M3",
            Self::PackedMxfp4 | Self::PackedMxfp4Scale => "U8",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensor {
    pub shape: Vec<u64>,
    pub storage: StorageClass,
}

struct Inventory {
    entries: BTreeMap<String, ExpectedTensor>,
    limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorFact {
    pub shard: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub byte_len: u64,
    pub storage: StorageClass,
}

#[derive(Debug)]
pub struct CheckpointManifest {
    pub config: ModelConfig,
    pub tensors: BTreeMap<String, TensorFact>,
    pub payload_bytes: u64,
    shards: BTreeMap<String, SafetensorsShardReader>,
    directory: PathBuf,
}

impl CheckpointManifest {
    /// Opens `params.json`, `consolidated.safetensors.index.json`, and every
    /// referenced shard header. No tensor payload is read or memory-mapped.
    pub fn open(directory: &Path) -> Result<Self, EngError> {
        crate::storage_guard::require_local(directory, "model weights")?;
        let params = read_bounded(
            &directory.join("params.json"),
            PARAMS_JSON_MAX_BYTES as u64,
            "params.json",
        )?;
        let config = ModelConfig::from_json(&params)?;
        let index_path = directory.join("consolidated.safetensors.index.json");
        let index = read_bounded(&index_path, 128 << 20, "checkpoint index")?;
        let index_json = serde_json::from_slice::<UniqueValue>(&index)
            .map_err(|e| bad(format!("index JSON: {e}")))?
            .0;
        let weight_map = parse_weight_map(&index)?;
        // One slot beyond the index lets a single missing expected tensor reach
        // `compare_names`, while large bogus external counts still stop early.
        let expected = build_inventory(&config, weight_map.len().saturating_add(1))?;
        compare_names(&expected, &weight_map)?;
        let shard_names: BTreeSet<&str> = weight_map.values().map(String::as_str).collect();
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut payload_bytes = 0u64;
        for shard_name in shard_names {
            let shard = SafetensorsShardReader::open(directory.join(shard_name))?;
            payload_bytes = payload_bytes
                .checked_add(shard.payload_len())
                .ok_or_else(|| bad("checkpoint payload byte count overflows u64"))?;
            for (name, tensor) in shard.tensors() {
                let indexed_shard = weight_map.get(name).ok_or_else(|| {
                    bad(format!(
                        "shard {shard_name:?} contains unindexed tensor {name:?}"
                    ))
                })?;
                if indexed_shard.as_str() != shard_name {
                    return Err(bad(format!(
                        "tensor {name:?} is indexed to {indexed_shard:?}, found in {shard_name:?}"
                    )));
                }
                if tensors.contains_key(name) {
                    return Err(bad(format!(
                        "tensor {name:?} occurs in more than one shard"
                    )));
                }
                let expectation = expected.get(name).ok_or_else(|| {
                    bad(format!(
                        "tensor {name:?} is not in the NemoChonk architecture"
                    ))
                })?;
                if tensor.shape() != expectation.shape.as_slice() {
                    return Err(bad(format!(
                        "tensor {name:?} has shape {:?}, expected {:?}",
                        tensor.shape(),
                        expectation.shape
                    )));
                }
                if tensor.dtype() != expectation.storage.stored_dtype() {
                    return Err(bad(format!(
                        "tensor {name:?} has dtype {}, expected {}",
                        tensor.dtype(),
                        expectation.storage.stored_dtype()
                    )));
                }
                tensors.insert(
                    name.to_owned(),
                    TensorFact {
                        shard: shard_name.to_owned(),
                        shape: tensor.shape().to_vec(),
                        dtype: tensor.dtype().to_owned(),
                        byte_len: tensor.byte_len(),
                        storage: expectation.storage,
                    },
                );
            }
            shards.insert(shard_name.to_owned(), shard);
        }
        for (name, shard) in &weight_map {
            let fact = tensors.get(name).ok_or_else(|| {
                bad(format!(
                    "index tensor {name:?} is missing from shard {shard:?}"
                ))
            })?;
            if fact.shard.as_str() != shard.as_str() {
                return Err(bad(format!(
                    "tensor {name:?} has inconsistent shard ownership"
                )));
            }
        }
        if let Some(metadata) = index_json.get("metadata") {
            let metadata = metadata
                .as_object()
                .ok_or_else(|| bad("index metadata must be an object"))?;
            if let Some(value) = metadata.get("total_size") {
                let total = value.as_u64().ok_or_else(|| {
                    bad("index metadata.total_size must be a nonnegative integer")
                })?;
                if total != payload_bytes {
                    return Err(bad(format!(
                        "index total_size {total} differs from shard payload bytes {payload_bytes}"
                    )));
                }
            }
        }
        Ok(Self {
            config,
            tensors,
            payload_bytes,
            shards,
            directory: directory.to_owned(),
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorFact> {
        self.tensors.get(name)
    }

    /// Reads one explicitly requested tensor. Callers must budget its allocation. Opening
    /// and validating a manifest never calls this method.
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>, EngError> {
        let fact = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("unknown tensor {name:?}")))?;
        let shard = self
            .shards
            .get_mut(&fact.shard)
            .ok_or_else(|| bad("tensor shard is not open"))?;
        shard.read_tensor(name)
    }

    pub fn read_tensor_range_into(
        &mut self,
        name: &str,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<(), EngError> {
        let fact = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("unknown tensor {name:?}")))?;
        let shard = self
            .shards
            .get_mut(&fact.shard)
            .ok_or_else(|| bad("tensor shard is not open"))?;
        shard.read_tensor_range_into(name, offset, bytes)
    }

    pub fn read_tensor_range(
        &mut self,
        name: &str,
        offset: u64,
        length: usize,
    ) -> Result<Vec<u8>, EngError> {
        let fact = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("unknown tensor {name:?}")))?;
        let shard = self
            .shards
            .get_mut(&fact.shard)
            .ok_or_else(|| bad("tensor shard is not open"))?;
        shard.read_tensor_range(name, offset, length)
    }

    /// The shard files this manifest opened, in deterministic name order.
    pub fn shard_paths(&self) -> Vec<PathBuf> {
        self.shards
            .keys()
            .filter_map(|shard| self.shard_path(shard))
            .collect()
    }

    pub fn shard_path(&self, shard: &str) -> Option<PathBuf> {
        self.shards
            .contains_key(shard)
            .then(|| self.directory.join(shard))
    }
}

fn bad(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("NemoChonk checkpoint: {}", message.into()))
}

fn read_bounded(path: &Path, limit: u64, what: &str) -> Result<Vec<u8>, EngError> {
    let len = fs::metadata(path)
        .map_err(|e| bad(format!("read {what} metadata: {e}")))?
        .len();
    if len > limit {
        return Err(EngError::MemoryPlan(format!(
            "{what} is {len} bytes, limit is {limit}"
        )));
    }
    fs::read(path).map_err(|e| bad(format!("read {what}: {e}")))
}

fn parse_weight_map(bytes: &[u8]) -> Result<BTreeMap<String, String>, EngError> {
    let root = serde_json::from_slice::<UniqueValue>(bytes)
        .map_err(|e| bad(format!("index JSON: {e}")))?
        .0;
    let map = root
        .get("weight_map")
        .and_then(|v| v.as_object())
        .filter(|m| !m.is_empty())
        .ok_or_else(|| bad("index requires a nonempty weight_map"))?;
    let mut result = BTreeMap::new();
    for (name, shard) in map {
        let shard = shard
            .as_str()
            .ok_or_else(|| bad(format!("tensor {name:?} shard is not a string")))?;
        if name.is_empty()
            || shard.is_empty()
            || !shard.ends_with(".safetensors")
            || shard.contains(['/', '\\'])
            || shard.bytes().any(|b| b.is_ascii_control())
        {
            return Err(bad(format!(
                "invalid tensor/shard name {name:?}/ {shard:?}"
            )));
        }
        result.insert(name.clone(), shard.to_owned());
    }
    Ok(result)
}

fn compare_names(
    expected: &BTreeMap<String, ExpectedTensor>,
    actual: &BTreeMap<String, String>,
) -> Result<(), EngError> {
    let missing: Vec<_> = expected
        .keys()
        .filter(|name| !actual.contains_key(name.as_str()))
        .take(8)
        .collect();
    let extra: Vec<_> = actual
        .keys()
        .filter(|name| !expected.contains_key(name.as_str()))
        .take(8)
        .collect();
    if !missing.is_empty() || !extra.is_empty() || expected.len() != actual.len() {
        return Err(bad(format!(
            "tensor inventory differs: missing {missing:?}, extra {extra:?}; expected {}, found {}",
            expected.len(),
            actual.len()
        )));
    }
    Ok(())
}

fn insert(
    map: &mut Inventory,
    name: String,
    shape: &[u64],
    storage: StorageClass,
) -> Result<(), EngError> {
    if map.entries.len() >= map.limit {
        return Err(bad("checkpoint index budget exceeded"));
    }
    if shape.contains(&0)
        || shape
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b))
            .is_none()
    {
        return Err(bad(format!(
            "invalid expected shape {shape:?} for {name:?}"
        )));
    }
    if map
        .entries
        .insert(
            name.clone(),
            ExpectedTensor {
                shape: shape.to_vec(),
                storage,
            },
        )
        .is_some()
    {
        return Err(bad(format!("duplicate expected tensor {name:?}")));
    }
    Ok(())
}

fn product<T: Copy + TryInto<u64>>(values: &[T], what: &str) -> Result<u64, EngError> {
    values.iter().try_fold(1u64, |total, &value| {
        let value = value
            .try_into()
            .map_err(|_| bad(format!("{what} exceeds u64")))?;
        total
            .checked_mul(value)
            .ok_or_else(|| bad(format!("{what} overflows u64")))
    })
}

fn div_exact(value: u64, divisor: u64, what: &str) -> Result<u64, EngError> {
    value
        .checked_div(divisor)
        .filter(|_| value.is_multiple_of(divisor))
        .ok_or_else(|| {
            bad(format!(
                "{what}: divisible by {divisor} required; got {value}"
            ))
        })
}

fn bf16(map: &mut Inventory, name: String, shape: &[u64]) -> Result<(), EngError> {
    insert(map, name, shape, StorageClass::Bf16)
}

fn f32(map: &mut Inventory, name: String, shape: &[u64]) -> Result<(), EngError> {
    insert(map, name, shape, StorageClass::F32)
}

fn build_inventory(
    config: &ModelConfig,
    limit: usize,
) -> Result<BTreeMap<String, ExpectedTensor>, EngError> {
    let mut map = Inventory {
        entries: BTreeMap::new(),
        limit,
    };
    let d = config.dim as u64;
    let h = config.hidden_dim as u64;
    let vocab = config.vocab_size as u64;
    bf16(&mut map, "tok_embeddings.weight".into(), &[vocab, d])?;
    bf16(&mut map, "norm.weight".into(), &[d])?;
    if config.tied_embeddings {
        return Err(bad(
            "tied embeddings are not supported by this consolidated loader",
        ));
    }
    bf16(&mut map, "output.weight".into(), &[vocab, d])?;
    bf16(&mut map, "wide_residual_readout.read_logit".into(), &[3])?;

    for block in &config.blocks {
        let layer = block.mixer_tensor_layer;
        let p = format!("layers.{layer}");
        bf16(&mut map, format!("{p}.attention_norm.weight"), &[d])?;
        connection(&mut map, &format!("{p}.attention_connection"))?;
        match block.mixer {
            MixerKind::Gdp => gdp_tensors(&mut map, config, &p)?,
            MixerKind::SparseAttention => {
                attention_tensors(&mut map, config, &p, block.has_own_indexer())?
            }
        }
        match block.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                let f = block
                    .ffn_tensor_layer
                    .ok_or_else(|| bad("dense FFN has no tensor sublayer"))?;
                let p = format!("layers.{f}");
                bf16(&mut map, format!("{p}.ffn_norm.weight"), &[d])?;
                connection(&mut map, &format!("{p}.ffn_connection"))?;
                bf16(&mut map, format!("{p}.ffn.ffn.w1.weight"), &[h, d])?;
                bf16(&mut map, format!("{p}.ffn.ffn.w2.weight"), &[d, h])?;
                f32(
                    &mut map,
                    format!("{p}.ffn.ffn.w1.qscale_weight"),
                    &[h, div_exact(d, 32, "dense FFN w1 scale input")?],
                )?;
                f32(
                    &mut map,
                    format!("{p}.ffn.ffn.w2.qscale_weight"),
                    &[d, div_exact(h, 32, "dense FFN w2 scale input")?],
                )?;
            }
            FfnKind::Moe => moe_tensors(&mut map, config, &p)?,
        }
    }
    if let Some(vision) = &config.vision {
        vision_tensors(&mut map, config, vision)?;
    }
    if let Some(mtp) = &config.mtp {
        mtp_tensors(&mut map, config, mtp)?;
    }
    Ok(map.entries)
}

fn connection(map: &mut Inventory, p: &str) -> Result<(), EngError> {
    bf16(map, format!("{p}.reader.read_logit"), &[3])?;
    bf16(map, format!("{p}.writer.write_logit"), &[3])?;
    bf16(map, format!("{p}.writer.discount.retention_logit"), &[3])
}

fn gdp_tensors(map: &mut Inventory, c: &ModelConfig, p: &str) -> Result<(), EngError> {
    let d = c.dim as u64;
    let g = &c.gdp;
    // GDP's K/V projections carry three planes per head. The output
    // projection consumes the 24 * 64 value plane (1536 in the preview),
    // while K uses 24 * 128 * 3 and V uses 24 * 64 * 3.
    let qk = product(&[g.qk_heads, g.qk_head_dim, 3], "GDP K projection")?;
    let v = product(&[g.v_heads, g.v_head_dim, 3], "GDP V projection")?;
    let output = product(&[g.v_heads, g.v_head_dim], "GDP output projection")?;
    let beta = product(&[g.householders, g.qk_heads], "GDP beta projection")?;
    let taps = g.conv_kernel_size as u64;
    for (name, shape) in [
        ("attention.wq.weight", vec![d, d]),
        ("attention.wk.weight", vec![qk, d]),
        ("attention.wv.weight", vec![v, d]),
        ("attention.wo.weight", vec![d, output]),
        ("attention.wo_gate.weight", vec![output, d]),
        ("attention.q_conv1d.weight", vec![d, taps]),
        ("attention.k_conv1d.weight", vec![qk, taps]),
        ("attention.v_conv1d.weight", vec![v, taps]),
        ("attention.o_norm.weight", vec![output]),
        ("attention.w_decay.weight", vec![g.qk_heads as u64, d]),
        ("attention.w_beta.weight", vec![beta, d]),
        ("attention.decay.A_log", vec![g.qk_heads as u64]),
        ("attention.decay.dt_bias", vec![g.qk_heads as u64]),
    ] {
        bf16(map, format!("{p}.{name}"), &shape)?;
    }
    Ok(())
}

fn attention_tensors(
    map: &mut Inventory,
    c: &ModelConfig,
    p: &str,
    indexer: bool,
) -> Result<(), EngError> {
    let d = c.dim as u64;
    let q = product(&[c.heads, c.head_dim], "attention query projection")?;
    let kv = product(&[c.kv_heads, c.head_dim], "attention KV projection")?;
    // The preview uses 16 query heads of dimension 256, hence q=4096.
    for (name, shape) in [
        ("attention.wq.weight", vec![q, d]),
        ("attention.wk.weight", vec![kv, d]),
        ("attention.wv.weight", vec![kv, d]),
        ("attention.wo.weight", vec![d, q]),
    ] {
        bf16(map, format!("{p}.{name}"), &shape)?;
        let scale_input = div_exact(
            shape[1],
            32,
            &format!("{p}.{name} quantization scale input"),
        )?;
        f32(
            map,
            format!("{p}.{}.qscale_weight", name.trim_end_matches(".weight")),
            &[shape[0], scale_input],
        )?;
    }
    if indexer {
        let di = &c.dsa;
        let id = di.head_dim as u64;
        let iq = product(&[di.heads, di.head_dim], "DSA indexer query projection")?;
        for (name, shape) in [
            ("attention.indexer.wq_b.weight", vec![iq, d]),
            ("attention.indexer.wk.weight", vec![id, d]),
            (
                "attention.indexer.weights_proj.weight",
                vec![di.heads as u64, d],
            ),
            ("attention.indexer.q_input_norm.weight", vec![d]),
            ("attention.indexer.q_input_norm.bias", vec![d]),
            ("attention.indexer.k_norm.weight", vec![id]),
            ("attention.indexer.k_norm.bias", vec![id]),
        ] {
            bf16(map, format!("{p}.{name}"), &shape)?;
        }
        f32(
            map,
            format!("{p}.attention.indexer.wq_b.qscale_weight"),
            &[iq, div_exact(d, 32, "DSA indexer scale input")?],
        )?;
    }
    Ok(())
}

fn moe_tensors(map: &mut Inventory, c: &ModelConfig, p: &str) -> Result<(), EngError> {
    let d = c.dim as u64;
    let m = &c.moe;
    let e = m.expert_hidden_dim as u64;
    let l = m.latent_dim as u64;
    bf16(map, format!("{p}.ffn_norm.weight"), &[d])?;
    connection(map, &format!("{p}.ffn_connection"))?;
    bf16(map, format!("{p}.gate.weight"), &[m.experts as u64, d])?;
    f32(map, format!("{p}.router_biases"), &[m.experts as u64])?;
    bf16(map, format!("{p}.routed_expert_up_proj.weight"), &[d, l])?;
    bf16(map, format!("{p}.routed_expert_down_proj.weight"), &[l, d])?;
    bf16(map, format!("{p}.routed_expert_norm.weight"), &[l])?;
    bf16(map, format!("{p}.shortcut_moe_pre_norm.weight"), &[d])?;
    bf16(map, format!("{p}.shortcut_moe_reader.read_logit"), &[3])?;
    for (name, shape) in [
        ("shared_experts.w1.weight", vec![e, d]),
        ("shared_experts.w2.weight", vec![d, e]),
    ] {
        bf16(map, format!("{p}.{name}"), &shape)?;
        let scale_input = div_exact(
            shape[1],
            32,
            &format!("{p}.{name} quantization scale input"),
        )?;
        f32(
            map,
            format!("{p}.{}.qscale_weight", name.trim_end_matches(".weight")),
            &[shape[0], scale_input],
        )?;
    }
    for expert in 0..m.experts {
        let ep = format!("{p}.experts.{expert}");
        // MXFP4 packs two four-bit values per byte; UE8M0 scales cover 32 values.
        insert(
            map,
            format!("{ep}.w1.weight"),
            &[e, div_exact(l, 2, "packed expert w1 input")?],
            StorageClass::PackedMxfp4,
        )?;
        insert(
            map,
            format!("{ep}.w1.weight_scale"),
            &[e, div_exact(l, 32, "expert w1 scale input")?],
            StorageClass::PackedMxfp4Scale,
        )?;
        insert(
            map,
            format!("{ep}.w2.weight"),
            &[l, div_exact(e, 2, "packed expert w2 input")?],
            StorageClass::PackedMxfp4,
        )?;
        insert(
            map,
            format!("{ep}.w2.weight_scale"),
            &[l, div_exact(e, 32, "expert w2 scale input")?],
            StorageClass::PackedMxfp4Scale,
        )?;
    }
    Ok(())
}

fn vision_tensors(map: &mut Inventory, c: &ModelConfig, v: &VisionConfig) -> Result<(), EngError> {
    let d = v.hidden_size as u64;
    let h = v.intermediate_size as u64;
    bf16(map, "vision_encoder.ln_pre.weight".into(), &[d])?;
    bf16(
        map,
        "vision_encoder.patch_conv.weight".into(),
        &[
            d,
            v.channels as u64,
            v.patch_size as u64,
            v.patch_size as u64,
        ],
    )?;
    for layer in 0..v.layers {
        let p = format!("vision_encoder.transformer.layers.{layer}");
        bf16(map, format!("{p}.attention_norm.weight"), &[d])?;
        bf16(map, format!("{p}.ffn_norm.weight"), &[d])?;
        for name in ["wq", "wk", "wv", "wo"] {
            bf16(map, format!("{p}.attention.{name}.weight"), &[d, d])?;
        }
        bf16(map, format!("{p}.feed_forward.w1.weight"), &[h, d])?;
        bf16(map, format!("{p}.feed_forward.w2.weight"), &[d, h])?;
        bf16(map, format!("{p}.feed_forward.w3.weight"), &[h, d])?;
    }
    let merge = v.spatial_merge_size as u64;
    let merged = product(&[d, merge, merge], "vision spatial merge")?;
    bf16(
        map,
        "patch_merger.merging_layer.weight".into(),
        &[d, merged],
    )?;
    bf16(map, "pre_mm_projector_norm.weight".into(), &[d])?;
    bf16(
        map,
        "vision_language_adapter.w_in.weight".into(),
        &[c.dim as u64, d],
    )?;
    bf16(
        map,
        "vision_language_adapter.w_out.weight".into(),
        &[c.dim as u64, c.dim as u64],
    )?;
    Ok(())
}

fn mtp_tensors(map: &mut Inventory, c: &ModelConfig, mtp: &MtpConfig) -> Result<(), EngError> {
    let d = c.dim as u64;
    for name in ["mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"] {
        bf16(map, name.into(), &[d])?;
    }
    let twice_d = product(&[d, 2], "MTP linear input")?;
    bf16(map, "mtp_linear.weight".into(), &[d, twice_d])?;
    f32(
        map,
        "mtp_linear.qscale_weight".into(),
        &[d, div_exact(twice_d, 32, "MTP linear scale input")?],
    )?;
    for layer in 0..mtp.layers {
        let p = format!("mtp_layers.{layer}");
        bf16(map, format!("{p}.attention_norm.weight"), &[d])?;
        attention_tensors(map, c, &p, true)?;
        // MTP uses the MoE tensors but not the main block's residual
        // connection/readout tensors, which are absent in the checkpoint.
        let m = &c.moe;
        let e = m.expert_hidden_dim as u64;
        let l = m.latent_dim as u64;
        bf16(map, format!("{p}.ffn_norm.weight"), &[d])?;
        bf16(map, format!("{p}.gate.weight"), &[m.experts as u64, d])?;
        f32(map, format!("{p}.router_biases"), &[m.experts as u64])?;
        bf16(map, format!("{p}.routed_expert_up_proj.weight"), &[d, l])?;
        bf16(map, format!("{p}.routed_expert_down_proj.weight"), &[l, d])?;
        bf16(map, format!("{p}.routed_expert_norm.weight"), &[l])?;
        bf16(map, format!("{p}.shortcut_moe_pre_norm.weight"), &[d])?;
        for (name, shape) in [
            ("shared_experts.w1.weight", vec![e, d]),
            ("shared_experts.w2.weight", vec![d, e]),
        ] {
            bf16(map, format!("{p}.{name}"), &shape)?;
            let scale_input = div_exact(
                shape[1],
                32,
                &format!("{p}.{name} quantization scale input"),
            )?;
            f32(
                map,
                format!("{p}.{}.qscale_weight", name.trim_end_matches(".weight")),
                &[shape[0], scale_input],
            )?;
        }
        for expert in 0..m.experts {
            let ep = format!("{p}.experts.{expert}");
            insert(
                map,
                format!("{ep}.w1.weight"),
                &[e, div_exact(l, 2, "packed expert w1 input")?],
                StorageClass::PackedMxfp4,
            )?;
            insert(
                map,
                format!("{ep}.w1.weight_scale"),
                &[e, div_exact(l, 32, "expert w1 scale input")?],
                StorageClass::PackedMxfp4Scale,
            )?;
            insert(
                map,
                format!("{ep}.w2.weight"),
                &[l, div_exact(e, 2, "packed expert w2 input")?],
                StorageClass::PackedMxfp4,
            )?;
            insert(
                map,
                format!("{ep}.w2.weight_scale"),
                &[l, div_exact(e, 32, "expert w2 scale input")?],
                StorageClass::PackedMxfp4Scale,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn expected_for_tests(
    config: &ModelConfig,
) -> Result<BTreeMap<String, ExpectedTensor>, EngError> {
    build_inventory(config, usize::MAX)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::Write;

    fn expected_tensors(
        config: &ModelConfig,
    ) -> Result<BTreeMap<String, ExpectedTensor>, EngError> {
        build_inventory(config, usize::MAX)
    }

    fn tiny_config() -> Value {
        json!({
            "dim": 32, "n_layers": 2, "head_dim": 2, "hidden_dim": 64,
            "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 16, "tied_embeddings": false,
            "max_position_embeddings": 32, "hybrid_layer_pattern": "M-",
            "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
            "dsa": {"topk": 2, "n_heads": 1, "head_dim": 2, "rope_head_dim": 0,
                "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-6,
                "sharing": "off,off", "fp8_indexer": true, "fp8_kv_cache": true},
            "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "num_experts": 2, "num_experts_per_tok": 1,
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 64, "num_shared_experts": 1,
                "expert_latent_dim": 32, "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
                "router_bias_space": "score"},
            "gdp": {"n_qk_heads": 1, "n_v_heads": 1, "qk_head_dim": 32, "v_head_dim": 32,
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

    fn parse_modified(mutate: impl FnOnce(&mut Value)) -> ModelConfig {
        let mut value = tiny_config();
        mutate(&mut value);
        ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap()
    }

    fn assert_geometry_error(config: &ModelConfig, expected: &str) {
        let error = expected_tensors(config).unwrap_err();
        assert!(
            error.describe().contains(expected),
            "expected {expected:?}, got {}",
            error.describe()
        );
    }

    fn write_shard(path: &Path, entries: &[(String, String, Vec<u64>)]) {
        let mut object = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape) in entries {
            let width = match dtype.as_str() {
                "BF16" => 2,
                "F32" => 4,
                "U8" | "F8_E4M3" => 1,
                _ => panic!(),
            };
            let len = shape.iter().product::<u64>() as usize * width;
            object.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len]}),
            );
            payload.resize(payload.len() + len, 0);
            offset += len;
        }
        let header = serde_json::to_vec(&Value::Object(object)).unwrap();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&payload).unwrap();
    }

    fn write_tiny_checkpoint(
        directory: &Path,
        mutate: impl FnOnce(&mut BTreeMap<String, ExpectedTensor>),
    ) {
        write_checkpoint(directory, &tiny_config(), mutate);
    }

    /// Writes a tiny valid consolidated checkpoint for admission planner tests.
    pub(crate) fn write_admission_fixture(directory: &Path) {
        let mut config = tiny_config();
        config["n_layers"] = json!(5);
        config["hybrid_layer_pattern"] = json!(concat!("M", "-M*E"));
        config["dsa"]["sharing"] = json!("off,off,off,full,off");
        config["head_dim"] = json!(32);
        config["n_heads"] = json!(1);
        config["n_kv_heads"] = json!(1);
        config["gdp"]["n_qk_heads"] = json!(2);
        config["gdp"]["n_v_heads"] = json!(2);
        config["gdp"]["qk_head_dim"] = json!(16);
        config["gdp"]["v_head_dim"] = json!(16);
        write_checkpoint(directory, &config, |_| {});
    }

    fn write_checkpoint(
        directory: &Path,
        config_value: &Value,
        mutate: impl FnOnce(&mut BTreeMap<String, ExpectedTensor>),
    ) {
        let config = ModelConfig::from_json(&serde_json::to_vec(config_value).unwrap()).unwrap();
        let mut expected = expected_tensors(&config).unwrap();
        mutate(&mut expected);
        fs::write(
            directory.join("params.json"),
            serde_json::to_vec(config_value).unwrap(),
        )
        .unwrap();
        let mut routes = serde_json::Map::new();
        let mut entries = Vec::new();
        let mut total = 0u64;
        for (name, expectation) in &expected {
            routes.insert(name.clone(), json!("tiny.safetensors"));
            let dtype = expectation.storage.stored_dtype();
            let len = expectation.shape.iter().product::<u64>()
                * match dtype {
                    "BF16" => 2,
                    "F32" => 4,
                    _ => 1,
                };
            total += len;
            entries.push((name.clone(), dtype.to_owned(), expectation.shape.clone()));
        }
        write_shard(&directory.join("tiny.safetensors"), &entries);
        fs::write(
            directory.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&json!({"metadata": {"total_size": total}, "weight_map": routes}))
                .unwrap(),
        )
        .unwrap();
    }

    fn open_modified_error(mutate: impl FnOnce(&mut Value)) -> EngError {
        open_modified_error_from(tiny_config(), mutate)
    }

    fn open_modified_error_from(base: Value, mutate: impl FnOnce(&mut Value)) -> EngError {
        let directory = tempfile::tempdir().unwrap();
        write_checkpoint(directory.path(), &base, |_| {});
        let mut value = base;
        mutate(&mut value);
        fs::write(
            directory.path().join("params.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        CheckpointManifest::open(directory.path()).unwrap_err()
    }

    #[test]
    fn synthetic_manifest_validates_and_reads_only_requested_payload() {
        let directory = tempfile::tempdir().unwrap();
        write_tiny_checkpoint(directory.path(), |_| {});
        let mut manifest = CheckpointManifest::open(directory.path()).unwrap();
        assert_eq!(manifest.config.dim, 32);
        assert_eq!(
            manifest.tensors.len(),
            expected_tensors(&manifest.config).unwrap().len()
        );
        let name = "tok_embeddings.weight";
        let len = manifest.tensor(name).unwrap().byte_len;
        assert_eq!(manifest.read_tensor_range(name, 1, 2).unwrap(), vec![0, 0]);
        assert_eq!(manifest.read_tensor(name).unwrap().len(), len as usize);
        assert!(manifest.read_tensor_range(name, len - 1, 2).is_err());
    }

    #[test]
    fn synthetic_manifest_rejects_wrong_shape_dtype_and_missing_tensor() {
        let directory = tempfile::tempdir().unwrap();
        write_tiny_checkpoint(directory.path(), |map| {
            map.get_mut("norm.weight").unwrap().shape = vec![5];
        });
        let error = CheckpointManifest::open(directory.path()).unwrap_err();
        assert!(error.describe().contains("shape"), "{}", error.describe());
        let directory = tempfile::tempdir().unwrap();
        write_tiny_checkpoint(directory.path(), |map| {
            map.remove("norm.weight");
        });
        let error = CheckpointManifest::open(directory.path()).unwrap_err();
        assert!(
            error.describe().contains("tensor inventory differs")
                && error.describe().contains("norm.weight"),
            "{}",
            error.describe()
        );
    }

    #[test]
    fn synthetic_manifest_rejects_wrong_dtype_and_cross_shard_ownership() {
        let directory = tempfile::tempdir().unwrap();
        write_tiny_checkpoint(directory.path(), |map| {
            map.get_mut("norm.weight").unwrap().storage = StorageClass::F32;
        });
        let error = CheckpointManifest::open(directory.path()).unwrap_err();
        assert!(error.describe().contains("dtype"), "{}", error.describe());

        let directory = tempfile::tempdir().unwrap();
        write_tiny_checkpoint(directory.path(), |_| {});
        let config = ModelConfig::from_json(&serde_json::to_vec(&tiny_config()).unwrap()).unwrap();
        let expected = expected_tensors(&config).unwrap();
        let (name, expectation) = expected.iter().next().unwrap();
        write_shard(
            &directory.path().join("other.safetensors"),
            &[(
                name.clone(),
                expectation.storage.stored_dtype().to_owned(),
                expectation.shape.clone(),
            )],
        );
        let index_path = directory.path().join("consolidated.safetensors.index.json");
        let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        index["weight_map"][name.as_str()] = json!("other.safetensors");
        fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        // `other` sorts before `tiny`, so the original copy is encountered
        // after the indexed copy and must be rejected as cross-shard ownership,
        // rather than being accepted as a duplicate or silently ignored.
        let error = CheckpointManifest::open(directory.path()).unwrap_err();
        assert!(
            error.describe().contains("found in"),
            "{}",
            error.describe()
        );
    }

    #[test]
    fn inventory_rejects_overflowing_external_geometry() {
        let error = open_modified_error(|value| {
            value["gdp"]["n_qk_heads"] = json!(usize::MAX);
            value["gdp"]["n_v_heads"] = json!(usize::MAX);
            value["gdp"]["qk_head_dim"] = json!(usize::MAX);
        });
        assert!(
            error.describe().contains("overflows u64"),
            "{}",
            error.describe()
        );

        let mut base = tiny_config();
        base["hybrid_layer_pattern"] = json!("ME");
        let error = open_modified_error_from(base, |value| {
            value["moe"]["num_experts"] = json!(10_000);
        });
        assert!(
            error.describe().contains("checkpoint index budget"),
            "{}",
            error.describe()
        );

        let mut base = tiny_config();
        base["vision_encoder"] = json!({
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 1,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
            "hidden_size": 32, "num_channels": 3, "image_size": 32,
            "max_image_size": 32, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        });
        let error = open_modified_error_from(base, |value| {
            value["vision_encoder"]["num_hidden_layers"] = json!(10_000);
        });
        assert!(
            error.describe().contains("checkpoint index budget"),
            "{}",
            error.describe()
        );

        let mut base = tiny_config();
        base["n_heads"] = json!(16);
        let dsa = base["dsa"].clone();
        base["mtp"] = json!({
            "n_layers": 1, "depth": 1, "target_activation_layers": "-1",
            "norm_strategy": "megatron", "is_moe": true, "shortcut_moe": true,
            "dsa": dsa
        });
        let error = open_modified_error_from(base, |value| {
            value["mtp"]["n_layers"] = json!(10_000);
        });
        assert!(
            error.describe().contains("checkpoint index budget"),
            "{}",
            error.describe()
        );
    }

    #[test]
    fn inventory_rejects_non_divisible_quantization_geometry() {
        let error = open_modified_error(|value| value["hidden_dim"] = json!(33));
        assert!(
            error.describe().contains("divisible by 32"),
            "{}",
            error.describe()
        );

        let attention = parse_modified(|value| {
            value["hybrid_layer_pattern"] = json!("*-");
            value["dsa"]["sharing"] = json!("full,off");
            value["n_heads"] = json!(33);
            value["head_dim"] = json!(1);
        });
        assert_geometry_error(&attention, "divisible by 32");

        let packed = parse_modified(|value| {
            value["hybrid_layer_pattern"] = json!("ME");
            value["moe"]["expert_latent_dim"] = json!(33);
        });
        assert_geometry_error(&packed, "divisible");

        let expert_scales = parse_modified(|value| {
            value["hybrid_layer_pattern"] = json!("ME");
            value["moe"]["expert_hidden_dim"] = json!(33);
        });
        assert_geometry_error(&expert_scales, "divisible by 32");
    }

    #[test]
    fn pinned_inventory_matches_every_generated_expectation() {
        let Some(root) = crate::test_paths::or_skip("NEMOCHONK_REFERENCE_DIR") else {
            return;
        };
        let (Some(params), Some(inventory)) = (
            crate::family::nemochonk::pinned_bytes(&root.join("params.json")),
            crate::family::nemochonk::pinned_bytes(&root.join("tensor-inventory.json")),
        ) else {
            return;
        };
        let config = ModelConfig::from_json(&params).unwrap();
        let expected = expected_tensors(&config).unwrap();
        let actual: Vec<Value> = serde_json::from_slice(&inventory).unwrap();
        assert_eq!(expected.len(), 60_861);
        assert_eq!(actual.len(), expected.len());
        let mut seen = BTreeSet::new();
        for row in actual {
            let name = row["name"].as_str().unwrap();
            assert!(seen.insert(name.to_owned()), "duplicate {name}");
            let expectation = expected
                .get(name)
                .unwrap_or_else(|| panic!("unexpected {name}"));
            let shape: Vec<u64> = serde_json::from_value(row["shape"].clone()).unwrap();
            assert_eq!(&shape, &expectation.shape, "{name}");
            assert_eq!(
                row["dtype"].as_str().unwrap(),
                expectation.storage.stored_dtype(),
                "{name}"
            );
        }
        for name in expected.keys() {
            assert!(seen.contains(name), "missing {name}");
        }
    }
}
