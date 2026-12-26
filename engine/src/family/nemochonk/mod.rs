//! Native Mistral 5 Nano / NemoChonk architecture descriptors.
//!
//! `BlockSpec` describes checkpoint sublayers. It does not turn the preview into an ordinary
//! transformer with 72 attention layers. The host F32 step and GGUF serving registration live in
//! `backend`, `checkpoint`, `checkpoint_weights`, `gguf`, `step`, `weights`, and `serve`.

pub(crate) mod backend;
pub(crate) mod checkpoint;
pub(crate) mod checkpoint_projector;
pub(crate) mod checkpoint_weights;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod cuda_step;
pub(crate) mod gguf;
pub(crate) mod project;
pub(crate) mod serve;
pub(crate) mod step;
pub(crate) mod weights;
pub use crate::tokenizer::tekken::{SpecialMode, TekkenTokenizer};
pub use checkpoint::{CheckpointManifest, ExpectedTensor, StorageClass, TensorFact};
pub use gguf::{DOCUMENTED_GGUF_SEQUENCE_TOKENS, GgufManifest, GgufTensorFact};

use crate::{EngError, checkpoint_json::UniqueValue};

/// Fifi's family identifier for this architecture.
pub const FAMILY: &str = "nemochonk";
/// The `general.architecture` value used by the native GGUF conversion.
pub const ARCHITECTURE: &str = "nemochonk";
/// The Hugging Face model whose consolidated checkpoint is the reference.
pub const MODEL_ID: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
/// The resolved revision used for the architecture reconnaissance.
pub const CHECKPOINT_REVISION: &str = "734979ee6f2e51b194a223139ce58b00f7a6dde2";
/// The resolved revision of the separate AtomicChat GGUF conversion.
pub const GGUF_REVISION: &str = "33135485d074dfb14ae97e65f0c42b35b320fa89";
/// Maximum consolidated `params.json` bytes accepted by the direct parser.
pub(crate) const PARAMS_JSON_MAX_BYTES: usize = 4 << 20;
/// Maximum declared sublayers accepted before building an inventory.
const MAX_SUBLAYERS: usize = 4_096;

/// The consolidated preview's hybrid sublayer pattern.
pub(crate) const PREVIEW_PATTERN: &str = concat!(
    "M",
    "-",
    "M-",
    "M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM",
    "-M-"
);
/// DSA ownership for each consolidated preview sublayer.
pub(crate) const PREVIEW_SHARING: &str = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";

/// The operation performed by a mixer sublayer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated DeltaProduct recurrent linear attention.
    Gdp,
    /// Sparse multi-query attention with a DSA indexer.
    SparseAttention,
}

/// The feed-forward operation attached to a mixer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

/// How a sparse-attention block obtains its DSA index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsaSharing {
    /// No DSA index is declared for this sublayer.
    Off,
    /// This block owns an indexer.
    Full,
    /// This block reuses the most recent full indexer.
    Shared,
}

/// One decoder block and its exact checkpoint-sublayer mapping.
///
/// MoE tensors are stored on the mixer sublayer, while a dense FFN has its
/// tensors on the following `-` sublayer.  Keeping both indices explicit
/// prevents a loader from silently shifting the expert bank by one layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub block: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer_tensor_layer: usize,
    pub ffn_tensor_layer: Option<usize>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub dsa: DsaSharing,
    /// Block owning the indexer for `dsa == Shared`.
    pub dsa_source: Option<usize>,
}

impl BlockSpec {
    pub fn has_own_indexer(&self) -> bool {
        self.mixer == MixerKind::SparseAttention && self.dsa == DsaSharing::Full
    }

    pub fn uses_sparse_attention(&self) -> bool {
        self.mixer == MixerKind::SparseAttention && self.dsa != DsaSharing::Off
    }
}

/// Parse the checkpoint's hybrid pattern and DSA sharing declaration.
///
/// `sublayer_count` is `params.json`'s `n_layers` (72 for the preview), not the number of decoder
/// blocks (40). The optional sharing list has one comma-separated entry per sublayer. `full` owns
/// an indexer, `shared` refers to the latest preceding `full` attention block, and `off` declares
/// no DSA index. The parser records `off` rather than silently substituting dense attention.
/// Execution policy must refuse that unsupported mode.
pub fn parse_hybrid_pattern(
    pattern: &str,
    sublayer_count: usize,
    sharing: Option<&str>,
) -> Result<Vec<BlockSpec>, EngError> {
    if sublayer_count > MAX_SUBLAYERS || pattern.len() > MAX_SUBLAYERS {
        return Err(EngError::Checkpoint(format!(
            "hybrid_layer_pattern or sublayer count exceeds {MAX_SUBLAYERS}"
        )));
    }
    let symbols: Vec<char> = pattern.chars().collect();
    if symbols.len() != sublayer_count {
        return Err(EngError::Checkpoint(format!(
            "hybrid_layer_pattern has {} sublayers, expected {sublayer_count}",
            symbols.len()
        )));
    }
    let sharing = match sharing {
        Some(raw) => {
            if raw.len() > sublayer_count.saturating_mul(7).saturating_sub(1) {
                return Err(EngError::Checkpoint(
                    "dsa.sharing entries exceed their declared length".into(),
                ));
            }
            let entries: Vec<&str> = raw.split(',').collect();
            if entries.len() != sublayer_count {
                return Err(EngError::Checkpoint(format!(
                    "dsa.sharing has {} entries, expected {sublayer_count}",
                    entries.len()
                )));
            }
            Some(entries)
        }
        None => None,
    };

    let mut blocks: Vec<BlockSpec> = Vec::new();
    let mut latest_full_indexer = None;
    for (sublayer, symbol) in symbols.into_iter().enumerate() {
        match symbol {
            'M' | '*' => {
                let mixer = if symbol == 'M' {
                    MixerKind::Gdp
                } else {
                    MixerKind::SparseAttention
                };
                let mode = sharing.as_ref().map_or_else(
                    || {
                        if mixer == MixerKind::SparseAttention {
                            "full"
                        } else {
                            "off"
                        }
                    },
                    |entries| entries[sublayer],
                );
                let dsa = match (mixer, mode) {
                    (MixerKind::Gdp, "off") => DsaSharing::Off,
                    (MixerKind::Gdp, _) => {
                        return Err(EngError::Checkpoint(format!(
                            "GDP sublayer {sublayer} declares DSA sharing {mode:?}"
                        )));
                    }
                    (MixerKind::SparseAttention, "off") => DsaSharing::Off,
                    (MixerKind::SparseAttention, "full") => DsaSharing::Full,
                    (MixerKind::SparseAttention, "shared") => DsaSharing::Shared,
                    (MixerKind::SparseAttention, _) => {
                        return Err(EngError::Checkpoint(format!(
                            "unknown DSA sharing mode {mode:?} at sublayer {sublayer}"
                        )));
                    }
                };
                let block = blocks.len();
                let dsa_source = if dsa == DsaSharing::Shared {
                    Some(latest_full_indexer.ok_or_else(|| {
                        EngError::Checkpoint(format!(
                            "shared DSA indexer at sublayer {sublayer} has no preceding full indexer"
                        ))
                    })?)
                } else {
                    None
                };
                if dsa == DsaSharing::Full {
                    latest_full_indexer = Some(block);
                }
                blocks.push(BlockSpec {
                    block,
                    mixer_sublayer: sublayer,
                    ffn_sublayer: None,
                    mixer_tensor_layer: sublayer,
                    ffn_tensor_layer: None,
                    mixer,
                    ffn: FfnKind::None,
                    dsa,
                    dsa_source,
                });
            }
            '-' | 'E' => {
                if let Some(entries) = sharing.as_ref()
                    && entries[sublayer] != "off"
                {
                    return Err(EngError::Checkpoint(format!(
                        "non-mixer sublayer {sublayer} declares DSA sharing {:?}",
                        entries[sublayer]
                    )));
                }
                let block = blocks.last_mut().ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "FFN symbol {symbol:?} at sublayer {sublayer} has no preceding mixer"
                    ))
                })?;
                if block.ffn != FfnKind::None {
                    return Err(EngError::Checkpoint(format!(
                        "block {} has more than one FFN sublayer",
                        block.block
                    )));
                }
                block.ffn = if symbol == '-' {
                    FfnKind::Dense
                } else {
                    FfnKind::Moe
                };
                block.ffn_sublayer = Some(sublayer);
                // Consolidated MegaTron checkpoints keep routed/shared expert
                // tensors beside the mixer; dense FFN tensors use the `-` row.
                block.ffn_tensor_layer = Some(if symbol == 'E' {
                    block.mixer_sublayer
                } else {
                    sublayer
                });
            }
            _ => {
                return Err(EngError::Checkpoint(format!(
                    "unexpected hybrid pattern symbol {symbol:?} at sublayer {sublayer}"
                )));
            }
        }
    }
    Ok(blocks)
}

/// Returns the preview's mixer-block descriptor in GGUF block order.
pub(crate) fn preview_blocks() -> Result<Vec<BlockSpec>, EngError> {
    parse_hybrid_pattern(PREVIEW_PATTERN, 72, Some(PREVIEW_SHARING))
}

/// Strictly parsed architecture and storage configuration from `params.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub sublayers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_positions: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f64,
    pub tied_embeddings: bool,
    pub unemb_logits_in_fp32: bool,
    pub blocks: Vec<BlockSpec>,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub gdp: GdpConfig,
    pub vision: Option<VisionConfig>,
    pub mtp: Option<MtpConfig>,
    pub quantization: QuantizationConfig,
    pub residual: ResidualConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    pub topk: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f64,
    pub sharing: Option<String>,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    pub expert_hidden_dim: usize,
    pub latent_dim: usize,
    pub shared_experts: usize,
    pub routed_scale: f64,
    pub renorm_strategy: String,
    pub load_balancing_bias: bool,
    pub router_bias_space: String,
    pub latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    pub packed_experts: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GdpConfig {
    pub qk_heads: usize,
    pub v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay_activation: String,
    pub decay_lower_bound: Option<f64>,
    pub householders: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub projector: String,
    pub adapter_bias: bool,
    pub rope_theta: f64,
    pub pre_projector_layer_norm: bool,
    pub projector_gelu_tanh_approximate: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub layers: usize,
    pub depth: usize,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub target_activation_layers: String,
    pub norm_strategy: String,
    pub dsa: DsaConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResidualConfig {
    pub residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f64,
    pub retention_init: f64,
    pub retention_max_forget: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizationConfig {
    pub activation_scheme: String,
    pub weight_scheme: String,
    pub weight_format: String,
    pub activation_format: String,
    pub dynamic_activation: bool,
    pub ue8m0_scales: bool,
    pub block_size_out: usize,
    pub block_size_in: usize,
    pub quantize_kv_a: bool,
    pub quantize_attention_projections: bool,
    pub quantize_indexer_q_projection: bool,
    pub packed_routed_experts: bool,
}

fn checkpoint<T>(message: impl Into<String>) -> Result<T, EngError> {
    Err(EngError::Checkpoint(message.into()))
}

fn object<'a>(
    value: &'a serde_json::Value,
    what: &str,
) -> Result<&'a serde_json::Map<String, serde_json::Value>, EngError> {
    value
        .as_object()
        .ok_or_else(|| EngError::Checkpoint(format!("{what} must be an object")))
}

fn field<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<&'a serde_json::Value, EngError> {
    object
        .get(key)
        .ok_or_else(|| EngError::Checkpoint(format!("{what} is missing {key:?}")))
}

fn usize_field(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<usize, EngError> {
    let value = field(object, key, what)?.as_u64().ok_or_else(|| {
        EngError::Checkpoint(format!("{what}.{key} must be a nonnegative integer"))
    })?;
    let value = usize::try_from(value)
        .map_err(|_| EngError::Checkpoint(format!("{what}.{key} exceeds host limits")))?;
    if value == 0 {
        return checkpoint(format!("{what}.{key} must be nonzero"));
    }
    Ok(value)
}

fn usize_field_allow_zero(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<usize, EngError> {
    let value = field(object, key, what)?.as_u64().ok_or_else(|| {
        EngError::Checkpoint(format!("{what}.{key} must be a nonnegative integer"))
    })?;
    usize::try_from(value)
        .map_err(|_| EngError::Checkpoint(format!("{what}.{key} exceeds host limits")))
}

fn f64_field(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<f64, EngError> {
    let value = field(object, key, what)?
        .as_f64()
        .ok_or_else(|| EngError::Checkpoint(format!("{what}.{key} must be numeric")))?;
    if !value.is_finite() {
        return checkpoint(format!("{what}.{key} must be finite"));
    }
    Ok(value)
}

fn bool_field(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<bool, EngError> {
    field(object, key, what)?
        .as_bool()
        .ok_or_else(|| EngError::Checkpoint(format!("{what}.{key} must be boolean")))
}

fn string_field(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<String, EngError> {
    field(object, key, what)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| EngError::Checkpoint(format!("{what}.{key} must be a string")))
}

fn nested<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<&'a serde_json::Map<String, serde_json::Value>, EngError> {
    object(field(map, key, what)?, &format!("{what}.{key}"))
}

fn expect_null(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<(), EngError> {
    match field(object, key, what)? {
        serde_json::Value::Null => Ok(()),
        _ => checkpoint(format!("{what}.{key} must be null for this loader")),
    }
}

fn expect_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
    expected: &str,
) -> Result<String, EngError> {
    let actual = string_field(object, key, what)?;
    if actual != expected {
        return checkpoint(format!("{what}.{key} is {actual:?}, expected {expected:?}"));
    }
    Ok(actual)
}

fn expect_bool(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
    expected: bool,
) -> Result<bool, EngError> {
    let actual = bool_field(object, key, what)?;
    if actual != expected {
        return checkpoint(format!("{what}.{key} is {actual}, expected {expected}"));
    }
    Ok(actual)
}

fn parse_dsa(value: &serde_json::Value, what: &str) -> Result<DsaConfig, EngError> {
    let o = object(value, what)?;
    let sharing = match field(o, "sharing", what)? {
        serde_json::Value::Null => None,
        serde_json::Value::String(value) => Some(value.clone()),
        _ => return checkpoint(format!("{what}.sharing must be a string or null")),
    };
    let rope_head_dim = usize_field_allow_zero(o, "rope_head_dim", what)?;
    if rope_head_dim != 0 {
        return checkpoint(format!(
            "{what}.rope_head_dim must be 0 for this NoPE loader"
        ));
    }
    let norm_eps = f64_field(o, "norm_eps", what)?;
    if norm_eps <= 0.0 {
        return checkpoint(format!("{what}.norm_eps must be positive"));
    }
    Ok(DsaConfig {
        topk: usize_field(o, "topk", what)?,
        heads: usize_field(o, "n_heads", what)?,
        head_dim: usize_field(o, "head_dim", what)?,
        rope_head_dim,
        match_nope: expect_bool(o, "match_nope", what, true)?,
        ssmax_scaling: expect_bool(o, "ssmax_scaling", what, false)?,
        norm_eps,
        sharing,
        fp8_indexer: bool_field(o, "fp8_indexer", what)?,
        fp8_kv_cache: bool_field(o, "fp8_kv_cache", what)?,
    })
}

impl ModelConfig {
    /// Parses the native consolidated-checkpoint configuration without accepting
    /// silent substitutions for unsupported operations or storage formats.
    pub fn from_json(bytes: &[u8]) -> Result<Self, EngError> {
        if bytes.len() > PARAMS_JSON_MAX_BYTES {
            return Err(EngError::Checkpoint(format!(
                "params JSON exceeds {PARAMS_JSON_MAX_BYTES} bytes"
            )));
        }
        let value = serde_json::from_slice::<UniqueValue>(bytes)
            .map_err(|e| EngError::Checkpoint(format!("params JSON: {e}")))?
            .0;
        let o = object(&value, "params")?;
        for key in [
            "ragged_attention",
            "softmax_tanh_gating",
            "llama_4_scaling",
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
            "yarn",
            "kv_sharing",
        ] {
            if let Some(value) = o.get(key)
                && !value.is_null()
            {
                return checkpoint(format!("params.{key} must be null for this loader"));
            }
        }
        if let Some(value) = o.get("ssmax_scaling")
            && value.as_bool() != Some(false)
        {
            return checkpoint("params.ssmax_scaling must be false for this loader");
        }
        if let Some(value) = o.get("lerope")
            && value.as_bool() != Some(false)
        {
            return checkpoint("params.lerope must be false for this loader");
        }
        if let Some(value) = o.get("nope")
            && value.as_str() != Some("nope")
        {
            return checkpoint("params.nope must be \"nope\" for this loader");
        }
        let dim = usize_field(o, "dim", "params")?;
        let hidden_dim = usize_field(o, "hidden_dim", "params")?;
        let sublayers = usize_field(o, "n_layers", "params")?;
        let heads = usize_field(o, "n_heads", "params")?;
        let kv_heads = usize_field(o, "n_kv_heads", "params")?;
        let head_dim = usize_field(o, "head_dim", "params")?;
        let vocab_size = usize_field(o, "vocab_size", "params")?;
        let max_positions = usize_field(o, "max_position_embeddings", "params")?;
        let norm_eps = f64_field(o, "norm_eps", "params")?;
        let rope_theta = f64_field(o, "rope_theta", "params")?;
        if norm_eps <= 0.0 || rope_theta <= 0.0 {
            return checkpoint("params norm_eps and rope_theta must be positive");
        }
        if heads % kv_heads != 0 {
            return checkpoint("params n_heads must be divisible by n_kv_heads");
        }
        let ffn_type = expect_string(o, "ffn_type", "params", "squared_relu")?;
        expect_string(o, "layer_naming_convention", "params", "megatron")?;
        let tied_embeddings = expect_bool(o, "tied_embeddings", "params", false)?;
        let unemb_logits_in_fp32 = expect_bool(o, "unemb_logits_in_fp32", "params", true)?;
        let squared_relu_tanh_clamp_scale =
            f64_field(o, "squared_relu_tanh_clamp_scale", "params")?;
        if squared_relu_tanh_clamp_scale != 16.0 {
            return checkpoint(format!(
                "params.squared_relu_tanh_clamp_scale is {squared_relu_tanh_clamp_scale}, expected 16"
            ));
        }
        let pattern = string_field(o, "hybrid_layer_pattern", "params")?;
        let dsa = parse_dsa(field(o, "dsa", "params")?, "params.dsa")?;
        // The pinned preview declares FP8 indexer and KV storage. The host path
        // deliberately keeps F32 math, but refuses other declared layouts rather
        // than guessing their storage contract. (MTP declares fp8_kv_cache=false,
        // so only the main decoder is constrained here.)
        if !dsa.fp8_indexer || !dsa.fp8_kv_cache {
            return checkpoint("params.dsa requires fp8_indexer and fp8_kv_cache for this loader");
        }
        let blocks = parse_hybrid_pattern(&pattern, sublayers, dsa.sharing.as_deref())?;
        let mo = nested(o, "moe", "params")?;
        let moe = MoeConfig {
            experts: usize_field(mo, "num_experts", "params.moe")?,
            top_k: usize_field(mo, "num_experts_per_tok", "params.moe")?,
            expert_hidden_dim: usize_field(mo, "expert_hidden_dim", "params.moe")?,
            latent_dim: usize_field(mo, "expert_latent_dim", "params.moe")?,
            shared_experts: usize_field(mo, "num_shared_experts", "params.moe")?,
            routed_scale: f64_field(mo, "routed_scale", "params.moe")?,
            renorm_strategy: expect_string(
                mo,
                "renorm_strategy",
                "params.moe",
                "NORMALIZED_SIGMOID",
            )?,
            load_balancing_bias: expect_bool(mo, "use_load_balancing_bias", "params.moe", true)?,
            router_bias_space: expect_string(mo, "router_bias_space", "params.moe", "score")?,
            latent_rms_norm: expect_bool(mo, "expert_latent_rms_norm", "params.moe", true)?,
            shortcut_moe_pos1: expect_bool(mo, "shortcut_moe_pos1", "params.moe", true)?,
            packed_experts: expect_string(mo, "experts_fake_quant", "params.moe", "mxfp4")?,
        };
        if moe.top_k > moe.experts || moe.routed_scale <= 0.0 {
            return checkpoint("params.moe has invalid top-k or routed_scale");
        }
        for key in [
            "expert_parallel",
            "expert_model_parallel",
            "route_every_n",
            "num_expert_groups",
            "num_expert_groups_per_tok",
        ] {
            if usize_field(mo, key, "params.moe")? != 1 {
                return checkpoint(format!(
                    "unsupported params.moe.{key}; only 1 is implemented"
                ));
            }
        }
        if usize_field_allow_zero(mo, "first_k_dense_replace", "params.moe")? != 0 {
            return checkpoint("unsupported nonzero first_k_dense_replace");
        }
        let go = nested(o, "gdp", "params")?;
        let decay = nested(go, "decay", "params.gdp")?;
        let decay_activation = expect_string(decay, "activation", "params.gdp.decay", "softplus")?;
        let decay_lower_bound = match field(decay, "lower_bound", "params.gdp.decay")? {
            serde_json::Value::Null => None,
            serde_json::Value::Number(value) => {
                let bound = value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        EngError::Checkpoint("params.gdp.decay.lower_bound must be finite".into())
                    })?;
                if bound > 0.0 {
                    return checkpoint("params.gdp.decay.lower_bound cannot be positive");
                }
                Some(bound)
            }
            _ => {
                return checkpoint("params.gdp.decay.lower_bound must be null or numeric");
            }
        };
        let gdp = GdpConfig {
            qk_heads: usize_field(go, "n_qk_heads", "params.gdp")?,
            v_heads: usize_field(go, "n_v_heads", "params.gdp")?,
            qk_head_dim: usize_field(go, "qk_head_dim", "params.gdp")?,
            v_head_dim: usize_field(go, "v_head_dim", "params.gdp")?,
            conv_kernel_size: usize_field(go, "conv_kernel_size", "params.gdp")?,
            output_gate: expect_string(go, "output_gate", "params.gdp", "mamba2")?,
            decay_activation,
            decay_lower_bound,
            householders: usize_field(go, "num_householder", "params.gdp")?,
        };
        if gdp.qk_heads != gdp.v_heads || gdp.conv_kernel_size != 4 || gdp.householders != 3 {
            return checkpoint(
                "this loader requires equal GDP head counts, conv kernel 4, and three Householder updates",
            );
        }
        let residual = nested(o, "residual", "params")?;
        expect_null(residual, "residual_discount", "params.residual")?;
        let wide = nested(residual, "wide_residual", "params.residual")?;
        let retention = nested(wide, "retention", "params.residual.wide_residual")?;
        let residual = ResidualConfig {
            residuals: usize_field(wide, "num_residuals", "params.residual.wide_residual")?,
            wide_embedding: expect_bool(
                wide,
                "wide_embedding",
                "params.residual.wide_residual",
                false,
            )?,
            write_init_scale: f64_field(wide, "write_init_scale", "params.residual.wide_residual")?,
            retention_init: f64_field(retention, "init", "params.residual.retention")?,
            retention_max_forget: f64_field(retention, "max_forget", "params.residual.retention")?,
        };
        if residual.residuals != 3
            || residual.write_init_scale <= 0.0
            || residual.retention_init <= 0.0
            || residual.retention_init > 1.0
            || residual.retention_max_forget < 0.0
            || residual.retention_max_forget > 1.0
        {
            return checkpoint("unsupported NemoChonk wide-residual geometry or retention range");
        }
        let q = nested(o, "quantization", "params")?;
        let quantization = QuantizationConfig {
            activation_scheme: expect_string(q, "qscheme_act", "params.quantization", "BLOCK")?,
            weight_scheme: expect_string(q, "qscheme_weight", "params.quantization", "BLOCK")?,
            weight_format: expect_string(q, "qformat_weight", "params.quantization", "fp8_e4m3")?,
            activation_format: expect_string(q, "qformat_act", "params.quantization", "fp8_e4m3")?,
            dynamic_activation: expect_bool(q, "qdynamic_act", "params.quantization", true)?,
            ue8m0_scales: expect_bool(q, "use_ue8m0_for_qscales", "params.quantization", true)?,
            block_size_out: usize_field(q, "block_size_out", "params.quantization")?,
            block_size_in: usize_field(q, "block_size_in", "params.quantization")?,
            quantize_kv_a: bool_field(q, "quantize_kv_a", "params.quantization")?,
            quantize_attention_projections: bool_field(
                q,
                "quantize_attn_projections",
                "params.quantization",
            )?,
            quantize_indexer_q_projection: bool_field(
                q,
                "quantize_indexer_q_projection",
                "params.quantization",
            )?,
            packed_routed_experts: nested(o, "converted", "params")
                .and_then(|c| bool_field(c, "PackMxfp4RoutedExperts", "params.converted"))?,
        };
        if quantization.block_size_out != 1
            || quantization.block_size_in != 32
            || quantization.quantize_kv_a
            || !quantization.quantize_attention_projections
            || !quantization.quantize_indexer_q_projection
            || !quantization.packed_routed_experts
        {
            return checkpoint(
                "unsupported NemoChonk quantization block geometry, projection flags, or unpacked routed experts",
            );
        }
        let vision = match o.get("vision_encoder") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => {
                let v = object(value, "params.vision_encoder")?;
                Some(VisionConfig {
                    hidden_size: usize_field(v, "hidden_size", "params.vision_encoder")?,
                    intermediate_size: usize_field(
                        v,
                        "intermediate_size",
                        "params.vision_encoder",
                    )?,
                    layers: usize_field(v, "num_hidden_layers", "params.vision_encoder")?,
                    heads: usize_field(v, "num_attention_heads", "params.vision_encoder")?,
                    channels: usize_field(v, "num_channels", "params.vision_encoder")?,
                    image_size: usize_field(v, "image_size", "params.vision_encoder")?,
                    max_image_size: usize_field(v, "max_image_size", "params.vision_encoder")?,
                    patch_size: usize_field(v, "patch_size", "params.vision_encoder")?,
                    spatial_merge_size: usize_field(
                        v,
                        "spatial_merge_size",
                        "params.vision_encoder",
                    )?,
                    image_token_id: u32::try_from(usize_field(
                        v,
                        "image_token_id",
                        "params.vision_encoder",
                    )?)
                    .map_err(|_| {
                        EngError::Checkpoint("vision image_token_id exceeds u32".into())
                    })?,
                    image_break_token_id: u32::try_from(usize_field(
                        v,
                        "image_break_token_id",
                        "params.vision_encoder",
                    )?)
                    .map_err(|_| {
                        EngError::Checkpoint("vision image_break_token_id exceeds u32".into())
                    })?,
                    image_end_token_id: u32::try_from(usize_field(
                        v,
                        "image_end_token_id",
                        "params.vision_encoder",
                    )?)
                    .map_err(|_| {
                        EngError::Checkpoint("vision image_end_token_id exceeds u32".into())
                    })?,
                    projector: expect_string(
                        v,
                        "mm_projector_id",
                        "params.vision_encoder",
                        "patch_merge",
                    )?,
                    adapter_bias: bool_field(v, "adapter_bias", "params.vision_encoder")?,
                    rope_theta: f64_field(v, "rope_theta", "params.vision_encoder")?,
                    pre_projector_layer_norm: expect_bool(
                        v,
                        "add_pre_mm_projector_layer_norm",
                        "params.vision_encoder",
                        true,
                    )?,
                    projector_gelu_tanh_approximate: expect_bool(
                        v,
                        "projector_gelu_tanh_approximate",
                        "params.vision_encoder",
                        true,
                    )?,
                })
            }
        };
        let mtp = match o.get("mtp") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => {
                let m = object(value, "params.mtp")?;
                Some(MtpConfig {
                    layers: usize_field(m, "n_layers", "params.mtp")?,
                    depth: usize_field(m, "depth", "params.mtp")?,
                    is_moe: bool_field(m, "is_moe", "params.mtp")?,
                    shortcut_moe: bool_field(m, "shortcut_moe", "params.mtp")?,
                    target_activation_layers: expect_string(
                        m,
                        "target_activation_layers",
                        "params.mtp",
                        "-1",
                    )?,
                    norm_strategy: expect_string(m, "norm_strategy", "params.mtp", "megatron")?,
                    dsa: parse_dsa(field(m, "dsa", "params.mtp")?, "params.mtp.dsa")?,
                })
            }
        };
        Ok(Self {
            dim,
            hidden_dim,
            sublayers,
            heads,
            kv_heads,
            head_dim,
            vocab_size,
            max_positions,
            norm_eps,
            rope_theta,
            ffn_type,
            squared_relu_tanh_clamp_scale,
            tied_embeddings,
            unemb_logits_in_fp32,
            blocks,
            dsa,
            moe,
            gdp,
            vision,
            mtp,
            quantization,
            residual,
        })
    }

    /// Checks the exact preview geometry. Other geometries remain available for synthetic loader
    /// tests but are not advertised as the preview model.
    pub fn validate_preview(&self) -> Result<(), EngError> {
        let expected = [
            3072, 12288, 72, 16, 1, 256, 262144, 1048576, 40, 512, 10, 4096, 768,
        ];
        let actual = [
            self.dim,
            self.hidden_dim,
            self.sublayers,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.vocab_size,
            self.max_positions,
            self.blocks.len(),
            self.moe.experts,
            self.moe.top_k,
            self.moe.expert_hidden_dim,
            self.moe.latent_dim,
        ];
        if actual != expected {
            return checkpoint(format!(
                "configuration is not the pinned NemoChonk preview geometry: {actual:?}"
            ));
        }
        if self
            .blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count()
            != 32
            || self
                .blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::SparseAttention)
                .count()
                != 8
            || self.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count() != 28
            || self
                .blocks
                .iter()
                .filter(|b| b.ffn == FfnKind::Dense)
                .count()
                != 4
            || self
                .blocks
                .iter()
                .any(|b| b.mixer == MixerKind::SparseAttention && b.dsa != DsaSharing::Full)
        {
            return checkpoint(
                "configuration does not have the preview 32 GDP / 8 full-indexer DSA and 28 MoE / 4 dense hybrid pattern",
            );
        }
        if self.dsa.topk != 2048
            || self.dsa.heads != 4
            || self.dsa.head_dim != 128
            || self.gdp.qk_heads != 24
            || self.gdp.qk_head_dim != 128
            || self.gdp.v_head_dim != 64
            || self.gdp.conv_kernel_size != 4
            || self.gdp.householders != 3
        {
            return checkpoint("configuration does not have the pinned preview GDP/DSA geometry");
        }
        let valid_vision = self.vision.as_ref().is_some_and(|v| {
            v.hidden_size == 2048
                && v.intermediate_size == 6144
                && v.layers == 30
                && v.heads == 16
                && v.patch_size == 14
                && v.image_size == 1540
                && v.max_image_size == 1540
                && v.spatial_merge_size == 2
        });
        let valid_mtp = self
            .mtp
            .as_ref()
            .is_some_and(|m| m.layers == 1 && m.depth == 3 && m.is_moe && m.shortcut_moe);
        if !valid_vision || !valid_mtp {
            return checkpoint(
                "configuration lacks the pinned preview vision encoder or three-token MTP declaration",
            );
        }
        Ok(())
    }
}

/// Lifecycle evidence for a capability.  These states are intentionally
/// separate: source presence never implies qualification or default enablement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilityState {
    Unsupported,
    Implemented,
    Wired,
    Measured,
    Qualified,
    DefaultEnabled,
}

/// A machine-readable capability row for effective-settings and hand-backs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    pub name: &'static str,
    pub state: CapabilityState,
    pub reason: &'static str,
}

/// The preview's truthful status: host-F32 execution and the server starter are
/// implemented and wired, but remain unmeasured and unqualified.
pub fn foundation_capabilities() -> Vec<Capability> {
    vec![
        Capability {
            name: "architecture_descriptor",
            state: CapabilityState::Implemented,
            reason: "strict hybrid pattern and checkpoint sublayer mapping",
        },
        Capability {
            name: "native_execution",
            state: CapabilityState::Implemented,
            reason: "host-F32 GDP, DSA, dense FFN, latent MoE and wide-residual step via shared TokenStepper",
        },
        Capability {
            name: "serving",
            state: CapabilityState::Wired,
            reason: "shared serial decode, admission, preflight and server starter use fixed host state",
        },
        Capability {
            name: "vision",
            state: CapabilityState::Unsupported,
            reason: "vision tensors are described but no native vision path exists",
        },
        Capability {
            name: "mtp",
            state: CapabilityState::Unsupported,
            reason: "the three-token head is not connected to speculative decoding",
        },
    ]
}

/// Reads data-dependent reference input. Ordinary host tests may skip an absent optional reference.
/// Qualification sets FIFI_TEST_REQUIRE_DATA=1, and then every absence is a panic rather than a
/// green early return.
#[cfg(test)]
pub(crate) fn pinned_bytes(path: &std::path::Path) -> Option<Vec<u8>> {
    match std::fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(error)
            if error.kind() == std::io::ErrorKind::NotFound
                && std::env::var("FIFI_TEST_REQUIRE_DATA").as_deref() != Ok("1") =>
        {
            eprintln!(
                "SKIPPING pinned input {} (set FIFI_TEST_REQUIRE_DATA=1 to require it): {error}",
                path.display()
            );
            None
        }
        Err(error) => panic!("required pinned input {}: {error}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_pattern_preserves_sublayer_and_tensor_ownership() {
        let blocks = parse_hybrid_pattern(PREVIEW_PATTERN, 72, Some(PREVIEW_SHARING)).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
            32
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.mixer == MixerKind::SparseAttention)
                .count(),
            8
        );
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 8);
        assert_eq!(blocks[0].mixer_tensor_layer, 0);
        assert_eq!(blocks[0].ffn_tensor_layer, Some(1));
        assert_eq!(blocks[3].mixer_tensor_layer, 5);
        assert_eq!(blocks[3].ffn_tensor_layer, Some(5));
        assert_eq!(blocks[3].ffn_sublayer, Some(6));
        assert!(blocks[3].has_own_indexer());
        assert_eq!(blocks[3].dsa_source, None);
        assert_eq!(blocks[39].ffn_tensor_layer, Some(71));
    }

    #[test]
    fn shared_indexer_must_reference_an_earlier_full_indexer() {
        let blocks = parse_hybrid_pattern("M*M*", 4, Some("off,full,off,shared")).unwrap();
        assert_eq!(blocks[1].dsa, DsaSharing::Full);
        assert_eq!(blocks[3].dsa, DsaSharing::Shared);
        assert_eq!(blocks[3].dsa_source, Some(1));
        assert!(parse_hybrid_pattern("M*M*", 4, Some("off,shared,off,full")).is_err());
    }

    #[test]
    fn malformed_patterns_fail_closed() {
        assert!(parse_hybrid_pattern("M", 2, None).is_err());
        assert!(parse_hybrid_pattern("E", 1, None).is_err());
        assert!(parse_hybrid_pattern("MEE", 3, None).is_err());
        assert!(parse_hybrid_pattern("MX", 2, None).is_err());
        assert!(parse_hybrid_pattern("M*M", 3, Some("off,full")).is_err());
        assert!(parse_hybrid_pattern("MMM", 3, Some("off,full,off")).is_err());
    }

    fn preview_params() -> serde_json::Value {
        serde_json::json!({
            "dim": 8, "n_layers": 4, "head_dim": 2, "hidden_dim": 16,
            "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": 32, "tied_embeddings": false,
            "max_position_embeddings": 128, "hybrid_layer_pattern": "M-*E",
            "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
            "dsa": {"topk": 4, "n_heads": 1, "head_dim": 2, "rope_head_dim": 0,
                "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-6,
                "sharing": "off,off,full,off", "fp8_indexer": true, "fp8_kv_cache": true},
            "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "num_experts": 4, "num_experts_per_tok": 2,
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 12, "num_shared_experts": 1,
                "expert_latent_dim": 4, "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
                "router_bias_space": "score"},
            "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 2, "v_head_dim": 2,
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

    #[test]
    fn strict_config_preserves_hybrid_and_quantization_geometry() {
        let config =
            ModelConfig::from_json(&serde_json::to_vec(&preview_params()).unwrap()).unwrap();
        assert_eq!(config.dim, 8);
        assert_eq!(config.blocks.len(), 2);
        assert_eq!(config.blocks[0].mixer, MixerKind::Gdp);
        assert_eq!(config.blocks[1].mixer, MixerKind::SparseAttention);
        assert_eq!(config.blocks[1].ffn, FfnKind::Moe);
        assert_eq!(config.blocks[1].ffn_tensor_layer, Some(2));
        assert_eq!(config.moe.packed_experts, "mxfp4");
        assert_eq!(config.quantization.weight_format, "fp8_e4m3");
        assert!(config.quantization.packed_routed_experts);
        assert!(config.vision.is_none());
        assert!(config.mtp.is_none());
    }

    #[test]
    fn strict_config_rejects_silent_substitutions() {
        let mut value = preview_params();
        value["ffn_type"] = serde_json::json!("swiglu");
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["moe"]["renorm_strategy"] = serde_json::json!("softmax");
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["quantization"]["block_size_in"] = serde_json::json!(64);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["moe"]["expert_parallel"] = serde_json::json!(2);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["sharing"] = serde_json::json!("off,off,shared,off");
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["sharing"] = serde_json::json!(PREVIEW_SHARING.replacen("full", "off", 1));
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["sharing"] =
            serde_json::json!(PREVIEW_SHARING.replacen("off,off", "off,full", 1));
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["match_nope"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["ssmax_scaling"] = serde_json::json!(true);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["rope_head_dim"] = serde_json::json!(4);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["quantization"]["quantize_kv_a"] = serde_json::json!(true);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["quantization"]["quantize_attn_projections"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["quantization"]["quantize_indexer_q_projection"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["tied_embeddings"] = serde_json::json!(true);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["moe"]["expert_latent_rms_norm"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["moe"]["shortcut_moe_pos1"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["moe"]["use_load_balancing_bias"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["gdp"]["conv_kernel_size"] = serde_json::json!(2);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["gdp"]["num_householder"] = serde_json::json!(2);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["gdp"]["decay"]["lower_bound"] = serde_json::json!(0.1);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["ssmax_scaling"] = serde_json::json!(true);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["squared_relu_tanh_clamp_scale"] = serde_json::json!(12.0);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["fp8_indexer"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = preview_params();
        value["dsa"]["fp8_kv_cache"] = serde_json::json!(false);
        assert!(ModelConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn bounded_params_and_pattern_inputs_refuse_oversized_requests() {
        let mut bytes = serde_json::to_vec(&preview_params()).unwrap();
        bytes.resize(PARAMS_JSON_MAX_BYTES + 1, b' ');
        let error = ModelConfig::from_json(&bytes).unwrap_err().describe();
        assert!(error.contains("exceeds"), "{error}");
        let error = parse_hybrid_pattern(&"M".repeat(MAX_SUBLAYERS + 1), 1, None)
            .unwrap_err()
            .describe();
        assert!(error.contains("exceeds"), "{error}");
        let sharing = "off,".repeat(MAX_SUBLAYERS + 1);
        let error = parse_hybrid_pattern("M", 1, Some(&sharing))
            .unwrap_err()
            .describe();
        assert!(error.contains("sharing"), "{error}");
        let error = parse_hybrid_pattern("**", 2, Some("shared,shared"))
            .unwrap_err()
            .describe();
        assert!(error.contains("no preceding full indexer"), "{error}");
        let blocks = parse_hybrid_pattern("**", 2, Some("full,shared")).unwrap();
        assert_eq!(blocks[1].dsa, DsaSharing::Shared);
        assert_eq!(blocks[1].dsa_source, Some(0));
    }

    #[test]
    fn pinned_preview_params_match_the_validated_geometry() {
        let Some(root) = crate::test_paths::or_skip("NEMOCHONK_REFERENCE_DIR") else {
            return;
        };
        let Some(bytes) = pinned_bytes(&root.join("params.json")) else {
            return;
        };
        let config = ModelConfig::from_json(&bytes).unwrap();
        config.validate_preview().unwrap();
        assert_eq!(config.blocks.len(), 40);
        assert_eq!(config.vision.unwrap().layers, 30);
        assert_eq!(config.mtp.unwrap().depth, 3);
    }

    #[test]
    fn foundation_reports_wired_execution_without_qualification() {
        let rows = foundation_capabilities();
        assert_eq!(
            rows.iter()
                .find(|r| r.name == "native_execution")
                .unwrap()
                .state,
            CapabilityState::Implemented
        );
        assert_eq!(
            rows.iter().find(|r| r.name == "serving").unwrap().state,
            CapabilityState::Wired
        );
        for name in ["vision", "mtp"] {
            assert_eq!(
                rows.iter().find(|r| r.name == name).unwrap().state,
                CapabilityState::Unsupported
            );
        }
        assert!(rows.iter().all(|row| !matches!(
            row.state,
            CapabilityState::Measured
                | CapabilityState::Qualified
                | CapabilityState::DefaultEnabled
        )));
    }
}
