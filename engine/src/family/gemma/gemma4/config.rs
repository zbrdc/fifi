use serde::Deserialize;
use serde_json::Value;

use crate::{EngError, checkpoint_json::UniqueValue};

const ARCHITECTURE: &str = "Gemma4UnifiedForConditionalGeneration";
const BOLT_ARCHITECTURE: &str = "Gemma4ForConditionalGeneration";

/// How many sessions the Bolt engine serves at once: an explicit positive count, or `auto` (the
/// default). The default asks the sequence planner for the count the free device memory funds
/// after the first session. A session is allocated at the time a request needs one. Thus a lone
/// client holds one session and the window rows of the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "RawMaxSeqs")]
pub(crate) enum MaxSeqs {
    Count(usize),
    Auto,
}

impl Default for MaxSeqs {
    /// The count the free device memory funds.
    fn default() -> Self {
        Self::Auto
    }
}

impl MaxSeqs {
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "only the CUDA starter reads explicit session counts"
        )
    )]
    pub(crate) fn explicit(self) -> Option<usize> {
        match self {
            Self::Count(count) => Some(count),
            Self::Auto => None,
        }
    }

    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter resolves session counts")
    )]
    pub(crate) fn from_explicit(explicit: Option<usize>) -> Self {
        match explicit {
            Some(count) => Self::Count(count),
            None => Self::Auto,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMaxSeqs {
    Count(u64),
    Word(String),
    /// Anything else: a negative number, a fraction, a boolean, a list.
    Other(Value),
}

impl TryFrom<RawMaxSeqs> for MaxSeqs {
    type Error = String;

    fn try_from(raw: RawMaxSeqs) -> Result<Self, String> {
        match raw {
            RawMaxSeqs::Count(count) if count >= 1 => Ok(Self::Count(count as usize)),
            RawMaxSeqs::Word(word) if word == "auto" => Ok(Self::Auto),
            RawMaxSeqs::Count(other) => Err(format!(
                "max_seqs accepts 1 or more, or \"auto\", got {other}"
            )),
            RawMaxSeqs::Word(other) => Err(format!(
                "max_seqs accepts 1 or more, or \"auto\", got {other:?}"
            )),
            RawMaxSeqs::Other(other) => Err(format!(
                "max_seqs accepts 1 or more, or \"auto\", got {other}"
            )),
        }
    }
}

/// The options of a `gemma4` engine entry.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Gemma4Options {
    /// The sessions served at once. Absent means the count the free memory funds.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter reads the count")
    )]
    pub(crate) max_seqs: Option<MaxSeqs>,
    /// The prompt rows fed per tick while several sessions are live, over all cold sessions
    /// together. Absent means the automatic share.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter reads the share")
    )]
    pub(crate) prompt_rows: Option<PromptRows>,
    /// The on-disk prefix cache: the same object every family takes (`dir`, `quota_bytes`,
    /// `enabled`). Absent means the default.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter reads the cache settings")
    )]
    pub(crate) kv_cache: Option<crate::family::kv_disk::KvCacheOptions>,
}

/// A prompt share per tick: from the smallest prefill chunk of the Bolt ladder to 4,096 rows. The worker
/// feeds at least a whole piece per tick, so a smaller share is refused rather than raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "RawPromptRows")]
pub(crate) struct PromptRows(pub(crate) usize);

#[derive(Deserialize)]
#[serde(untagged)]
enum RawPromptRows {
    Rows(u64),
    Other(Value),
}

impl TryFrom<RawPromptRows> for PromptRows {
    type Error = String;

    fn try_from(raw: RawPromptRows) -> Result<Self, String> {
        use crate::family::mem::hybrid_kv::WINDOW_PREFILL_LADDER_64_TO_8;
        let piece = WINDOW_PREFILL_LADDER_64_TO_8[WINDOW_PREFILL_LADDER_64_TO_8.len() - 1] as u64;
        match raw {
            RawPromptRows::Rows(rows) if rows < piece => Err(format!(
                "prompt_rows {rows} is below one planned piece of {piece} rows: the engine feeds at least a whole piece per tick, so the share is {piece} to 4096"
            )),
            RawPromptRows::Rows(rows) if rows <= 4096 => Ok(Self(rows as usize)),
            RawPromptRows::Rows(rows) => Err(format!(
                "prompt_rows {rows} is above 4096: the share is {piece} to 4096"
            )),
            RawPromptRows::Other(other) => Err(format!(
                "prompt_rows accepts a row count from {piece} to 4096, got {other}"
            )),
        }
    }
}

impl Gemma4Options {
    /// The explicit prompt share for an entry that sets one.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter reads the share")
    )]
    pub(crate) fn prompt_rows(&self) -> Option<usize> {
        self.prompt_rows.map(|rows| rows.0)
    }

    /// The count the engine starts with.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "only the CUDA starter reads the count")
    )]
    pub(crate) fn seqs(&self) -> MaxSeqs {
        self.max_seqs.unwrap_or_default()
    }
}

pub fn check_humanizer_config(json: &[u8]) -> Result<(), EngError> {
    let root = serde_json::from_slice::<UniqueValue>(json)
        .map_err(|error| EngError::Checkpoint(format!("configuration JSON: {error}")))?
        .0;
    if !root.is_object() {
        return Err(EngError::Checkpoint(
            "configuration must be a JSON object".into(),
        ));
    }
    expect_string(&root, "model_type", "model_type", "gemma4_unified")?;
    expect_architecture(&root, ARCHITECTURE)?;
    expect_bool(&root, "tie_word_embeddings", "tie_word_embeddings", true)?;
    let text = root
        .get("text_config")
        .ok_or_else(|| EngError::Checkpoint("configuration lacks text_config".into()))?;
    if !text.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config must be a JSON object".into(),
        ));
    }
    expect_string(
        text,
        "model_type",
        "text_config.model_type",
        "gemma4_unified_text",
    )?;
    expect_bool(
        text,
        "tie_word_embeddings",
        "text_config.tie_word_embeddings",
        true,
    )?;
    check_layer_types(text, 48)?;
    check_rope_parameters(text)?;
    expect_string(
        text,
        "hidden_activation",
        "text_config.hidden_activation",
        "gelu_pytorch_tanh",
    )?;
    expect_f64(text, "rms_norm_eps", "text_config.rms_norm_eps", 1e-6)?;
    expect_f64(
        text,
        "final_logit_softcapping",
        "text_config.final_logit_softcapping",
        30.0,
    )?;
    expect_bool(text, "attention_bias", "text_config.attention_bias", false)?;
    expect_bool(
        text,
        "attention_k_eq_v",
        "text_config.attention_k_eq_v",
        true,
    )?;
    expect_bool(
        text,
        "enable_moe_block",
        "text_config.enable_moe_block",
        false,
    )?;
    expect_bool(text, "use_cache", "text_config.use_cache", true)?;
    expect_bool(
        text,
        "use_double_wide_mlp",
        "text_config.use_double_wide_mlp",
        false,
    )?;
    expect_string(
        text,
        "use_bidirectional_attention",
        "text_config.use_bidirectional_attention",
        "vision",
    )?;
    for name in ["num_experts", "top_k_experts", "moe_intermediate_size"] {
        expect_null(text, name)?;
    }
    for (name, expected) in [
        ("num_kv_shared_layers", 0),
        ("hidden_size_per_layer_input", 0),
    ] {
        expect_u32(text, name, expected)?;
    }
    for (name, expected) in [
        ("hidden_size", 3840),
        ("intermediate_size", 15360),
        ("num_hidden_layers", 48),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 8),
        ("num_global_key_value_heads", 1),
        ("head_dim", 256),
        ("global_head_dim", 512),
        ("vocab_size", 262144),
        ("vocab_size_per_layer_input", 262144),
        ("bos_token_id", 2),
        ("eos_token_id", 1),
        ("pad_token_id", 0),
    ] {
        expect_u32(text, name, expected)?;
    }
    // The context and the window are the checkpoint's own: any positive window the resident
    // ring takes, and any context that holds it.
    let window = u32_in(
        text,
        "sliding_window",
        1,
        super::gguf::HUMANIZER_CELLS as u32,
    )?;
    u32_in(text, "max_position_embeddings", window, u32::MAX)?;
    Ok(())
}

/// The strict configuration check for the Nemotron 3.5 Bolt E4B checkpoint
/// (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`): the base Gemma 4 architecture with two KV heads
/// and eighteen shared-K/V layers. The multimodal checkpoint carries vision and audio sections this
/// family does not serve. The check reads only the root identity and the text stack.
pub fn check_bolt_config(json: &[u8]) -> Result<(), EngError> {
    let root = serde_json::from_slice::<UniqueValue>(json)
        .map_err(|error| EngError::Checkpoint(format!("configuration JSON: {error}")))?
        .0;
    if !root.is_object() {
        return Err(EngError::Checkpoint(
            "configuration must be a JSON object".into(),
        ));
    }
    expect_string(&root, "model_type", "model_type", "gemma4")?;
    expect_architecture(&root, BOLT_ARCHITECTURE)?;
    expect_bool(&root, "tie_word_embeddings", "tie_word_embeddings", true)?;
    let text = root
        .get("text_config")
        .ok_or_else(|| EngError::Checkpoint("configuration lacks text_config".into()))?;
    if !text.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config must be a JSON object".into(),
        ));
    }
    expect_string(text, "model_type", "text_config.model_type", "gemma4_text")?;
    expect_bool(
        text,
        "tie_word_embeddings",
        "text_config.tie_word_embeddings",
        true,
    )?;
    check_layer_types(text, 42)?;
    check_rope_parameters(text)?;
    expect_string(
        text,
        "hidden_activation",
        "text_config.hidden_activation",
        "gelu_pytorch_tanh",
    )?;
    expect_f64(text, "rms_norm_eps", "text_config.rms_norm_eps", 1e-6)?;
    expect_f64(
        text,
        "final_logit_softcapping",
        "text_config.final_logit_softcapping",
        30.0,
    )?;
    expect_bool(text, "attention_bias", "text_config.attention_bias", false)?;
    expect_bool(
        text,
        "attention_k_eq_v",
        "text_config.attention_k_eq_v",
        false,
    )?;
    expect_bool(
        text,
        "enable_moe_block",
        "text_config.enable_moe_block",
        false,
    )?;
    expect_bool(text, "use_cache", "text_config.use_cache", true)?;
    expect_bool(
        text,
        "use_double_wide_mlp",
        "text_config.use_double_wide_mlp",
        false,
    )?;
    expect_null(text, "use_bidirectional_attention")?;
    for name in [
        "num_experts",
        "top_k_experts",
        "expert_intermediate_size",
        "num_global_key_value_heads",
    ] {
        expect_null(text, name)?;
    }
    for (name, expected) in [
        ("hidden_size", 2560),
        ("intermediate_size", 10_240),
        ("num_hidden_layers", 42),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 2),
        ("num_kv_shared_layers", 18),
        ("hidden_size_per_layer_input", 256),
        ("head_dim", 256),
        ("global_head_dim", 512),
        ("vocab_size", 262_144),
        ("vocab_size_per_layer_input", 262_144),
    ] {
        expect_u32(text, name, expected)?;
    }
    // The resident code is built for one window; the context is the checkpoint's own.
    let window = super::gguf::BOLT_WINDOW as u32;
    u32_in(text, "sliding_window", window, window)?;
    u32_in(text, "max_position_embeddings", window, u32::MAX)?;
    Ok(())
}

/// Checks the published google/gemma-4-31B-it text geometry and math. The
/// image encoder is present in the checkpoint but is not part of this text stack.
pub fn check_google_31b_config(json: &[u8]) -> Result<(), EngError> {
    let root = serde_json::from_slice::<UniqueValue>(json)
        .map_err(|error| EngError::Checkpoint(format!("configuration JSON: {error}")))?
        .0;
    if !root.is_object() {
        return Err(EngError::Checkpoint(
            "configuration must be a JSON object".into(),
        ));
    }
    expect_string(&root, "model_type", "model_type", "gemma4")?;
    expect_architecture(&root, BOLT_ARCHITECTURE)?;
    expect_bool(&root, "tie_word_embeddings", "tie_word_embeddings", true)?;
    let text = required(&root, "text_config")?;
    if !text.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config must be a JSON object".into(),
        ));
    }
    expect_string(text, "model_type", "text_config.model_type", "gemma4_text")?;
    expect_bool(
        text,
        "tie_word_embeddings",
        "text_config.tie_word_embeddings",
        true,
    )?;
    expect_bool(
        text,
        "attention_k_eq_v",
        "text_config.attention_k_eq_v",
        true,
    )?;
    expect_bool(
        text,
        "enable_moe_block",
        "text_config.enable_moe_block",
        false,
    )?;
    expect_bool(text, "attention_bias", "text_config.attention_bias", false)?;
    expect_bool(text, "use_cache", "text_config.use_cache", true)?;
    expect_bool(
        text,
        "use_double_wide_mlp",
        "text_config.use_double_wide_mlp",
        false,
    )?;
    expect_string(
        text,
        "use_bidirectional_attention",
        "text_config.use_bidirectional_attention",
        "vision",
    )?;
    expect_string(
        text,
        "hidden_activation",
        "text_config.hidden_activation",
        "gelu_pytorch_tanh",
    )?;
    for name in ["num_experts", "top_k_experts", "expert_intermediate_size"] {
        expect_null(text, name)?;
    }
    expect_f64(text, "rms_norm_eps", "text_config.rms_norm_eps", 1e-6)?;
    expect_f64(
        text,
        "final_logit_softcapping",
        "text_config.final_logit_softcapping",
        30.0,
    )?;
    check_layer_types(text, 60)?;
    check_rope_parameters(text)?;
    for (field, expected) in [
        ("hidden_size", 5376),
        ("intermediate_size", 21_504),
        ("num_hidden_layers", 60),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 16),
        ("num_global_key_value_heads", 4),
        ("head_dim", 256),
        ("global_head_dim", 512),
        ("num_kv_shared_layers", 0),
        ("hidden_size_per_layer_input", 0),
        ("vocab_size", 262_144),
        ("vocab_size_per_layer_input", 262_144),
    ] {
        expect_u32(text, field, expected)?;
    }
    expect_u32(text, "sliding_window", 1024)?;
    expect_u32(text, "max_position_embeddings", 262_144)?;
    Ok(())
}

fn expect_architecture(root: &Value, architecture: &str) -> Result<(), EngError> {
    let name = "architectures";
    let value = required(root, name)?;
    let found = value
        .as_array()
        .ok_or_else(|| EngError::Checkpoint(format!("configuration {name} must be an array")))?;
    if found.len() == 1 && found[0].as_str() == Some(architecture) {
        return Ok(());
    }
    Err(EngError::Checkpoint(format!(
        "configuration {name} is {value}, expected [{architecture:?}]"
    )))
}

fn expect_string(object: &Value, key: &str, name: &str, expected: &str) -> Result<(), EngError> {
    let value = required(object, key)
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {name}")))?;
    let found = value
        .as_str()
        .ok_or_else(|| EngError::Checkpoint(format!("configuration {name} must be a string")))?;
    if found != expected {
        return Err(EngError::Checkpoint(format!(
            "configuration {name} is {found:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn expect_bool(object: &Value, key: &str, name: &str, expected: bool) -> Result<(), EngError> {
    let value = required(object, key)
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {name}")))?;
    let found = value
        .as_bool()
        .ok_or_else(|| EngError::Checkpoint(format!("configuration {name} must be a boolean")))?;
    if found != expected {
        return Err(EngError::Checkpoint(format!(
            "configuration {name} is {found}, expected {expected}"
        )));
    }
    Ok(())
}

fn required<'a>(object: &'a Value, name: &str) -> Result<&'a Value, EngError> {
    object
        .get(name)
        .ok_or_else(|| EngError::Checkpoint(format!("configuration lacks {name}")))
}

fn expect_u32(object: &Value, name: &str, expected: u32) -> Result<(), EngError> {
    u32_in(object, name, expected, expected).map(|_| ())
}

fn u32_in(object: &Value, name: &str, least: u32, most: u32) -> Result<u32, EngError> {
    let path = format!("text_config.{name}");
    let value = required(object, name)
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {path}")))?;
    let found = value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .ok_or_else(|| {
            EngError::Checkpoint(format!("configuration {path} must be a u32 integer"))
        })?;
    if !(least..=most).contains(&found) {
        let want = if least == most {
            least.to_string()
        } else {
            format!("{least} to {most}")
        };
        return Err(EngError::Checkpoint(format!(
            "configuration {path} is {found}, expected {want}"
        )));
    }
    Ok(found)
}

fn check_layer_types(text: &Value, layers: usize) -> Result<(), EngError> {
    let name = "text_config.layer_types";
    let value = required(text, "layer_types")
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {name}")))?;
    let kinds = value
        .as_array()
        .ok_or_else(|| EngError::Checkpoint(format!("configuration {name} must be an array")))?;
    if kinds.len() != layers {
        return Err(EngError::Checkpoint(format!(
            "configuration {name} has {} entries, expected {layers}",
            kinds.len()
        )));
    }
    for (index, layer) in kinds.iter().enumerate() {
        let expected = if index % 6 == 5 {
            "full_attention"
        } else {
            "sliding_attention"
        };
        if layer.as_str() != Some(expected) {
            return Err(EngError::Checkpoint(format!(
                "configuration {name}[{index}] is {layer}, expected {expected:?}"
            )));
        }
    }
    Ok(())
}

fn check_rope_parameters(text: &Value) -> Result<(), EngError> {
    let parameters = required(text, "rope_parameters").map_err(|_| {
        EngError::Checkpoint("configuration lacks text_config.rope_parameters".into())
    })?;
    if !parameters.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config.rope_parameters must be an object".into(),
        ));
    }
    let full = required(parameters, "full_attention").map_err(|_| {
        EngError::Checkpoint(
            "configuration lacks text_config.rope_parameters.full_attention".into(),
        )
    })?;
    if !full.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config.rope_parameters.full_attention must be an object".into(),
        ));
    }
    if let Some(factor) = full.get("factor")
        && factor.as_f64() != Some(1.0)
    {
        return Err(EngError::Checkpoint(
            "configuration text_config.rope_parameters.full_attention.factor must be the number 1.0".into(),
        ));
    }
    expect_string(
        full,
        "rope_type",
        "text_config.rope_parameters.full_attention.rope_type",
        "proportional",
    )?;
    expect_f64(
        full,
        "rope_theta",
        "text_config.rope_parameters.full_attention.rope_theta",
        1_000_000.0,
    )?;
    expect_f64(
        full,
        "partial_rotary_factor",
        "text_config.rope_parameters.full_attention.partial_rotary_factor",
        0.25,
    )?;

    let sliding = required(parameters, "sliding_attention").map_err(|_| {
        EngError::Checkpoint(
            "configuration lacks text_config.rope_parameters.sliding_attention".into(),
        )
    })?;
    if !sliding.is_object() {
        return Err(EngError::Checkpoint(
            "configuration text_config.rope_parameters.sliding_attention must be an object".into(),
        ));
    }
    expect_string(
        sliding,
        "rope_type",
        "text_config.rope_parameters.sliding_attention.rope_type",
        "default",
    )?;
    expect_f64(
        sliding,
        "rope_theta",
        "text_config.rope_parameters.sliding_attention.rope_theta",
        10_000.0,
    )
}

fn expect_f64(object: &Value, key: &str, path: &str, expected: f64) -> Result<(), EngError> {
    let value = required(object, key)
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {path}")))?;
    let found = value
        .as_f64()
        .ok_or_else(|| EngError::Checkpoint(format!("configuration {path} must be a number")))?;
    if found != expected {
        return Err(EngError::Checkpoint(format!(
            "configuration {path} is {found}, expected {expected}"
        )));
    }
    Ok(())
}

fn expect_null(object: &Value, name: &str) -> Result<(), EngError> {
    let path = format!("text_config.{name}");
    let value = required(object, name)
        .map_err(|_| EngError::Checkpoint(format!("configuration lacks {path}")))?;
    if value.is_null() {
        return Ok(());
    }
    Err(EngError::Checkpoint(format!(
        "configuration {path} is {value}, expected null"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn architecture_refusal_names_found_and_expected() {
        let root = json!({"architectures": ["OtherArch"]});
        let Err(EngError::Checkpoint(message)) = expect_architecture(&root, "TestArch") else {
            panic!("expected a checkpoint refusal");
        };
        assert_eq!(
            message,
            "configuration architectures is [\"OtherArch\"], expected [\"TestArch\"]"
        );
    }

    #[test]
    fn layer_type_refusal_names_found_and_expected() {
        let text = json!({"layer_types": ["full_attention", "sliding_attention"]});
        let Err(EngError::Checkpoint(message)) = check_layer_types(&text, 2) else {
            panic!("expected a checkpoint refusal");
        };
        assert_eq!(
            message,
            "configuration text_config.layer_types[0] is \"full_attention\", \
             expected \"sliding_attention\""
        );
    }

    #[test]
    fn null_refusal_names_the_found_value() {
        let text = json!({"use_bidirectional_attention": true});
        let Err(EngError::Checkpoint(message)) = expect_null(&text, "use_bidirectional_attention")
        else {
            panic!("expected a checkpoint refusal");
        };
        assert_eq!(
            message,
            "configuration text_config.use_bidirectional_attention is true, expected null"
        );
    }
}
