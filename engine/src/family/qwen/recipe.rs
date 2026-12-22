//! Qwen routed-expert GGUF header parser over the shared [`crate::family::step::trunk_recipe`]
//! builder.

use crate::EngError;
use crate::family::step::loop_shape::{LoopShape, RopePlan};
#[cfg(test)]
pub(crate) use crate::family::step::trunk_recipe::layers;
pub(crate) use crate::family::step::trunk_recipe::{Blocks, Model, every_nth_attends};
use crate::weights::{GgufHeader, MetaValue};

/// The architecture name of the routed-expert models of the lineage.
pub(crate) const ROUTED_EXPERTS: &str = "qwen35moe";

/// The routed-expert model of `header`: every `full_attention_interval`-th block attends, the
/// delta inputs are stored apart, the feed-forward is a block of experts beside a gated shared
/// expert, and rotary parameters (including optional YaRN scaling) are validated through
/// [`crate::family::yarn_policy::YarnPolicy`]. Refuses a header of another architecture.
pub(crate) fn routed_experts(header: &GgufHeader) -> Result<Model, EngError> {
    routed_experts_with_override(header, crate::family::yarn_policy::env_scale_override()?)
}

pub(crate) fn routed_experts_with_override(
    header: &GgufHeader,
    scale_override: Option<crate::family::yarn_policy::RopeScaleOverride>,
) -> Result<Model, EngError> {
    let arch = ROUTED_EXPERTS;
    let reject = |what: String| EngError::Checkpoint(format!("{arch}: {what}"));
    if header.meta("general.architecture") != Some(&MetaValue::String(arch.to_owned())) {
        return Err(reject("general.architecture is another model's".to_owned()));
    }
    let count = |key: &str| -> Result<usize, EngError> {
        header
            .meta_u32(&format!("{arch}.{key}"))
            .map(|v| v as usize)
            .filter(|v| *v > 0)
            .ok_or_else(|| reject(format!("{key} is missing, zero or not a u32")))
    };
    let real = |key: &str| -> Result<f32, EngError> {
        match header.meta(&format!("{arch}.{key}")) {
            Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
            _ => Err(reject(format!("{key} is missing or not a positive f32"))),
        }
    };
    let (value_heads, inner) = (count("ssm.time_step_rank")?, count("ssm.inner_size")?);
    let expert_width = count("expert_feed_forward_length")?;
    if expert_width != count("expert_shared_feed_forward_length")? {
        return Err(reject(
            "the shared expert is not as wide as the experts".to_owned(),
        ));
    }
    if !inner.is_multiple_of(value_heads) {
        return Err(reject(
            "the delta value heads do not divide its inner width".to_owned(),
        ));
    }
    let head_dim = count("attention.key_length")?;
    if head_dim != count("attention.value_length")? {
        return Err(reject("attention key and value lengths differ".to_owned()));
    }
    let vocab = match header.meta("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(meta)) => meta.len as usize,
        _ => return Err(reject("tokenizer.ggml.tokens is missing".to_owned())),
    };
    let context = count("context_length")?;
    let shape = LoopShape {
        hidden: count("embedding_length")?,
        feed_forward: expert_width,
        heads_q: count("attention.head_count")?,
        heads_kv: count("attention.head_count_kv")?,
        head_dim,
        delta_key_heads: count("ssm.group_count")?,
        delta_key_dim: count("ssm.state_size")?,
        delta_value_heads: value_heads,
        delta_value_dim: inner / value_heads,
        conv_kernel: count("ssm.conv_kernel")?,
        vocab,
        context,
        eps: real("attention.layer_norm_rms_epsilon")?,
    };
    if scale_override.is_some()
        && matches!(
            header.meta(&format!("{arch}.rope.scaling.type")),
            Some(MetaValue::String(kind)) if kind == "yarn"
        )
    {
        return Err(EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR cannot override {arch} checkpoints with built-in YaRN scaling"
        )));
    }
    let yarn =
        crate::family::yarn_policy::YarnPolicy::from_header_for_arch(header, arch, scale_override)?;
    yarn.checked_for_head_dim(head_dim, arch)?;
    let mut shape = shape;
    if scale_override.is_some() {
        shape.context = crate::family::yarn_policy::scaled_context_ceiling(
            u32::try_from(context).unwrap_or(u32::MAX),
            scale_override,
        ) as usize;
    }
    Ok(Model {
        family: "qwen",
        shape,
        visits: every_nth_attends(count("block_count")?, count("full_attention_interval")?),
        blocks: Blocks {
            split_delta_inputs: true,
            experts: true,
        },
        experts: Some((count("expert_count")?, count("expert_used_count")?)),
        identity: crate::family::kv_format::policy::checkpoint_identity(header)
            .map_err(|e| reject(format!("{e:?}")))?,
        rope: RopePlan {
            dims: yarn.rotary_dim(),
            sections: [yarn.pair_count(), 0, 0, 0],
            freq_base: yarn.freq_base() as f32,
            factor: yarn.factor() as f32,
            original_context: yarn.orig_context_len(),
        },
    })
}

/// The model of the lineage a file holds and the routing of its two-stream range: the
/// routed-expert model by its architecture name, the looped model otherwise (its own reader
/// refuses a header that is neither).
#[cfg(feature = "native-cuda")]
pub(crate) fn model_of(
    file: &std::sync::Arc<crate::weights::GgufWeights>,
) -> Result<(Model, crate::family::step::loop_step::step::Routing), EngError> {
    use crate::family::step::loop_step::step::{Routing, looped};
    if file.header().meta("general.architecture") == Some(&MetaValue::String(ROUTED_EXPERTS.into()))
    {
        return Ok((
            routed_experts(file.header())?,
            Routing {
                pre_scale: 1.0,
                iterations: 1,
                fixed_identity: true,
            },
        ));
    }
    let host =
        crate::family::qwen::sensenova::weights::LoopWeights::open(std::sync::Arc::clone(file))?;
    let identity = crate::family::kv_format::policy::checkpoint_identity(file.header())?;
    Ok((
        looped(host.shape(), host.plan().visits(), host.rope(), identity),
        host.plan().routing(),
    ))
}
