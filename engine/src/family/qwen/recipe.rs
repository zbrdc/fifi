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
    let count = |key: &str| header.meta_arch_nonzero_usize(arch, key);
    let real = |key: &str| header.meta_arch_positive_f32(arch, key);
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

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::family::yarn_policy::{
        RopeScaleOverride,
        test_support::{Kv, build_header, kv_f32, kv_str, kv_str_array, kv_u32},
    };
    use crate::weights::GgufType;

    fn qwen35moe_base_kvs() -> Vec<Kv> {
        vec![
            kv_str("general.architecture", "qwen35moe"),
            kv_u32("general.file_type", 15),
            kv_u32("qwen35moe.ssm.time_step_rank", 8),
            kv_u32("qwen35moe.ssm.inner_size", 64),
            kv_u32("qwen35moe.expert_feed_forward_length", 128),
            kv_u32("qwen35moe.expert_shared_feed_forward_length", 128),
            kv_u32("qwen35moe.attention.key_length", 64),
            kv_u32("qwen35moe.attention.value_length", 64),
            kv_str_array("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
            kv_u32("qwen35moe.context_length", 32_768),
            kv_u32("qwen35moe.embedding_length", 256),
            kv_u32("qwen35moe.attention.head_count", 4),
            kv_u32("qwen35moe.attention.head_count_kv", 2),
            kv_u32("qwen35moe.ssm.group_count", 2),
            kv_u32("qwen35moe.ssm.state_size", 16),
            kv_u32("qwen35moe.ssm.conv_kernel", 4),
            kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32("qwen35moe.block_count", 8),
            kv_u32("qwen35moe.full_attention_interval", 4),
            kv_u32("qwen35moe.expert_count", 8),
            kv_u32("qwen35moe.expert_used_count", 2),
            kv_u32("qwen35moe.rope.dimension_count", 64),
            kv_f32("qwen35moe.rope.freq_base", 1_000_000.0),
        ]
    }

    #[test]
    fn qwen_routed_experts_accepts_unscaled_and_yarn_and_rejects_unsupported_rope() {
        // 1. Unscaled qwen35moe header produces identical RopePlan defaults.
        let unscaled = build_header(&qwen35moe_base_kvs(), &[]);
        let model = routed_experts(&unscaled).expect("unscaled qwen35moe loads");
        assert_eq!(model.rope.dims, 64);
        assert_eq!(model.rope.sections, [32, 0, 0, 0]);
        assert_eq!(model.rope.freq_base, 1_000_000.0);
        assert_eq!(model.rope.factor, 1.0);
        assert_eq!(model.rope.original_context, 32_768);

        // 2. YaRN-scaled qwen35moe header propagates exact factor and original_context.
        let mut yarn_kvs = qwen35moe_base_kvs();
        yarn_kvs.push(kv_str("qwen35moe.rope.scaling.type", "yarn"));
        yarn_kvs.push(kv_f32("qwen35moe.rope.scaling.factor", 4.0));
        yarn_kvs.push(kv_u32(
            "qwen35moe.rope.scaling.original_context_length",
            8_192,
        ));
        let yarn_header = build_header(&yarn_kvs, &[]);
        let yarn_model = routed_experts(&yarn_header).expect("yarn qwen35moe loads");
        assert_eq!(yarn_model.rope.dims, 64);
        assert_eq!(yarn_model.rope.sections, [32, 0, 0, 0]);
        assert_eq!(yarn_model.rope.freq_base, 1_000_000.0);
        assert_eq!(yarn_model.rope.factor, 4.0);
        assert_eq!(yarn_model.rope.original_context, 8_192);

        // 3. Unsupported scaling type "linear" fails loud with EngError::Checkpoint.
        let mut linear_kvs = qwen35moe_base_kvs();
        linear_kvs.push(kv_str("qwen35moe.rope.scaling.type", "linear"));
        linear_kvs.push(kv_f32("qwen35moe.rope.scaling.factor", 2.0));
        let linear_header = build_header(&linear_kvs, &[]);
        let err = routed_experts(&linear_header)
            .err()
            .expect("linear scaling must fail");
        assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        assert!(err.describe().contains("linear"));

        // 4. Unexpected rope_freqs.weight tensor fails loud with EngError::Checkpoint.
        let freqs_header = build_header(
            &qwen35moe_base_kvs(),
            &[("rope_freqs.weight", GgufType::F32, &[32])],
        );
        let err = routed_experts(&freqs_header)
            .err()
            .expect("rope_freqs.weight must fail");
        assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        assert!(err.describe().contains("rope_freqs.weight"));

        // 5. Opt-in override extends unscaled qwen35moe and refuses built-in YaRN.
        let ext =
            routed_experts_with_override(&unscaled, Some(RopeScaleOverride::with_factor(2.0)))
                .expect("unscaled qwen35moe accepts 2x YaRN override");
        assert_eq!(ext.rope.factor, 2.0);
        assert_eq!(ext.shape.context, 65_536);
        let err =
            routed_experts_with_override(&yarn_header, Some(RopeScaleOverride::with_factor(2.0)))
                .err()
                .expect("override on built-in YaRN must fail closed");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }
}
