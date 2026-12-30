//! Shared loop-step model dimensions and YaRN-scaled MRoPE planning.
//!
//! Promoted from `family::qwen::sensenova` so shared modules (`step`, `kv_format`, `server`)
//! and non-Qwen families (`flint`, `muse_glimmer`, `minicpm5`) describe step shapes and rotary
//! tables without importing from a vendor-specific tree.

use crate::{
    EngError,
    weights::{ArrayMeta, GgufHeader, GgufWeights, MetaValue},
};

/// Model dimensions consumed by the shared `LoopStep` runtime and KV structural keys.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub(crate) struct LoopShape {
    pub(crate) hidden: usize,
    pub(crate) feed_forward: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    /// GDN key heads (`ssm.group_count`). Key dim is `ssm.state_size`.
    pub(crate) delta_key_heads: usize,
    pub(crate) delta_key_dim: usize,
    /// GDN value heads (`ssm.time_step_rank`). Value dim is `inner / heads`.
    pub(crate) delta_value_heads: usize,
    pub(crate) delta_value_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) vocab: usize,
    /// `attention.context_length`: the recurrent state has no trim, so the
    /// whole committed history must stay under it.
    pub(crate) context: usize,
    pub(crate) eps: f32,
}

impl LoopShape {
    pub(crate) fn delta_inner(&self) -> usize {
        self.delta_value_heads * self.delta_value_dim
    }
    /// Conv channels `[q | k | v]` of the fused `attn_qkv_gate` projection.
    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.delta_key_heads * self.delta_key_dim + self.delta_inner()
    }
    /// Output rows of `attn_qkv_gate`: conv channels plus the `z` gate.
    pub(crate) fn qkvz_dim(&self) -> usize {
        self.conv_dim() + self.delta_inner()
    }
}

/// YaRN-scaled MRoPE geometry of full-attention layers.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct RopePlan {
    /// Rotary dimension count (even), the first dimensions of each head.
    pub(crate) dims: usize,
    /// Section sizes in pair units: temporal, height, width, extra.
    pub(crate) sections: [usize; 4],
    pub(crate) freq_base: f32,
    /// YaRN scale factor (`rope.scaling.factor`).
    pub(crate) factor: f32,
    /// Context the frequencies were trained at.
    pub(crate) original_context: usize,
}

impl RopePlan {
    pub(crate) fn from_header(
        weights: &GgufWeights,
        header: &GgufHeader,
        arch: &str,
    ) -> Result<Self, EngError> {
        let dims = parse_rope_dims(header, arch)?;
        if header
            .meta(&format!("{arch}.rope.scaling.attn_factor"))
            .is_some_and(|value| value != &MetaValue::F32(1.0))
        {
            return Err(rope_err(
                arch,
                "non-default rope attention scaling is unsupported",
            ));
        }
        let (factor, original) = parse_rope_scaling(header, arch)?;
        let freq_base = match scalar_meta(header, arch, &format!("{arch}.rope.freq_base"))? {
            MetaValue::F32(v) => v,
            _ => return Err(rope_err(arch, "rope.freq_base is not an f32")),
        };
        let sections = parse_rope_sections(weights, header, arch, dims)?;
        if !(factor.is_finite() && freq_base.is_finite() && freq_base > 1.0) {
            return Err(rope_err(arch, "rope scaling parameters are out of range"));
        }
        Ok(Self {
            dims,
            sections,
            freq_base,
            factor,
            original_context: original,
        })
    }
}

fn rope_err(arch: &str, message: &str) -> EngError {
    EngError::Checkpoint(format!("{arch}: {message}"))
}

fn parse_rope_dims(header: &GgufHeader, arch: &str) -> Result<usize, EngError> {
    let dims = match scalar_meta(header, arch, &format!("{arch}.rope.dimension_count"))? {
        MetaValue::U32(v) => v as usize,
        _ => return Err(rope_err(arch, "rope.dimension_count is not a u32")),
    };
    if dims == 0 || !dims.is_multiple_of(2) {
        return Err(rope_err(
            arch,
            "rope.dimension_count must be even and positive",
        ));
    }
    Ok(dims)
}

fn parse_rope_scaling(header: &GgufHeader, arch: &str) -> Result<(f32, usize), EngError> {
    let scaling = format!("{arch}.rope.scaling.type");
    if header.meta(&scaling).is_none() {
        // No scaling block: the trained frequencies run unchanged over the model context.
        let context = match scalar_meta(header, arch, &format!("{arch}.context_length"))? {
            MetaValue::U32(v) => v as usize,
            _ => return Err(rope_err(arch, "context_length is not a u32")),
        };
        return Ok((1.0, context));
    }
    match scalar_meta(header, arch, &scaling)? {
        MetaValue::String(kind) if kind == "yarn" => {}
        _ => return Err(rope_err(arch, "only yarn rope scaling is supported")),
    }
    let factor = match scalar_meta(header, arch, &format!("{arch}.rope.scaling.factor"))? {
        MetaValue::F32(v) => v,
        _ => return Err(rope_err(arch, "rope.scaling.factor is not an f32")),
    };
    let original = match scalar_meta(
        header,
        arch,
        &format!("{arch}.rope.scaling.original_context_length"),
    )? {
        MetaValue::U32(v) => v as usize,
        _ => {
            return Err(rope_err(
                arch,
                "rope.scaling.original_context_length is not a u32",
            ));
        }
    };
    if !(factor.is_finite() && factor > 1.0) || original == 0 {
        return Err(rope_err(arch, "rope scaling parameters are out of range"));
    }
    Ok((factor, original))
}

fn parse_rope_sections(
    weights: &GgufWeights,
    header: &GgufHeader,
    arch: &str,
    dims: usize,
) -> Result<[usize; 4], EngError> {
    let meta = match header.meta(&format!("{arch}.rope.dimension_sections")) {
        Some(MetaValue::Array(meta)) => meta,
        _ => {
            return Err(rope_err(
                arch,
                "rope.dimension_sections is missing or not an array",
            ));
        }
    };
    if meta.len != 4 || !matches!(meta.elem_type, 4 | 5) {
        return Err(rope_err(
            arch,
            "rope.dimension_sections must hold four sections",
        ));
    }
    let bytes = meta_array_bytes(weights, meta, 16)?;
    let mut sections = [0usize; 4];
    for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        sections[i] = u32::from_le_bytes(*chunk) as usize;
    }
    if sections.iter().sum::<usize>() != dims / 2 {
        return Err(rope_err(
            arch,
            "rope.dimension_sections must sum to half the rotary dimensions",
        ));
    }
    Ok(sections)
}

fn scalar_meta(header: &GgufHeader, arch: &str, key: &str) -> Result<MetaValue, EngError> {
    header
        .meta(key)
        .cloned()
        .ok_or_else(|| EngError::Checkpoint(format!("{arch}: metadata key {key} is missing")))
        .and_then(|value| {
            if matches!(value, MetaValue::Array(_)) {
                Err(EngError::Checkpoint(format!(
                    "{arch}: metadata key {key} must be a scalar"
                )))
            } else {
                Ok(value)
            }
        })
}

fn meta_array_bytes(
    weights: &GgufWeights,
    meta: &ArrayMeta,
    len: usize,
) -> Result<Vec<u8>, EngError> {
    let mut buf = vec![0u8; len];
    weights.read_header_range(meta.byte_range.start, &mut buf)?;
    Ok(buf)
}

/// The per-pair inverse frequencies of the YaRN rope as a table. The table holds the same
/// progressive powers and the same ramp blend the host reference applies inline. Thus a device
/// table built here agrees with the host reference by construction (the kernel reads
/// `pos * table[i]` where the host applies `theta * blend`).
#[cfg_attr(
    all(not(test), not(feature = "native-cuda")),
    expect(
        dead_code,
        reason = "read by the native-cuda steps and the family tests"
    )
)]
pub(crate) fn yarn_inv_freq(rope: &RopePlan) -> Vec<f32> {
    let dims = rope.dims;
    let half = dims / 2;
    let base = rope.freq_base;
    let freq_scale = 1.0 / rope.factor;
    let low = corr_dim(dims, rope.original_context as f32, 32.0, base)
        .floor()
        .max(0.0);
    let high = corr_dim(dims, rope.original_context as f32, 1.0, base)
        .ceil()
        .min(dims as f32 - 1.0);
    let mut theta = 1.0f32;
    let theta_scale = base.powf(-2.0 / dims as f32);
    let mut table = Vec::with_capacity(half);
    for i in 0..half {
        let ramp = ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
        table.push(theta * ((1.0 - ramp) + freq_scale * ramp));
        theta *= theta_scale;
    }
    table
}

/// YaRN correction boundary: `dims * ln(orig / (beta * 2pi)) / (2 ln base)` —
/// the dim index where a `beta`-wavelength fits the original context.
/// `low` clamps at 0 and `high` at `dims - 1`, as in `ggml_rope_yarn_corr_dims`.
pub(in crate::family) fn corr_dim(dims: usize, orig: f32, beta: f32, base: f32) -> f32 {
    dims as f32 * (orig / (beta * std::f32::consts::TAU)).ln() / (2.0 * base.ln())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::GgufLimits;

    /// A header with no `rope.scaling` block plans the trained frequencies unchanged: the
    /// shape of a checkpoint trained without YaRN, such as the SenseNova Decision file.
    #[test]
    fn a_header_without_a_scaling_block_keeps_the_trained_frequencies() {
        use crate::tokenizer::gguf::tests::{gguf_file, kv, kv_array};
        let sections: Vec<Vec<u8>> = [2u32, 0, 0, 0]
            .iter()
            .map(|section| section.to_le_bytes().to_vec())
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rope.gguf");
        std::fs::write(
            &path,
            gguf_file(&[
                kv("t.rope.dimension_count", 4, &4u32.to_le_bytes()),
                kv("t.context_length", 4, &4_096u32.to_le_bytes()),
                kv("t.rope.freq_base", 6, &10_000f32.to_le_bytes()),
                kv_array("t.rope.dimension_sections", 4, &sections),
            ]),
        )
        .unwrap();
        let limits = GgufLimits {
            max_header_bytes: 1 << 20,
            max_tensor_bytes: 1 << 20,
        };
        let weights = GgufWeights::open_any_type(&path, limits, None).unwrap();
        let rope = RopePlan::from_header(&weights, weights.header(), "t").unwrap();
        assert_eq!(
            rope,
            RopePlan {
                dims: 4,
                sections: [2, 0, 0, 0],
                freq_base: 10_000.0,
                factor: 1.0,
                original_context: 4_096,
            }
        );
        // With this plan a position turns each pair by its trained frequency, whatever the
        // ramp: the factor is 1.
        let mut head = vec![1.0f32, 1.0, 0.0, 0.0];
        crate::family::qwen::sensenova::step::apply_yarn(&mut head, &rope, 3);
        for (pair, theta) in [3.0f32, 3.0 * 10_000f32.powf(-2.0 / 4.0)]
            .into_iter()
            .enumerate()
        {
            assert!((head[pair] - theta.cos()).abs() < 1e-6, "pair {pair}");
            assert!((head[pair + 2] - theta.sin()).abs() < 1e-6, "pair {pair}");
        }
    }
}
