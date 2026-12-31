//! Unified `nemotron_h_moe` GGUF family (Nemotron-Labs-Cascade-3-30B-A3B and compatibles).
//!
//! Architecture descriptor parsed directly from GGUF header metadata (no safetensors
//! `config.json` required). Reuses Fifi's shared infrastructure end-to-end:
//! - Weight loading and dequantization: `weights::GgufWeights` (`Q8_0`, `Q5_0`, `IQ4_NL`, `MXFP4`,
//!   `F32`, `F16`, `BF16`).
//! - Tokenizer: `tokenizer::gguf::bundle_from_gguf_for` (`gpt2` + `tekken`).
//! - Block math: `nemotron35::forward::{rms_norm, mamba, attention_block_step_with_projector, moe}`
//!   (Mamba-2 SSM, NoPE GQA attention, 2-matrix ReLU² MoE with sigmoid + correction bias).
//! - Canonical state layout & prefix reuse: `family::step::host_state::mamba_f32_layout`
//!   (`RecurrentKind::Mamba`, `PositionEncoding::None`, two-plane F32 KV) + `HostStepState`.
//! - Serving, session, sampling & grammar: `SerialDecode`, `DecodeSession`, `Sampler`,
//!   `LazyGrammar`, `bounded_context`, `spawn_engine_noted`.

pub mod serve;
#[cfg(any(test, not(all(feature = "native-cuda", target_os = "linux"))))]
pub(crate) mod step;
pub(crate) mod weights;

use crate::{
    EngError,
    family::step::{host_state::mamba_f32_layout, layout::StepStateLayout},
    weights::{GgufHeader, MetaValue},
};

/// GGUF `general.architecture` identifier for Nemotron-H MoE checkpoints.
pub(crate) const ARCH: &str = "nemotron_h_moe";

/// Server family identifier for Nemotron-H MoE checkpoints.
pub(crate) const FAMILY: &str = "nemotron_h_moe";

/// Default Mamba-2 lower clamp for `dt`: none.
///
/// The checkpoint config has `time_step_min` = 0.001. The value bounds only the log-uniform
/// init of `dt_bias`. The runtime limit `time_step_limit` defaults to `(0.0, inf)`.
///
/// A clamp at 0.001 makes the step of 9.1% of the Cascade-3 heads up to 880x too large (median
/// 2.8x). Their learned `softplus(dt_bias)` is below 0.001, down to 1.1e-6.
///
/// The engine reads no runtime `time_step_limit` from a checkpoint. A checkpoint whose config
/// sets one would get no clamp.
pub(crate) const DEFAULT_TIME_STEP_MIN: f32 = 0.0;

/// Kind of each layer in a `nemotron_h_moe` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockKind {
    Mamba,
    Moe,
    Attention,
}

/// Complete model geometry parsed from `nemotron_h_moe.*` GGUF header metadata.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NemotronHMoeSpec {
    pub(crate) block_count: usize,
    pub(crate) context_length: u32,
    pub(crate) hidden_size: usize,
    pub(crate) vocab_size: usize,
    pub(crate) rms_eps: f32,
    // Attention (NoPE GQA)
    pub(crate) attention_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    // Mamba-2 SSM
    pub(crate) ssm_conv_kernel: usize,
    pub(crate) ssm_state_size: usize,
    pub(crate) ssm_group_count: usize,
    pub(crate) ssm_inner_size: usize,
    pub(crate) ssm_num_heads: usize,
    pub(crate) time_step_min: f32,
    // MoE (non-gated 2-matrix ReLU²)
    pub(crate) expert_count: usize,
    pub(crate) expert_used_count: usize,
    pub(crate) expert_group_count: usize,
    pub(crate) expert_group_used_count: usize,
    pub(crate) moe_intermediate_size: usize,
    pub(crate) shared_expert_intermediate_size: usize,
    pub(crate) shared_expert_count: usize,
    pub(crate) norm_topk_prob: bool,
    pub(crate) routed_scaling_factor: f32,
    // Layer topology
    pub(crate) blocks: Vec<BlockKind>,
}

fn classify_blocks(
    ff_lengths: &[u32],
    kv_counts: &[u32],
    moe_intermediate_size: usize,
) -> Result<(usize, Vec<BlockKind>), EngError> {
    let mut kv_heads = 0usize;
    let mut blocks = Vec::with_capacity(ff_lengths.len());
    for (i, (&ff, &kv)) in ff_lengths.iter().zip(kv_counts).enumerate() {
        if ff > 0 && kv > 0 {
            return Err(spec_err(format!(
                "block {i} has both feed_forward_length={ff} and head_count_kv={kv}"
            )));
        }
        if ff > 0 {
            if ff as usize != moe_intermediate_size {
                return Err(spec_err(format!(
                    "block {i} feed_forward_length={ff} != expert_feed_forward_length={moe_intermediate_size}"
                )));
            }
            blocks.push(BlockKind::Moe);
            continue;
        }
        if kv > 0 {
            let kv = kv as usize;
            if kv_heads == 0 {
                kv_heads = kv;
            } else if kv != kv_heads {
                return Err(spec_err(format!(
                    "block {i} head_count_kv={kv} differs from earlier attention blocks ({kv_heads})"
                )));
            }
            blocks.push(BlockKind::Attention);
            continue;
        }
        blocks.push(BlockKind::Mamba);
    }
    Ok((kv_heads, blocks))
}

impl NemotronHMoeSpec {
    /// Parses and validates a [`NemotronHMoeSpec`] from a GGUF header and its backing file path
    /// (needed to read the per-layer `ArrayMeta` slices `feed_forward_length` and `head_count_kv`).
    pub(crate) fn from_header_file(
        header: &GgufHeader,
        path: &std::path::Path,
    ) -> Result<Self, EngError> {
        let file = std::fs::File::open(path)
            .map_err(|e| spec_err(format!("open {}: {e}", path.display())))?;
        Self::from_header_with_reader(header, |offset, buf| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_exact_at(buf, offset)
                    .map_err(|e| spec_err(format!("read header array at {offset}: {e}")))
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = &file;
                f.seek(SeekFrom::Start(offset))
                    .and_then(|_| f.read_exact(buf))
                    .map_err(|e| spec_err(format!("read header array at {offset}: {e}")))
            }
        })
    }

    /// Parses and validates a [`NemotronHMoeSpec`] from a GGUF header and a range reader.
    pub(crate) fn from_header_with_reader(
        header: &GgufHeader,
        mut read_at: impl FnMut(u64, &mut [u8]) -> Result<(), EngError>,
    ) -> Result<Self, EngError> {
        crate::family::gguf_model::expect_architecture(header, ARCH, spec_err)?;

        let block_count = req_usize(header, "nemotron_h_moe.block_count")?;
        let context_length = req_u32(header, "nemotron_h_moe.context_length")?;
        let hidden_size = req_usize(header, "nemotron_h_moe.embedding_length")?;
        let vocab_size = req_usize(header, "nemotron_h_moe.vocab_size")?;
        let rms_eps = req_f32(header, "nemotron_h_moe.attention.layer_norm_rms_epsilon")?;

        let attention_heads = req_usize(header, "nemotron_h_moe.attention.head_count")?;
        let head_dim = req_usize(header, "nemotron_h_moe.attention.key_length")?;
        let value_length = req_usize(header, "nemotron_h_moe.attention.value_length")?;
        if value_length != head_dim {
            return Err(spec_err(format!(
                "value_length ({value_length}) must equal key_length ({head_dim})"
            )));
        }

        let ssm_conv_kernel = req_usize(header, "nemotron_h_moe.ssm.conv_kernel")?;
        let ssm_state_size = req_usize(header, "nemotron_h_moe.ssm.state_size")?;
        let ssm_group_count = req_usize(header, "nemotron_h_moe.ssm.group_count")?;
        let ssm_inner_size = req_usize(header, "nemotron_h_moe.ssm.inner_size")?;
        let ssm_num_heads = req_usize(header, "nemotron_h_moe.ssm.time_step_rank")?;

        let expert_count = req_usize(header, "nemotron_h_moe.expert_count")?;
        let expert_used_count = req_usize(header, "nemotron_h_moe.expert_used_count")?;
        let expert_group_count = req_usize(header, "nemotron_h_moe.expert_group_count")?;
        let expert_group_used_count = req_usize(header, "nemotron_h_moe.expert_group_used_count")?;
        let moe_intermediate_size = req_usize(header, "nemotron_h_moe.expert_feed_forward_length")?;
        let shared_expert_intermediate_size =
            req_usize(header, "nemotron_h_moe.expert_shared_feed_forward_length")?;
        let shared_expert_count = req_usize(header, "nemotron_h_moe.expert_shared_count")?;
        let norm_topk_prob = req_bool(header, "nemotron_h_moe.expert_weights_norm")?;
        let routed_scaling_factor = req_f32(header, "nemotron_h_moe.expert_weights_scale")?;

        let ff_lengths = req_u32_array(header, "nemotron_h_moe.feed_forward_length", &mut read_at)?;
        let kv_counts = req_u32_array(
            header,
            "nemotron_h_moe.attention.head_count_kv",
            &mut read_at,
        )?;
        if ff_lengths.len() != block_count || kv_counts.len() != block_count {
            return Err(spec_err(format!(
                "layer arrays must have length block_count ({block_count}), got ff={} kv={}",
                ff_lengths.len(),
                kv_counts.len()
            )));
        }

        let (kv_heads, blocks) = classify_blocks(&ff_lengths, &kv_counts, moe_intermediate_size)?;

        let spec = Self {
            block_count,
            context_length,
            hidden_size,
            vocab_size,
            rms_eps,
            attention_heads,
            kv_heads,
            head_dim,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_inner_size,
            ssm_num_heads,
            time_step_min: DEFAULT_TIME_STEP_MIN,
            expert_count,
            expert_used_count,
            expert_group_count,
            expert_group_used_count,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            shared_expert_count,
            norm_topk_prob,
            routed_scaling_factor,
            blocks,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.block_count == 0
            || self.context_length == 0
            || self.hidden_size == 0
            || self.vocab_size == 0
        {
            return Err(spec_err(
                "block_count, context_length, hidden_size, and vocab_size must be positive",
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(spec_err("rms_eps must be positive and finite"));
        }
        self.validate_ssm()?;
        self.validate_attention()?;
        self.validate_moe()
    }

    fn validate_ssm(&self) -> Result<(), EngError> {
        if self.ssm_num_heads == 0
            || self.ssm_inner_size == 0
            || self.ssm_state_size == 0
            || self.ssm_group_count == 0
            || self.ssm_conv_kernel == 0
            || !self.ssm_inner_size.is_multiple_of(self.ssm_num_heads)
            || !self.ssm_num_heads.is_multiple_of(self.ssm_group_count)
        {
            return Err(spec_err(
                "invalid Mamba-2 SSM geometry (heads, inner_size, state_size, group_count, conv_kernel)",
            ));
        }
        Ok(())
    }

    fn validate_attention(&self) -> Result<(), EngError> {
        if self.attention_count() > 0
            && (self.attention_heads == 0
                || self.kv_heads == 0
                || self.head_dim == 0
                || !self.attention_heads.is_multiple_of(self.kv_heads))
        {
            return Err(spec_err(
                "invalid attention geometry (head_count must be a multiple of kv_heads)",
            ));
        }
        Ok(())
    }

    fn validate_moe(&self) -> Result<(), EngError> {
        if self.moe_count() > 0
            && (self.expert_count == 0
                || self.expert_used_count == 0
                || self.expert_used_count > self.expert_count
                || self.expert_group_count == 0
                || self.expert_group_used_count == 0
                || !self.expert_count.is_multiple_of(self.expert_group_count)
                || self.moe_intermediate_size == 0
                || self.shared_expert_count != 1
                || self.shared_expert_intermediate_size == 0
                || !self.routed_scaling_factor.is_finite()
                || self.routed_scaling_factor <= 0.0)
        {
            return Err(spec_err("invalid MoE geometry or routing parameters"));
        }
        Ok(())
    }

    pub(crate) fn ssm_head_dim(&self) -> usize {
        self.ssm_inner_size / self.ssm_num_heads
    }

    /// `conv_dim = inner_size + 2 * group_count * state_size` (x, B, C concatenated).
    pub(crate) fn conv_dim(&self) -> usize {
        self.ssm_inner_size + 2 * self.ssm_group_count * self.ssm_state_size
    }

    /// `in_proj_dim = inner_size (z) + conv_dim (x, B, C) + num_heads (dt)`.
    #[cfg(any(test, not(all(feature = "native-cuda", target_os = "linux"))))]
    pub(crate) fn ssm_in_dim(&self) -> usize {
        self.ssm_inner_size + self.conv_dim() + self.ssm_num_heads
    }

    pub(crate) fn mamba_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| **b == BlockKind::Mamba)
            .count()
    }

    pub(crate) fn attention_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| **b == BlockKind::Attention)
            .count()
    }

    pub(crate) fn moe_count(&self) -> usize {
        self.blocks.iter().filter(|b| **b == BlockKind::Moe).count()
    }

    /// Canonical shared [`StepStateLayout`] for `context_limit` positions:
    /// `RecurrentKind::Mamba` slots + two-plane F32 NoPE attention visits.
    pub(crate) fn canonical_state_layout(
        &self,
        context_limit: u32,
    ) -> Result<StepStateLayout, EngError> {
        let rows = usize::try_from(context_limit)
            .map_err(|_| spec_err("context_limit exceeds host usize"))?;
        mamba_f32_layout(
            rows,
            self.mamba_count(),
            self.conv_dim() * self.ssm_conv_kernel,
            self.ssm_num_heads * self.ssm_head_dim() * self.ssm_state_size,
            self.attention_count(),
            self.kv_heads as u64,
            self.head_dim as u64,
        )
    }

    /// Shared `family::step::recipe::Layer` representation for this checkpoint.
    ///
    /// Maps every block onto Fifi's unified recipe contract (`Mixer::Mamba`,
    /// `Mixer::Attend(Scoring::rotary)` for NoPE GQA, `Forward::RoutedUngated` for 2-matrix
    /// ReLU² MoE, and single-half `Mixer::None` / `Forward::None`).
    #[cfg(any(
        feature = "native-cuda",
        all(
            test,
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        )
    ))]
    pub(crate) fn recipe_layers(&self) -> Vec<crate::family::step::recipe::Layer> {
        use crate::family::step::{
            attend::Scoring,
            recipe::{Forward, Layer, MambaNames, Mixer, Site, number_slots},
        };
        let mut layers: Vec<Layer> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let stem = format!("blk.{i}");
                let n = |tail: &str| format!("{stem}.{tail}");
                match kind {
                    BlockKind::Mamba => Layer {
                        norms: [Some(n("attn_norm.weight")), None],
                        site: Site::Plain,
                        mixer: Mixer::Mamba {
                            names: Box::new(MambaNames {
                                in_proj: n("ssm_in.weight"),
                                out_proj: n("ssm_out.weight"),
                                conv_weight: n("ssm_conv1d.weight"),
                                conv_bias: n("ssm_conv1d.bias"),
                                dt_bias: n("ssm_dt.bias"),
                                a: n("ssm_a"),
                                d: n("ssm_d"),
                                norm: n("ssm_norm.weight"),
                            }),
                            slot: 0,
                        },
                        forward: Forward::None,
                    },
                    BlockKind::Moe => Layer {
                        norms: [None, Some(n("attn_norm.weight"))],
                        site: Site::Plain,
                        mixer: Mixer::None,
                        forward: Forward::RoutedUngated {
                            router: n("ffn_gate_inp.weight"),
                            bias: Some(n("exp_probs_b.bias")),
                            stacks: [n("ffn_up_exps.weight"), n("ffn_down_exps.weight")],
                            shared: Some([n("ffn_up_shexp.weight"), n("ffn_down_shexp.weight")]),
                        },
                    },
                    BlockKind::Attention => Layer {
                        norms: [Some(n("attn_norm.weight")), None],
                        site: Site::Plain,
                        mixer: Mixer::Attend {
                            scoring: Scoring::rotary(stem, None, false),
                            slot: 0,
                        },
                        forward: Forward::None,
                    },
                }
            })
            .collect();
        number_slots(&mut layers);
        layers
    }

    /// Exact tensor name inventory expected in the GGUF file.
    #[cfg(any(test, not(all(feature = "native-cuda", target_os = "linux"))))]
    pub(crate) fn expected_tensors(&self) -> Vec<String> {
        let mut names = vec![
            "token_embd.weight".to_owned(),
            "output_norm.weight".to_owned(),
            "output.weight".to_owned(),
        ];
        for (i, kind) in self.blocks.iter().enumerate() {
            names.push(format!("blk.{i}.attn_norm.weight"));
            match kind {
                BlockKind::Mamba => {
                    for s in [
                        "ssm_in.weight",
                        "ssm_out.weight",
                        "ssm_conv1d.weight",
                        "ssm_conv1d.bias",
                        "ssm_a",
                        "ssm_d",
                        "ssm_dt.bias",
                        "ssm_norm.weight",
                    ] {
                        names.push(format!("blk.{i}.{s}"));
                    }
                }
                BlockKind::Moe => {
                    for s in [
                        "ffn_gate_inp.weight",
                        "exp_probs_b.bias",
                        "ffn_up_exps.weight",
                        "ffn_down_exps.weight",
                        "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight",
                    ] {
                        names.push(format!("blk.{i}.{s}"));
                    }
                }
                BlockKind::Attention => {
                    for s in [
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "attn_output.weight",
                    ] {
                        names.push(format!("blk.{i}.{s}"));
                    }
                }
            }
        }
        names
    }
}

fn spec_err(msg: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("{FAMILY}: {}", msg.into()))
}

fn req_u32(header: &GgufHeader, key: &str) -> Result<u32, EngError> {
    match header.meta(key) {
        Some(MetaValue::U32(v)) => Ok(*v),
        Some(MetaValue::I32(v)) if *v >= 0 => Ok(*v as u32),
        Some(MetaValue::U64(v)) => {
            u32::try_from(*v).map_err(|_| spec_err(format!("{key} overflow")))
        }
        _ => Err(spec_err(format!("missing or non-u32 metadata key {key}"))),
    }
}

fn req_usize(header: &GgufHeader, key: &str) -> Result<usize, EngError> {
    usize::try_from(req_u32(header, key)?).map_err(|_| spec_err(format!("{key} exceeds usize")))
}

fn req_f32(header: &GgufHeader, key: &str) -> Result<f32, EngError> {
    match header.meta(key) {
        Some(MetaValue::F32(v)) if v.is_finite() => Ok(*v),
        Some(MetaValue::F64(v)) if v.is_finite() => Ok(*v as f32),
        _ => Err(spec_err(format!(
            "missing or non-finite f32 metadata key {key}"
        ))),
    }
}

fn req_bool(header: &GgufHeader, key: &str) -> Result<bool, EngError> {
    header
        .meta_bool(key)
        .ok_or_else(|| spec_err(format!("missing or non-bool metadata key {key}")))
}

fn req_u32_array(
    header: &GgufHeader,
    key: &str,
    read_at: &mut impl FnMut(u64, &mut [u8]) -> Result<(), EngError>,
) -> Result<Vec<u32>, EngError> {
    let Some(MetaValue::Array(meta)) = header.meta(key) else {
        return Err(spec_err(format!("missing or non-array metadata key {key}")));
    };
    let byte_len = meta
        .byte_range
        .end
        .checked_sub(meta.byte_range.start)
        .ok_or_else(|| spec_err(format!("{key} invalid byte range")))?;
    let elem_size = match meta.elem_type {
        4 | 5 => 4u64, // u32 / i32
        other => {
            return Err(spec_err(format!(
                "{key} element type {other} is not u32/i32"
            )));
        }
    };
    if byte_len != meta.len.saturating_mul(elem_size) {
        return Err(spec_err(format!(
            "{key} byte length {byte_len} != {} * {elem_size}",
            meta.len
        )));
    }
    let mut buf = vec![0u8; byte_len as usize];
    read_at(meta.byte_range.start, &mut buf)?;
    let mut out = Vec::with_capacity(meta.len as usize);
    for chunk in buf.as_chunks::<4>().0 {
        if meta.elem_type == 4 {
            out.push(u32::from_le_bytes(*chunk));
        } else {
            let v = i32::from_le_bytes(*chunk);
            if v < 0 {
                return Err(spec_err(format!("{key} contains negative value {v}")));
            }
            out.push(v as u32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv_str(k: &str, v: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(8u32.to_le_bytes()); // string
        b.extend((v.len() as u64).to_le_bytes());
        b.extend(v.as_bytes());
        b
    }

    fn kv_u32(k: &str, v: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(4u32.to_le_bytes()); // u32
        b.extend(v.to_le_bytes());
        b
    }

    fn kv_f32(k: &str, v: f32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(6u32.to_le_bytes()); // f32
        b.extend(v.to_le_bytes());
        b
    }

    fn kv_bool(k: &str, v: bool) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(7u32.to_le_bytes()); // bool
        b.push(u8::from(v));
        b
    }

    fn kv_u32_arr(k: &str, vals: &[u32]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(9u32.to_le_bytes()); // array
        b.extend(4u32.to_le_bytes()); // u32 elem
        b.extend((vals.len() as u64).to_le_bytes());
        for v in vals {
            b.extend(v.to_le_bytes());
        }
        b
    }

    fn tiny_header_bytes() -> Vec<u8> {
        let kvs = [
            kv_str("general.architecture", "nemotron_h_moe"),
            kv_u32("nemotron_h_moe.block_count", 3),
            kv_u32("nemotron_h_moe.context_length", 1024),
            kv_u32("nemotron_h_moe.embedding_length", 32),
            kv_u32("nemotron_h_moe.vocab_size", 64),
            kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5),
            kv_u32("nemotron_h_moe.attention.head_count", 4),
            kv_u32("nemotron_h_moe.attention.key_length", 8),
            kv_u32("nemotron_h_moe.attention.value_length", 8),
            kv_u32("nemotron_h_moe.ssm.conv_kernel", 4),
            kv_u32("nemotron_h_moe.ssm.state_size", 4),
            kv_u32("nemotron_h_moe.ssm.group_count", 2),
            kv_u32("nemotron_h_moe.ssm.inner_size", 16),
            kv_u32("nemotron_h_moe.ssm.time_step_rank", 4),
            kv_u32("nemotron_h_moe.expert_count", 4),
            kv_u32("nemotron_h_moe.expert_used_count", 2),
            kv_u32("nemotron_h_moe.expert_group_count", 1),
            kv_u32("nemotron_h_moe.expert_group_used_count", 1),
            kv_u32("nemotron_h_moe.expert_feed_forward_length", 16),
            kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", 32),
            kv_u32("nemotron_h_moe.expert_shared_count", 1),
            kv_bool("nemotron_h_moe.expert_weights_norm", true),
            kv_f32("nemotron_h_moe.expert_weights_scale", 2.5),
            kv_u32_arr("nemotron_h_moe.feed_forward_length", &[0, 16, 0]),
            kv_u32_arr("nemotron_h_moe.attention.head_count_kv", &[0, 0, 2]),
        ];
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes()); // tensors
        out.extend((kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend(kv);
        }
        out
    }

    #[test]
    fn parses_valid_hybrid_spec_and_canonical_state_layout() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, tiny_header_bytes()).unwrap();
        let header = crate::weights::shared_header(&path, 1 << 20).unwrap();
        let spec = NemotronHMoeSpec::from_header_file(&header, &path).unwrap();

        assert_eq!(
            spec.blocks,
            vec![BlockKind::Mamba, BlockKind::Moe, BlockKind::Attention]
        );
        assert_eq!(spec.mamba_count(), 1);
        assert_eq!(spec.moe_count(), 1);
        assert_eq!(spec.attention_count(), 1);
        assert_eq!(spec.ssm_head_dim(), 4);
        assert_eq!(spec.conv_dim(), 32); // 16 + 2 * 2 * 4
        assert_eq!(spec.ssm_in_dim(), 52); // 16 + 32 + 4
        assert_eq!(spec.time_step_min, 0.0); // the reference applies no runtime dt clamp
        assert_eq!(
            spec.expected_tensors().len(),
            3 + (1 + 8) + (1 + 6) + (1 + 4)
        );

        let layout = spec.canonical_state_layout(64).unwrap();
        assert!(layout.standalone_bytes().unwrap() > 0);

        #[cfg(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        ))]
        {
            // Shared recipe::Layer inventory matches expected_tensors() 1-for-1.
            let mut recipe_tensors: Vec<String> = vec![
                "token_embd.weight".to_owned(),
                "output_norm.weight".to_owned(),
                "output.weight".to_owned(),
            ];
            for layer in spec.recipe_layers() {
                recipe_tensors.extend(layer.tensors());
            }
            let mut expected = spec.expected_tensors();
            recipe_tensors.sort();
            expected.sort();
            assert_eq!(recipe_tensors, expected);
        }
    }
}
