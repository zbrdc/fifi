//! Shared Muse Glimmer 1.5 GGUF metadata and geometry specification for CUDA and Metal.
//!
//! Translates a `general.architecture == "muse-glimmer"` GGUF header into checked model
//! geometry, per-visit [`attend::Dims`] (mixed Full-NoPE and SWA RoPE), per-visit
//! [`SlidingWindow`] rings, and the canonical [`PositionEncoding`].
//!
//! Checked against `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (llama.cpp PR #27149 export):
//! - Dense SwiGLU text model (52 blocks, hidden 6656, ffn 19968, 32 Q / 2 KV heads, head_dim 128).
//! - Alternating `[sliding, sliding, sliding, full]` attention (`sliding_window == 2048`): sliding
//!   layers apply RoPE (`rope.freq_base_swa`), full layers are NoPE (`rot_dims == 0`).
//! - Every block carries `attn_gate.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`,
//!   `post_attention_norm.weight`, and `post_ffw_norm.weight`.
//! - The exporter folds `qk_scale_factor` (3.87) into `attn_q_norm.weight` (constant 3.87 vs.
//!   1.0 in `attn_k_norm.weight`) and emits plain RMSNorm weights (not `1 + w`), so attention uses
//!   the standard `1 / sqrt(head_dim)` scale.

#![cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]

pub(crate) use super::ARCH;
use crate::EngError;
use crate::family::step::layout::{PositionEncoding, SlidingWindow};
use crate::weights::{ArrayMeta, GgufHeader, GgufWeights, MetaValue};

/// Default post-norm RMS epsilon from the pinned Muse Glimmer 1.5 HF config (the GGUF export
/// currently omits a separate key for post-attention / post-FFW norms).
pub(crate) const DEFAULT_POST_NORM_EPS: f32 = 1e-8;

/// Authoritative geometry, attention topology, and output-head scalars parsed from a
/// Muse Glimmer 1.5 GGUF checkpoint.
#[derive(Debug, Clone)]
pub(crate) struct MuseGlimmerGgufSpec {
    pub(crate) block_count: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    pub(crate) freq_base_swa: f32,
    pub(crate) eps: f32,
    /// RMSNorm epsilon for `post_attention_norm` and `post_ffw_norm`.
    pub(crate) post_norm_eps: f32,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    pub(crate) sliding_window: usize,
    pub(crate) is_swa: Vec<bool>,
    /// Optional hidden-state multiplier applied before `output.weight` (GGUF `logit_scale`).
    pub(crate) logit_scale: Option<f32>,
    /// Optional final logit softcap (GGUF `final_logit_softcapping`).
    pub(crate) final_logit_softcapping: Option<f32>,
}

fn reject(what: impl AsRef<str>) -> EngError {
    EngError::Checkpoint(format!("{ARCH}: {}", what.as_ref()))
}

fn meta_usize(header: &GgufHeader, key: &str) -> Result<usize, EngError> {
    header
        .meta_u32(&format!("{ARCH}.{key}"))
        .map(|v| v as usize)
        .filter(|v| *v > 0)
        .ok_or_else(|| reject(format!("{key} is missing, zero or not a u32")))
}

fn meta_usize_or(header: &GgufHeader, key: &str, default: usize) -> usize {
    header
        .meta_u32(&format!("{ARCH}.{key}"))
        .map_or(default, |v| v as usize)
}

fn meta_f32(header: &GgufHeader, key: &str) -> Result<f32, EngError> {
    match header.meta(&format!("{ARCH}.{key}")) {
        Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
        _ => Err(reject(format!("{key} is missing or not a positive f32"))),
    }
}

fn meta_opt_f32(header: &GgufHeader, key: &str) -> Result<Option<f32>, EngError> {
    match header.meta(&format!("{ARCH}.{key}")) {
        None => Ok(None),
        Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(Some(*v)),
        Some(_) => Err(reject(format!("{key} is not a positive finite f32"))),
    }
}

fn decode_bool_array(
    header: &GgufHeader,
    key: &str,
    expected_len: usize,
    read_array: &mut impl FnMut(&ArrayMeta, &mut [u8]) -> Result<(), EngError>,
) -> Result<Vec<bool>, EngError> {
    let Some(MetaValue::Array(arr)) = header.meta(key) else {
        return Err(reject(format!("{key} is missing or not a GGUF array")));
    };
    if arr.elem_type != 7 || arr.len as usize != expected_len {
        return Err(reject(format!(
            "{key} must be a bool[{expected_len}] array (got elem_type={}, len={})",
            arr.elem_type, arr.len
        )));
    }
    let len = usize::try_from(arr.byte_range.end.saturating_sub(arr.byte_range.start))
        .map_err(|_| reject(format!("{key} byte range overflows usize")))?;
    if len != expected_len {
        return Err(reject(format!(
            "{key} encoded byte length {len} differs from {expected_len}"
        )));
    }
    let mut bytes = vec![0u8; len];
    read_array(arr, &mut bytes)?;
    Ok(bytes.into_iter().map(|b| b != 0).collect())
}

fn require_tensor(header: &GgufHeader, name: &str) -> Result<(), EngError> {
    if header.tensor(name).is_none() {
        return Err(reject(format!("required tensor {name} is missing")));
    }
    Ok(())
}

impl MuseGlimmerGgufSpec {
    /// Parses from an already-opened [`GgufWeights`] without mapping tensor payloads.
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code)
    )]
    pub(crate) fn from_weights(weights: &GgufWeights) -> Result<Self, EngError> {
        Self::parse_with(weights.header(), &mut |arr, buf| {
            weights.read_header_range(arr.byte_range.start, buf)
        })
    }

    /// Parses from a full-file mapped buffer (e.g. Metal `WeightMap` or unit tests).
    #[cfg(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn from_mapped_bytes(
        header: &GgufHeader,
        file_bytes: &[u8],
    ) -> Result<Self, EngError> {
        Self::parse_with(header, &mut |arr, buf| {
            let start = usize::try_from(arr.byte_range.start)
                .map_err(|_| reject("array start offset overflows usize"))?;
            let end = start
                .checked_add(buf.len())
                .ok_or_else(|| reject("array end offset overflows usize"))?;
            let slice = file_bytes
                .get(start..end)
                .ok_or_else(|| reject("metadata array falls outside mapped GGUF bytes"))?;
            buf.copy_from_slice(slice);
            Ok(())
        })
    }

    fn parse_with(
        header: &GgufHeader,
        read_array: &mut impl FnMut(&ArrayMeta, &mut [u8]) -> Result<(), EngError>,
    ) -> Result<Self, EngError> {
        if header.meta("general.architecture") != Some(&MetaValue::String(ARCH.to_owned())) {
            return Err(reject("general.architecture is not muse-glimmer"));
        }
        if matches!(
            header.meta(&format!("{ARCH}.rope.scaling.type")),
            Some(MetaValue::String(kind)) if !kind.eq_ignore_ascii_case("none")
        ) {
            return Err(reject(
                "rope.scaling.type is not supported by Muse Glimmer step execution",
            ));
        }
        if meta_usize_or(header, "expert_count", 0) > 0 {
            return Err(reject(
                "expert_count is non-zero; expected dense Muse Glimmer text model",
            ));
        }

        let block_count = meta_usize(header, "block_count")?;
        let hidden = meta_usize(header, "embedding_length")?;
        let ffn = meta_usize(header, "feed_forward_length")?;
        let heads_q = meta_usize(header, "attention.head_count")?;
        let heads_kv = meta_usize(header, "attention.head_count_kv")?;
        if !heads_q.is_multiple_of(heads_kv) {
            return Err(reject(format!(
                "attention.head_count {heads_q} is not divisible by head_count_kv {heads_kv}"
            )));
        }
        let head_dim = meta_usize(header, "attention.key_length")?;
        if head_dim != meta_usize(header, "attention.value_length")? {
            return Err(reject("attention key and value lengths differ"));
        }
        let eps = meta_f32(header, "attention.layer_norm_rms_epsilon")?;
        let post_norm_eps = meta_opt_f32(header, "attention.post_norm_rms_epsilon")?
            .unwrap_or(DEFAULT_POST_NORM_EPS);
        let freq_base = meta_opt_f32(header, "rope.freq_base")?.unwrap_or(500_000.0);
        let freq_base_swa = meta_opt_f32(header, "rope.freq_base_swa")?.unwrap_or(freq_base);
        let rot_dims = header
            .meta_u32(&format!("{ARCH}.rope.dimension_count"))
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(head_dim);
        if rot_dims > head_dim || !rot_dims.is_power_of_two() || rot_dims < 2 {
            return Err(reject(format!(
                "invalid rope.dimension_count {rot_dims} for head_dim {head_dim}"
            )));
        }
        let context = meta_usize(header, "context_length")?;
        let vocab = match header.meta("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(meta)) => usize::try_from(meta.len)
                .map_err(|_| reject("tokenizer vocabulary size overflows usize"))?,
            _ => return Err(reject("tokenizer.ggml.tokens is missing")),
        };
        if let Some(meta_vocab) = header.meta_u32(&format!("{ARCH}.vocab_size"))
            && meta_vocab as usize != vocab
        {
            return Err(reject(format!(
                "vocab_size {meta_vocab} differs from tokenizer.ggml.tokens length {vocab}"
            )));
        }
        let logit_scale = meta_opt_f32(header, "logit_scale")?;
        let final_logit_softcapping = meta_opt_f32(header, "final_logit_softcapping")?;

        let is_swa = decode_bool_array(
            header,
            &format!("{ARCH}.attention.sliding_window_pattern"),
            block_count,
            read_array,
        )?;
        let sliding_window = if is_swa.iter().any(|&v| v) {
            meta_usize(header, "attention.sliding_window")?
        } else {
            meta_usize_or(header, "attention.sliding_window", 0)
        };

        for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
            require_tensor(header, name)?;
        }
        for i in 0..block_count {
            let stem = format!("blk.{i}");
            for suffix in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "post_ffw_norm.weight",
            ] {
                require_tensor(header, &format!("{stem}.{suffix}"))?;
            }
        }

        Ok(Self {
            block_count,
            hidden,
            ffn,
            heads_q,
            heads_kv,
            head_dim,
            rot_dims,
            freq_base,
            freq_base_swa,
            eps,
            post_norm_eps,
            context,
            vocab,
            sliding_window,
            is_swa,
            logit_scale,
            final_logit_softcapping,
        })
    }

    /// Per-attention-slot logical sliding window (`None` on full-attention NoPE layers).
    pub(crate) fn slot_windows(&self) -> Vec<Option<usize>> {
        self.is_swa
            .iter()
            .map(|&swa| swa.then_some(self.sliding_window))
            .collect()
    }

    /// Per-attention-slot [`SlidingWindow`] bounds with write/rollback `slack`, for building a
    /// ring-backed [`crate::family::step::layout::StepStateLayout`].
    pub(crate) fn sliding_per_slot(
        &self,
        slack: usize,
    ) -> Result<Vec<Option<SlidingWindow>>, EngError> {
        let mut windows = Vec::with_capacity(self.block_count);
        for &swa in &self.is_swa {
            let entry = if swa {
                let ring = self
                    .sliding_window
                    .checked_add(slack)
                    .ok_or_else(|| reject("sliding window plus slack overflows usize"))?;
                Some(SlidingWindow::new(self.sliding_window, slack, ring)?)
            } else {
                None
            };
            windows.push(entry);
        }
        Ok(windows)
    }

    /// Canonical positional encoding descriptor for state snapshot and disk tier identity checks.
    pub(crate) fn position_encoding(&self) -> PositionEncoding {
        PositionEncoding::rotary(
            self.rot_dims,
            self.freq_base_swa,
            1.0,
            self.context,
            [0, 0, 0],
            None,
        )
    }

    /// Converts geometry into a [`crate::family::step::loop_shape::LoopShape`] for shared
    /// `LoopStep` scratch planning.
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code)
    )]
    pub(crate) fn to_loop_shape(&self) -> crate::family::step::loop_shape::LoopShape {
        crate::family::step::loop_shape::LoopShape {
            hidden: self.hidden,
            feed_forward: self.ffn,
            heads_q: self.heads_q,
            heads_kv: self.heads_kv,
            head_dim: self.head_dim,
            delta_key_heads: 0,
            delta_key_dim: 0,
            delta_value_heads: 0,
            delta_value_dim: 0,
            conv_kernel: 1,
            vocab: self.vocab,
            context: self.context,
            eps: self.eps,
        }
    }
}

#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod native_recipe {
    use super::MuseGlimmerGgufSpec;
    use crate::family::step::attend;

    impl MuseGlimmerGgufSpec {
        /// Per-slot attention dimensions: sliding layers apply RoPE (`freq_base_swa`). Full layers
        /// are NoPE (`rot_dims == 0`). Uses `1 / sqrt(head_dim)`. The reason is that the GGUF
        /// exporter folds `qk_scale_factor` into `attn_q_norm.weight`.
        pub(crate) fn slot_dims(&self, row_splits: usize) -> Vec<attend::Dims> {
            let scale = (self.head_dim as f32).sqrt().recip();
            self.is_swa
                .iter()
                .map(|&swa| attend::Dims {
                    heads: self.heads_q,
                    kv_heads: self.heads_kv,
                    head_dim: self.head_dim,
                    scale,
                    eps: self.eps,
                    rot_dims: if swa { self.rot_dims } else { 0 },
                    freq_base: if swa {
                        self.freq_base_swa
                    } else {
                        self.freq_base
                    },
                    row_splits,
                })
                .collect()
        }

        /// Shared `LoopStep` layer list: gated rotary/NoPE attention with QK-norm, unscaled
        /// sandwich post-norms (`post_norm_eps`), and dense SwiGLU FFN.
        pub(crate) fn layers(&self) -> Vec<crate::family::step::recipe::Layer> {
            use crate::family::step::{
                attend::Scoring,
                recipe::{Forward, Layer, Mixer, Site},
            };
            (0..self.block_count)
                .map(|i| {
                    let stem = format!("blk.{i}");
                    let blk = |name: &str| format!("blk.{i}.{name}.weight");
                    Layer {
                        norms: [Some(blk("attn_norm")), Some(blk("ffn_norm"))],
                        site: Site::PostNorm {
                            post: [blk("post_attention_norm"), blk("post_ffw_norm")],
                            scale: None,
                            eps: Some(self.post_norm_eps),
                        },
                        mixer: Mixer::Attend {
                            scoring: Scoring::Rotary {
                                stem,
                                gate: Some(blk("attn_gate")),
                                norms: true,
                                sinks: None,
                            },
                            slot: i,
                        },
                        forward: Forward::Dense([blk("ffn_gate"), blk("ffn_up"), blk("ffn_down")]),
                    }
                })
                .collect()
        }

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        pub(crate) fn step_spec(
            &self,
            sliding_slack: usize,
            q8_kv: bool,
        ) -> Result<crate::family::step::loop_step::step::StepSpec, crate::EngError> {
            use crate::family::step::loop_step::step::StepSpec;
            let row_splits = StepSpec::pure_attn_row_splits(q8_kv);
            let plan_spec = crate::family::step::dormant_exec::StepPlanSpec::from_muse_glimmer(
                self,
                sliding_slack,
                q8_kv,
            )?;
            StepSpec::from_pure_attn(
                super::ARCH,
                self.to_loop_shape(),
                self.layers(),
                None,
                self.ffn,
                0,
                true,
                self.slot_dims(row_splits),
                self.slot_windows(),
                self.rot_dims,
                self.freq_base_swa,
                self.context,
                self.final_logit_softcapping,
                Some(self.eps),
                plan_spec,
            )
        }
    }
}

/// The shared step's dormant-KV plan for a Muse Glimmer GGUF specification with per-slot sliding
/// windows and caller-selected `q8_kv`. The family owns this builder. The shared step keeps the
/// generic parts it calls.
#[cfg(feature = "native-cuda")]
impl crate::family::step::dormant_exec::StepPlanSpec {
    pub(crate) fn from_muse_glimmer(
        spec: &MuseGlimmerGgufSpec,
        sliding_slack: usize,
        q8_kv: bool,
    ) -> Result<Self, EngError> {
        let layers = spec.layers();
        let sliding = spec.sliding_per_slot(sliding_slack)?;
        Self::from_parts(
            ARCH,
            [0, 0, 0, spec.block_count],
            [spec.heads_q, spec.heads_kv, spec.head_dim],
            q8_kv,
            (
                spec.rot_dims,
                [0, 0, 0, 0],
                spec.freq_base_swa,
                1.0,
                spec.context,
            ),
        )
        .with_layers_of(&layers)?
        .with_sliding_per_slot(sliding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        write_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_bool_arr(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    }

    fn write_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        write_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &s in vals {
            write_str(buf, s);
        }
    }

    fn write_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, off: u64) {
        write_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    fn synthetic_gguf(
        swa_pattern: &[bool],
        omit_tensor: Option<&str>,
        vocab_override: Option<u32>,
        expert_count: Option<u32>,
    ) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![6656, 2], 12),
            ("output.weight".into(), vec![6656, 2], 12),
            ("output_norm.weight".into(), vec![6656], 0),
        ];
        for i in 0..swa_pattern.len() {
            let s = format!("blk.{i}");
            for (tail, dims, ty) in [
                ("attn_norm.weight", vec![6656], 0),
                ("attn_q.weight", vec![6656, 4096], 12),
                ("attn_k.weight", vec![6656, 256], 12),
                ("attn_v.weight", vec![6656, 256], 12),
                ("attn_gate.weight", vec![6656, 4096], 12),
                ("attn_output.weight", vec![4096, 6656], 12),
                ("attn_q_norm.weight", vec![128], 0),
                ("attn_k_norm.weight", vec![128], 0),
                ("post_attention_norm.weight", vec![6656], 0),
                ("ffn_norm.weight", vec![6656], 0),
                ("ffn_gate.weight", vec![6656, 19968], 12),
                ("ffn_up.weight", vec![6656, 19968], 12),
                ("ffn_down.weight", vec![19968, 6656], 12),
                ("post_ffw_norm.weight", vec![6656], 0),
            ] {
                let name = format!("{s}.{tail}");
                if omit_tensor != Some(name.as_str()) {
                    tensors.push((name, dims, ty));
                }
            }
        }
        let mut data = Vec::new();
        data.extend_from_slice(b"GGUF");
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count_at = data.len();
        data.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_count = 0u64;
        macro_rules! kv {
            ($e:expr) => {{
                $e;
                kv_count += 1;
            }};
        }
        kv!(write_kv_str(&mut data, "general.architecture", ARCH));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.block_count",
            swa_pattern.len() as u32
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.context_length",
            1_048_576
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.embedding_length",
            6656
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.feed_forward_length",
            19968
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.attention.head_count",
            32
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.attention.head_count_kv",
            2
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.attention.key_length",
            128
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.attention.value_length",
            128
        ));
        kv!(write_kv_f32(
            &mut data,
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            1e-5
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.attention.sliding_window",
            2048
        ));
        kv!(write_kv_bool_arr(
            &mut data,
            "muse-glimmer.attention.sliding_window_pattern",
            swa_pattern
        ));
        kv!(write_kv_f32(
            &mut data,
            "muse-glimmer.rope.freq_base",
            500_000.0
        ));
        kv!(write_kv_f32(
            &mut data,
            "muse-glimmer.rope.freq_base_swa",
            500_000.0
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.rope.dimension_count",
            128
        ));
        kv!(write_kv_f32(
            &mut data,
            "muse-glimmer.final_logit_softcapping",
            20.0
        ));
        kv!(write_kv_f32(
            &mut data,
            "muse-glimmer.logit_scale",
            0.196_116_13
        ));
        kv!(write_kv_u32(
            &mut data,
            "muse-glimmer.vocab_size",
            vocab_override.unwrap_or(2)
        ));
        if let Some(n) = expert_count {
            kv!(write_kv_u32(&mut data, "muse-glimmer.expert_count", n));
        }
        kv!(write_kv_str_arr(
            &mut data,
            "tokenizer.ggml.tokens",
            &["a", "b"]
        ));
        data[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());

        let mut off = 0u64;
        for (name, dims, ty) in &tensors {
            write_tensor_info(&mut data, name, dims, *ty, off);
            off += 1 << 28;
        }
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        data
    }

    fn parse(data: &[u8]) -> Result<MuseGlimmerGgufSpec, EngError> {
        let mut cursor = std::io::Cursor::new(data);
        let header = GgufHeader::parse(&mut cursor, u64::MAX, u64::MAX).expect("parse header");
        MuseGlimmerGgufSpec::from_mapped_bytes(&header, data)
    }

    #[test]
    fn parses_mixed_swa_rope_and_full_nope_spec() {
        let data = synthetic_gguf(&[true, true, true, false], None, None, None);
        let spec = parse(&data).expect("spec");
        assert_eq!(crate::family::muse_glimmer::FAMILY, "muse_glimmer");
        assert_eq!(spec.block_count, 4);
        assert_eq!(spec.hidden, 6656);
        assert_eq!(spec.ffn, 19968);
        assert_eq!(spec.heads_q, 32);
        assert_eq!(spec.heads_kv, 2);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.rot_dims, 128);
        assert_eq!(spec.freq_base, 500_000.0);
        assert!((spec.eps - 1e-5).abs() < 1e-9);
        assert!((spec.post_norm_eps - DEFAULT_POST_NORM_EPS).abs() < 1e-12);
        let shape = spec.to_loop_shape();
        assert_eq!(shape.hidden, 6656);
        assert_eq!(shape.feed_forward, 19968);
        assert_eq!(spec.context, 1_048_576);
        assert_eq!(spec.vocab, 2);
        assert_eq!(spec.final_logit_softcapping, Some(20.0));
        assert!((spec.logit_scale.unwrap() - 0.196_116_13).abs() < 1e-7);

        #[cfg(any(
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        ))]
        {
            let dims = spec.slot_dims(16);
            assert_eq!(dims[0].rot_dims, 128);
            assert_eq!(dims[2].rot_dims, 128);
            assert_eq!(dims[3].rot_dims, 0);
            assert!((dims[0].scale - (128.0f32).sqrt().recip()).abs() < 1e-7);
        }

        assert_eq!(
            spec.slot_windows(),
            vec![Some(2048), Some(2048), Some(2048), None]
        );
        let sliding = spec.sliding_per_slot(15).expect("sliding");
        assert_eq!(sliding[0].unwrap().ring_capacity, 2063);
        assert!(sliding[3].is_none());
        let _pos = spec.position_encoding();
    }

    #[test]
    fn rejects_missing_gated_or_post_norm_tensors() {
        for missing in [
            "blk.0.attn_gate.weight",
            "blk.3.post_attention_norm.weight",
            "blk.3.post_ffw_norm.weight",
        ] {
            let data = synthetic_gguf(&[true, true, true, false], Some(missing), None, None);
            let err = parse(&data).expect_err("missing tensor must fail");
            assert!(
                format!("{err:?}").contains(missing),
                "expected {missing} in error: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_vocab_mismatch_and_moe_headers() {
        let mismatch = synthetic_gguf(&[true], None, Some(99), None);
        assert!(parse(&mismatch).is_err());

        let moe = synthetic_gguf(&[true], None, None, Some(8));
        assert!(parse(&moe).is_err());
    }

    #[test]
    #[ignore = "needs MUSE_GLIMMER_TOKENIZER_DIR with the pinned HF tokenizer files"]
    fn loads_pinned_hf_tokenizer_and_renders_chat_prompt() {
        use crate::family::MUSE_GLIMMER_PROTOCOL;
        use crate::tokenizer::{
            PromptMessage, ReasoningEffort, Role, ThinkingControl, TokenizerBundle,
        };
        let dir = std::path::PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR")
                .expect("set MUSE_GLIMMER_TOKENIZER_DIR to the HF tokenizer files"),
        );
        let bundle = TokenizerBundle::load_observed_for(&dir, MUSE_GLIMMER_PROTOCOL)
            .expect("load Muse Glimmer HF tokenizer with protocol");
        assert_eq!(bundle.protocol().name, "muse_glimmer");
        assert_eq!(bundle.vocab_size(), 202_048);
        let tok = bundle.tokenizer();
        for (token, id) in [
            ("<|begin_of_text|>", 200_000u32),
            ("<|end_of_text|>", 200_001),
            ("<|eot|>", 200_008),
            ("<|eom|>", 200_007),
            ("<|start|>", 200_022),
            ("<|message|>", 200_023),
            ("<|finetune_right_pad|>", 200_018),
        ] {
            assert_eq!(tok.token_id(token), Some(id), "{token}");
        }
        assert_eq!(bundle.eos_token_ids(), &[200_001, 200_008]);
        let msgs = [PromptMessage {
            role: Role::User,
            content: Some("Say hi".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        let rendered = bundle
            .render_prompt(&msgs, &[], ThinkingControl::DEFAULT)
            .expect("render Muse Glimmer template");
        eprintln!("rendered prompt:\n{rendered}");
        assert!(
            rendered.contains("<|start|>user<|message|>Say hi<|eot|>"),
            "missing user turn in rendered prompt"
        );
        assert!(
            rendered.ends_with("<|start|>assistant"),
            "generation prompt must end with the assistant header"
        );
        let low = bundle
            .render_prompt(
                &msgs,
                &[],
                ThinkingControl::with_effort(ReasoningEffort::Low),
            )
            .expect("render Muse Glimmer template at low effort");
        assert_ne!(low, rendered, "reasoning_effort must reach the template");
        let rejected = bundle.render_prompt(&msgs, &[], ThinkingControl::OFF);
        assert!(
            rejected.is_err(),
            "Muse Glimmer always reasons and rejects thinking off"
        );
    }

    #[test]
    fn serve_prefill_piece_fits_muse_hidden() {
        use crate::family::step::prefill_geometry::PrefillGeometry;
        let geometry = PrefillGeometry {
            piece_rows: 512,
            flag: "",
        };
        geometry
            .check_capacity(6656)
            .expect("Muse Glimmer prefill piece must fit hidden 6656");
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod cuda_tests {
    use super::*;
    use crate::family::project::cuda::{CudaWeights, served_admission};
    use crate::family::step::card_device::{CardDevice, embed_table_keep_free};
    use crate::family::step::expert_store::{
        load_planned_native_dense_uninterleave_qk, swa_kv_device_reserve,
    };
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::recipe::{dense_tensors, gate_fuses};
    use crate::family::step::stepper::DeviceStep;
    use crate::family::step::trunk_recipe::tensors;
    use crate::kernels::cuda::CudaContext;
    use crate::weights::GgufLimits;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::Arc;

    fn top5(logits: &[f32]) -> Vec<(usize, f32)> {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.select_nth_unstable_by(4, |&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(5);
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        idx.into_iter().map(|i| (i, logits[i])).collect()
    }

    fn check_logits(label: &str, logits: &[f32], vocab: usize, softcap: Option<f32>) -> usize {
        assert_eq!(logits.len(), vocab, "{label}: logits len mismatch");
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite logit at {i}: {v}");
            if let Some(cap) = softcap {
                assert!(
                    v.abs() <= cap + 1e-3,
                    "{label}: logit {v} at {i} exceeded softcap {cap}"
                );
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        assert!(
            max_v - min_v > 0.1,
            "{label}: collapsed logits [{min_v}, {max_v}]"
        );
        let t5 = top5(logits);
        eprintln!("{label}: range=[{min_v:.4}, {max_v:.4}] top5={t5:?}");
        t5[0].0
    }

    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and a CUDA GPU"]
    fn real_gguf_loads_and_matches_prefill_vs_decode() {
        let path = PathBuf::from(
            std::env::var("MUSE_GLIMMER_GGUF_FILE")
                .expect("set MUSE_GLIMMER_GGUF_FILE to Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        );
        let limits = GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&path, limits, None).expect("open gguf"));
        let spec = MuseGlimmerGgufSpec::from_weights(&gguf).expect("parse muse-glimmer spec");
        assert_eq!(spec.block_count, 52);
        assert_eq!(spec.heads_q, 32);
        assert_eq!(spec.heads_kv, 2);
        assert_eq!(spec.final_logit_softcapping, Some(20.0));
        assert!(spec.logit_scale.is_some());

        let ctx = Rc::new(CudaContext::with_admission(&served_admission()).expect("cuda ctx"));
        let model_layers = spec.layers();
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim);
        let (keep_free, _) = embed_table_keep_free(&gguf, true);
        let kv_per_cell = LoopStep::swa_kv_bytes_per_cell_for(
            &spec.is_swa,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
        )
        .expect("kv_per_cell");
        let piece = 16usize;
        let slack = 16usize;
        let requested = Some(4096usize);
        let swa_layers = spec.is_swa.iter().filter(|&&swa| swa).count();
        let reserve_bytes = swa_kv_device_reserve(
            ARCH,
            keep_free,
            swa_layers,
            spec.sliding_window,
            slack,
            spec.heads_kv,
            spec.head_dim,
            kv_per_cell,
            4096,
        )
        .expect("reserve");
        let (mut loaded, plan) = load_planned_native_dense_uninterleave_qk(
            ARCH,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            reserve_bytes,
            &["FIFI_HOST_EXPERT_BYTES"],
            spec.head_dim,
        )
        .expect("load weights");
        let scale = spec.logit_scale.expect("logit_scale");
        loaded
            .scale_raw_f32(&ctx, "output_norm.weight", scale)
            .expect("scale output_norm");
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let slack = piece.max(16);
        let init = spec.step_spec(slack, false).expect("step_spec");
        let mut no_experts = None;
        let mut step = LoopStep::open_spec_planned(
            Rc::clone(&ctx),
            loaded,
            init.plan_spec,
            spec.context,
            requested,
            keep_free,
            1,
            true,
            &mut no_experts,
            piece,
            |q8| spec.step_spec(slack, q8),
        )
        .expect("open LoopStep");
        let mem = ctx.memory_info().expect("memory_info");
        eprintln!(
            "muse-glimmer loaded: cache_rows={} kv={} host_mapped={} free_mib={:.0} total_mib={:.0}",
            step.cache_rows(),
            step.kv_format_label(),
            plan.planned_host_bytes,
            mem.free as f64 / (1024.0 * 1024.0),
            mem.total as f64 / (1024.0 * 1024.0),
        );
        step.configure_dormant_identity(gguf.header(), true)
            .expect("dormant identity");
        let mut card =
            CardDevice::new_for_shape(step, &gguf, spec.vocab, spec.hidden, 0).expect("CardDevice");

        let bos = 200_000u32;
        let l0 = card.window_rows(&[bos], 0).expect("decode pos 0");
        let t0 = check_logits(
            "decode[pos=0]",
            &l0[0],
            spec.vocab,
            spec.final_logit_softcapping,
        );
        let l1 = card.window_rows(&[t0 as u32], 1).expect("decode pos 1");
        let _t1 = check_logits(
            "decode[pos=1]",
            &l1[0],
            spec.vocab,
            spec.final_logit_softcapping,
        );
        let diff_01: f32 = l0[0]
            .iter()
            .zip(&l1[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_01 > 0.1,
            "KV state did not advance: max diff={diff_01}"
        );

        card.reset().expect("reset");
        let p = card
            .window_rows(&[bos, t0 as u32], 0)
            .expect("prefill [bos, t0]");
        let _p1 = check_logits(
            "prefill[pos=1]",
            &p[1],
            spec.vocab,
            spec.final_logit_softcapping,
        );
        let max_pd = p[1]
            .iter()
            .zip(&l1[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let p1_top = top5(&p[1])[0].0;
        let l1_top = top5(&l1[0])[0].0;
        eprintln!(
            "prefill-vs-decode pos=1: max_abs_diff={max_pd:.5} top1 prefill={p1_top} decode={l1_top}"
        );
        assert!(
            max_pd < 0.25,
            "prefill vs decode diverged: max_abs_diff={max_pd}"
        );
    }

    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE, MUSE_GLIMMER_TOKENIZER_DIR and a CUDA GPU"]
    fn real_gguf_generates_chat_reply_framing() {
        use crate::tokenizer::{
            IncrementalDecoder, PromptMessage, Role, ThinkingControl, TokenizerBundle,
        };
        let path = PathBuf::from(
            std::env::var("MUSE_GLIMMER_GGUF_FILE")
                .expect("set MUSE_GLIMMER_GGUF_FILE to Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        );
        let tok_dir = PathBuf::from(
            std::env::var("MUSE_GLIMMER_TOKENIZER_DIR")
                .expect("set MUSE_GLIMMER_TOKENIZER_DIR to the HF tokenizer files"),
        );
        let bundle = TokenizerBundle::load_observed(&tok_dir).expect("load tokenizer");
        let limits = GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let gguf = Arc::new(GgufWeights::open_any_type(&path, limits, None).expect("open gguf"));
        let spec = MuseGlimmerGgufSpec::from_weights(&gguf).expect("parse muse-glimmer spec");
        let ctx = Rc::new(CudaContext::with_admission(&served_admission()).expect("cuda ctx"));
        let model_layers = spec.layers();
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim);
        let (keep_free, _) = embed_table_keep_free(&gguf, true);
        let kv_per_cell = LoopStep::swa_kv_bytes_per_cell_for(
            &spec.is_swa,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
        )
        .expect("kv_per_cell");
        let piece = 256usize;
        let slack = piece.max(16);
        let requested = Some(4096usize);
        let swa_layers = spec.is_swa.iter().filter(|&&swa| swa).count();
        let reserve_bytes = swa_kv_device_reserve(
            ARCH,
            keep_free,
            swa_layers,
            spec.sliding_window,
            slack,
            spec.heads_kv,
            spec.head_dim,
            kv_per_cell,
            4096,
        )
        .expect("reserve");
        let (mut loaded, _plan) = load_planned_native_dense_uninterleave_qk(
            ARCH,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            reserve_bytes,
            &["FIFI_HOST_EXPERT_BYTES"],
            spec.head_dim,
        )
        .expect("load weights");
        let scale = spec.logit_scale.expect("logit_scale");
        loaded
            .scale_raw_f32(&ctx, "output_norm.weight", scale)
            .expect("scale output_norm");
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let slack = piece.max(16);
        let init = spec.step_spec(slack, false).expect("step_spec");
        let mut no_experts = None;
        let mut step = LoopStep::open_spec_planned(
            Rc::clone(&ctx),
            loaded,
            init.plan_spec,
            spec.context,
            requested,
            keep_free,
            1,
            true,
            &mut no_experts,
            piece,
            |q8| spec.step_spec(slack, q8),
        )
        .expect("open LoopStep");
        step.configure_dormant_identity(gguf.header(), true)
            .expect("dormant identity");
        let mut card =
            CardDevice::new_for_shape(step, &gguf, spec.vocab, spec.hidden, 0).expect("CardDevice");

        let msgs = [PromptMessage {
            role: Role::User,
            content: Some("Reply with one short sentence: hello.".to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        let prompt_ids = bundle
            .encode_prompt(&msgs, &[], ThinkingControl::DEFAULT)
            .expect("encode prompt");
        let last_prompt = prompt_ids[prompt_ids.len() - 1];
        card.feed_rows(&prompt_ids[..prompt_ids.len() - 1], 0)
            .expect("feed prompt");
        let mut logits = card
            .logits(last_prompt, prompt_ids.len() - 1)
            .expect("prompt logits");
        let mut decoder = IncrementalDecoder::including_special_tokens(bundle.tokenizer());
        let mut text = String::new();
        for pos in (prompt_ids.len()..).take(32) {
            let tok = top5(&logits)[0].0 as u32;
            let chunk = decoder.push(tok).expect("decode chunk");
            text.push_str(&chunk);
            if matches!(tok, 200_001 | 200_008) {
                break;
            }
            logits = card.logits(tok, pos).expect("decode step");
        }
        let _ = decoder.finish();
        eprintln!("generated chat text={text:?}");
        assert!(
            text.starts_with(" to=self<|message|>"),
            "Muse Glimmer greedy chat framing mismatch: {text:?}"
        );
    }
}
