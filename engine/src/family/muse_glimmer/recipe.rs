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
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    first_block: usize,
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
    header.meta_arch_nonzero_usize(ARCH, key)
}

fn meta_usize_or(header: &GgufHeader, key: &str, default: usize) -> usize {
    header.meta_arch_usize_or(ARCH, key, default)
}

fn meta_f32(header: &GgufHeader, key: &str) -> Result<f32, EngError> {
    header.meta_arch_positive_f32(ARCH, key)
}

fn meta_opt_f32(header: &GgufHeader, key: &str) -> Result<Option<f32>, EngError> {
    header.meta_arch_opt_positive_f32(ARCH, key)
}

fn decode_bool_array(
    header: &GgufHeader,
    key: &str,
    expected_len: usize,
    read_array: &mut impl FnMut(&ArrayMeta, &mut [u8]) -> Result<(), EngError>,
) -> Result<Vec<bool>, EngError> {
    header.decode_bool_array(ARCH, key, expected_len, read_array)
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
        crate::family::gguf_model::expect_architecture(header, ARCH, reject)?;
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
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            first_block: 0,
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
        SlidingWindow::slot_windows(&self.is_swa, self.sliding_window).collect()
    }

    /// Per-attention-slot [`SlidingWindow`] bounds with write/rollback `slack`, for building a
    /// ring-backed [`crate::family::step::layout::StepStateLayout`].
    pub(crate) fn sliding_per_slot(
        &self,
        slack: usize,
    ) -> Result<Vec<Option<SlidingWindow>>, EngError> {
        SlidingWindow::per_slot(ARCH, &self.is_swa, self.sliding_window, slack)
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
                .map(|slot| {
                    let stem = format!("blk.{slot}");
                    // A staged test keeps global checkpoint names but owns local KV slots.
                    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
                    let stem = match self.first_block {
                        0 => stem,
                        start => format!("blk.{}", start + slot),
                    };
                    let blk = |name: &str| format!("{stem}.{name}.weight");
                    Layer {
                        norms: [Some(blk("attn_norm")), Some(blk("ffn_norm"))],
                        site: Site::PostNorm {
                            post: [blk("post_attention_norm"), blk("post_ffw_norm")],
                            scale: None,
                            eps: Some(self.post_norm_eps),
                        },
                        forward: Forward::Dense([blk("ffn_gate"), blk("ffn_up"), blk("ffn_down")]),
                        mixer: Mixer::Attend {
                            scoring: Scoring::Rotary {
                                gate: Some(blk("attn_gate")),
                                stem,
                                norms: true,
                                sinks: None,
                            },
                            slot,
                        },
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
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                use crate::family::step::recipe::Mixer;
                let mut part = spec.clone();
                part.first_block = 2;
                part.block_count = 2;
                part.is_swa = spec.is_swa[2..].to_vec();
                let layers = part.layers();
                assert_eq!(
                    layers[0].norms[0].as_deref(),
                    Some("blk.2.attn_norm.weight")
                );
                assert_eq!(
                    layers[1].norms[0].as_deref(),
                    Some("blk.3.attn_norm.weight")
                );
                assert!(matches!(layers[0].mixer, Mixer::Attend { slot: 0, .. }));
                assert!(matches!(layers[1].mixer, Mixer::Attend { slot: 1, .. }));
            }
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
    fn rejects_wrong_and_missing_architecture() {
        fn header_with_arch(arch: Option<&str>) -> Vec<u8> {
            let mut data = Vec::new();
            data.extend_from_slice(b"GGUF");
            data.extend_from_slice(&3u32.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            let kv_count = u64::from(arch.is_some());
            data.extend_from_slice(&kv_count.to_le_bytes());
            if let Some(arch) = arch {
                write_kv_str(&mut data, "general.architecture", arch);
            }
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            data
        }

        let wrong = header_with_arch(Some("other"));
        let err = parse(&wrong).expect_err("wrong architecture must fail");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("general.architecture") && msg.contains("other"),
            "unexpected wrong-architecture error: {msg}"
        );

        let missing = header_with_arch(None);
        let err = parse(&missing).expect_err("missing architecture must fail");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("general.architecture") && msg.contains("missing"),
            "unexpected missing-architecture error: {msg}"
        );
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
    use crate::family::step::loop_step::step::{DenseStageEnd, LoopStep};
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Trial {
        Serial,
        LastHead,
        Pipeline,
        Audit,
        Compact,
        Windows,
    }

    macro_rules! arm {
        ($name:ident,$split:literal,$long:literal,$gemm:literal,$attn:literal,$piece:literal) => {
            arm!($name, $split, $long, $gemm, $attn, $piece, Serial);
        };
        ($name:ident,$split:literal,$long:literal,$gemm:literal,$attn:literal,$piece:literal,$trial:ident) => {
            #[test]
            #[ignore = "requires admitted CUDA 3060,3080 and Muse UD4"]
            fn $name() -> Result<(), crate::EngError> {
                staged($split, $long, $gemm, $attn, $piece, Trial::$trial)
            }
        };
    }
    arm!(muse_base_stage_22, 22, false, 0, false, 128);
    arm!(muse_lasthead_stage_23, 23, false, 0, false, 128, LastHead);
    arm!(muse_lasthead_long_23, 23, true, 0, false, 128, LastHead);
    arm!(muse_pipeline_stage_23, 23, false, 0, false, 128, Pipeline);
    arm!(muse_pipeline_long_23, 23, true, 0, false, 128, Pipeline);
    arm!(muse_audit_stage_23, 23, false, 0, false, 128, Audit);
    arm!(muse_audit_long_23, 23, true, 0, false, 128, Audit);
    arm!(muse_compact_stage_23, 23, false, 0, false, 128, Compact);
    arm!(muse_compact_long_23, 23, true, 0, false, 128, Compact);
    arm!(muse_windows_stage_23, 23, false, 0, false, 128, Windows);
    arm!(muse_windows_long_23, 23, true, 0, false, 128, Windows);
    arm!(muse_base_long_22, 22, true, 0, false, 128);
    arm!(muse_base_stage_23, 23, false, 0, false, 128);
    arm!(muse_base_long_23, 23, true, 0, false, 128);
    arm!(muse_gemm_stage_22, 22, false, 1, false, 128);
    arm!(muse_gemm_long_22, 22, true, 1, false, 128);
    arm!(muse_gemm_stage_23, 23, false, 1, false, 128);
    arm!(muse_gemm_long_23, 23, true, 1, false, 128);
    arm!(muse_attn_stage_22, 22, false, 0, true, 128);
    arm!(muse_attn_long_22, 22, true, 0, true, 128);
    arm!(muse_attn_stage_23, 23, false, 0, true, 128);
    arm!(muse_attn_long_23, 23, true, 0, true, 128);
    arm!(muse_both_stage_22, 22, false, 1, true, 128);
    arm!(muse_both_long_22, 22, true, 1, true, 128);
    arm!(muse_both_stage_23, 23, false, 1, true, 128);
    arm!(muse_both_long_23, 23, true, 1, true, 128);
    arm!(muse_dp_stage_22, 22, false, 2, true, 128);
    arm!(muse_dp_long_22, 22, true, 2, true, 128);
    arm!(muse_dp_stage_23, 23, false, 2, true, 128);
    arm!(muse_dp_long_23, 23, true, 2, true, 128);
    arm!(muse_wide_stage_22, 22, false, 1, true, 512);
    arm!(muse_wide_long_22, 22, true, 1, true, 512);
    arm!(muse_wide_stage_23, 23, false, 1, true, 512);
    arm!(muse_wide_long_23, 23, true, 1, true, 512);
    arm!(muse_fast_stage_22, 22, false, 0, false, 512);
    arm!(muse_fast_long_22, 22, true, 0, false, 512);
    arm!(muse_fast_stage_23, 23, false, 0, false, 512);
    arm!(muse_fast_long_23, 23, true, 0, false, 512);
    arm!(muse_ref16_stage_22, 22, false, 1, true, 16);
    arm!(muse_ref16_long_22, 22, true, 1, true, 16);
    arm!(muse_ref16_stage_23, 23, false, 1, true, 16);
    arm!(muse_ref16_long_23, 23, true, 1, true, 16);

    fn staged(
        split: usize,
        long: bool,
        gemm: u8,
        align_attn: bool,
        piece: usize,
        trial: Trial,
    ) -> Result<(), crate::EngError> {
        use crate::family::project::{
            Projector,
            gguf::{GgufMatrix, GgufProjector},
        };
        use crate::family::step::{
            dormant_exec::le_f32, embed_norm::norm_embed_rows, tail::read_logits_row,
        };
        use crate::tokenizer::{
            IncrementalDecoder, PromptMessage, ReasoningEffort, Role, ThinkingControl,
            TokenizerBundle,
        };
        use sha2::{Digest, Sha256};
        use std::time::Instant;

        crate::trace::install_from_env();
        let path = PathBuf::from(std::env::var("MUSE_GLIMMER_GGUF_FILE").unwrap());
        let dir = PathBuf::from(std::env::var("MUSE_GLIMMER_TOKENIZER_DIR").unwrap());
        let bundle =
            TokenizerBundle::load_observed_for(&dir, crate::family::MUSE_GLIMMER_PROTOCOL)?;
        let gguf = Arc::new(GgufWeights::open_any_type(
            &path,
            GgufLimits {
                max_header_bytes: 128 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )?);
        let spec = MuseGlimmerGgufSpec::from_weights(&gguf)?;
        assert_eq!(spec.block_count, 52);
        // Both stages take FP32 rows; the parameter-free embedding norm runs only at input.
        let (keep, _) = embed_table_keep_free(&gguf, false);
        let load = |device, blocks: std::ops::Range<usize>| -> Result<_, crate::EngError> {
            let start = Instant::now();
            let ctx = Rc::new(CudaContext::with_admission_on(device, &served_admission())?);
            let part = MuseGlimmerGgufSpec {
                first_block: blocks.start,
                block_count: blocks.len(),
                is_swa: spec.is_swa[blocks.clone()].to_vec(),
                ..spec.clone()
            };
            let layers = part.layers();
            let cell = LoopStep::swa_kv_bytes_per_cell_for(
                &part.is_swa,
                part.heads_q,
                part.heads_kv,
                part.head_dim,
            )?;
            let reserve = swa_kv_device_reserve(
                ARCH,
                keep,
                part.is_swa.iter().filter(|&&s| s).count(),
                part.sliding_window,
                piece,
                part.heads_kv,
                part.head_dim,
                cell,
                4096,
            )?;
            let (mut weights, plan) = load_planned_native_dense_uninterleave_qk(
                ARCH,
                &ctx,
                &gguf,
                &layers,
                &tensors(&layers),
                &dense_tensors(&layers, Some("output.weight")),
                &gate_fuses(&layers, part.head_dim),
                reserve,
                &[],
                part.head_dim,
            )?;
            assert_eq!(plan.planned_host_bytes, 0);
            assert_eq!(weights.host_mapped_bytes(), 0);
            if blocks.end == spec.block_count {
                weights.scale_raw_f32(&ctx, "output_norm.weight", spec.logit_scale.unwrap())?;
            }
            eprintln!(
                "device={device} blocks={blocks:?} weights={} reserve={reserve} load_ns={}",
                weights.device_bytes(),
                start.elapsed().as_nanos()
            );
            Ok((ctx, weights, part))
        };
        let (a, wa, pa) = load(1, 0..split)?;
        let (b, wb, pb) = load(0, split..spec.block_count)?;
        let slack = piece.max(16);
        let mut no_experts = None;
        let mut first = LoopStep::open_spec_planned(
            Rc::clone(&a),
            &wa,
            pa.step_spec(slack, false)?.plan_spec,
            spec.context,
            Some(4096),
            keep,
            1,
            true,
            &mut no_experts,
            piece,
            |q8| pa.step_spec(slack, q8),
        )?;
        let mut last = LoopStep::open_spec_planned(
            Rc::clone(&b),
            &wb,
            pb.step_spec(slack, false)?.plan_spec,
            spec.context,
            Some(4096),
            keep,
            1,
            true,
            &mut no_experts,
            piece,
            |q8| pb.step_spec(slack, q8),
        )?;
        let width = a.device_multiprocessors()?.min(b.device_multiprocessors()?);
        assert!(width > 0);
        if align_attn {
            first.set_prefill_attention_partition(width)?;
            last.set_prefill_attention_partition(width)?;
            assert!(last.set_prefill_attention_partition(0).is_err());
        }
        let partition = match gemm {
            0 => None,
            1 => Some(i32::try_from(width).unwrap()),
            2 => Some(1),
            _ => unreachable!(),
        };
        #[cfg(feature = "cuda-arms-qualification")]
        {
            a.q4k_partition_sms.set(partition);
            b.q4k_partition_sms.set(partition);
        }
        #[cfg(not(feature = "cuda-arms-qualification"))]
        if partition.is_some() {
            return Err(crate::EngError::BadRequest(
                "muse_glimmer: partitioned gemm requires cuda-arms-qualification".into(),
            ));
        }
        eprintln!("partition={partition:?} align_attn={align_attn} width={width} piece={piece}");
        assert_eq!(first.visit_count() + last.visit_count(), spec.block_count);
        let rows = first.cache_rows().min(last.cache_rows());
        let chunk = first.prefill_piece_rows()?.min(last.prefill_piece_rows()?);
        assert_eq!(first.kv_format_label(), last.kv_format_label());
        eprintln!(
            "ready rows={rows} piece={chunk} kv={} free_first={} free_last={}",
            first.kv_format_label(),
            a.memory_info()?.free,
            b.memory_info()?.free
        );
        let content = if long {
            format!(
                "The passcode is JADE. {} What is the passcode? Reply with just the passcode.",
                " The sky is blue.".repeat(460)
            )
        } else {
            "What is the capital of France? Reply with just the city name.".into()
        };
        let message = PromptMessage {
            role: Role::User,
            content: Some(content),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        };
        let ids = bundle.encode_prompt(
            &[message],
            &[],
            ThinkingControl::with_effort(ReasoningEffort::Low),
        )?;
        assert!(!long || ids.len() > spec.sliding_window);
        let cap = 768;
        assert!(ids.len() + cap <= rows);
        eprintln!(
            "prompt={} ids_sha256={:x}",
            ids.len(),
            Sha256::digest(
                ids.iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>()
            )
        );
        if trial == Trial::Windows {
            let embedding = crate::family::speculate::cuda_output::GgufEmbedding::new(
                &gguf,
                spec.vocab,
                spec.hidden,
            )?;
            return crate::family::step::loop_step::step::dense_window::compare(
                first, last, embedding, &bundle, &ids,
            );
        }
        let matrix = GgufMatrix::new(gguf.header(), "token_embd.weight", spec.vocab, spec.hidden)?;
        let mut proj = GgufProjector::new(Arc::clone(&gguf));
        let mut decoder = IncrementalDecoder::including_special_tokens(bundle.tokenizer());
        let mut text = String::new();
        let mut token = 0;
        let mut digest = Sha256::new();
        let mut visible = false;
        let mut pos = 0;
        let pipeline = matches!(trial, Trial::Pipeline | Trial::Audit | Trial::Compact);
        let pick = matches!(trial, Trial::Audit | Trial::Compact);
        let read_full = trial != Trial::Compact;
        let mut heads = 0;
        let mut draws = 0;
        let before = b.buffer_requests().ranged_d2h;
        eprintln!("trial={trial:?} pipeline={pipeline} read_full={read_full}");
        let begin = Instant::now();
        for i in 0..cap {
            let now = Instant::now();
            let input = if i == 0 {
                ids.as_slice()
            } else {
                std::slice::from_ref(&token)
            };
            let mut first_ns = 0;
            let mut last_ns = 0;
            let mut bytes = 0;
            let batches = input.chunks(chunk);
            let pieces = batches.len();
            for (index, batch) in batches.enumerate() {
                let mut x = proj.rows(&matrix, batch)?;
                norm_embed_rows(&mut x, spec.hidden, spec.eps);
                let src = le_f32(&x);
                let t = Instant::now();
                let residual = first.run_dense_stage(&src, pos, DenseStageEnd::Transfer)?;
                first_ns += t.elapsed().as_nanos();
                bytes += residual.len();
                let t = Instant::now();
                // Allow one downstream chunk while the upstream GPU computes the next.
                if pipeline && index > 0 {
                    last.stream().synchronize()?;
                }
                let final_piece = index + 1 == pieces;
                let end = if final_piece || trial == Trial::Serial {
                    heads += 1;
                    DenseStageEnd::Logits
                } else {
                    DenseStageEnd::CacheOnly
                };
                last.run_dense_stage(&residual, pos, end)?;
                if !pipeline || final_piece {
                    last.stream().synchronize()?;
                }
                last_ns += t.elapsed().as_nanos();
                pos += batch.len();
            }
            if i == 0 {
                assert_eq!(heads, if trial == Trial::Serial { pieces } else { 1 });
                eprintln!("pieces={pieces} prompt_heads={heads}");
            }
            let picked = pick.then(|| last.dense_stage_pick()).transpose()?;
            let logits = read_full
                .then(|| read_logits_row(last.stream(), last.logits_row(), spec.vocab))
                .transpose()?;
            token = if let Some(row) = &logits {
                assert!(row.iter().all(|x| x.is_finite()));
                let host = crate::family::scoring::argmax_low_id(row).expect("finite row");
                if let Some(id) = picked {
                    assert_eq!(host, id, "greedy mismatch at {i}");
                }
                host
            } else {
                picked.expect("compact result")
            };
            let elapsed = now.elapsed().as_nanos();
            draws += 1;
            text.push_str(&decoder.push(token)?);
            if !visible
                && text
                    .split_once("to=user<|message|>")
                    .is_some_and(|(_, s)| !s.trim().is_empty())
            {
                visible = true;
                eprintln!("visible_ns={}", begin.elapsed().as_nanos());
            }
            if let Some(row) = logits {
                digest.update(le_f32(&row));
                if i == 0 {
                    eprintln!("initial_sha256={:x}", digest.clone().finalize());
                }
            }
            eprintln!(
                "row={i} ns={elapsed} first_ns={first_ns} last_ns={last_ns} bytes={bytes} token={token}"
            );
            if bundle.eos_token_ids().contains(&token) {
                break;
            }
        }
        text.push_str(&decoder.finish()?);
        let answer = text
            .split_once("to=user<|message|>")
            .map(|(_, s)| s.split("<|").next().unwrap().trim())
            .unwrap_or_default();
        let total_ns = begin.elapsed().as_nanos();
        let hash = if read_full {
            format!("{:x}", digest.finalize())
        } else {
            "omitted".into()
        };
        let after = b.buffer_requests().ranged_d2h;
        let reads = |n| after.get(&n).copied().unwrap_or(0) - before.get(&n).copied().unwrap_or(0);
        let full = reads(spec.vocab * size_of::<f32>());
        let pairs = reads(crate::kernels::cuda::resident::step_params::RESULT_PAIR_BYTES);
        eprintln!("draws={draws} heads={heads} full_reads={full} pair_reads={pairs}");
        assert_eq!(full, if read_full { draws } else { 0 });
        assert_eq!(pairs, if pick { draws } else { 0 });
        eprintln!(
            "total_ns={total_ns} logits_sha256={hash} eos={} answer={answer:?}",
            bundle.eos_token_ids().contains(&token)
        );
        assert!(bundle.eos_token_ids().contains(&token));
        assert_eq!(
            answer.trim_end_matches('.'),
            if long { "JADE" } else { "Paris" }
        );
        Ok(())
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
        spec.step_spec(slack, false)
            .expect("step_spec")
            .plan_spec
            .check_kv_experimental()
            .expect("kv experimental check");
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
        let loaded = Rc::new(loaded);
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
        spec.step_spec(slack, false)
            .expect("step_spec")
            .plan_spec
            .check_kv_experimental()
            .expect("kv experimental check");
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
        let loaded = Rc::new(loaded);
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

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn synth_q4k_weight(
        ctx: &CudaContext,
        name: &str,
        rows: usize,
        k: usize,
        seed: u64,
        scale: f32,
    ) -> crate::family::project::cuda::CudaWeight {
        use crate::family::project::cuda::CudaWeight;
        use crate::kernels::cuda::QuantTensor;
        use crate::weights::GgufType;
        assert!(k.is_multiple_of(256), "q4k k={k} must be a multiple of 256");
        let blocks_per_row = k / 256;
        let row_bytes = blocks_per_row * 144;
        let source_len = rows * row_bytes;
        let mut data = vec![0u8; source_len];
        let mut rng = seed;
        let d_bits = half::f16::from_f32(scale).to_le_bytes();
        let dmin_bits = half::f16::from_f32(scale * 0.5).to_le_bytes();
        for row in 0..rows {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * 144;
                data[off..off + 2].copy_from_slice(&d_bits);
                data[off + 2..off + 4].copy_from_slice(&dmin_bits);
                for j in 0..12 {
                    data[off + 4 + j] = ((rng >> 56) as u8) & 0x3f;
                    let _ = lcg_f32(&mut rng);
                }
                for j in 0..128 {
                    let lo = ((lcg_f32(&mut rng) + 1.0) * 7.5).round().clamp(0.0, 15.0) as u8;
                    let hi = ((lcg_f32(&mut rng) + 1.0) * 7.5).round().clamp(0.0, 15.0) as u8;
                    data[off + 16 + j] = lo | (hi << 4);
                }
            }
        }
        let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        };
        let weight = ctx
            .upload_native(
                QuantTensor {
                    name: "synth",
                    ty: GgufType::Q4K,
                    n_rows: rows,
                    k,
                    source_len,
                },
                1 << 20,
                &mut read,
            )
            .expect("upload q4_k");
        CudaWeight::Native {
            name: name.to_owned(),
            weight,
        }
    }

    fn synth_raw_f32(
        ctx: &CudaContext,
        name: &str,
        vals: &[f32],
    ) -> crate::family::project::cuda::CudaWeight {
        use crate::family::project::cuda::CudaWeight;
        use crate::family::step::dormant_exec::le_f32;
        use crate::weights::GgufType;
        CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer: ctx.upload(&le_f32(vals)).expect("upload raw f32"),
        }
    }

    /// The batched window of a Muse-geometry step (16 heads on one KV head, head_dim 128, one
    /// sliding layer and one full layer) is the bytes of the single-row decodes. The runner's
    /// request picks the row kind. With Q8 rows the full layer runs the short Q8 rule at these
    /// positions (48 to 55 keys) and the sliding layer keeps fp16 rows: both single-row plans
    /// have to match the window's (`LoopStep::decode_row_splits`).
    #[test]
    fn synthetic_muse_step_pooled_window_matches_single_row() {
        use crate::family::project::cuda::CudaWeight;
        use crate::family::sampler::Sampler;
        use crate::family::step::embed_norm::norm_embed_rows;
        use crate::family::step::loop_step::step::LoopPart;
        use crate::family::step::tail::read_logits_row;
        use crate::family::step::window_parity;
        use crate::kernels::cuda::device_present;

        const TEST: &str = "family::muse_glimmer::recipe::cuda_tests::synthetic_muse_step_pooled_window_matches_single_row";
        if !device_present(TEST) {
            return;
        }
        let spec = MuseGlimmerGgufSpec {
            first_block: 0,
            block_count: 2,
            hidden: 512,
            ffn: 1024,
            heads_q: 16,
            heads_kv: 1,
            head_dim: 128,
            rot_dims: 128,
            freq_base: 500_000.0,
            freq_base_swa: 10_000.0,
            eps: 1e-6,
            post_norm_eps: 1e-8,
            context: 128,
            vocab: 256,
            sliding_window: 64,
            is_swa: vec![true, false],
            logit_scale: Some(0.25),
            final_logit_softcapping: Some(20.0),
        };
        let (h, ffn, hq, hkv, hd, vocab) = (
            spec.hidden,
            spec.ffn,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
            spec.vocab,
        );
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let mut weights_vec: Vec<CudaWeight> = Vec::new();
        let mut rng = 0x1720_cafe_babe_0001_u64;
        let ones_h = vec![1.0_f32; h];
        let ones_hd = vec![1.0_f32; hd];
        let scaled_out_norm = vec![spec.logit_scale.expect("logit_scale"); h];
        weights_vec.push(synth_q4k_weight(
            &ctx,
            "output.weight",
            vocab,
            h,
            101,
            0.0005,
        ));
        weights_vec.push(synth_raw_f32(&ctx, "output_norm.weight", &scaled_out_norm));
        for b in 0..spec.block_count {
            let s = format!("blk.{b}");
            let seed_base = 1000 + b as u64 * 100;
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.attn_norm.weight"),
                &ones_h,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.attn_q.weight"),
                2 * hq * hd,
                h,
                seed_base + 1,
                0.004,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.attn_k.weight"),
                hkv * hd,
                h,
                seed_base + 2,
                0.004,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.attn_v.weight"),
                hkv * hd,
                h,
                seed_base + 3,
                0.004,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.attn_output.weight"),
                h,
                hq * hd,
                seed_base + 4,
                0.004,
            ));
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.attn_q_norm.weight"),
                &ones_hd,
            ));
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.attn_k_norm.weight"),
                &ones_hd,
            ));
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.post_attention_norm.weight"),
                &ones_h,
            ));
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.ffn_norm.weight"),
                &ones_h,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.ffn_gate.weight"),
                ffn,
                h,
                seed_base + 5,
                0.004,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.ffn_up.weight"),
                ffn,
                h,
                seed_base + 6,
                0.004,
            ));
            weights_vec.push(synth_q4k_weight(
                &ctx,
                &format!("{s}.ffn_down.weight"),
                h,
                ffn,
                seed_base + 7,
                0.004,
            ));
            weights_vec.push(synth_raw_f32(
                &ctx,
                &format!("{s}.post_ffw_norm.weight"),
                &ones_h,
            ));
        }
        let loaded = CudaWeights::from_weights(weights_vec).expect("synth weights");
        let embeds: Vec<f32> = (0..vocab * h).map(|_| 0.25 * lcg_f32(&mut rng)).collect();
        let gather = |toks: &[u32]| -> Result<Vec<f32>, EngError> {
            let mut rows = Vec::with_capacity(toks.len() * h);
            for &tok in toks {
                let idx = (tok as usize) % vocab;
                rows.extend_from_slice(&embeds[idx * h..(idx + 1) * h]);
            }
            norm_embed_rows(&mut rows, h, spec.eps);
            Ok(rows)
        };

        // The row kind comes from the runner's request. The step resolves its KV format from the
        // request, not from the spec flag, so one process runs one arm. `FIFI_STEP_KV_FORMAT=q8`
        // opens Q8 rows; without it the step opens F16 rows. The chain runs this test once per
        // request, and the arm asserts the format it got.
        let q8_kv = std::env::var("FIFI_STEP_KV_FORMAT").as_deref() == Ok("q8");
        let slack = 16usize;
        let desc = spec.step_spec(slack, q8_kv).expect("step_spec");
        let mut no_experts = None;
        let mut step = LoopStep::open_spec_with_dormant_plan(
            Rc::clone(&ctx),
            &loaded,
            desc,
            spec.context,
            q8_kv,
            None,
            (None, None),
            &mut no_experts,
            false,
            spec.context,
            16,
            None,
            (4, 0),
        )
        .expect("open synthetic LoopStep");
        let format = step.kv_format_label();
        eprintln!("synthetic_muse_window kv={q8_kv} format={format}");
        let expected =
            crate::family::step::dormant_exec::StepPlanSpec::from_muse_glimmer(&spec, slack, q8_kv)
                .expect("plan spec")
                .kv_format_label(q8_kv);
        assert_eq!(
            format, expected,
            "the step must open on the requested KV rows"
        );
        step.set_batched_window(true);
        assert!(
            step.can_batch_window(),
            "synthetic Muse-geometry step must be eligible for batched window"
        );

        let prefix = 40usize;
        let windows = 8usize;
        let total = prefix + windows;
        let streams: Vec<Vec<u32>> = (0..4usize)
            .map(|s| window_parity::hashed_ids(total, vocab, s as u32 + 1))
            .collect();

        let feed_one = |step: &mut LoopStep<'_>, part: &mut LoopPart, ids: &[u32]| {
            step.swap_part(part);
            let mut out = Vec::with_capacity(ids.len());
            for (pos, &tok) in ids.iter().enumerate() {
                let row = gather(&[tok]).expect("gather");
                step.decode(&row, pos).expect("single decode");
                out.push(read_logits_row(step.stream(), step.logits_row(), vocab).expect("logits"));
            }
            step.swap_part(part);
            part.fed = ids.len();
            out
        };

        let mut refs = Vec::with_capacity(streams.len());
        for s in &streams {
            let mut part = step.new_part(total).expect("ref part");
            refs.push(feed_one(&mut step, &mut part, s));
        }

        let greedy = Sampler::greedy();
        for width in [2usize, 4] {
            let mut parts: Vec<LoopPart> = (0..width)
                .map(|s| {
                    let mut p = step.new_part(total).expect("window part");
                    let _ = feed_one(&mut step, &mut p, &streams[s][..prefix]);
                    p
                })
                .collect();
            let samplers: Vec<&Sampler> = (0..width).map(|_| &greedy).collect();
            let mut max_abs_diff = 0.0_f32;
            let mut greedy_flips = 0usize;
            for w in 0..windows {
                let toks: Vec<u32> = (0..width).map(|s| streams[s][prefix + w]).collect();
                let mut refs_mut: Vec<&mut LoopPart> = parts.iter_mut().collect();
                let drawn = step
                    .step_parts_drawn(&mut refs_mut, &toks, &samplers, vocab, gather)
                    .expect("step_parts_drawn");
                let rows = step.window_logits_rows(width).expect("window_logits_rows");
                for s in 0..width {
                    let expected = &refs[s][prefix + w];
                    let got = &rows[s];
                    for (&a, &b) in got.iter().zip(expected) {
                        max_abs_diff = max_abs_diff.max((a - b).abs());
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "width={width} session={s} win={w}: logit bit mismatch got={a} exp={b}"
                        );
                    }
                    let mut best = 0usize;
                    for i in 1..expected.len() {
                        if expected[i] > expected[best] {
                            best = i;
                        }
                    }
                    let exp_tok = best as u32;
                    if w == 0 && s == 0 {
                        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
                        for &v in expected {
                            min_v = min_v.min(v);
                            max_v = max_v.max(v);
                        }
                        eprintln!(
                            "synthetic_muse_window kv={q8_kv} width={width} s=0 win=0 logit range=[{min_v:.4}, {max_v:.4}] top1={exp_tok}"
                        );
                    }
                    if drawn[s] != exp_tok {
                        greedy_flips += 1;
                    }
                    assert_eq!(
                        drawn[s], exp_tok,
                        "width={width} session={s} win={w}: greedy mismatch"
                    );
                }
            }
            eprintln!(
                "synthetic_muse_window kv={q8_kv} width={width}: prefix={prefix} windows={windows} greedy_flips={greedy_flips} max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    #[ignore = "needs MUSE_GLIMMER_GGUF_FILE and a CUDA GPU"]
    fn real_gguf_pooled_batched_window_parity() {
        use crate::family::step::pooled_host::PooledDeviceStep;
        use crate::family::step::window_parity;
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
        let slack = piece.max(16);
        let requested = Some(4096usize);
        spec.step_spec(slack, false)
            .expect("step_spec")
            .plan_spec
            .check_kv_experimental()
            .expect("kv experimental check");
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
            &[],
            spec.head_dim,
        )
        .expect("load weights");
        let scale = spec.logit_scale.expect("logit_scale");
        loaded
            .scale_raw_f32(&ctx, "output_norm.weight", scale)
            .expect("scale output_norm");
        let loaded = Rc::new(loaded);
        let init = spec.step_spec(slack, false).expect("step_spec");
        let mut no_experts = None;
        let mut step = LoopStep::open_spec_planned(
            Rc::clone(&ctx),
            loaded,
            init.plan_spec,
            spec.context,
            requested,
            keep_free,
            4,
            true,
            &mut no_experts,
            piece,
            |q8| spec.step_spec(slack, q8),
        )
        .expect("open LoopStep");
        step.set_batched_window(true);
        step.configure_dormant_identity(gguf.header(), true)
            .expect("dormant identity");
        let mut card =
            CardDevice::new_for_shape(step, &gguf, spec.vocab, spec.hidden, 0).expect("CardDevice");
        assert!(
            card.batched(),
            "Muse Glimmer CardDevice must report batched"
        );
        let windows = 8usize;
        let prefix = match std::env::var("FIFI_MUSE_PARITY_PREFIX") {
            Ok(raw) => {
                let parsed: usize = raw
                    .parse()
                    .expect("FIFI_MUSE_PARITY_PREFIX must be a positive integer");
                assert!(
                    parsed > 0 && parsed <= 4096 - windows,
                    "FIFI_MUSE_PARITY_PREFIX must be in 1..={}",
                    4096 - windows
                );
                parsed
            }
            Err(std::env::VarError::NotPresent) => 48usize,
            Err(std::env::VarError::NotUnicode(_)) => {
                panic!("FIFI_MUSE_PARITY_PREFIX must be valid UTF-8")
            }
        };
        let streams: Vec<Vec<u32>> = (0..4usize)
            .map(|s| window_parity::hashed_ids(prefix + windows, spec.vocab, s as u32 + 1))
            .collect();
        let mut feed = |card: &mut CardDevice,
                        part: &mut crate::family::step::loop_step::step::LoopPart,
                        ids: &[u32],
                        pos: usize| {
            card.swap_part(part);
            let rows: Result<window_parity::WindowRows, EngError> = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| card.logits(id, pos + i))
                .collect();
            card.swap_part(part);
            *CardDevice::part_cursor_mut(part).0 = pos + ids.len();
            rows
        };
        let arms = [vec![0, 1], vec![0, 1, 2, 3]];
        let report = window_parity::pooled(
            &mut card,
            &mut feed,
            &mut CardDevice::window_logits_rows,
            &streams,
            prefix,
            windows,
            &arms,
            spec.vocab,
        )
        .expect("pooled parity");
        let mut max_abs = 0.0_f32;
        let mut greedy_flips = 0usize;
        for arm in &report.arms {
            eprintln!(
                "muse_pooled_parity sessions={:?} secs={:.2} prefix_equal={:?} diffs={:?}",
                arm.sessions,
                arm.seconds,
                arm.prefix_equal,
                arm.differences
                    .iter()
                    .map(|d| d.as_ref().map(|d| (
                        d.positions.len(),
                        d.greedy_flips.len(),
                        d.max_abs
                    )))
                    .collect::<Vec<_>>(),
            );
            assert!(
                arm.prefix_equal.iter().all(|&b| b),
                "prefix replay differed for sessions {:?}",
                arm.sessions
            );
            for d in arm.differences.iter().flatten() {
                max_abs = max_abs.max(d.max_abs);
                greedy_flips += d.greedy_flips.len();
            }
        }
        eprintln!(
            "muse_pooled_parity parts_repeat_equal={:?} repeat_equal={} greedy_flips={greedy_flips} max_abs_diff={max_abs:.6}",
            report.parts_repeat_equal, report.repeat_equal
        );
        assert!(report.repeat_equal, "repeated arm differed");
        assert!(
            report.parts_repeat_equal.iter().all(|&b| b),
            "single-row parts repeat differed"
        );
        assert_eq!(greedy_flips, 0, "greedy flips occurred in pooled windows");
        assert!(
            max_abs <= 1e-5,
            "pooled window max_abs_diff={max_abs} exceeded 1e-5"
        );
    }
}

/// The synthetic checkpoint of the admission and preflight tests.
#[cfg(test)]
pub(crate) mod test_gguf {
    /// Writes a small Muse Glimmer GGUF with one layer per entry of `swa_pattern`. Without
    /// `include_gate` the attention gates are missing, which the loader must refuse.
    pub(crate) fn write_test_muse_gguf(
        path: &std::path::Path,
        swa_pattern: &[bool],
        include_gate: bool,
    ) {
        let mut buf = Vec::new();
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let w_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let w_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            w_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![256, 2], 12),
            ("output.weight".into(), vec![256, 2], 12),
            ("output_norm.weight".into(), vec![256], 0),
        ];
        for i in 0..swa_pattern.len() {
            for (tail, dims, ty) in [
                ("attn_norm.weight", vec![256], 0),
                ("attn_q.weight", vec![256, 4096], 12),
                ("attn_k.weight", vec![256, 256], 12),
                ("attn_v.weight", vec![256, 256], 12),
                ("attn_gate.weight", vec![256, 4096], 12),
                ("attn_output.weight", vec![4096, 256], 12),
                ("attn_q_norm.weight", vec![128], 0),
                ("attn_k_norm.weight", vec![128], 0),
                ("post_attention_norm.weight", vec![256], 0),
                ("ffn_norm.weight", vec![256], 0),
                ("ffn_gate.weight", vec![256, 256], 12),
                ("ffn_up.weight", vec![256, 256], 12),
                ("ffn_down.weight", vec![256, 256], 12),
                ("post_ffw_norm.weight", vec![256], 0),
            ] {
                if !include_gate && tail == "attn_gate.weight" {
                    continue;
                }
                tensors.push((format!("blk.{i}.{tail}"), dims, ty));
            }
        }
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());
        w_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        w_str(&mut buf, super::super::ARCH);
        w_u32(
            &mut buf,
            "muse-glimmer.block_count",
            swa_pattern.len() as u32,
        );
        w_u32(&mut buf, "muse-glimmer.context_length", 1_048_576);
        w_u32(&mut buf, "muse-glimmer.embedding_length", 256);
        w_u32(&mut buf, "muse-glimmer.feed_forward_length", 256);
        w_u32(&mut buf, "muse-glimmer.attention.head_count", 32);
        w_u32(&mut buf, "muse-glimmer.attention.head_count_kv", 2);
        w_u32(&mut buf, "muse-glimmer.attention.key_length", 128);
        w_u32(&mut buf, "muse-glimmer.attention.value_length", 128);
        w_f32(
            &mut buf,
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            1e-5,
        );
        w_u32(&mut buf, "muse-glimmer.attention.sliding_window", 2048);
        w_str(&mut buf, "muse-glimmer.attention.sliding_window_pattern");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(swa_pattern.len() as u64).to_le_bytes());
        for &b in swa_pattern {
            buf.push(u8::from(b));
        }
        w_u32(&mut buf, "muse-glimmer.vocab_size", 2);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        w_str(&mut buf, "a");
        w_str(&mut buf, "b");
        let mut off = 0u64;
        for (name, dims, ty) in &tensors {
            w_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            let elems: u64 = dims.iter().product();
            let byte_len = match *ty {
                0 => elems * 4,
                12 => {
                    assert_eq!(elems % 256, 0);
                    (elems / 256) * 144
                }
                other => panic!("unexpected ggml type {other}"),
            };
            off += byte_len.next_multiple_of(32);
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        let data_start = buf.len() as u64;
        let mut file = std::fs::File::create(path).expect("create test muse gguf");
        std::io::Write::write_all(&mut file, &buf).expect("write test muse gguf header");
        file.set_len(data_start + off)
            .expect("extend test muse gguf payload");
    }
}
