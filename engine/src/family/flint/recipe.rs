//! Shared Flint GGUF metadata and execution recipe builder for CUDA and Metal.
//!
//! Translates a `general.architecture == "flint"` GGUF header into the shared [`Layer`] recipe,
//! per-visit [`attend::Dims`] (mixed Full-NoPE and SWA RoPE), per-visit [`SlidingWindow`] rings,
//! and unbiased sigmoid routing. Thus both `LoopStep` (CUDA) and `MetalStepRunner` (Metal) share
//! one authoritative specification with zero duplicated parsing.

#![cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]

use crate::EngError;
use crate::family::step::layout::{PositionEncoding, SlidingWindow};
use crate::weights::{ArrayMeta, GgufHeader, GgufWeights, MetaValue};

/// GGUF `general.architecture` identifier for Flint checkpoints.
pub(crate) const ARCH: &str = "flint";

/// Authoritative geometry, attention topology, and tensor-presence specification parsed from a
/// Flint GGUF checkpoint.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
#[derive(Debug, Clone)]
pub(crate) struct FlintGgufSpec {
    pub(crate) block_count: usize,
    pub(crate) hidden: usize,
    pub(crate) dense_ff: usize,
    pub(crate) expert_ff: usize,
    pub(crate) shared_ff: usize,
    pub(crate) leading_dense: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    pub(crate) eps: f32,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    pub(crate) experts: usize,
    pub(crate) experts_used: usize,
    pub(crate) sliding_window: usize,
    pub(crate) is_swa: Vec<bool>,
    pub(crate) has_rope: Vec<bool>,
    pub(crate) has_sinks: Vec<bool>,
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

fn meta_opt_f32(header: &GgufHeader, key: &str, default: f32) -> Result<f32, EngError> {
    match header.meta(&format!("{ARCH}.{key}")) {
        None => Ok(default),
        Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(*v),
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
            "{key} must be a bool[{}] array (got elem_type={}, len={})",
            expected_len, arr.elem_type, arr.len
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

impl FlintGgufSpec {
    /// Parses from an already-opened [`GgufWeights`] without mapping tensor payloads.
    pub(crate) fn from_weights(weights: &GgufWeights) -> Result<Self, EngError> {
        Self::parse_with(weights.header(), &mut |arr, buf| {
            weights.read_header_range(arr.byte_range.start, buf)
        })
    }

    /// Parses from a full-file mapped buffer (e.g. Metal `WeightMap`).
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
            return Err(reject("general.architecture is not flint"));
        }
        if matches!(
            header.meta(&format!("{ARCH}.rope.scaling.type")),
            Some(MetaValue::String(kind)) if !kind.eq_ignore_ascii_case("none")
        ) {
            return Err(reject(
                "rope.scaling.type is not supported yet by shared Flint step execution",
            ));
        }
        let block_count = meta_usize(header, "block_count")?;
        let hidden = meta_usize(header, "embedding_length")?;
        let leading_dense = meta_usize_or(header, "leading_dense_block_count", 0);
        if leading_dense > block_count {
            return Err(reject(format!(
                "leading_dense_block_count {leading_dense} exceeds block_count {block_count}"
            )));
        }
        let dense_ff = if leading_dense > 0 {
            meta_usize(header, "feed_forward_length")?
        } else {
            meta_usize_or(header, "feed_forward_length", 0)
        };
        let heads_q = meta_usize(header, "attention.head_count")?;
        let heads_kv = meta_usize(header, "attention.head_count_kv")?;
        let head_dim = meta_usize(header, "attention.key_length")?;
        if head_dim != meta_usize(header, "attention.value_length")? {
            return Err(reject("attention key and value lengths differ"));
        }
        let eps = meta_f32(header, "attention.layer_norm_rms_epsilon")?;
        let freq_base = meta_opt_f32(header, "rope.freq_base", 10_000.0)?;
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
        let experts = meta_usize(header, "expert_count")?;
        let experts_used = meta_usize(header, "expert_used_count")?;
        if experts_used > experts {
            return Err(reject(format!(
                "expert_used_count {experts_used} exceeds expert_count {experts}"
            )));
        }
        let expert_ff = meta_usize(header, "expert_feed_forward_length")?;
        let shared_ff = meta_usize_or(header, "expert_shared_feed_forward_length", 0);

        // Validate unbiased normalized sigmoid MoE routing semantics before serving.
        if let Some(gating) = header.meta_u32(&format!("{ARCH}.expert_gating_func"))
            && gating != 2
        {
            return Err(reject(format!(
                "unsupported expert_gating_func {gating}; expected 2 (sigmoid)"
            )));
        }
        match header.meta(&format!("{ARCH}.expert_weights_norm")) {
            Some(MetaValue::Bool(true)) | Some(MetaValue::U32(1)) | None => {}
            Some(MetaValue::Bool(false)) => {
                return Err(reject(
                    "unsupported expert_weights_norm false; expected true (normalized top-k weights)",
                ));
            }
            Some(MetaValue::U32(norm)) => {
                return Err(reject(format!(
                    "unsupported expert_weights_norm {norm}; expected 1 (normalized top-k weights)"
                )));
            }
            Some(other) => {
                return Err(reject(format!(
                    "unsupported expert_weights_norm metadata type {other:?}; expected bool true or u32 1"
                )));
            }
        }
        if let Some(MetaValue::F32(scale)) = header.meta(&format!("{ARCH}.expert_weights_scale"))
            && (scale - 1.0).abs() > 1e-6
        {
            return Err(reject(format!(
                "unsupported expert_weights_scale {scale}; expected 1.0"
            )));
        }

        let is_swa = decode_bool_array(
            header,
            &format!("{ARCH}.attention.sliding_window_pattern"),
            block_count,
            read_array,
        )?;
        let rope_key = if header
            .meta(&format!("{ARCH}.attention.rope_pattern"))
            .is_some()
        {
            format!("{ARCH}.attention.rope_pattern")
        } else {
            format!("{ARCH}.rope.pattern")
        };
        let has_rope = decode_bool_array(header, &rope_key, block_count, read_array)?;
        let sliding_window = if is_swa.iter().any(|&v| v) {
            meta_usize(header, "attention.sliding_window")?
        } else {
            meta_usize_or(header, "attention.sliding_window", 0)
        };

        let mut has_sinks = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let stem = format!("blk.{i}");
            if header.tensor(&format!("{stem}.attn_gate.weight")).is_some() {
                return Err(reject(format!(
                    "{stem}.attn_gate.weight present; Flint path serves ungated attention"
                )));
            }
            has_sinks.push(
                header
                    .tensor(&format!("{stem}.attn_sinks.weight"))
                    .is_some(),
            );
            if i >= leading_dense {
                if header.tensor(&format!("{stem}.exp_probs_b.bias")).is_some() {
                    return Err(reject(format!(
                        "{stem}.exp_probs_b.bias present; expected unbiased sigmoid routing"
                    )));
                }
                if header
                    .tensor(&format!("{stem}.ffn_gate_inp_shexp.weight"))
                    .is_some()
                {
                    return Err(reject(format!(
                        "{stem}.ffn_gate_inp_shexp.weight present; expected ungated shared expert"
                    )));
                }
                let layer_shared = header
                    .tensor(&format!("{stem}.ffn_gate_shexp.weight"))
                    .is_some();
                if layer_shared && shared_ff == 0 {
                    return Err(reject(format!(
                        "{stem}.ffn_gate_shexp.weight present while expert_shared_feed_forward_length is 0"
                    )));
                }
                if !layer_shared {
                    return Err(reject(format!(
                        "{stem}.ffn_gate_shexp.weight is missing; routed layers require shared expert tensors"
                    )));
                }
            }
        }

        Ok(Self {
            block_count,
            hidden,
            dense_ff,
            expert_ff,
            shared_ff,
            leading_dense,
            heads_q,
            heads_kv,
            head_dim,
            rot_dims,
            freq_base,
            eps,
            context,
            vocab,
            experts,
            experts_used,
            sliding_window,
            is_swa,
            has_rope,
            has_sinks,
        })
    }

    /// Per-attention-slot logical sliding window (`None` on full attention layers).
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
            windows.push(if swa {
                let ring = self
                    .sliding_window
                    .checked_add(slack)
                    .ok_or_else(|| reject("sliding window plus slack overflows usize"))?;
                Some(SlidingWindow::new(self.sliding_window, slack, ring)?)
            } else {
                None
            });
        }
        Ok(windows)
    }

    /// Canonical positional encoding descriptor for state snapshot and disk tier identity checks.
    pub(crate) fn position_encoding(&self) -> PositionEncoding {
        PositionEncoding::rotary(
            self.rot_dims,
            self.freq_base,
            1.0,
            self.context,
            [0, 0, 0],
            None,
        )
    }

    /// Converts geometry into a [`crate::family::step::loop_shape::LoopShape`] for shared
    /// `LoopStep` scratch planning.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn to_loop_shape(&self) -> crate::family::step::loop_shape::LoopShape {
        crate::family::step::loop_shape::LoopShape {
            hidden: self.hidden,
            feed_forward: self.expert_ff,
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

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn step_spec(
        &self,
        sliding_slack: usize,
        q8_kv: bool,
    ) -> Result<crate::family::step::loop_step::step::StepSpec, EngError> {
        let layers = self.layers();
        let row_splits =
            crate::family::step::loop_step::step::StepSpec::pure_attn_row_splits(q8_kv);
        let plan_spec = crate::family::step::dormant_exec::StepPlanSpec::from_flint(
            self,
            sliding_slack,
            q8_kv,
        )?
        .with_layers_of(&layers)?;
        crate::family::step::loop_step::step::StepSpec::from_pure_attn(
            ARCH,
            self.to_loop_shape(),
            layers,
            Some((self.experts, self.experts_used)),
            self.dense_ff,
            self.shared_ff,
            false,
            self.slot_dims(row_splits),
            self.slot_windows(),
            self.rot_dims,
            self.freq_base,
            self.context,
            None,
            None,
            plan_spec,
        )
    }
}

#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod native_recipe {
    use super::FlintGgufSpec;
    use crate::family::step::{
        attend::{self, Scoring},
        moe,
        recipe::{Forward, Layer, Mixer, Site},
    };

    impl FlintGgufSpec {
        pub(crate) fn layers(&self) -> Vec<Layer> {
            let mut out = Vec::with_capacity(self.block_count);
            for i in 0..self.block_count {
                let stem = format!("blk.{i}");
                let sinks = self.has_sinks[i].then(|| format!("{stem}.attn_sinks.weight"));
                let three = |tail: &str| {
                    ["gate", "up", "down"].map(|part| format!("{stem}.ffn_{part}{tail}.weight"))
                };
                let forward = if i < self.leading_dense {
                    Forward::Dense(three(""))
                } else {
                    Forward::Routed(moe::Names {
                        router: format!("{stem}.ffn_gate_inp.weight"),
                        rule: moe::Router::Sigmoid {
                            bias: None,
                            rule: moe::SigmoidRule::Device,
                        },
                        stacks: three("_exps"),
                        shared: three("_shexp"),
                    })
                };
                out.push(Layer {
                    norms: [
                        Some(format!("{stem}.attn_norm.weight")),
                        Some(format!("{stem}.ffn_norm.weight")),
                    ],
                    site: Site::Plain,
                    mixer: Mixer::Attend {
                        scoring: Scoring::Rotary {
                            stem,
                            gate: None,
                            norms: true,
                            sinks,
                        },
                        slot: i,
                    },
                    forward,
                });
            }
            out
        }

        pub(crate) fn slot_dims(&self, row_splits: usize) -> Vec<attend::Dims> {
            let scale = (self.head_dim as f32).sqrt().recip();
            (0..self.block_count)
                .map(|i| attend::Dims {
                    heads: self.heads_q,
                    kv_heads: self.heads_kv,
                    head_dim: self.head_dim,
                    scale,
                    eps: self.eps,
                    rot_dims: if self.has_rope[i] { self.rot_dims } else { 0 },
                    freq_base: self.freq_base,
                    row_splits,
                })
                .collect()
        }
    }
}

/// The shared step's dormant-KV plan for a Flint GGUF specification (`sliding_per_slot` omitted for
/// a specification in which no attention slot uses sliding windows). The family owns this builder.
/// The shared step keeps the generic parts this builder calls.
#[cfg(feature = "native-cuda")]
impl crate::family::step::dormant_exec::StepPlanSpec {
    pub(crate) fn from_flint(
        flint: &FlintGgufSpec,
        sliding_slack: usize,
        q8_kv: bool,
    ) -> Result<Self, EngError> {
        let mut plan_spec = Self::from_parts(
            ARCH,
            [0, 0, 0, flint.block_count],
            [flint.heads_q, flint.heads_kv, flint.head_dim],
            q8_kv,
            (
                flint.rot_dims,
                [0, 0, 0, 0],
                flint.freq_base,
                1.0,
                flint.context,
            ),
        );
        if flint.is_swa.iter().any(|&swa| swa) {
            plan_spec = plan_spec.with_sliding_per_slot(flint.sliding_per_slot(sliding_slack)?)?;
        }
        if flint.has_sinks.iter().any(|&s| s) {
            plan_spec = plan_spec.with_has_sinks(true);
        }
        Ok(plan_spec)
    }
}

/// Resolves startup GPU KV reserve bytes for a Flint GGUF model, combining SWA ring fixed
/// headroom with the shared step's full-attention reserve for the rest.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dormant_flint_startup_gpu_reserve_bytes(
    flint: &FlintGgufSpec,
    keep_free: u64,
    slack: usize,
    kv_per_cell: u64,
    dormant_target_kv: usize,
    dense_fallback_kv: usize,
    piece_rows: usize,
) -> Result<u64, EngError> {
    let swa_layers = flint.is_swa.iter().filter(|&&swa| swa).count();
    let swa_base = crate::family::step::expert_placement::swa_kv_base_reserve(
        keep_free,
        swa_layers,
        flint.sliding_window,
        slack,
        flint.heads_kv,
        flint.head_dim,
    );
    let q8_kv = crate::family::step::step_q8_kv_enabled_with_default(
        flint.heads_q,
        flint.heads_kv,
        flint.head_dim,
        false,
    )?;
    let plan_spec =
        crate::family::step::dormant_exec::StepPlanSpec::from_flint(flint, slack, q8_kv)?;
    crate::family::step::dormant_exec::dormant_startup_gpu_reserve_bytes(
        &plan_spec,
        swa_base,
        kv_per_cell,
        dormant_target_kv,
        dense_fallback_kv,
        1,
        false,
        piece_rows,
    )
}

#[cfg(all(
    test,
    any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )
))]
mod tests {
    use super::*;
    use crate::family::step::recipe::Forward;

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

    #[test]
    fn parses_mixed_full_nope_and_swa_rope_recipe() {
        let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
        for i in 0..3 {
            let s = format!("blk.{i}");
            tensors.push((format!("{s}.attn_norm.weight"), vec![2048], 0));
            tensors.push((format!("{s}.attn_q.weight"), vec![2048, 4096], 8));
            tensors.push((format!("{s}.attn_k.weight"), vec![2048, 512], 8));
            tensors.push((format!("{s}.attn_v.weight"), vec![2048, 512], 8));
            tensors.push((format!("{s}.attn_output.weight"), vec![4096, 2048], 8));
            tensors.push((format!("{s}.attn_q_norm.weight"), vec![128], 0));
            tensors.push((format!("{s}.attn_k_norm.weight"), vec![128], 0));
            tensors.push((format!("{s}.attn_sinks.weight"), vec![32], 0));
            tensors.push((format!("{s}.ffn_norm.weight"), vec![2048], 0));
            if i < 1 {
                for p in ["gate", "up", "down"] {
                    tensors.push((format!("{s}.ffn_{p}.weight"), vec![2048, 6144], 8));
                }
            } else {
                tensors.push((format!("{s}.ffn_gate_inp.weight"), vec![2048, 256], 0));
                for p in ["gate", "up", "down"] {
                    tensors.push((format!("{s}.ffn_{p}_exps.weight"), vec![2048, 512, 256], 12));
                    tensors.push((format!("{s}.ffn_{p}_shexp.weight"), vec![2048, 1024], 8));
                }
            }
        }
        let mut data = Vec::new();
        data.extend_from_slice(b"GGUF");
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count_at = data.len();
        data.extend_from_slice(&0u64.to_le_bytes());
        write_kv_str(&mut data, "general.architecture", "flint");
        write_kv_u32(&mut data, "flint.block_count", 3);
        write_kv_u32(&mut data, "flint.context_length", 262_144);
        write_kv_u32(&mut data, "flint.embedding_length", 2048);
        write_kv_u32(&mut data, "flint.feed_forward_length", 6144);
        write_kv_u32(&mut data, "flint.leading_dense_block_count", 1);
        write_kv_u32(&mut data, "flint.attention.head_count", 32);
        write_kv_u32(&mut data, "flint.attention.head_count_kv", 4);
        write_kv_u32(&mut data, "flint.attention.key_length", 128);
        write_kv_u32(&mut data, "flint.attention.value_length", 128);
        write_kv_f32(&mut data, "flint.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_u32(&mut data, "flint.attention.sliding_window", 513);
        write_kv_bool_arr(
            &mut data,
            "flint.attention.sliding_window_pattern",
            &[false, false, true],
        );
        write_kv_bool_arr(
            &mut data,
            "flint.attention.rope_pattern",
            &[false, false, true],
        );
        write_kv_f32(&mut data, "flint.rope.freq_base", 10_000.0);
        write_kv_u32(&mut data, "flint.expert_count", 256);
        write_kv_u32(&mut data, "flint.expert_used_count", 6);
        write_kv_u32(&mut data, "flint.expert_feed_forward_length", 512);
        write_kv_u32(&mut data, "flint.expert_shared_feed_forward_length", 1024);
        write_kv_str_arr(&mut data, "tokenizer.ggml.tokens", &["a", "b"]);
        let kv_count = 20u64;
        data[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());
        let mut off = 0u64;
        for (name, dims, ty) in &tensors {
            write_tensor_info(&mut data, name, dims, *ty, off);
            off += 1 << 28;
        }
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        let mut cursor = std::io::Cursor::new(&data);
        let header = GgufHeader::parse(&mut cursor, u64::MAX, u64::MAX).expect("parse header");
        let spec = FlintGgufSpec::from_mapped_bytes(&header, &data).expect("spec");
        assert_eq!(spec.dense_ff, 6144);
        assert_eq!(spec.shared_ff, 1024);
        assert_eq!(spec.expert_ff, 512);
        let layers = spec.layers();
        assert_eq!(layers.len(), 3);
        assert!(matches!(layers[0].forward, Forward::Dense(_)));
        assert!(matches!(layers[1].forward, Forward::Routed(_)));
        let dims = spec.slot_dims(16);
        assert_eq!(dims[0].rot_dims, 0);
        assert_eq!(dims[2].rot_dims, 128);
        assert_eq!(spec.slot_windows(), vec![None, None, Some(513)]);
        let sliding = spec.sliding_per_slot(15).expect("sliding");
        assert!(sliding[0].is_none());
        assert_eq!(sliding[2].unwrap().ring_capacity, 528);
    }
}
