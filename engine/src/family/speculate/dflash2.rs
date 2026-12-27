//! Model-agnostic DFlash2 block drafter on the shared speculative decoding infrastructure.
//!
//! DFlash2 is a separate checkpoint architecture (`general.architecture = "dflash"` with
//! `dflash.selector_softcap_after_correction = true`), distinct from the DSpark variant in
//! [`super::dspark`]. All dimensions are read from the GGUF header so any target family
//! (CUDA, Metal/Mac, or CPU) can condition it through [`super::driver::TargetConditioning`].

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared DFlash2 drafter staged for family serving integration"
    )
)]

use std::collections::HashMap;
use std::path::Path;

use crate::{
    EngError,
    weights::{GgufLimits, GgufType, GgufWeights, MetaValue},
};

mod block;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod cuda;
#[cfg(test)]
pub(super) mod tests;

pub(crate) use block::Dflash2Accelerator;

const MAX_HEADER_BYTES: u64 = 32 << 20;
const MAX_TENSOR_BYTES: u64 = 1 << 30;
const GGUF_ARRAY_I32: u32 = 5;
const GGUF_ARRAY_BOOL: u32 = 7;

fn bad(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("DFlash2: {}", detail.into()))
}

/// Geometry and hyperparameters parsed from a DFlash2 GGUF header.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dflash2Config {
    pub(crate) block_count: usize,
    pub(crate) hidden: usize,
    /// Per-tap feature width exported by the target model (`dflash.target_hidden_size`, or `hidden`
    /// for an omitted key). For example, the width is `4 * 2560 = 10240` for 4-stream
    /// hyper-connection targets.
    pub(crate) target_hidden_size: usize,
    pub(crate) ffn_hidden: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) sliding_window: usize,
    pub(crate) mask_token_id: u32,
    pub(crate) block_size: usize,
    pub(crate) selector_top_k: usize,
    pub(crate) selector_rank: usize,
    pub(crate) conv_kernel_size: usize,
    pub(crate) conv_group_size: usize,
    /// Optional final logit softcapping applied after selector correction (used by Inkling,
    /// and `None` for standard DFlash2 checkpoints such as SenseNova-Loop and Raon-1).
    pub(crate) softcap: Option<f32>,
    pub(crate) rope_theta: f32,
    pub(crate) rms_eps: f32,
    pub(crate) causal: bool,
    pub(crate) sliding_window_pattern: Vec<bool>,
    pub(crate) target_visits: Vec<usize>,
    pub(crate) vocab_size: usize,
}

impl Dflash2Config {
    pub(crate) fn draft_count(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    pub(crate) fn tap_width(&self) -> usize {
        self.target_visits.len() * self.target_hidden_size
    }

    pub(crate) fn q_width(&self) -> usize {
        self.heads_q * self.head_dim
    }

    pub(crate) fn kv_width(&self) -> usize {
        self.heads_kv * self.head_dim
    }

    pub(crate) fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group_size
    }

    pub(crate) fn conv_proj_width(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }
}

/// Shared DFlash2 block drafter implementing [`super::driver::Drafter`].
pub(crate) struct Dflash2Drafter {
    weights: GgufWeights,
    config: Dflash2Config,
    /// Small preloaded F32 norm and conv_base tensors: the preload avoids repeated mmap reads
    /// per step.
    preloaded: HashMap<String, Vec<f32>>,
    kv_cache: block::CachedDraftKv,
    accelerator: Option<Box<dyn Dflash2Accelerator + Send>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    device: Option<cuda::Dflash2Cuda>,
}

impl Dflash2Drafter {
    /// Opens and validates a single-file DFlash2 GGUF checkpoint.
    pub(crate) fn open(path: &Path) -> Result<Self, EngError> {
        let weights = GgufWeights::open_any_type(
            path,
            GgufLimits {
                max_header_bytes: MAX_HEADER_BYTES,
                max_tensor_bytes: MAX_TENSOR_BYTES,
            },
            None,
        )?;
        weights.require_single_file("DFlash2")?;
        let config = parse_and_validate(&weights)?;
        let preloaded = preload_small_tensors(&weights, config.block_count)?;
        let kv_cache = block::CachedDraftKv::new(config.block_count);
        Ok(Self {
            weights,
            config,
            preloaded,
            kv_cache,
            accelerator: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device: None,
        })
    }

    /// Attaches a custom linear-projection accelerator (e.g. a Mac/Metal GEMV backend).
    pub(crate) fn with_accelerator(
        mut self,
        accelerator: Box<dyn Dflash2Accelerator + Send>,
    ) -> Self {
        self.accelerator = Some(accelerator);
        self
    }

    /// Uploads DFlash2 projection matrices onto `cuda`, accelerating all matrix projections
    /// through the shared `dense_gemv` kernel while respecting `reserve_floor`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn enable_cuda(
        &mut self,
        cuda: &crate::kernels::cuda::CudaContext,
        reserve_floor: impl Fn(u64) -> u64,
    ) -> Result<(), EngError> {
        self.device = Some(cuda::Dflash2Cuda::load(
            cuda,
            &self.weights,
            &self.config,
            reserve_floor,
        )?);
        self.kv_cache.invalidate();
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn cuda_resident_bytes(&self) -> Option<usize> {
        self.device.as_ref().map(cuda::Dflash2Cuda::resident_bytes)
    }

    /// Drops cached committed K/V rows (e.g. on session reset).
    pub(crate) fn invalidate_cache(&mut self) {
        self.kv_cache.invalidate();
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(device) = self.device.as_mut() {
            device.invalidate_cache();
        }
    }

    pub(crate) fn config(&self) -> &Dflash2Config {
        &self.config
    }

    pub(crate) fn target_visits(&self) -> &[usize] {
        &self.config.target_visits
    }

    pub(crate) fn draft_count(&self) -> usize {
        self.config.draft_count()
    }
}

fn require_usize(weights: &GgufWeights, key: &str) -> Result<usize, EngError> {
    let value = weights
        .header()
        .meta_u32(key)
        .ok_or_else(|| bad(format!("missing or invalid u32 metadata {key}")))?
        as usize;
    if value == 0 {
        return Err(bad(format!("metadata {key} must be positive")));
    }
    Ok(value)
}

fn require_f32(weights: &GgufWeights, key: &str) -> Result<f32, EngError> {
    match weights.header().meta(key) {
        Some(MetaValue::F32(v)) if v.is_finite() => Ok(*v),
        _ => Err(bad(format!("missing or non-finite f32 metadata {key}"))),
    }
}

fn require_bool(weights: &GgufWeights, key: &str) -> Result<bool, EngError> {
    match weights.header().meta(key) {
        Some(MetaValue::Bool(v)) => Ok(*v),
        _ => Err(bad(format!("missing bool metadata {key}"))),
    }
}

fn read_bool_array(
    weights: &GgufWeights,
    key: &str,
    expected_len: usize,
) -> Result<Vec<bool>, EngError> {
    let Some(MetaValue::Array(arr)) = weights.header().meta(key) else {
        return Err(bad(format!("missing array metadata {key}")));
    };
    if arr.elem_type != GGUF_ARRAY_BOOL || arr.len as usize != expected_len {
        return Err(bad(format!(
            "metadata {key} must be a bool array of length {expected_len}"
        )));
    }
    let mut raw = vec![0u8; expected_len];
    weights.read_header_range(arr.byte_range.start, &mut raw)?;
    Ok(raw.into_iter().map(|b| b != 0).collect())
}

fn read_target_visits(weights: &GgufWeights) -> Result<Vec<usize>, EngError> {
    let key = if weights.header().meta("dflash.target_visits").is_some() {
        "dflash.target_visits"
    } else if weights.header().meta("dflash.target_layers").is_some() {
        "dflash.target_layers"
    } else {
        return Err(bad("missing dflash.target_visits / dflash.target_layers"));
    };
    let Some(MetaValue::Array(arr)) = weights.header().meta(key) else {
        return Err(bad(format!("metadata {key} must be an array")));
    };
    if arr.elem_type != GGUF_ARRAY_I32 || arr.len == 0 {
        return Err(bad(format!("metadata {key} must be a non-empty i32 array")));
    }
    let count = arr.len as usize;
    let mut bytes = vec![0u8; count * 4];
    weights.read_header_range(arr.byte_range.start, &mut bytes)?;
    let mut visits = Vec::with_capacity(count);
    for &chunk in bytes.as_chunks::<4>().0 {
        let v = i32::from_le_bytes(chunk);
        if v < 0 {
            return Err(bad(format!("negative target visit {v} in {key}")));
        }
        visits.push(v as usize);
    }
    Ok(visits)
}

fn parse_and_validate(weights: &GgufWeights) -> Result<Dflash2Config, EngError> {
    let h = weights.header();
    let is_dflash_arch = crate::family::gguf_model::read_architecture(h, EngError::Checkpoint)
        .is_ok_and(|a| a == "dflash");
    let has_selector_top_k = h.meta_u32("dflash.selector_top_k").is_some_and(|k| k > 0);
    let has_softcap_flag = matches!(
        h.meta("dflash.selector_softcap_after_correction"),
        Some(MetaValue::Bool(true))
    );
    if !is_dflash_arch || (!has_selector_top_k && !has_softcap_flag) {
        return Err(bad("not a DFlash2 checkpoint"));
    }

    let block_count = require_usize(weights, "dflash.block_count")?;
    let hidden = require_usize(weights, "dflash.embedding_length")?;
    let target_hidden_size = match h.meta("dflash.target_hidden_size") {
        None => hidden,
        Some(_) => require_usize(weights, "dflash.target_hidden_size")?,
    };
    let ffn_hidden = require_usize(weights, "dflash.feed_forward_length")?;
    let heads_q = require_usize(weights, "dflash.attention.head_count")?;
    let heads_kv = require_usize(weights, "dflash.attention.head_count_kv")?;
    let head_dim = require_usize(weights, "dflash.attention.key_length")?;
    let value_dim = require_usize(weights, "dflash.attention.value_length")?;
    if head_dim != value_dim || !head_dim.is_multiple_of(2) {
        return Err(bad(format!(
            "head_dim mismatch or odd dimension (key={head_dim}, value={value_dim})"
        )));
    }
    if !heads_q.is_multiple_of(heads_kv) {
        return Err(bad(format!(
            "heads_q ({heads_q}) must be a multiple of heads_kv ({heads_kv})"
        )));
    }
    let sliding_window = require_usize(weights, "dflash.attention.sliding_window")?;
    let mask_token_id = h
        .meta_u32("tokenizer.ggml.mask_token_id")
        .ok_or_else(|| bad("missing tokenizer.ggml.mask_token_id"))?;
    let block_size = require_usize(weights, "dflash.block_size")?;
    if block_size < 2 {
        return Err(bad("dflash.block_size must be at least 2"));
    }
    let selector_top_k = require_usize(weights, "dflash.selector_top_k")?;
    let selector_rank = require_usize(weights, "dflash.selector_rank")?;
    let conv_kernel_size = require_usize(weights, "dflash.conv_kernel_size")?;
    let conv_group_size = require_usize(weights, "dflash.conv_group_size")?;
    if !hidden.is_multiple_of(conv_group_size) {
        return Err(bad(format!(
            "embedding_length ({hidden}) must be divisible by conv_group_size ({conv_group_size})"
        )));
    }
    let softcap = match h.meta("dflash.final_logit_softcapping") {
        None => None,
        Some(_) => {
            let v = require_f32(weights, "dflash.final_logit_softcapping")?;
            if v <= 0.0 {
                return Err(bad("dflash.final_logit_softcapping must be positive"));
            }
            Some(v)
        }
    };
    let rope_theta = require_f32(weights, "dflash.rope.freq_base")?;
    if rope_theta <= 0.0 {
        return Err(bad("dflash.rope.freq_base must be positive"));
    }
    let rms_eps = require_f32(weights, "dflash.attention.layer_norm_rms_epsilon")?;
    if rms_eps <= 0.0 {
        return Err(bad(
            "dflash.attention.layer_norm_rms_epsilon must be positive",
        ));
    }
    let causal = require_bool(weights, "dflash.attention.causal")?;
    let sliding_window_pattern = read_bool_array(
        weights,
        "dflash.attention.sliding_window_pattern",
        block_count,
    )?;
    let target_visits = read_target_visits(weights)?;

    let pred_tensor = h
        .tensor("selector_predecessor.weight")
        .ok_or_else(|| bad("missing selector_predecessor.weight"))?;
    if pred_tensor.dims().len() != 2 || pred_tensor.dims()[0] as usize != selector_rank {
        return Err(bad("invalid selector_predecessor.weight dimensions"));
    }
    let vocab_size = pred_tensor.dims()[1] as usize;
    if vocab_size == 0 || mask_token_id as usize >= vocab_size {
        return Err(bad(format!(
            "mask_token_id ({mask_token_id}) out of range for vocab_size ({vocab_size})"
        )));
    }

    let config = Dflash2Config {
        block_count,
        hidden,
        target_hidden_size,
        ffn_hidden,
        heads_q,
        heads_kv,
        head_dim,
        sliding_window,
        mask_token_id,
        block_size,
        selector_top_k,
        selector_rank,
        conv_kernel_size,
        conv_group_size,
        softcap,
        rope_theta,
        rms_eps,
        causal,
        sliding_window_pattern,
        target_visits,
        vocab_size,
    };
    validate_tensors(weights, &config)?;
    Ok(config)
}

fn validate_tensors(weights: &GgufWeights, c: &Dflash2Config) -> Result<(), EngError> {
    let h = weights.header();
    let expected_count = 6 + c.block_count * 15;
    if h.tensors().len() != expected_count {
        return Err(bad(format!(
            "expected {expected_count} tensors for {} blocks, found {}",
            c.block_count,
            h.tensors().len()
        )));
    }
    let check = |name: &str, dims: &[u64], matrix: bool| {
        let ok = h.tensor(name).is_some_and(|t| {
            t.dims() == dims
                && if matrix {
                    let ty = t.ggml_type();
                    crate::weights::is_plain_float(ty) || ty == GgufType::Q80 || ty == GgufType::Q4K
                } else {
                    t.ggml_type() == GgufType::F32
                }
        });
        if ok {
            Ok(())
        } else {
            Err(bad(format!("invalid DFlash2 tensor {name}")))
        }
    };

    let (hid, ffn, q, kv, hd, rank, vocab, tap, cp, ck) = (
        c.hidden as u64,
        c.ffn_hidden as u64,
        c.q_width() as u64,
        c.kv_width() as u64,
        c.head_dim as u64,
        c.selector_rank as u64,
        c.vocab_size as u64,
        c.tap_width() as u64,
        c.conv_proj_width() as u64,
        c.conv_kernel_size as u64,
    );

    for (name, dims) in [
        ("fc.weight", [tap, hid]),
        ("selector_hidden.weight", [hid, rank]),
        ("selector_predecessor.weight", [rank, vocab]),
        ("selector_successor.weight", [rank, vocab]),
    ] {
        check(name, &dims, true)?;
    }
    for name in ["enc.output_norm.weight", "output_norm.weight"] {
        check(name, &[hid], false)?;
    }
    for i in 0..c.block_count {
        for (name, dims) in [
            ("attn_q", [hid, q]),
            ("attn_k", [hid, kv]),
            ("attn_v", [hid, kv]),
            ("attn_output", [q, hid]),
            ("ffn_gate", [hid, ffn]),
            ("ffn_up", [hid, ffn]),
            ("ffn_down", [ffn, hid]),
            ("attn_conv_proj", [hid, cp]),
            ("ffn_conv_proj", [hid, cp]),
        ] {
            check(&format!("blk.{i}.{name}.weight"), &dims, true)?;
        }
        for (name, dim) in [
            ("attn_norm", hid),
            ("ffn_norm", hid),
            ("attn_q_norm", hd),
            ("attn_k_norm", hd),
        ] {
            check(&format!("blk.{i}.{name}.weight"), &[dim], false)?;
        }
        for name in ["attn_conv_base", "ffn_conv_base"] {
            check(&format!("blk.{i}.{name}"), &[hid, ck, 2], false)?;
        }
    }
    Ok(())
}

fn preload_small_tensors(
    weights: &GgufWeights,
    block_count: usize,
) -> Result<HashMap<String, Vec<f32>>, EngError> {
    let mut map = HashMap::with_capacity(2 + block_count * 6);
    let mut load = |name: String| -> Result<(), EngError> {
        let (ty, bytes) = weights.read_tensor(&name)?;
        map.insert(name, crate::weights::dequantize(ty, &bytes)?);
        Ok(())
    };
    load("enc.output_norm.weight".to_owned())?;
    load("output_norm.weight".to_owned())?;
    for i in 0..block_count {
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_conv_base",
            "ffn_conv_base",
        ] {
            load(format!("blk.{i}.{suffix}"))?;
        }
    }
    Ok(map)
}
