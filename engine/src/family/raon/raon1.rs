//! GGUF model opener for Raon-1-mini-preview (`general.architecture` = `raon1`).
//!
//! The open is strict, like the Qwen3.6 one. A tensor of any type the role does not allow fails
//! and names the tensor or key. An extra or missing tensor, or a wrong shape, does the same. There
//! is no skip mode. It builds the full 731-tensor inventory of the published Q4_K_M file.
//! Both the host reference (`reference.rs`) and the CUDA serving device (`cuda.rs`) read through
//! this opener.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::{
    EngError,
    weights::{GgufHeader, GgufLimits, GgufType, GgufWeights, MetaValue, dequantize},
};

/// The Q4_K_M conversion's largest tensor is the untied head: Q6_K, 2560 by 259,840,
/// 545,664,000 bytes of source data. One gibibyte bounds each raw tensor read. The dequantized f32
/// output can be larger (the embedding's read_f32 allocates about 2.66 GB).
const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 100_000_000,
    max_tensor_bytes: 1 << 30,
};

/// Which attention a layer uses. MLA layers sit at indexes 3, 7, 11, 15, 19, 23, 24 (the stack ends
/// with two of them). The other 18 are Raon Delta Attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaonKind {
    Rda,
    Mla,
}

/// Geometry of one raon1 checkpoint. All dims in GGUF order: `dims[0]` is the row length.
/// `RAON_1_MINI_PREVIEW` holds the published model. Tests build tiny members.
#[derive(Debug, Clone, Copy)]
pub struct Raon1Spec {
    pub layers: usize,
    /// Dense feed-forward layers at the start of the stack (leading dense block).
    pub leading_dense: usize,
    pub hidden: u64,
    pub vocab: u64,
    /// Attention head count: the MLA query heads and the RDA heads share it.
    /// The per-head width is `head_dim`.
    pub heads: u64,
    /// RDA q/k/v and gate width per head, and also the MLA gate and output width.
    pub head_dim: u64,
    /// MLA query LoRA rank (attn_q_a / attn_q_b boundary).
    pub q_lora: u64,
    /// MLA per-head key width that `attn_q_b` produces (`attention.key_length_mla`).
    pub key_mla: u64,
    /// MLA compressed key/value latent width (attn_kv_a_mqa row length).
    pub kv_latent: u64,
    /// The `attn_kv_a_mqa` output width: the key/value latent plus the rope dims
    /// (512 + 64 on the model).
    pub kv_a_width: u64,
    /// MLA per-head key width after `attn_k_b`. On the model this is `key_length_mla` minus the
    /// rope part (192 - 64).
    pub k_head: u64,
    /// MLA per-head value width after `attn_v_b`.
    pub v_head: u64,
    pub time_step_rank: u64,
    pub conv_kernel: u64,
    pub experts: u64,
    /// Routed experts used per token (`expert_used_count`).
    pub experts_used: u64,
    pub moe_inter: u64,
    pub dense_inter: u64,
    /// Raon-mHC residual streams (`hyper_connection.count`).
    pub streams: u64,
    pub mla_layers: &'static [usize],
    /// The MoE layers whose down experts are Q5_0 in the published Q4_K_M file. Every other MoE
    /// layer's down experts are Q8_0.
    pub down_q5_0_layers: &'static [usize],
}

pub const RAON_1_MINI_PREVIEW: Raon1Spec = Raon1Spec {
    layers: 25,
    leading_dense: 1,
    hidden: 2560,
    vocab: 259_840,
    heads: 40,
    head_dim: 128,
    q_lora: 576,
    key_mla: 192,
    kv_latent: 512,
    kv_a_width: 576,
    k_head: 128,
    v_head: 128,
    time_step_rank: 128,
    conv_kernel: 4,
    experts: 128,
    experts_used: 6,
    moe_inter: 1088,
    dense_inter: 12_032,
    streams: 4,
    mla_layers: &[3, 7, 11, 15, 19, 23, 24],
    down_q5_0_layers: &[3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19],
};

impl Raon1Spec {
    fn kind(self, layer: usize) -> RaonKind {
        if self.mla_layers.contains(&layer) {
            RaonKind::Mla
        } else {
            RaonKind::Rda
        }
    }

    fn moe(self, layer: usize) -> bool {
        layer >= self.leading_dense
    }

    /// The shared RDA/MLA projection width: `heads * head_dim` (5,120 on the model).
    fn proj_width(self) -> u64 {
        self.heads * self.head_dim
    }

    /// The mHC mix matrix row count: `streams * streams + 1` (17 on the model).
    fn mix_count(self) -> u64 {
        self.streams * self.streams + 1
    }

    /// The expected tensors of one checkpoint, in layer order. 731 entries for
    /// `RAON_1_MINI_PREVIEW` on the published Q4_K_M file.
    pub fn inventory(self) -> Vec<Expected> {
        self.inventory_with_effort(&[])
    }

    /// Expected tensors including `ffn_effort_steer.weight` for each declared `effort_layers` entry.
    pub fn inventory_with_effort(self, effort_layers: &[usize]) -> Vec<Expected> {
        let mut out = vec![self.expected(
            "token_embd.weight",
            GgufType::Q4K,
            &[self.hidden, self.vocab],
        )];
        for layer in 0..self.layers {
            for suffix in self.layer_suffixes(layer) {
                out.push(self.layer_tensor(layer, &suffix));
            }
            if effort_layers.contains(&layer) {
                out.push(self.expected(
                    &format!("blk.{layer}.ffn_effort_steer.weight"),
                    GgufType::F32,
                    &[self.hidden],
                ));
            }
        }
        out.push(self.expected("output_norm.weight", GgufType::F32, &[self.hidden]));
        out.push(self.expected("output.weight", GgufType::Q6K, &[self.hidden, self.vocab]));
        out
    }

    /// Every tensor of one layer, in file order: the norm and mHC group, the mixer,
    /// then the feed-forward group.
    fn layer_suffixes(self, layer: usize) -> Vec<Suffix> {
        let mut out = vec![
            Suffix::AttnNorm,
            Suffix::FfnNorm,
            Suffix::HcAttnBase,
            Suffix::HcAttnFn,
            Suffix::HcAttnScale,
            Suffix::HcFfnBase,
            Suffix::HcFfnFn,
            Suffix::HcFfnScale,
        ];
        match self.kind(layer) {
            RaonKind::Rda => out.extend([
                Suffix::AttnQ,
                Suffix::AttnK,
                Suffix::AttnV,
                Suffix::AttnOutput,
                Suffix::SsmA,
                Suffix::SsmBeta,
                Suffix::SsmRda,
                Suffix::SsmConv1dK,
                Suffix::SsmConv1dQ,
                Suffix::SsmConv1dV,
                Suffix::SsmDtBias,
                Suffix::SsmFA,
                Suffix::SsmFB,
                Suffix::SsmG,
                Suffix::SsmNorm,
            ]),
            RaonKind::Mla => out.extend([
                Suffix::AttnGate,
                Suffix::AttnQA,
                Suffix::AttnQANorm,
                Suffix::AttnQB,
                Suffix::AttnKvAMqa,
                Suffix::AttnKvANorm,
                Suffix::AttnKB,
                Suffix::AttnVB,
                Suffix::AttnOutput,
            ]),
        }
        if self.moe(layer) {
            out.extend([
                Suffix::FfnGateInp,
                Suffix::FfnGateExps,
                Suffix::FfnUpExps,
                Suffix::FfnDownExps,
                Suffix::FfnGateShexp,
                Suffix::FfnUpShexp,
                Suffix::FfnDownShexp,
                Suffix::ExpProbsB,
            ]);
        } else {
            out.extend([Suffix::FfnGate, Suffix::FfnUp, Suffix::FfnDown]);
        }
        out
    }

    fn layer_tensor(self, layer: usize, suffix: &Suffix) -> Expected {
        let name = format!("blk.{layer}.{}", suffix.name());
        let (ty, dims) = self.shape(layer, *suffix);
        Expected {
            name,
            ty,
            dims: dims.to_vec(),
        }
    }

    fn expected(self, name: &str, ty: GgufType, dims: &[u64]) -> Expected {
        Expected {
            name: name.to_owned(),
            ty,
            dims: dims.to_vec(),
        }
    }

    /// The published down-expert type of one MoE layer.
    fn down_type(self, layer: usize) -> GgufType {
        if self.down_q5_0_layers.contains(&layer) {
            GgufType::Q50
        } else {
            GgufType::Q80
        }
    }

    /// Type and dims of one suffix. Every role pins the exact Q4_K_M type it was
    /// converted to, the down experts included, per layer.
    ///
    /// The two helpers partition all `Suffix` variants. The golden role-table test
    /// checks every emitted variant and its shape.
    fn shape(self, layer: usize, suffix: Suffix) -> (GgufType, Vec<u64>) {
        self.shape_core_and_ssm(suffix)
            .or_else(|| self.shape_mla_and_ffn(layer, suffix))
            .unwrap_or_else(|| unreachable!("unhandled suffix {suffix:?}"))
    }

    /// Type and dims for norm, mHC, RDA, shared attention, and SSM tensors.
    fn shape_core_and_ssm(self, suffix: Suffix) -> Option<(GgufType, Vec<u64>)> {
        use GgufType::{F16, F32, Q6K, Q80};
        let (h, w, mix) = (self.hidden, self.proj_width(), self.mix_count());
        Some(match suffix {
            Suffix::AttnNorm | Suffix::FfnNorm => (F32, vec![h]),
            Suffix::HcAttnBase | Suffix::HcFfnBase => (F32, vec![mix]),
            Suffix::HcAttnFn | Suffix::HcFfnFn => (F16, vec![self.streams * h, mix]),
            Suffix::HcAttnScale | Suffix::HcFfnScale => (F32, vec![self.streams]),
            Suffix::AttnQ | Suffix::AttnK | Suffix::AttnV | Suffix::SsmG => (Q6K, vec![h, w]),
            Suffix::AttnOutput => (Q80, vec![w, h]),
            Suffix::AttnGate => (Q80, vec![h, w]),
            Suffix::SsmA => (F32, vec![self.heads]),
            Suffix::SsmBeta | Suffix::SsmRda => (F16, vec![h, self.heads]),
            Suffix::SsmConv1dK | Suffix::SsmConv1dQ | Suffix::SsmConv1dV => {
                (F32, vec![self.conv_kernel, 1, w])
            }
            Suffix::SsmDtBias => (F32, vec![w]),
            Suffix::SsmFA => (F16, vec![h, self.time_step_rank]),
            Suffix::SsmFB => (F16, vec![self.time_step_rank, w]),
            Suffix::SsmNorm => (F32, vec![self.head_dim]),
            _ => return None,
        })
    }

    /// Type and dims for MLA, MoE FFN, and dense FFN tensors.
    fn shape_mla_and_ffn(self, layer: usize, suffix: Suffix) -> Option<(GgufType, Vec<u64>)> {
        use GgufType::{F32, Q4K, Q6K, Q80};
        let h = self.hidden;
        Some(match suffix {
            Suffix::AttnQA => (Q6K, vec![h, self.q_lora]),
            Suffix::AttnQANorm => (F32, vec![self.q_lora]),
            Suffix::AttnQB => (Q80, vec![self.q_lora, self.heads * self.key_mla]),
            Suffix::AttnKvAMqa => (Q6K, vec![h, self.kv_a_width]),
            Suffix::AttnKvANorm => (F32, vec![self.kv_latent]),
            Suffix::AttnKB => (Q80, vec![self.k_head, self.kv_latent, self.heads]),
            Suffix::AttnVB => (Q6K, vec![self.kv_latent, self.v_head, self.heads]),
            Suffix::FfnGateInp => (F32, vec![h, self.experts]),
            Suffix::FfnGateExps | Suffix::FfnUpExps => (Q4K, vec![h, self.moe_inter, self.experts]),
            Suffix::FfnDownExps => (self.down_type(layer), vec![self.moe_inter, h, self.experts]),
            Suffix::FfnGateShexp | Suffix::FfnUpShexp => (Q6K, vec![h, self.moe_inter]),
            Suffix::FfnDownShexp => (Q80, vec![self.moe_inter, h]),
            Suffix::ExpProbsB => (F32, vec![self.experts]),
            Suffix::FfnGate | Suffix::FfnUp => (Q4K, vec![h, self.dense_inter]),
            Suffix::FfnDown => (Q6K, vec![self.dense_inter, h]),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Suffix {
    AttnNorm,
    FfnNorm,
    HcAttnBase,
    HcAttnFn,
    HcAttnScale,
    HcFfnBase,
    HcFfnFn,
    HcFfnScale,
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnGate,
    SsmA,
    SsmBeta,
    SsmRda,
    SsmConv1dK,
    SsmConv1dQ,
    SsmConv1dV,
    SsmDtBias,
    SsmFA,
    SsmFB,
    SsmG,
    SsmNorm,
    AttnQA,
    AttnQANorm,
    AttnQB,
    AttnKvAMqa,
    AttnKvANorm,
    AttnKB,
    AttnVB,
    FfnGateInp,
    FfnGateExps,
    FfnUpExps,
    FfnDownExps,
    FfnGateShexp,
    FfnUpShexp,
    FfnDownShexp,
    ExpProbsB,
    FfnGate,
    FfnUp,
    FfnDown,
}

impl Suffix {
    fn name(self) -> &'static str {
        [
            "attn_norm.weight",
            "ffn_norm.weight",
            "hc_attn_base.weight",
            "hc_attn_fn.weight",
            "hc_attn_scale.weight",
            "hc_ffn_base.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_scale.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "ssm_a",
            "ssm_beta.weight",
            "ssm_rda.weight",
            "ssm_conv1d_k.weight",
            "ssm_conv1d_q.weight",
            "ssm_conv1d_v.weight",
            "ssm_dt.bias",
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_g.weight",
            "ssm_norm.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "exp_probs_b.bias",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ][self as usize]
    }
}

pub use crate::family::gguf_inventory::Expected;

impl Expected {
    /// Source bytes of this tensor in the file's own type, or the error a wrong
    /// row length or an overflowing product produces.
    #[cfg(test)]
    fn byte_len(&self, ty: GgufType) -> Result<u64, EngError> {
        let block = ty.block_elems();
        if !self.dims[0].is_multiple_of(block) {
            return Err(reject(format!(
                "tensor {} has row length {} not a multiple of the {} block {}",
                self.name,
                self.dims[0],
                ty.name(),
                block
            )));
        }
        let elements = self
            .dims
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| reject(format!("tensor {} dims product overflows u64", self.name)))?;
        elements
            .checked_div(block)
            .and_then(|blocks| blocks.checked_mul(ty.block_bytes()))
            .ok_or_else(|| reject(format!("tensor {} byte length overflows u64", self.name)))
    }
}

/// Reasoning effort steering metadata (`raon1.reasoning_effort.*`).
#[derive(Debug, Clone, PartialEq)]
pub struct EffortSteering {
    pub names: Vec<String>,
    pub alphas: Vec<f32>,
    pub default_index: usize,
    pub layers: Vec<usize>,
}

impl EffortSteering {
    pub fn default_alpha(&self) -> f32 {
        self.alphas[self.default_index]
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by per-request effort routing in #165 Slice 2B"
        )
    )]
    pub fn alpha_for(&self, name: &str) -> Result<f32, EngError> {
        self.names
            .iter()
            .position(|entry| entry == name)
            .map(|idx| self.alphas[idx])
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "raon1 model: unknown reasoning effort {name:?} (expected one of {:?})",
                    self.names
                ))
            })
    }

    pub fn contains_layer(&self, layer: usize) -> bool {
        self.layers.contains(&layer)
    }
}

/// An opened Raon-1-mini-preview GGUF file.
#[derive(Debug)]
pub struct Raon1Model {
    weights: Arc<GgufWeights>,
    spec: Raon1Spec,
    effort: Option<EffortSteering>,
    path: PathBuf,
}

impl Raon1Model {
    pub fn spec(&self) -> Raon1Spec {
        self.spec
    }

    pub fn effort(&self) -> Option<&EffortSteering> {
        self.effort.as_ref()
    }

    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "consumed by CUDA inventory planning in raon1/cuda.rs"
        )
    )]
    pub fn effort_layers(&self) -> &[usize] {
        self.effort.as_ref().map_or(&[], |e| e.layers.as_slice())
    }

    pub fn default_effort_alpha(&self) -> f32 {
        self.effort
            .as_ref()
            .map_or(0.0, EffortSteering::default_alpha)
    }

    #[cfg(feature = "native-cuda")]
    pub(crate) fn weights(&self) -> &GgufWeights {
        &self.weights
    }

    #[cfg(feature = "native-cuda")]
    pub(crate) fn weights_arc(&self) -> Arc<GgufWeights> {
        Arc::clone(&self.weights)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &GgufHeader {
        self.weights.header()
    }

    /// One tensor dequantized to host F32, read by name. The host reference reads
    /// layer by layer, so this is per name, not a whole-model copy. The open already
    /// pinned every tensor's type and dims, and `read_tensor` fails on an unknown
    /// name, so nothing is re-checked here.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, EngError> {
        let (ty, bytes) = self.weights.read_tensor(name)?;
        dequantize(ty, &bytes)
    }

    /// One tensor dequantized to host F32 plus its file type. The host
    /// reference needs the type to reproduce the fork's per-matmul activation
    /// quantization.
    pub fn read_f32_typed(&self, name: &str) -> Result<(Vec<f32>, GgufType), EngError> {
        let (ty, bytes) = self.weights.read_tensor(name)?;
        Ok((dequantize(ty, &bytes)?, ty))
    }
}

/// Selects the chat protocol matching the checkpoint's `raon1.reasoning_effort.*` metadata.
pub fn protocol_for_gguf(path: &Path) -> Result<crate::tokenizer::ChatProtocol, EngError> {
    let weights = GgufWeights::open_any_type(path, LIMITS, None)?;
    if weights
        .read_meta_f32_array("raon1.reasoning_effort.alpha", 16)?
        .is_none()
    {
        return Ok(crate::family::RAON1_PROTOCOL);
    }
    let names = weights.read_meta_string_array("raon1.reasoning_effort.names", 16, 2048)?;
    let lmh_only = names.as_deref().is_none_or(|list| {
        list.iter()
            .all(|n| matches!(n.as_str(), "low" | "medium" | "high"))
    });
    Ok(if lmh_only {
        crate::family::RAON1_EFFORT_LMH_PROTOCOL
    } else {
        crate::family::RAON1_EFFORT_PROTOCOL
    })
}

/// Opens the published Raon-1-mini-preview Q4_K_M GGUF strictly: architecture,
/// pinned geometry keys, then the full tensor set, types and dims.
pub fn open_raon_1_mini_preview(
    path: &Path,
    header_sha256: Option<&str>,
) -> Result<Raon1Model, EngError> {
    open_with_spec(path, header_sha256, RAON_1_MINI_PREVIEW)
}

const NATIVE_BF16_SUFFIXES: [&str; 6] = [
    "hc_attn_fn.weight",
    "hc_ffn_fn.weight",
    "ssm_beta.weight",
    "ssm_rda.weight",
    "ssm_f_a.weight",
    "ssm_f_b.weight",
];

fn allows_native_bf16(name: &str) -> bool {
    NATIVE_BF16_SUFFIXES.iter().any(|suffix| {
        name.strip_suffix(suffix)
            .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'))
    })
}

fn open_with_spec(
    path: &Path,
    header_sha256: Option<&str>,
    spec: Raon1Spec,
) -> Result<Raon1Model, EngError> {
    #[cfg_attr(not(feature = "native-cuda"), allow(unused_mut))]
    let mut weights = GgufWeights::open_any_type(path, LIMITS, header_sha256)?;
    weights.require_single_file("the Raon engine")?;
    check_metadata(weights.header(), spec)?;
    let effort = parse_effort_steering(&weights, spec)?;
    let effort_layers = effort.as_ref().map_or(&[][..], |e| e.layers.as_slice());
    check_tensors(weights.header(), spec, effort_layers)?;
    #[cfg(feature = "native-cuda")]
    {
        let bf16: Vec<String> = weights
            .header()
            .tensors()
            .iter()
            .filter(|t| t.ggml_type() == GgufType::Bf16 && allows_native_bf16(t.name()))
            .map(|t| t.name().to_owned())
            .collect();
        weights.mark_raw_bf16(bf16.iter().map(String::as_str));
    }
    Ok(Raon1Model {
        weights: Arc::new(weights),
        spec,
        effort,
        path: path.to_path_buf(),
    })
}

fn parse_effort_steering(
    weights: &GgufWeights,
    spec: Raon1Spec,
) -> Result<Option<EffortSteering>, EngError> {
    const MAX_EFFORTS: usize = 16;
    const MAX_EFFORT_NAME_BYTES: usize = 63;
    const MAX_EFFORT_ARRAY_BYTES: usize = 2048;
    let alphas = weights.read_meta_f32_array("raon1.reasoning_effort.alpha", MAX_EFFORTS)?;
    let names = weights.read_meta_string_array(
        "raon1.reasoning_effort.names",
        MAX_EFFORTS,
        MAX_EFFORT_ARRAY_BYTES,
    )?;
    let layers_raw = weights.read_meta_u32_array("raon1.reasoning_effort.layers", spec.layers)?;
    let default_meta = weights.header().meta("raon1.reasoning_effort.default");
    let Some(alphas) = alphas else {
        if names.is_some() || layers_raw.is_some() || default_meta.is_some() {
            return Err(reject(
                "reasoning_effort metadata present without raon1.reasoning_effort.alpha",
            ));
        }
        return Ok(None);
    };
    if alphas.is_empty() || alphas.iter().any(|&a| !a.is_finite() || a < 0.0) {
        return Err(reject(
            "raon1.reasoning_effort.alpha must contain 1..=16 finite non-negative values",
        ));
    }
    let names = names.unwrap_or_else(|| {
        ["low", "medium", "high"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    });
    if names.len() != alphas.len() {
        return Err(reject(format!(
            "raon1.reasoning_effort.names len {} differs from alpha len {}",
            names.len(),
            alphas.len()
        )));
    }
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() || name.len() > MAX_EFFORT_NAME_BYTES {
            return Err(reject(format!("invalid reasoning effort name {name:?}")));
        }
        if names[..i].iter().any(|prev| prev == name) {
            return Err(reject(format!("duplicate reasoning effort name {name:?}")));
        }
    }
    let Some(layers_raw) = layers_raw else {
        return Err(reject(
            "raon1.reasoning_effort.layers is required when alpha is present",
        ));
    };
    if layers_raw.is_empty() {
        return Err(reject("raon1.reasoning_effort.layers must not be empty"));
    }
    let mut layers = Vec::with_capacity(layers_raw.len());
    for raw in layers_raw {
        let layer = raw as usize;
        if layer < spec.leading_dense || layer >= spec.layers {
            return Err(reject(format!(
                "raon1.reasoning_effort layer {layer} is not a MoE layer ({}..{})",
                spec.leading_dense, spec.layers
            )));
        }
        if layers.contains(&layer) {
            return Err(reject(format!(
                "duplicate raon1.reasoning_effort layer {layer}"
            )));
        }
        layers.push(layer);
    }
    let default_index =
        match default_meta {
            None => 0,
            Some(MetaValue::String(name)) => names
                .iter()
                .position(|entry| entry == name)
                .ok_or_else(|| {
                    reject(format!(
                        "raon1.reasoning_effort.default {name:?} is not in names"
                    ))
                })?,
            Some(_) => {
                return Err(reject("raon1.reasoning_effort.default is not a string"));
            }
        };
    Ok(Some(EffortSteering {
        names,
        alphas,
        default_index,
        layers,
    }))
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn forward_steer_for_passes(
    effort: Option<&EffortSteering>,
    spec: Raon1Spec,
    passes: usize,
) -> Result<Option<crate::family::step::recipe::ForwardSteerConfig>, EngError> {
    let Some(effort) = effort else {
        return Ok(None);
    };
    let visits =
        crate::family::step::recipe::looped_visits(spec.layers, LOOP_CORE.0..=LOOP_CORE.1, passes)?;
    let tensors = visits
        .into_iter()
        .map(|v| {
            effort
                .contains_layer(v.layer)
                .then(|| format!("blk.{}.ffn_effort_steer.weight", v.layer))
        })
        .collect();
    let named_scales = effort
        .names
        .iter()
        .zip(effort.alphas.iter())
        .map(|(name, &alpha)| (name.clone(), alpha))
        .collect();
    Ok(Some(
        crate::family::step::recipe::ForwardSteerConfig::with_presets(
            tensors,
            effort.default_alpha(),
            named_scales,
        ),
    ))
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("raon1 model: {}", message.into()))
}

/// The geometry keys the inventory is generated from. Hyperparameters (situ betas,
/// epsilons, gating function) are read by the host reference's `hyper()`, not
/// pinned here.
fn check_metadata(header: &GgufHeader, spec: Raon1Spec) -> Result<(), EngError> {
    crate::family::gguf_model::expect_architecture(header, "raon1", reject)?;
    let pinned: [(&str, u64); 20] = [
        ("raon1.block_count", spec.layers as u64),
        ("raon1.embedding_length", spec.hidden),
        ("raon1.vocab_size", spec.vocab),
        ("raon1.attention.head_count", spec.heads),
        ("raon1.attention.q_lora_rank", spec.q_lora),
        ("raon1.attention.kv_lora_rank", spec.kv_latent),
        ("raon1.attention.key_length", spec.kv_a_width),
        ("raon1.attention.key_length_mla", spec.key_mla),
        ("raon1.attention.value_length", spec.kv_latent),
        ("raon1.attention.value_length_mla", spec.v_head),
        ("raon1.kda.head_dim", spec.head_dim),
        ("raon1.ssm.conv_kernel", spec.conv_kernel),
        ("raon1.ssm.time_step_rank", spec.time_step_rank),
        ("raon1.expert_count", spec.experts),
        ("raon1.expert_used_count", spec.experts_used),
        ("raon1.expert_shared_count", 1),
        ("raon1.expert_feed_forward_length", spec.moe_inter),
        ("raon1.feed_forward_length", spec.dense_inter),
        ("raon1.leading_dense_block_count", spec.leading_dense as u64),
        ("raon1.hyper_connection.count", spec.streams),
    ];
    for (key, want) in pinned {
        match header.meta(key) {
            Some(MetaValue::U32(found)) if u64::from(*found) == want => {}
            Some(MetaValue::U64(found)) if *found == want => {}
            Some(MetaValue::U32(found)) => {
                return Err(reject(format!(
                    "metadata key {key} is {found}, expected {want}"
                )));
            }
            Some(MetaValue::U64(found)) => {
                return Err(reject(format!(
                    "metadata key {key} is {found}, expected {want}"
                )));
            }
            Some(_) => {
                return Err(reject(format!(
                    "metadata key {key} is not a u32 or u64 integer"
                )));
            }
            None => return Err(reject(format!("metadata key {key} is missing"))),
        }
    }
    Ok(())
}

fn check_tensors(
    header: &GgufHeader,
    spec: Raon1Spec,
    effort_layers: &[usize],
) -> Result<(), EngError> {
    use crate::family::gguf_inventory::{check_tensors_with, type_accepted};
    check_tensors_with(
        header,
        "raon1",
        &spec.inventory_with_effort(effort_layers),
        |expected, found| {
            type_accepted(expected.ty, found)
                || (expected.ty == GgufType::F16
                    && found == GgufType::Bf16
                    && allows_native_bf16(&expected.name))
        },
        reject,
    )
}

/// The looped-depth core: layers 12 to 22 (the coda, 23 and 24, is visited once).
pub(crate) const LOOP_CORE: (usize, usize) = (12, 22);

/// Parses `FIFI_RAON_LOOP_PASSES` text (valid values: `1` or `2`).
pub(crate) fn parse_loop_passes(text: &str) -> Result<usize, EngError> {
    match text.trim().parse::<usize>() {
        Ok(passes @ (1 | 2)) => Ok(passes),
        _ => Err(EngError::BadRequest(format!(
            "FIFI_RAON_LOOP_PASSES={text:?}: expected 1 or 2"
        ))),
    }
}

/// Resolves `FIFI_RAON_LOOP_PASSES` (default `1`) together with whether it came from the
/// environment, keeping a single authoritative production reader for the switch.
pub(crate) fn resolved_loop_passes() -> Result<(usize, bool), EngError> {
    let Some(raw) = std::env::var_os("FIFI_RAON_LOOP_PASSES") else {
        return Ok((1, false));
    };
    let passes = parse_loop_passes(
        raw.to_str()
            .ok_or_else(|| EngError::BadRequest("FIFI_RAON_LOOP_PASSES must be UTF-8".into()))?,
    )?;
    Ok((passes, true))
}

/// Resolves `FIFI_RAON_LOOP_PASSES` (default `1`).
pub(crate) fn planned_loop_passes() -> Result<usize, EngError> {
    resolved_loop_passes().map(|(passes, _)| passes)
}

#[cfg(feature = "native-cuda")]
pub(crate) mod cuda;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod recipe;
pub mod reference;
pub mod serve;

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod pooled_host_tests;
#[cfg(test)]
mod tests;
