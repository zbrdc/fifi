//! GGUF model opener for Raon-1 (`general.architecture` = `raon1`).
//!
//! The open is strict, like the Qwen3.6 one. Geometry and layer layout are derived from the GGUF
//! header. A tensor of any type the role does not allow fails and names the tensor or key. An
//! extra or missing tensor, or a wrong shape, does the same. There is no skip mode.
//! Both the host reference (`reference.rs`) and the serving device (`cuda.rs` / `serve.rs`) read
//! through this opener.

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

/// Which attention mixer a layer uses: Raon Delta Attention (RDA) or Multi-head Latent Attention (MLA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaonKind {
    Rda,
    Mla,
}

/// Geometry of one raon1 checkpoint. All dims in GGUF order: `dims[0]` is the row length.
/// Production opens derive this dynamically via [`Raon1Spec::from_header`].
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// (512 + 64 on Raon-1-mini).
    pub kv_a_width: u64,
    /// MLA per-head key width after `attn_k_b`. Equal to `key_length_mla` minus the
    /// rope part (192 - 64 on Raon-1-mini).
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
    pub mla_layers: Vec<usize>,
}

/// Constructs the published Raon-1-mini-preview geometry for tests.
#[cfg(test)]
pub(crate) fn raon_1_mini_preview() -> Raon1Spec {
    Raon1Spec {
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
        mla_layers: vec![3, 7, 11, 15, 19, 23, 24],
    }
}

fn read_u64_key(header: &GgufHeader, key: &str) -> Result<u64, EngError> {
    header.meta_u64(key).ok_or_else(|| {
        let why = header
            .meta(key)
            .map_or("is missing", |_| "is not a u32 or u64 integer");
        reject(format!("metadata key {key} {why}"))
    })
}

fn scan_mla_layers(header: &GgufHeader, layers: usize) -> Result<Vec<usize>, EngError> {
    let mut mla_layers = Vec::new();
    for layer in 0..layers {
        let mla = header
            .tensor(&format!("blk.{layer}.attn_kv_a_mqa.weight"))
            .is_some();
        let rda = header
            .tensor(&format!("blk.{layer}.ssm_rda.weight"))
            .is_some();
        if mla == rda {
            let state = if mla { "both" } else { "neither" };
            return Err(reject(format!(
                "layer {layer} has {state} attn_kv_a_mqa.weight and ssm_rda.weight"
            )));
        }
        if mla {
            mla_layers.push(layer);
        }
    }
    Ok(mla_layers)
}

fn check_geom_invariants(s: &Raon1Spec, vlen: u64, shared: u64, nt: usize) -> Result<(), EngError> {
    let rope = s.kv_a_width.saturating_sub(s.kv_latent);
    let checks = [
        (s.layers <= nt, "block_count exceeds header tensor count"),
        (
            s.leading_dense <= s.layers,
            "leading_dense_block_count exceeds block_count",
        ),
        (
            vlen == s.kv_latent,
            "attention.value_length disagrees with kv_lora_rank",
        ),
        (
            s.experts_used <= s.experts,
            "expert_used_count exceeds expert_count",
        ),
        (shared == 1, "expert_shared_count expected 1"),
        (
            s.v_head == s.head_dim,
            "attention.value_length_mla must equal kda.head_dim",
        ),
        (
            s.kv_a_width > s.kv_latent,
            "attention.key_length must exceed kv_lora_rank",
        ),
        (
            s.key_mla > rope,
            "attention.key_length_mla must exceed rope width",
        ),
    ];
    if let Some((_, msg)) = checks.into_iter().find(|(ok, _)| !ok) {
        return Err(reject(format!("raon1.{msg}")));
    }
    let m = u64::checked_mul;
    let w = m(s.heads, s.head_dim);
    w.and_then(|w| m(w, s.head_dim))
        .and_then(|_| m(w?, s.conv_kernel)?.checked_mul(12))
        .and_then(|_| m(m(s.heads, s.kv_latent)?, s.head_dim))
        .and_then(|_| m(s.heads, s.key_mla))
        .and_then(|_| m(s.streams, s.hidden))
        .and_then(|_| m(s.streams, s.streams)?.checked_add(1))
        .map(|_| ())
        .ok_or_else(|| reject("raon1 geometry dimensions overflow u64"))
}

impl Raon1Spec {
    /// Derives checkpoint geometry and MLA layer indices from a GGUF header.
    pub(crate) fn from_header(header: &GgufHeader) -> Result<Self, EngError> {
        crate::family::gguf_model::expect_architecture(header, "raon1", reject)?;
        let nz = |k| {
            read_u64_key(header, k).and_then(|v| {
                (v != 0)
                    .then_some(v)
                    .ok_or_else(|| reject(format!("metadata key {k} must be non-zero")))
            })
        };
        let layers = usize::try_from(nz("raon1.block_count")?)
            .map_err(|_| reject("raon1.block_count exceeds usize"))?;
        let leading_dense =
            usize::try_from(read_u64_key(header, "raon1.leading_dense_block_count")?)
                .map_err(|_| reject("raon1.leading_dense_block_count exceeds usize"))?;
        let (kv_latent, kv_a_width, key_mla) = (
            nz("raon1.attention.kv_lora_rank")?,
            nz("raon1.attention.key_length")?,
            nz("raon1.attention.key_length_mla")?,
        );
        let mut spec = Self {
            layers,
            leading_dense,
            hidden: nz("raon1.embedding_length")?,
            vocab: nz("raon1.vocab_size")?,
            heads: nz("raon1.attention.head_count")?,
            head_dim: nz("raon1.kda.head_dim")?,
            q_lora: nz("raon1.attention.q_lora_rank")?,
            key_mla,
            kv_latent,
            kv_a_width,
            k_head: key_mla.saturating_sub(kv_a_width.saturating_sub(kv_latent)),
            v_head: nz("raon1.attention.value_length_mla")?,
            time_step_rank: nz("raon1.ssm.time_step_rank")?,
            conv_kernel: nz("raon1.ssm.conv_kernel")?,
            experts: nz("raon1.expert_count")?,
            experts_used: nz("raon1.expert_used_count")?,
            moe_inter: nz("raon1.expert_feed_forward_length")?,
            dense_inter: nz("raon1.feed_forward_length")?,
            streams: nz("raon1.hyper_connection.count")?,
            mla_layers: Vec::new(),
        };
        check_geom_invariants(
            &spec,
            nz("raon1.attention.value_length")?,
            read_u64_key(header, "raon1.expert_shared_count")?,
            header.tensors().len(),
        )?;
        spec.mla_layers = scan_mla_layers(header, layers)?;
        Ok(spec)
    }

    fn kind(&self, layer: usize) -> RaonKind {
        if self.mla_layers.contains(&layer) {
            RaonKind::Mla
        } else {
            RaonKind::Rda
        }
    }

    fn moe(&self, layer: usize) -> bool {
        layer >= self.leading_dense
    }

    /// The shared RDA/MLA projection width: `heads * head_dim` (5,120 on Raon-1-mini).
    fn proj_width(&self) -> u64 {
        self.heads * self.head_dim
    }

    /// The mHC mix matrix row count: `streams * streams + 1` (17 on Raon-1-mini).
    fn mix_count(&self) -> u64 {
        self.streams * self.streams + 1
    }

    /// The expected tensors of one checkpoint, in layer order.
    pub fn inventory(&self) -> Vec<Expected> {
        self.inventory_with_effort(&[])
    }

    /// Expected tensors including `ffn_effort_steer.weight` for each declared `effort_layers` entry.
    pub fn inventory_with_effort(&self, effort_layers: &[usize]) -> Vec<Expected> {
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
    fn layer_suffixes(&self, layer: usize) -> Vec<Suffix> {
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

    fn layer_tensor(&self, layer: usize, suffix: &Suffix) -> Expected {
        let name = format!("blk.{layer}.{}", suffix.name());
        let (ty, dims) = self.shape(*suffix);
        Expected {
            name,
            ty,
            dims: dims.to_vec(),
        }
    }

    fn expected(&self, name: &str, ty: GgufType, dims: &[u64]) -> Expected {
        Expected {
            name: name.to_owned(),
            ty,
            dims: dims.to_vec(),
        }
    }

    /// Type and dims of one suffix. Quantized 2D and MoE roles accept any tiled block quant.
    ///
    /// The two helpers partition all `Suffix` variants. The golden role-table test
    /// checks every emitted variant and its shape.
    fn shape(&self, suffix: Suffix) -> (GgufType, Vec<u64>) {
        self.shape_core_and_ssm(suffix)
            .or_else(|| self.shape_mla_and_ffn(suffix))
            .unwrap_or_else(|| unreachable!("unhandled suffix {suffix:?}"))
    }

    /// Type and dims for norm, mHC, RDA, shared attention, and SSM tensors.
    fn shape_core_and_ssm(&self, suffix: Suffix) -> Option<(GgufType, Vec<u64>)> {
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
    fn shape_mla_and_ffn(&self, suffix: Suffix) -> Option<(GgufType, Vec<u64>)> {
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
            Suffix::FfnDownExps => (Q80, vec![self.moe_inter, h, self.experts]),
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
    pub fn spec(&self) -> &Raon1Spec {
        &self.spec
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

/// Opens a Raon-1 GGUF file strictly, deriving geometry and MLA layer layout from its header.
pub fn open_raon1(path: &Path, header_sha256: Option<&str>) -> Result<Raon1Model, EngError> {
    let weights = GgufWeights::open_any_type(path, LIMITS, header_sha256)?;
    weights.require_single_file("the Raon engine")?;
    let spec = Raon1Spec::from_header(weights.header())?;
    finish_open(weights, spec, path)
}

/// Thin compatibility wrapper calling [`open_raon1`].
pub fn open_raon_1_mini_preview(
    path: &Path,
    header_sha256: Option<&str>,
) -> Result<Raon1Model, EngError> {
    open_raon1(path, header_sha256)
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

fn finish_open(
    #[cfg_attr(not(feature = "native-cuda"), allow(unused_mut))] mut weights: GgufWeights,
    spec: Raon1Spec,
    path: &Path,
) -> Result<Raon1Model, EngError> {
    let effort = parse_effort_steering(&weights, &spec)?;
    let effort_layers = effort.as_ref().map_or(&[][..], |e| e.layers.as_slice());
    check_tensors(weights.header(), &spec, effort_layers)?;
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
    spec: &Raon1Spec,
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

pub(crate) fn validate_loop_core(spec: &Raon1Spec, passes: usize) -> Result<(), EngError> {
    if passes > 1 && LOOP_CORE.1 >= spec.layers {
        return Err(reject(format!(
            "FIFI_RAON_LOOP_PASSES={passes} requires layers > {} for loop core {}..={}",
            LOOP_CORE.1, LOOP_CORE.0, LOOP_CORE.1
        )));
    }
    Ok(())
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn forward_steer_for_passes(
    effort: Option<&EffortSteering>,
    spec: &Raon1Spec,
    passes: usize,
) -> Result<Option<crate::family::step::recipe::ForwardSteerConfig>, EngError> {
    let Some(effort) = effort else {
        return Ok(None);
    };
    validate_loop_core(spec, passes)?;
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

fn check_tensors(
    header: &GgufHeader,
    spec: &Raon1Spec,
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

/// Whether the fixed demand of a Raon-1 card load carries the bytes of the device embedding table.
#[cfg(any(test, feature = "native-cuda"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableDemand {
    /// The demand holds the table's bytes, so the context ceiling keeps room for the table.
    Carry,
    /// The demand leaves the table's bytes out, as before the table entered the step floor.
    /// `CardDevice::new_for_shape` then uploads the table only where it fits beside the reserve.
    Omit,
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
