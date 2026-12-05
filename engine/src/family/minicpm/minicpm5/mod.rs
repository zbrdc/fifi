//! GGUF model opener for MiniCPM5-15B-A2.5B (`general.architecture` = `minicpm5_moe`).
//!
//! The open is strict, like the Raon-1 one: a tensor of any type the role does not
//! allow, an extra or missing tensor, or a wrong shape fails and names the tensor or
//! key. There is no skip mode. This is the CPU host path: it builds the full
//! 418-tensor inventory of the published Q4_K_M file and reads tensors back as host
//! F32. On a native CUDA build the loader also opens the file's step in the shared
//! stepper ([`MiniCPM5Model::device_step`]); no serving path is written yet.
//!
//! The stack: 28 pre-norm layers with gated grouped-query attention (a fused
//! `q_gate_proj` that the converter splits into `attn_q` and `attn_gate`; the
//! attention output takes `sigmoid(gate)` before `attn_output`), rotate-half RoPE over
//! the whole 128-wide head at theta 5e6, a dense feed-forward at layer 0, then 27
//! routed blocks of 160 experts with top-16 choice, one shared expert and a router
//! that scores by sigmoid plus the `exp_probs_b.bias` correction, normalizes the kept
//! weights and scales them by `routed_scaling_factor` (3.66). The embeddings are
//! untied. These are facts of the published file, checked by the tests against the
//! real header; the opener itself reads only what the header pins.

use std::path::{Path, PathBuf};

use crate::{
    EngError,
    weights::{GgufHeader, GgufLimits, GgufType, GgufWeights, MetaValue, dequantize},
};
#[cfg(feature = "native-cuda")]
use crate::{
    family::step::device_step::{FileEmbedding, RowsDeviceStep},
    family::step::stepper::DeviceStepper,
    kernels::cuda::CudaContext,
};

/// The `general.architecture` of the GGUF file and the `model_type` of the checkpoint.
pub const ARCHITECTURE: &str = "minicpm5_moe";

/// The Q4_K_M conversion's largest tensor is the untied head: Q6_K, 2048 by 130,560,
/// 219,750,400 bytes of source data. One gibibyte bounds each raw tensor read; the
/// dequantized f32 output of the head is larger (about 1.07 GB).
const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 100_000_000,
    max_tensor_bytes: 1 << 30,
};

/// Geometry of one minicpm5 checkpoint. All dims in GGUF order: `dims[0]` is the row
/// length. [`MINICPM5_15B_A2B5`] holds the published model; tests build tiny members.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MiniCPM5Spec {
    pub layers: usize,
    /// Dense feed-forward layers at the start of the stack (`leading_dense_block_count`).
    pub leading_dense: usize,
    pub hidden: u64,
    pub vocab: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub context: u64,
    pub experts: u64,
    /// Routed experts used per token (`expert_used_count`).
    pub experts_used: u64,
    pub moe_inter: u64,
    pub dense_inter: u64,
    /// Always-active shared experts; the shared MLP is `moe_inter` times this wide.
    pub shared_experts: u64,
    /// The scale applied to the normalized kept weights (`expert_weights_scale`).
    pub routed_scale: f32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// The MoE layers whose `attn_v` is Q6_K in the published Q4_K_M file; every
    /// other layer's `attn_v` is Q4_K.
    pub v_q6k_layers: &'static [usize],
    /// The MoE layers whose down experts and shared down are Q6_K in the published
    /// Q4_K_M file; every other MoE layer's are Q4_K.
    pub down_q6k_layers: &'static [usize],
}

/// `openbmb/MiniCPM5-15B-A2.5B`, as the published Q4_K_M GGUF lays it out.
pub const MINICPM5_15B_A2B5: MiniCPM5Spec = MiniCPM5Spec {
    layers: 28,
    leading_dense: 1,
    hidden: 2048,
    vocab: 130_560,
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    context: 524_288,
    experts: 160,
    experts_used: 16,
    moe_inter: 512,
    dense_inter: 8192,
    shared_experts: 1,
    routed_scale: 3.66,
    rope_theta: 5_000_000.0,
    rms_eps: 1e-6,
    v_q6k_layers: &[0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27],
    down_q6k_layers: &[1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27],
};

/// The floor under the sum of the kept router scores. The reference adds it to the sum; the
/// shared step divides by the greater of the sum and it
/// (`kernels/cuda/native/resident/router.cu`). The two forms agree for every kept sum above
/// 6.7e-13 (`wa`: 1e-20 * 2^26). The reference reads it in every test build; the recipe reads
/// it where the shared step is compiled.
#[cfg(any(
    test,
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
const ROUTED_SUM_FLOOR: f32 = 1e-20;

impl MiniCPM5Spec {
    /// The query, gate and output width of the attention: `heads * head_dim` (4,096).
    pub fn q_width(self) -> u64 {
        self.heads * self.head_dim
    }

    /// The key and value width: `kv_heads * head_dim` (256).
    pub fn kv_width(self) -> u64 {
        self.kv_heads * self.head_dim
    }

    /// The shared expert's intermediate width: `moe_inter * shared_experts`.
    pub fn shared_inter(self) -> u64 {
        self.moe_inter * self.shared_experts
    }

    pub fn moe(self, layer: usize) -> bool {
        layer >= self.leading_dense
    }

    /// The published Q4_K_M type of `attn_v` at `layer`.
    pub fn v_type(self, layer: usize) -> GgufType {
        if self.v_q6k_layers.contains(&layer) {
            GgufType::Q6K
        } else {
            GgufType::Q4K
        }
    }

    /// The published Q4_K_M type of the down experts and the shared down at `layer`.
    pub fn down_type(self, layer: usize) -> GgufType {
        if self.down_q6k_layers.contains(&layer) {
            GgufType::Q6K
        } else {
            GgufType::Q4K
        }
    }

    /// The expected tensors of one checkpoint: the embedding, every layer, the final
    /// norm and the untied head. 418 entries for [`MINICPM5_15B_A2B5`].
    pub fn inventory(self) -> Vec<Expected> {
        let h = self.hidden;
        let w = self.q_width();
        let kv = self.kv_width();
        let mut out = vec![self.expected("token_embd.weight", GgufType::Q4K, &[h, self.vocab])];
        for layer in 0..self.layers {
            let blk = |name: &str| format!("blk.{layer}.{name}");
            out.extend([
                self.expected(&blk("attn_norm.weight"), GgufType::F32, &[h]),
                self.expected(&blk("attn_q.weight"), GgufType::Q4K, &[h, w]),
                self.expected(&blk("attn_k.weight"), GgufType::Q4K, &[h, kv]),
                self.expected(&blk("attn_v.weight"), self.v_type(layer), &[h, kv]),
                self.expected(&blk("attn_gate.weight"), GgufType::Q4K, &[h, w]),
                self.expected(&blk("attn_output.weight"), GgufType::Q4K, &[w, h]),
                self.expected(&blk("ffn_norm.weight"), GgufType::F32, &[h]),
            ]);
            if self.moe(layer) {
                let (e, m) = (self.experts, self.moe_inter);
                let shared = self.shared_inter();
                let down = self.down_type(layer);
                out.extend([
                    self.expected(&blk("ffn_gate_inp.weight"), GgufType::F32, &[h, e]),
                    self.expected(&blk("exp_probs_b.bias"), GgufType::F32, &[e]),
                    self.expected(&blk("ffn_gate_exps.weight"), GgufType::Q4K, &[h, m, e]),
                    self.expected(&blk("ffn_up_exps.weight"), GgufType::Q4K, &[h, m, e]),
                    self.expected(&blk("ffn_down_exps.weight"), down, &[m, h, e]),
                    self.expected(&blk("ffn_gate_shexp.weight"), GgufType::Q4K, &[h, shared]),
                    self.expected(&blk("ffn_up_shexp.weight"), GgufType::Q4K, &[h, shared]),
                    self.expected(&blk("ffn_down_shexp.weight"), down, &[shared, h]),
                ]);
            } else {
                let d = self.dense_inter;
                out.extend([
                    self.expected(&blk("ffn_gate.weight"), GgufType::Q4K, &[h, d]),
                    self.expected(&blk("ffn_up.weight"), GgufType::Q4K, &[h, d]),
                    self.expected(&blk("ffn_down.weight"), GgufType::Q6K, &[d, h]),
                ]);
            }
        }
        out.push(self.expected("output_norm.weight", GgufType::F32, &[h]));
        out.push(self.expected("output.weight", GgufType::Q6K, &[h, self.vocab]));
        out
    }

    fn expected(&self, name: &str, ty: GgufType, dims: &[u64]) -> Expected {
        Expected {
            name: name.to_owned(),
            ty,
            dims: dims.to_vec(),
        }
    }
}

/// One expected tensor: the name, the exact GGUF type, and the exact dims.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub ty: GgufType,
    pub dims: Vec<u64>,
}

/// An opened MiniCPM5 GGUF file.
#[derive(Debug)]
pub struct MiniCPM5Model {
    weights: GgufWeights,
    spec: MiniCPM5Spec,
    path: PathBuf,
}

impl MiniCPM5Model {
    pub fn spec(&self) -> MiniCPM5Spec {
        self.spec
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &GgufHeader {
        self.weights.header()
    }

    /// One tensor dequantized to host F32, read by name. The open already pinned
    /// every tensor's type and dims, and `read_tensor` fails on an unknown name, so
    /// nothing is re-checked here.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, EngError> {
        let (ty, bytes) = self.read_raw(name)?;
        dequantize(ty, &bytes)
    }

    /// One tensor's GGUF type and bytes, for the host reference that dequantizes
    /// expert planes one at a time.
    pub(crate) fn read_raw(&self, name: &str) -> Result<(GgufType, Vec<u8>), EngError> {
        self.weights.read_tensor(name)
    }

    /// The CUDA step of this file over `cells` positions, in the shared stepper: the walk cuts
    /// the chunks and reads every chunk's status word, the stepper keeps the prefix state, and
    /// the embedding rows come from `token_embd.weight` as read.
    #[cfg(feature = "native-cuda")]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the serving starter that calls it is the next slice"
        )
    )]
    pub(crate) fn device_step(
        &self,
        ctx: std::rc::Rc<CudaContext>,
        cells: usize,
    ) -> Result<DeviceStepper<RowsDeviceStep<step::MiniCPM5Step, FileEmbedding>>, EngError> {
        let weights = step::load(&ctx, &self.weights, self.spec)?;
        let step = step::MiniCPM5Step::new(std::rc::Rc::clone(&ctx), weights, self.spec, cells)?;
        let embedding = FileEmbedding::load(
            &self.weights,
            "token_embd.weight",
            self.spec.vocab as usize,
            self.spec.hidden as usize,
        )?;
        Ok(DeviceStepper::over(RowsDeviceStep::new(step, embedding)?))
    }
}

/// Opens the published MiniCPM5-15B-A2.5B Q4_K_M GGUF strictly: architecture, pinned
/// geometry and router keys, then the full tensor set, types and dims.
pub fn open_minicpm5_15b_a2b5(
    path: &Path,
    header_sha256: Option<&str>,
) -> Result<MiniCPM5Model, EngError> {
    open_with_spec(path, header_sha256, MINICPM5_15B_A2B5)
}

fn open_with_spec(
    path: &Path,
    header_sha256: Option<&str>,
    spec: MiniCPM5Spec,
) -> Result<MiniCPM5Model, EngError> {
    let weights = GgufWeights::open(path, LIMITS, header_sha256)?;
    weights.require_single_file("the MiniCPM5 engine")?;
    check_metadata(weights.header(), spec)?;
    check_tensors(weights.header(), spec)?;
    Ok(MiniCPM5Model {
        weights,
        spec,
        path: path.to_path_buf(),
    })
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("minicpm5 model: {}", message.into()))
}

/// The geometry and router keys the inventory is generated from. The router's two
/// switches are pinned because they change the math, not the layout: a softmax or an
/// unnormalized weighting would need a different block. The published header states no
/// vocabulary size; the tensor dims pin it.
fn check_metadata(header: &GgufHeader, spec: MiniCPM5Spec) -> Result<(), EngError> {
    match header.meta("general.architecture") {
        Some(MetaValue::String(found)) if found == ARCHITECTURE => {}
        Some(MetaValue::String(found)) => {
            return Err(reject(format!(
                "metadata key general.architecture is {found}, expected {ARCHITECTURE}"
            )));
        }
        _ => {
            return Err(reject(
                "metadata key general.architecture is missing or not a string",
            ));
        }
    }
    let pinned: [(&str, u64); 15] = [
        ("minicpm5_moe.block_count", spec.layers as u64),
        ("minicpm5_moe.context_length", spec.context),
        ("minicpm5_moe.embedding_length", spec.hidden),
        ("minicpm5_moe.attention.head_count", spec.heads),
        ("minicpm5_moe.attention.head_count_kv", spec.kv_heads),
        ("minicpm5_moe.attention.key_length", spec.head_dim),
        ("minicpm5_moe.attention.value_length", spec.head_dim),
        ("minicpm5_moe.rope.dimension_count", spec.head_dim),
        ("minicpm5_moe.feed_forward_length", spec.dense_inter),
        (
            "minicpm5_moe.leading_dense_block_count",
            spec.leading_dense as u64,
        ),
        ("minicpm5_moe.expert_count", spec.experts),
        ("minicpm5_moe.expert_used_count", spec.experts_used),
        ("minicpm5_moe.expert_shared_count", spec.shared_experts),
        ("minicpm5_moe.expert_feed_forward_length", spec.moe_inter),
        // The converter writes SIGMOID as 2; the model has no other gating function.
        ("minicpm5_moe.expert_gating_func", 2),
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
    for (key, want) in [
        ("minicpm5_moe.expert_weights_scale", spec.routed_scale),
        ("minicpm5_moe.rope.freq_base", spec.rope_theta),
        (
            "minicpm5_moe.attention.layer_norm_rms_epsilon",
            spec.rms_eps,
        ),
    ] {
        match header.meta(key) {
            Some(MetaValue::F32(found)) if *found == want => {}
            Some(MetaValue::F32(found)) => {
                return Err(reject(format!(
                    "metadata key {key} is {found}, expected {want}"
                )));
            }
            Some(_) => {
                return Err(reject(format!("metadata key {key} is not a float32")));
            }
            None => return Err(reject(format!("metadata key {key} is missing"))),
        }
    }
    match header.meta("minicpm5_moe.expert_weights_norm") {
        Some(MetaValue::Bool(true)) => {}
        Some(MetaValue::Bool(found)) => {
            return Err(reject(format!(
                "metadata key minicpm5_moe.expert_weights_norm is {found}, expected true"
            )));
        }
        Some(_) => {
            return Err(reject(
                "metadata key minicpm5_moe.expert_weights_norm is not a boolean",
            ));
        }
        None => {
            return Err(reject(
                "metadata key minicpm5_moe.expert_weights_norm is missing",
            ));
        }
    }
    Ok(())
}

/// A quantized role takes any type a kernel reads, so other quantizations and
/// fine-tunes open; a float role takes only its own type.
fn type_accepted(published: GgufType, found: GgufType) -> bool {
    if published.is_tiled_block_quant() {
        found.is_tiled_block_quant()
    } else {
        found == published
    }
}

fn check_tensors(header: &GgufHeader, spec: MiniCPM5Spec) -> Result<(), EngError> {
    let inventory = spec.inventory();
    for tensor in header.tensors() {
        if !inventory
            .iter()
            .any(|expected| expected.name == tensor.name())
        {
            return Err(reject(format!(
                "tensor {} is not in the minicpm5 inventory",
                tensor.name()
            )));
        }
    }
    for expected in &inventory {
        let tensor = header
            .tensor(&expected.name)
            .ok_or_else(|| reject(format!("tensor {} is missing", expected.name)))?;
        let ty = tensor.ggml_type();
        if !type_accepted(expected.ty, ty) {
            return Err(reject(format!(
                "tensor {} has type {}, which no kernel route takes for this role (the published \
                 file has {}; a quantized role takes Q4_K, Q5_0, Q6_K or Q8_0)",
                expected.name,
                ty.name(),
                expected.ty.name()
            )));
        }
        if tensor.dims() != expected.dims.as_slice() {
            return Err(reject(format!(
                "tensor {} has dims {:?}, expected {:?}",
                expected.name,
                tensor.dims(),
                expected.dims
            )));
        }
    }
    Ok(())
}

/// The shared step is compiled for the CUDA and Metal backends only.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[allow(
    dead_code,
    reason = "on builds without the native CUDA step only the tests read this list"
)]
mod recipe;
#[cfg(test)]
pub mod reference;
#[cfg(feature = "native-cuda")]
mod step;
#[cfg(test)]
mod tests;
