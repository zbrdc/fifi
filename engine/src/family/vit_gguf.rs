//! Pure-Rust GGUF `mmproj` Vision Transformer (ViT) weight loader with `ResourceLedger` admission.
//!
//! Validates `clip` vision metadata and tensor shapes before reserving host `f32` bytes.
//! Decodes tensors through shared [`GgufWeights`] and [`dequantize`] with [`ResourceLedger`] admission.
//! Supports fused `attn_qkv` and split `attn_q`/`attn_k`/`attn_v` attention layouts.
//! Supports `GELU` and `SwiGLU` feed-forward blocks.

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::EngError;
use crate::family::media_input::{
    CLIP_MEAN, CLIP_STD, FrameSource, ImageContainer, ImageFrameSequence, MediaLimits, MediaMime,
    PatchTensor, PreprocessConfig, RgbImage, SIGLIP_MEAN, SIGLIP_STD, decode_image_bytes,
    preprocess_image, preprocess_video, sniff_container,
};
use crate::family::mem::resource_ledger::{
    CommittedAllocation, PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerId,
};
use crate::family::mmproj::{
    EncodedMedia, MediaModality, MmprojEncoder, MmprojProjector, MmprojSpec,
};
use crate::family::vit_ref::{
    AttentionSpan, LinearRef, MergeProjectorWeights, MlpWeights, NormKind, NormWeights,
    VitAttentionWeights, VitBlockWeights, VitEncoderWeights, build_rotary_2d_merge_order,
    vit_encode_patches,
};
use crate::weights::{
    GgufHeader, GgufLimits, GgufTensor, GgufWeights, MetaValue, check_dequantizable, dequantize,
};

const LOADER_LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 64 << 20,
    max_tensor_bytes: 1 << 30,
};

/// Validated metadata extracted from a GGUF `clip` vision projector header.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VitGgufMeta {
    pub(crate) spec: MmprojSpec,
    pub(crate) rope_theta: Option<f64>,
    pub(crate) use_rms_norm: Option<bool>,
    pub(crate) image_mean: Option<[f32; 3]>,
    pub(crate) image_std: Option<[f32; 3]>,
}

impl VitGgufMeta {
    pub(crate) fn projector_type(&self) -> &str {
        self.spec.projector.label()
    }

    pub(crate) fn image_size(&self) -> usize {
        self.spec.geometry.image_size
    }

    pub(crate) fn patch_size(&self) -> usize {
        self.spec.geometry.patch_size
    }

    pub(crate) fn vision_hidden(&self) -> usize {
        self.spec.geometry.embedding_length
    }

    pub(crate) fn ffn_dim(&self) -> usize {
        self.spec.geometry.feed_forward_length
    }

    pub(crate) fn block_count(&self) -> usize {
        self.spec.geometry.block_count
    }

    pub(crate) fn head_count(&self) -> usize {
        self.spec.geometry.head_count
    }

    pub(crate) fn text_hidden(&self) -> usize {
        self.spec.geometry.projection_dim
    }

    pub(crate) fn layer_norm_epsilon(&self) -> f64 {
        f64::from(self.spec.geometry.layer_norm_epsilon)
    }

    pub(crate) fn spatial_merge_size(&self) -> usize {
        self.spec.geometry.spatial_merge_size.unwrap_or(1)
    }

    pub(crate) fn temporal_patch_size(&self) -> usize {
        self.spec.geometry.temporal_patch_size.unwrap_or(1)
    }

    /// Returns the flattened input width `3 * temporal_patch_size * patch_size^2`.
    pub(crate) fn patch_dim(&self) -> Result<usize, EngError> {
        let p2 = checked_mul(self.patch_size(), self.patch_size(), "patch area")?;
        let tp2 = checked_mul(self.temporal_patch_size(), p2, "temporal patch area")?;
        checked_mul(3, tp2, "patch_dim")
    }

    /// Returns the merged input width `spatial_merge_size^2 * vision_hidden`.
    pub(crate) fn merged_dim(&self) -> Result<usize, EngError> {
        let merge = self.spatial_merge_size();
        let area = checked_mul(merge, merge, "spatial merge area")?;
        checked_mul(area, self.vision_hidden(), "merged_dim")
    }

    /// Parses and validates `clip` vision encoder metadata via [`MmprojSpec::from_header`].
    ///
    /// Reads optional `clip.vision.image_mean` and `clip.vision.image_std` arrays from `weights`.
    pub(crate) fn from_weights(weights: &GgufWeights) -> Result<Self, EngError> {
        let header = weights.header();
        let spec = MmprojSpec::from_header(header)?;
        let rope_theta = read_opt_positive_f32(header, "clip.vision.attention.rope_theta")?;
        let use_rms_norm = read_opt_bool(header, "clip.vision.use_rms_norm")?;
        let image_mean = read_opt_f32_triple(weights, "clip.vision.image_mean", false)?;
        let image_std = read_opt_f32_triple(weights, "clip.vision.image_std", true)?;
        if image_mean.is_some() != image_std.is_some() {
            return Err(EngError::Checkpoint(
                "vit gguf: clip.vision.image_mean and clip.vision.image_std must both be present or both omitted".to_owned(),
            ));
        }
        let meta = Self {
            spec,
            rope_theta,
            use_rms_norm,
            image_mean,
            image_std,
        };
        let _ = meta.patch_dim()?;
        let _ = meta.merged_dim()?;
        Ok(meta)
    }

    /// Derives default preprocessing settings bounded by `limits` and encoder metadata.
    ///
    /// Unknown projector variants require explicit `image_mean` and `image_std` metadata.
    pub(crate) fn default_preprocess_config(
        &self,
        limits: &MediaLimits,
    ) -> Result<PreprocessConfig, EngError> {
        limits.validate()?;
        let patch_size = u32::try_from(self.patch_size()).map_err(|_| {
            EngError::BadRequest("mmproj: patch_size does not fit in u32".to_owned())
        })?;
        let spatial_merge_size = u32::try_from(self.spatial_merge_size()).map_err(|_| {
            EngError::BadRequest("mmproj: spatial_merge_size does not fit in u32".to_owned())
        })?;
        let factor = patch_size.checked_mul(spatial_merge_size).ok_or_else(|| {
            EngError::BadRequest("mmproj: preprocess factor overflows u32".to_owned())
        })?;
        let min_pixels = u64::from(factor) * u64::from(factor);
        let side = u64::try_from(self.image_size()).unwrap_or(u64::MAX);
        let image_pixels = side.saturating_mul(side);
        let max_pixels = limits.max_pixels.min(image_pixels);
        let (mean, std) = match (self.image_mean, self.image_std) {
            (Some(mean), Some(std)) => (mean, std),
            _ => match self.spec.projector {
                MmprojProjector::Clip => (CLIP_MEAN, CLIP_STD),
                MmprojProjector::Siglip
                | MmprojProjector::Qwen2Vl
                | MmprojProjector::Qwen25Vl
                | MmprojProjector::Pixtral
                | MmprojProjector::Gemma3
                | MmprojProjector::MuseGlimmer
                | MmprojProjector::MuseGlimmer15 => (SIGLIP_MEAN, SIGLIP_STD),
                MmprojProjector::Unknown(ref name) => {
                    return Err(EngError::Checkpoint(format!(
                        "mmproj: unknown projector '{name}' requires explicit clip.vision.image_mean and clip.vision.image_std"
                    )));
                }
            },
        };
        let cfg = PreprocessConfig {
            patch_size,
            spatial_merge_size,
            min_pixels,
            max_pixels,
            mean,
            std,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Resource accounting context passed to [`load_vit_gguf`].
pub(crate) struct VitLedgerBudget<'a> {
    pub(crate) ledger: &'a Arc<ResourceLedger>,
    pub(crate) owner: ResourceOwnerId,
    pub(crate) domain: PhysicalMemoryDomain,
}

/// Owned row-major dense linear layer `[out_dim, in_dim]` with optional bias.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedLinear {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
}

/// Normalization variant inferred from loaded norm tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnedNormKind {
    Layer,
    Rms,
}

/// Owned parameters for one normalization layer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedNorm {
    pub(crate) kind: OwnedNormKind,
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
    pub(crate) eps: f64,
}

/// Owned self-attention projections for one ViT block.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedAttention {
    pub(crate) q: OwnedLinear,
    pub(crate) k: OwnedLinear,
    pub(crate) v: OwnedLinear,
    pub(crate) out: OwnedLinear,
}

/// Owned feed-forward MLP variant for one ViT block.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OwnedMlp {
    Gelu {
        fc1: OwnedLinear,
        fc2: OwnedLinear,
    },
    SwiGlu {
        gate: OwnedLinear,
        up: OwnedLinear,
        down: OwnedLinear,
    },
}

/// Owned parameters for one ViT transformer block.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedVitBlock {
    pub(crate) norm1: OwnedNorm,
    pub(crate) attn: OwnedAttention,
    pub(crate) norm2: OwnedNorm,
    pub(crate) mlp: OwnedMlp,
}

/// Owned spatial-merge projector layers mapping vision hidden rows to text hidden rows.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OwnedMergerProjector {
    pub(crate) spatial_merge_size: usize,
    pub(crate) pre_norm: Option<OwnedNorm>,
    pub(crate) fc1: OwnedLinear,
    pub(crate) fc2: OwnedLinear,
}

/// Decoded ViT encoder weights held in host `f32` memory with optional ledger ownership.
pub(crate) struct LoadedVitWeights {
    pub(crate) meta: VitGgufMeta,
    pub(crate) header_sha256: [u8; 32],
    pub(crate) patch_embed: OwnedLinear,
    pub(crate) pos_embed: Option<Vec<f32>>,
    pub(crate) pos_embed_rows: Option<usize>,
    pub(crate) pre_norm: Option<OwnedNorm>,
    pub(crate) blocks: Vec<OwnedVitBlock>,
    pub(crate) merger: OwnedMergerProjector,
    pub(crate) host_f32_bytes: u64,
    _allocation: Option<CommittedAllocation>,
}

impl fmt::Debug for LoadedVitWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedVitWeights")
            .field("meta", &self.meta)
            .field("pos_embed_rows", &self.pos_embed_rows)
            .field("has_pre_norm", &self.pre_norm.is_some())
            .field("blocks", &self.blocks.len())
            .field("host_f32_bytes", &self.host_f32_bytes)
            .field("has_allocation", &self._allocation.is_some())
            .finish()
    }
}

fn load_vit_gguf_from_weights(
    weights: &GgufWeights,
    meta: VitGgufMeta,
    budget: Option<VitLedgerBudget<'_>>,
) -> Result<LoadedVitWeights, EngError> {
    let plan = build_load_plan(weights.header(), &meta)?;
    let host_f32_bytes = plan
        .total_elems
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| EngError::Checkpoint("vit gguf: host f32 byte count overflows".into()))?;
    let reservation = reserve_budget(budget, host_f32_bytes)?;
    let loaded = decode_planned_weights(weights, meta, plan, host_f32_bytes)?;
    let allocation = reservation.map(|res| res.commit());
    Ok(LoadedVitWeights {
        _allocation: allocation,
        ..loaded
    })
}

/// Opens a single-file GGUF `mmproj` checkpoint and validates all tensors.
/// Reserves optional `f32` budget bytes in `budget`, then decodes finite weights.
///
/// `host_f32_bytes` equals the exact resident decoded `f32` payload size.
/// Splitting fused `attn_qkv` consumes the source tensor into disjoint `q`, `k`, and `v` vectors.
pub(crate) fn load_vit_gguf(
    path: &Path,
    header_sha256: Option<&str>,
    budget: Option<VitLedgerBudget<'_>>,
) -> Result<LoadedVitWeights, EngError> {
    let weights = GgufWeights::open_any_type(path, LOADER_LIMITS, header_sha256)?;
    weights.require_single_file("the GGUF vision projector loader")?;
    let meta = VitGgufMeta::from_weights(&weights)?;
    load_vit_gguf_from_weights(&weights, meta, budget)
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::Checkpoint(format!("vit gguf: {label} overflows usize")))
}

fn read_opt_positive_f32(header: &GgufHeader, key: &str) -> Result<Option<f64>, EngError> {
    match header.meta(key) {
        None => Ok(None),
        Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => Ok(Some(f64::from(*v))),
        Some(_) => Err(EngError::Checkpoint(format!(
            "vit gguf: {key} is not a positive finite f32"
        ))),
    }
}

fn read_opt_f32_triple(
    weights: &GgufWeights,
    key: &str,
    require_positive: bool,
) -> Result<Option<[f32; 3]>, EngError> {
    let Some(val) = weights.header().meta(key) else {
        return Ok(None);
    };
    let MetaValue::Array(arr) = val else {
        return Err(EngError::Checkpoint(format!(
            "vit gguf: {key} must be an f32[3] array"
        )));
    };
    // GGUF element type 6 is IEEE-754 little-endian f32.
    if arr.elem_type != 6 || arr.len != 3 {
        return Err(EngError::Checkpoint(format!(
            "vit gguf: {key} must be an f32[3] array (got elem_type={}, len={})",
            arr.elem_type, arr.len
        )));
    }
    let byte_len = arr.byte_range.end.checked_sub(arr.byte_range.start);
    if byte_len != Some(12) {
        return Err(EngError::Checkpoint(format!(
            "vit gguf: {key} byte range length must be 12"
        )));
    }
    let mut raw = [0u8; 12];
    weights.read_header_range(arr.byte_range.start, &mut raw)?;
    let mut out = [0.0f32; 3];
    for (idx, dst) in out.iter_mut().enumerate() {
        let start = idx * 4;
        let v = f32::from_le_bytes([raw[start], raw[start + 1], raw[start + 2], raw[start + 3]]);
        if !v.is_finite() || (require_positive && v <= 0.0) {
            let rule = if require_positive {
                "positive finite"
            } else {
                "finite"
            };
            return Err(EngError::Checkpoint(format!(
                "vit gguf: {key}[{idx}] must be {rule} f32"
            )));
        }
        *dst = v;
    }
    Ok(Some(out))
}

fn read_opt_bool(header: &GgufHeader, key: &str) -> Result<Option<bool>, EngError> {
    match header.meta(key) {
        None => Ok(None),
        Some(MetaValue::Bool(v)) => Ok(Some(*v)),
        Some(_) => Err(EngError::Checkpoint(format!(
            "vit gguf: {key} is not a boolean"
        ))),
    }
}

fn reserve_budget(
    budget: Option<VitLedgerBudget<'_>>,
    host_f32_bytes: u64,
) -> Result<Option<crate::family::mem::resource_ledger::LedgerReservation>, EngError> {
    let Some(b) = budget else {
        return Ok(None);
    };
    let reservation = b
        .ledger
        .try_reserve(
            b.owner,
            b.domain,
            ResourceCategory::DenseWeights,
            host_f32_bytes,
        )
        .map_err(|err| {
            EngError::MemoryPlan(format!(
                "vit gguf: failed to reserve {host_f32_bytes} B for host weights: {}",
                err.reason
            ))
        })?;
    Ok(Some(reservation))
}

struct LinearPlan {
    weight_name: String,
    bias_name: Option<String>,
    in_dim: usize,
    out_dim: usize,
}

struct NormPlan {
    weight_name: String,
    bias_name: Option<String>,
    kind: OwnedNormKind,
}

enum QkvPlan {
    Fused {
        weight_name: String,
        bias_name: Option<String>,
    },
    Split {
        q: LinearPlan,
        k: LinearPlan,
        v: LinearPlan,
    },
}

enum MlpPlan {
    Gelu {
        fc1: LinearPlan,
        fc2: LinearPlan,
    },
    SwiGlu {
        gate: LinearPlan,
        up: LinearPlan,
        down: LinearPlan,
    },
}

struct BlockPlan {
    norm1: NormPlan,
    qkv: QkvPlan,
    attn_out: LinearPlan,
    norm2: NormPlan,
    mlp: MlpPlan,
}

struct MergerPlan {
    pre_norm: Option<NormPlan>,
    fc1: LinearPlan,
    fc2: LinearPlan,
}

struct VitLoadPlan {
    patch_embed: LinearPlan,
    pos_embed_rows: Option<usize>,
    pre_norm: Option<NormPlan>,
    blocks: Vec<BlockPlan>,
    merger: MergerPlan,
    total_elems: u64,
}

struct PlanBuilder<'a> {
    header: &'a GgufHeader,
    total_elems: u64,
}

impl<'a> PlanBuilder<'a> {
    fn new(header: &'a GgufHeader) -> Self {
        Self {
            header,
            total_elems: 0,
        }
    }

    fn require_tensor(&self, name: &str) -> Result<&'a GgufTensor, EngError> {
        self.header
            .tensor(name)
            .ok_or_else(|| EngError::Checkpoint(format!("vit gguf: missing tensor {name}")))
    }

    fn record_tensor(&mut self, tensor: &GgufTensor, expected_elems: u64) -> Result<(), EngError> {
        check_dequantizable(tensor.ggml_type())?;
        if tensor.element_count() != expected_elems {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor {} element count {} does not match expected {expected_elems}",
                tensor.name(),
                tensor.element_count()
            )));
        }
        self.total_elems = self
            .total_elems
            .checked_add(expected_elems)
            .ok_or_else(|| {
                EngError::Checkpoint("vit gguf: tensor element total overflows".into())
            })?;
        Ok(())
    }

    fn plan_1d(&mut self, name: &str, expected_len: usize) -> Result<(), EngError> {
        let tensor = self.require_tensor(name)?;
        if tensor.dims() != [expected_len as u64] {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor {name} dims {:?} do not match [{expected_len}]",
                tensor.dims()
            )));
        }
        self.record_tensor(tensor, expected_len as u64)
    }

    fn plan_opt_bias(&mut self, prefix: &str, out_dim: usize) -> Result<Option<String>, EngError> {
        let name = format!("{prefix}.bias");
        if self.header.tensor(&name).is_none() {
            return Ok(None);
        }
        self.plan_1d(&name, out_dim)?;
        Ok(Some(name))
    }

    fn plan_2d(&mut self, name: &str, in_dim: usize, out_dim: usize) -> Result<(), EngError> {
        let tensor = self.require_tensor(name)?;
        let expected = [in_dim as u64, out_dim as u64];
        if tensor.dims() != expected {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor {name} dims {:?} do not match {expected:?}",
                tensor.dims()
            )));
        }
        let elems = checked_mul(in_dim, out_dim, name)? as u64;
        self.record_tensor(tensor, elems)
    }

    fn plan_linear(
        &mut self,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<LinearPlan, EngError> {
        let weight_name = format!("{prefix}.weight");
        let bias_name = format!("{prefix}.bias");
        if self.header.tensor(&weight_name).is_none() {
            if self.header.tensor(&bias_name).is_some() {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: found {bias_name} without {weight_name}"
                )));
            }
            return Err(EngError::Checkpoint(format!(
                "vit gguf: missing tensor {weight_name}"
            )));
        }
        self.plan_2d(&weight_name, in_dim, out_dim)?;
        let bias_name = self.plan_opt_bias(prefix, out_dim)?;
        Ok(LinearPlan {
            weight_name,
            bias_name,
            in_dim,
            out_dim,
        })
    }

    fn plan_norm(
        &mut self,
        prefix: &str,
        dim: usize,
        use_rms_norm: Option<bool>,
    ) -> Result<NormPlan, EngError> {
        let weight_name = format!("{prefix}.weight");
        let bias_name = format!("{prefix}.bias");
        if self.header.tensor(&weight_name).is_none() {
            if self.header.tensor(&bias_name).is_some() {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: found {bias_name} without {weight_name}"
                )));
            }
            return Err(EngError::Checkpoint(format!(
                "vit gguf: missing tensor {weight_name}"
            )));
        }
        self.plan_1d(&weight_name, dim)?;
        let bias = self.plan_opt_bias(prefix, dim)?;
        let kind = match (use_rms_norm, bias.is_some()) {
            (Some(true), true) => {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: {prefix} has bias but clip.vision.use_rms_norm is true"
                )));
            }
            (Some(true), false) | (None, false) => OwnedNormKind::Rms,
            (Some(false), _) | (None, true) => OwnedNormKind::Layer,
        };
        Ok(NormPlan {
            weight_name,
            bias_name: bias,
            kind,
        })
    }

    fn plan_opt_norm(
        &mut self,
        prefix: &str,
        dim: usize,
        use_rms_norm: Option<bool>,
    ) -> Result<Option<NormPlan>, EngError> {
        let has_weight = self.header.tensor(&format!("{prefix}.weight")).is_some();
        let has_bias = self.header.tensor(&format!("{prefix}.bias")).is_some();
        if !has_weight && !has_bias {
            return Ok(None);
        }
        self.plan_norm(prefix, dim, use_rms_norm).map(Some)
    }

    fn plan_patch_embed(&mut self, meta: &VitGgufMeta) -> Result<LinearPlan, EngError> {
        for tensor in self.header.tensors() {
            let name = tensor.name();
            if name.starts_with("v.patch_embd.")
                && !matches!(name, "v.patch_embd.weight" | "v.patch_embd.bias")
            {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: unsupported patch embedding tensor {name}"
                )));
            }
        }
        let patch_dim = meta.patch_dim()?;
        let weight_name = "v.patch_embd.weight";
        let bias_name = "v.patch_embd.bias";
        let Some(tensor) = self.header.tensor(weight_name) else {
            if self.header.tensor(bias_name).is_some() {
                return Err(EngError::Checkpoint(
                    "vit gguf: found v.patch_embd.bias without v.patch_embd.weight".to_owned(),
                ));
            }
            return Err(EngError::Checkpoint(
                "vit gguf: missing tensor v.patch_embd.weight".to_owned(),
            ));
        };
        let p = meta.patch_size() as u64;
        let t = meta.temporal_patch_size() as u64;
        let h = meta.vision_hidden() as u64;
        let channels_t = checked_mul(3, meta.temporal_patch_size(), "temporal channels")? as u64;
        let shape_ok = match tensor.dims() {
            [d0, d1] => *d0 == patch_dim as u64 && *d1 == h,
            [d0, d1, d2, d3] => *d0 == p && *d1 == p && *d2 == channels_t && *d3 == h,
            _ => false,
        };
        if !shape_ok {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor {weight_name} dims {:?} do not match patch_dim={patch_dim}, patch={p}, temporal={t}, hidden={h}",
                tensor.dims()
            )));
        }
        let elems = checked_mul(patch_dim, meta.vision_hidden(), weight_name)? as u64;
        self.record_tensor(tensor, elems)?;
        let bias_name = self.plan_opt_bias("v.patch_embd", meta.vision_hidden())?;
        Ok(LinearPlan {
            weight_name: weight_name.to_owned(),
            bias_name,
            in_dim: patch_dim,
            out_dim: meta.vision_hidden(),
        })
    }

    fn plan_pos_embed(&mut self, vision_hidden: usize) -> Result<Option<usize>, EngError> {
        let Some(tensor) = self.header.tensor("v.position_embd.weight") else {
            return Ok(None);
        };
        let [d0, d1] = tensor.dims() else {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor v.position_embd.weight dims {:?} must be 2D",
                tensor.dims()
            )));
        };
        if *d0 != vision_hidden as u64 || *d1 == 0 {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor v.position_embd.weight dims {:?} do not match [{vision_hidden}, num_positions]",
                tensor.dims()
            )));
        }
        let rows = usize::try_from(*d1)
            .map_err(|_| EngError::Checkpoint("vit gguf: pos_embed rows overflow usize".into()))?;
        let elems = checked_mul(rows, vision_hidden, "v.position_embd.weight")? as u64;
        self.record_tensor(tensor, elems)?;
        Ok(Some(rows))
    }

    fn plan_qkv(&mut self, base: &str, dim: usize) -> Result<QkvPlan, EngError> {
        let fused_prefix = format!("{base}.attn_qkv");
        let fused_w = format!("{fused_prefix}.weight");
        let fused_b = format!("{fused_prefix}.bias");
        let has_fused_w = self.header.tensor(&fused_w).is_some();
        let has_fused_b = self.header.tensor(&fused_b).is_some();
        let has_fused = has_fused_w || has_fused_b;

        let split_prefixes = [
            format!("{base}.attn_q"),
            format!("{base}.attn_k"),
            format!("{base}.attn_v"),
        ];
        let any_split = split_prefixes.iter().any(|p| {
            self.header.tensor(&format!("{p}.weight")).is_some()
                || self.header.tensor(&format!("{p}.bias")).is_some()
        });
        if has_fused && any_split {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: {base} mixes fused attn_qkv with split attn_q/k/v tensors"
            )));
        }
        if has_fused {
            if !has_fused_w {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: found {fused_b} without {fused_w}"
                )));
            }
            let three_d = checked_mul(3, dim, &fused_w)?;
            self.plan_2d(&fused_w, dim, three_d)?;
            let bias_name = self.plan_opt_bias(&fused_prefix, three_d)?;
            return Ok(QkvPlan::Fused {
                weight_name: fused_w,
                bias_name,
            });
        }
        if !any_split {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: {base} is missing attn_qkv or split attn_q/attn_k/attn_v"
            )));
        }
        let q = self.plan_linear(&split_prefixes[0], dim, dim)?;
        let k = self.plan_linear(&split_prefixes[1], dim, dim)?;
        let v = self.plan_linear(&split_prefixes[2], dim, dim)?;
        Ok(QkvPlan::Split { q, k, v })
    }

    fn plan_mlp(&mut self, base: &str, dim: usize, ffn_dim: usize) -> Result<MlpPlan, EngError> {
        let gate_prefix = format!("{base}.ffn_gate");
        let has_gate_w = self
            .header
            .tensor(&format!("{gate_prefix}.weight"))
            .is_some();
        let has_gate_b = self.header.tensor(&format!("{gate_prefix}.bias")).is_some();
        if !has_gate_w && has_gate_b {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: found {gate_prefix}.bias without {gate_prefix}.weight"
            )));
        }
        if has_gate_w {
            let gate = self.plan_linear(&gate_prefix, dim, ffn_dim)?;
            let up = self.plan_linear(&format!("{base}.ffn_up"), dim, ffn_dim)?;
            let down = self.plan_linear(&format!("{base}.ffn_down"), ffn_dim, dim)?;
            Ok(MlpPlan::SwiGlu { gate, up, down })
        } else {
            let fc1 = self.plan_linear(&format!("{base}.ffn_up"), dim, ffn_dim)?;
            let fc2 = self.plan_linear(&format!("{base}.ffn_down"), ffn_dim, dim)?;
            Ok(MlpPlan::Gelu { fc1, fc2 })
        }
    }

    fn plan_block(&mut self, idx: usize, meta: &VitGgufMeta) -> Result<BlockPlan, EngError> {
        let base = format!("v.blk.{idx}");
        let dim = meta.vision_hidden();
        let norm1 = self.plan_norm(&format!("{base}.ln1"), dim, meta.use_rms_norm)?;
        let qkv = self.plan_qkv(&base, dim)?;
        let attn_out = self.plan_linear(&format!("{base}.attn_out"), dim, dim)?;
        let norm2 = self.plan_norm(&format!("{base}.ln2"), dim, meta.use_rms_norm)?;
        let mlp = self.plan_mlp(&base, dim, meta.ffn_dim())?;
        Ok(BlockPlan {
            norm1,
            qkv,
            attn_out,
            norm2,
            mlp,
        })
    }

    fn plan_merger(&mut self, meta: &VitGgufMeta) -> Result<MergerPlan, EngError> {
        for tensor in self.header.tensors() {
            let name = tensor.name();
            if name.starts_with("mm.")
                && !matches!(
                    name,
                    "mm.ln.weight"
                        | "mm.ln.bias"
                        | "mm.0.weight"
                        | "mm.0.bias"
                        | "mm.2.weight"
                        | "mm.2.bias"
                )
            {
                return Err(EngError::Checkpoint(format!(
                    "vit gguf: unsupported projector tensor {name}"
                )));
            }
        }
        let post_ln = self.plan_opt_norm("v.post_ln", meta.vision_hidden(), meta.use_rms_norm)?;
        let mm_ln = self.plan_opt_norm("mm.ln", meta.vision_hidden(), meta.use_rms_norm)?;
        if post_ln.is_some() && mm_ln.is_some() {
            return Err(EngError::Checkpoint(
                "vit gguf: found both v.post_ln and mm.ln projector norm tensors".to_owned(),
            ));
        }
        let pre_norm = post_ln.or(mm_ln);
        let merged_dim = meta.merged_dim()?;
        let mm0 = self.require_tensor("mm.0.weight")?;
        let [d0, d1] = mm0.dims() else {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor mm.0.weight dims {:?} must be 2D",
                mm0.dims()
            )));
        };
        if *d0 != merged_dim as u64 || *d1 == 0 {
            return Err(EngError::Checkpoint(format!(
                "vit gguf: tensor mm.0.weight dims {:?} do not match [{merged_dim}, fc1_out]",
                mm0.dims()
            )));
        }
        let fc1_out = usize::try_from(*d1)
            .map_err(|_| EngError::Checkpoint("vit gguf: mm.0 fc1_out overflows usize".into()))?;
        let fc1 = self.plan_linear("mm.0", merged_dim, fc1_out)?;
        let fc2 = self.plan_linear("mm.2", fc1_out, meta.text_hidden())?;
        Ok(MergerPlan { pre_norm, fc1, fc2 })
    }
}

fn build_load_plan(header: &GgufHeader, meta: &VitGgufMeta) -> Result<VitLoadPlan, EngError> {
    let mut builder = PlanBuilder::new(header);
    let patch_embed = builder.plan_patch_embed(meta)?;
    let pos_embed_rows = builder.plan_pos_embed(meta.vision_hidden())?;
    let pre_norm = builder.plan_opt_norm("v.pre_ln", meta.vision_hidden(), meta.use_rms_norm)?;
    let mut blocks = Vec::with_capacity(meta.block_count());
    for idx in 0..meta.block_count() {
        blocks.push(builder.plan_block(idx, meta)?);
    }
    let merger = builder.plan_merger(meta)?;
    Ok(VitLoadPlan {
        patch_embed,
        pos_embed_rows,
        pre_norm,
        blocks,
        merger,
        total_elems: builder.total_elems,
    })
}

fn decode_finite(weights: &GgufWeights, name: &str) -> Result<Vec<f32>, EngError> {
    let (ty, raw) = weights.read_tensor(name)?;
    let values = dequantize(ty, &raw)?;
    if let Some((idx, &val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(EngError::Checkpoint(format!(
            "vit gguf: tensor {name} contains non-finite value {val} at element {idx}"
        )));
    }
    Ok(values)
}

fn decode_linear(weights: &GgufWeights, plan: &LinearPlan) -> Result<OwnedLinear, EngError> {
    let weight = decode_finite(weights, &plan.weight_name)?;
    let bias = match &plan.bias_name {
        Some(name) => Some(decode_finite(weights, name)?),
        None => None,
    };
    Ok(OwnedLinear {
        weight,
        bias,
        in_dim: plan.in_dim,
        out_dim: plan.out_dim,
    })
}

fn decode_norm(weights: &GgufWeights, plan: &NormPlan, eps: f64) -> Result<OwnedNorm, EngError> {
    let weight = decode_finite(weights, &plan.weight_name)?;
    let bias = match &plan.bias_name {
        Some(name) => Some(decode_finite(weights, name)?),
        None => None,
    };
    Ok(OwnedNorm {
        kind: plan.kind,
        weight,
        bias,
        eps,
    })
}

fn decode_qkv(
    weights: &GgufWeights,
    plan: &QkvPlan,
    dim: usize,
) -> Result<(OwnedLinear, OwnedLinear, OwnedLinear), EngError> {
    match plan {
        QkvPlan::Fused {
            weight_name,
            bias_name,
        } => {
            let mut q_w = decode_finite(weights, weight_name)?;
            let slice_elems = checked_mul(dim, dim, weight_name)?;
            let mut k_w = q_w.split_off(slice_elems);
            let v_w = k_w.split_off(slice_elems);
            let (q_b, k_b, v_b) = match bias_name {
                Some(name) => {
                    let mut qb = decode_finite(weights, name)?;
                    let mut kb = qb.split_off(dim);
                    let vb = kb.split_off(dim);
                    (Some(qb), Some(kb), Some(vb))
                }
                None => (None, None, None),
            };
            Ok((
                OwnedLinear {
                    weight: q_w,
                    bias: q_b,
                    in_dim: dim,
                    out_dim: dim,
                },
                OwnedLinear {
                    weight: k_w,
                    bias: k_b,
                    in_dim: dim,
                    out_dim: dim,
                },
                OwnedLinear {
                    weight: v_w,
                    bias: v_b,
                    in_dim: dim,
                    out_dim: dim,
                },
            ))
        }
        QkvPlan::Split { q, k, v } => Ok((
            decode_linear(weights, q)?,
            decode_linear(weights, k)?,
            decode_linear(weights, v)?,
        )),
    }
}

fn decode_mlp(weights: &GgufWeights, plan: &MlpPlan) -> Result<OwnedMlp, EngError> {
    match plan {
        MlpPlan::Gelu { fc1, fc2 } => Ok(OwnedMlp::Gelu {
            fc1: decode_linear(weights, fc1)?,
            fc2: decode_linear(weights, fc2)?,
        }),
        MlpPlan::SwiGlu { gate, up, down } => Ok(OwnedMlp::SwiGlu {
            gate: decode_linear(weights, gate)?,
            up: decode_linear(weights, up)?,
            down: decode_linear(weights, down)?,
        }),
    }
}

fn decode_planned_weights(
    weights: &GgufWeights,
    meta: VitGgufMeta,
    plan: VitLoadPlan,
    host_f32_bytes: u64,
) -> Result<LoadedVitWeights, EngError> {
    let patch_embed = decode_linear(weights, &plan.patch_embed)?;
    let pos_embed = match plan.pos_embed_rows {
        Some(_) => Some(decode_finite(weights, "v.position_embd.weight")?),
        None => None,
    };
    let pre_norm = match &plan.pre_norm {
        Some(p) => Some(decode_norm(weights, p, meta.layer_norm_epsilon())?),
        None => None,
    };
    let mut blocks = Vec::with_capacity(plan.blocks.len());
    for block_plan in &plan.blocks {
        let norm1 = decode_norm(weights, &block_plan.norm1, meta.layer_norm_epsilon())?;
        let (q, k, v) = decode_qkv(weights, &block_plan.qkv, meta.vision_hidden())?;
        let out = decode_linear(weights, &block_plan.attn_out)?;
        let norm2 = decode_norm(weights, &block_plan.norm2, meta.layer_norm_epsilon())?;
        let mlp = decode_mlp(weights, &block_plan.mlp)?;
        blocks.push(OwnedVitBlock {
            norm1,
            attn: OwnedAttention { q, k, v, out },
            norm2,
            mlp,
        });
    }
    let merger_pre_norm = match &plan.merger.pre_norm {
        Some(p) => Some(decode_norm(weights, p, meta.layer_norm_epsilon())?),
        None => None,
    };
    let fc1 = decode_linear(weights, &plan.merger.fc1)?;
    let fc2 = decode_linear(weights, &plan.merger.fc2)?;
    let spatial_merge_size = meta.spatial_merge_size();
    Ok(LoadedVitWeights {
        header_sha256: weights.header().header_sha256(),
        meta,
        patch_embed,
        pos_embed,
        pos_embed_rows: plan.pos_embed_rows,
        pre_norm,
        blocks,
        merger: OwnedMergerProjector {
            spatial_merge_size,
            pre_norm: merger_pre_norm,
            fc1,
            fc2,
        },
        host_f32_bytes,
        _allocation: None,
    })
}

fn as_linear_ref(layer: &OwnedLinear) -> LinearRef<'_> {
    LinearRef {
        weight: &layer.weight,
        bias: layer.bias.as_deref(),
        in_dim: layer.in_dim,
        out_dim: layer.out_dim,
    }
}

fn as_norm_weights(norm: &OwnedNorm) -> NormWeights<'_> {
    let kind = match norm.kind {
        OwnedNormKind::Layer => NormKind::Layer,
        OwnedNormKind::Rms => NormKind::Rms,
    };
    NormWeights {
        kind,
        weight: &norm.weight,
        bias: norm.bias.as_deref(),
        eps: norm.eps,
    }
}

fn as_block_weights(block: &OwnedVitBlock, heads: usize) -> VitBlockWeights<'_> {
    let mlp = match &block.mlp {
        OwnedMlp::Gelu { fc1, fc2 } => MlpWeights::Gelu {
            fc1: as_linear_ref(fc1),
            fc2: as_linear_ref(fc2),
        },
        OwnedMlp::SwiGlu { gate, up, down } => MlpWeights::SwiGlu {
            gate: as_linear_ref(gate),
            up: as_linear_ref(up),
            down: as_linear_ref(down),
        },
    };
    VitBlockWeights {
        norm1: as_norm_weights(&block.norm1),
        attn: VitAttentionWeights {
            heads,
            q: as_linear_ref(&block.attn.q),
            k: as_linear_ref(&block.attn.k),
            v: as_linear_ref(&block.attn.v),
            out: as_linear_ref(&block.attn.out),
        },
        norm2: as_norm_weights(&block.norm2),
        mlp,
        span: AttentionSpan::Full,
    }
}

fn container_mime(container: ImageContainer) -> MediaMime {
    match container {
        ImageContainer::PpmP6 => MediaMime::Ppm,
        ImageContainer::Png => MediaMime::Png,
        ImageContainer::Jpeg => MediaMime::Jpeg,
        ImageContainer::Webp => MediaMime::Webp,
    }
}

/// CPU reference multimodal encoder uniting `vit_gguf`, `media_input`, `vit_ref`, and `mmproj`.
///
/// Decodes supported images via `media_input`, runs `vit_encode_patches`, and returns verified
/// [`EncodedMedia`] rows ready for [`crate::family::mmproj::PromptSpan`].
pub(crate) struct GgufMmprojEncoder {
    weights: LoadedVitWeights,
    preprocess: PreprocessConfig,
    limits: MediaLimits,
}

fn validate_preprocess_for_meta(
    meta: &VitGgufMeta,
    preprocess: &PreprocessConfig,
) -> Result<(), EngError> {
    preprocess.validate()?;
    let expected_patch = u32::try_from(meta.patch_size())
        .map_err(|_| EngError::BadRequest("mmproj: patch_size does not fit in u32".to_owned()))?;
    let expected_merge = u32::try_from(meta.spatial_merge_size()).map_err(|_| {
        EngError::BadRequest("mmproj: spatial_merge_size does not fit in u32".to_owned())
    })?;
    if preprocess.patch_size != expected_patch {
        return Err(EngError::BadRequest(format!(
            "mmproj: preprocess patch_size {} does not match weights patch_size {expected_patch}",
            preprocess.patch_size
        )));
    }
    if preprocess.spatial_merge_size != expected_merge {
        return Err(EngError::BadRequest(format!(
            "mmproj: preprocess spatial_merge_size {} does not match weights spatial_merge_size {expected_merge}",
            preprocess.spatial_merge_size
        )));
    }
    Ok(())
}

impl GgufMmprojEncoder {
    /// Opens a single-file GGUF `mmproj` checkpoint and validates compatibility before decoding.
    ///
    /// Rejects mismatched `header_sha256`, `text_hidden`, or `preprocess` before reserving weights.
    pub(crate) fn open_path(
        path: &Path,
        text_hidden: usize,
        header_sha256: Option<&str>,
        limits: MediaLimits,
        preprocess: Option<PreprocessConfig>,
        budget: Option<VitLedgerBudget<'_>>,
    ) -> Result<Self, EngError> {
        limits.validate()?;
        let gguf = GgufWeights::open_any_type(path, LOADER_LIMITS, header_sha256)?;
        gguf.require_single_file("the GGUF vision projector loader")?;
        let meta = VitGgufMeta::from_weights(&gguf)?;
        meta.spec.validate_text_hidden(text_hidden)?;
        let resolved_preprocess = match preprocess {
            Some(cfg) => cfg,
            None => meta.default_preprocess_config(&limits)?,
        };
        validate_preprocess_for_meta(&meta, &resolved_preprocess)?;
        let weights = load_vit_gguf_from_weights(&gguf, meta, budget)?;
        Ok(Self {
            weights,
            preprocess: resolved_preprocess,
            limits,
        })
    }

    /// Validates `preprocess` and `limits` against `weights` geometry before constructing.
    pub(crate) fn new(
        weights: LoadedVitWeights,
        preprocess: PreprocessConfig,
        limits: MediaLimits,
    ) -> Result<Self, EngError> {
        limits.validate()?;
        validate_preprocess_for_meta(&weights.meta, &preprocess)?;
        Ok(Self {
            weights,
            preprocess,
            limits,
        })
    }

    /// Returns the loaded weights and authoritative [`MmprojSpec`].
    pub(crate) fn weights(&self) -> &LoadedVitWeights {
        &self.weights
    }

    /// Encodes a pre-packed [`PatchTensor`] through the `f64`-accumulated ViT reference path.
    pub(crate) fn encode_patches(&self, patches: &PatchTensor) -> Result<EncodedMedia, EngError> {
        let meta = &self.weights.meta;
        let expected_dim = meta.patch_dim()?;
        if patches.patch_dim != expected_dim {
            return Err(EngError::BadRequest(format!(
                "mmproj: patch_dim {} does not match weights patch_dim {expected_dim}",
                patches.patch_dim
            )));
        }
        let grid_t = usize::try_from(patches.grid_t)
            .map_err(|_| EngError::BadRequest("mmproj: grid_t overflows usize".to_owned()))?;
        let grid_h = usize::try_from(patches.grid_h)
            .map_err(|_| EngError::BadRequest("mmproj: grid_h overflows usize".to_owned()))?;
        let grid_w = usize::try_from(patches.grid_w)
            .map_err(|_| EngError::BadRequest("mmproj: grid_w overflows usize".to_owned()))?;
        let merge = meta.spatial_merge_size();
        if grid_t == 0 || grid_h == 0 || grid_w == 0 {
            return Err(EngError::BadRequest(
                "mmproj: patch grid dimensions must be positive".to_owned(),
            ));
        }
        if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
            return Err(EngError::BadRequest(format!(
                "mmproj: patch grid {grid_h}x{grid_w} is not divisible by merge size {merge}"
            )));
        }
        let tokens = checked_mul(grid_t, checked_mul(grid_h, grid_w, "spatial")?, "tokens")?;
        if let Some(pos_rows) = self.weights.pos_embed_rows
            && pos_rows != tokens
        {
            return Err(EngError::BadRequest(format!(
                "mmproj: pos_embed rows {pos_rows} do not match patch token count {tokens}"
            )));
        }
        let rope = match meta.rope_theta {
            Some(theta) => {
                let head_dim = meta.vision_hidden() / meta.head_count();
                Some(build_rotary_2d_merge_order(
                    grid_t, grid_h, grid_w, merge, head_dim, theta,
                )?)
            }
            None => None,
        };
        let blocks: Vec<VitBlockWeights<'_>> = self
            .weights
            .blocks
            .iter()
            .map(|b| as_block_weights(b, meta.head_count()))
            .collect();
        let encoder = VitEncoderWeights {
            patch_embed: as_linear_ref(&self.weights.patch_embed),
            pos_embed: self.weights.pos_embed.as_deref(),
            pre_norm: self.weights.pre_norm.as_ref().map(as_norm_weights),
            blocks: &blocks,
            rope: rope.as_ref(),
            merger: MergeProjectorWeights {
                spatial_merge_size: self.weights.merger.spatial_merge_size,
                pre_norm: self.weights.merger.pre_norm.as_ref().map(as_norm_weights),
                fc1: as_linear_ref(&self.weights.merger.fc1),
                fc2: as_linear_ref(&self.weights.merger.fc2),
            },
        };
        let rows = vit_encode_patches(&patches.values, tokens, &encoder)?;
        let merged_h = grid_h / merge;
        let merged_w = grid_w / merge;
        let merged_tokens = checked_mul(grid_t, merged_h * merged_w, "merged tokens")?;
        EncodedMedia::new(
            rows,
            merged_tokens,
            meta.text_hidden(),
            (grid_t, merged_h, merged_w),
            patches.content_digest,
        )
    }

    /// Preprocesses and encodes one decoded `RgbImage`.
    ///
    /// Models with `temporal_patch_size > 1` pad the single frame via [`preprocess_video`],
    /// which hashes the padded frame pair under the video patch domain tag.
    pub(crate) fn encode_image(&self, img: &RgbImage) -> Result<EncodedMedia, EngError> {
        self.limits
            .validate_dimensions("image", img.width, img.height)?;
        let temporal = self.weights.meta.temporal_patch_size();
        let patches = if temporal == 1 {
            preprocess_image(img, &self.preprocess)?
        } else {
            let seq = ImageFrameSequence::new(vec![img.clone()]);
            preprocess_video(&seq, temporal, &self.limits, &self.preprocess)?
        };
        self.encode_patches(&patches)
    }

    /// Samples, preprocesses, and encodes decoded video frames from `source`.
    pub(crate) fn encode_video_frames(
        &self,
        source: &dyn FrameSource,
    ) -> Result<EncodedMedia, EngError> {
        let temporal = self.weights.meta.temporal_patch_size();
        let patches = preprocess_video(source, temporal, &self.limits, &self.preprocess)?;
        self.encode_patches(&patches)
    }
}

impl MmprojEncoder for GgufMmprojEncoder {
    fn encode(
        &self,
        spec: &MmprojSpec,
        modality: MediaModality,
        payload: &[u8],
    ) -> Result<EncodedMedia, EngError> {
        if spec.header_sha256 != self.weights.header_sha256 {
            return Err(EngError::BadRequest(
                "mmproj: spec header_sha256 does not match loaded encoder weights".to_owned(),
            ));
        }
        match modality {
            MediaModality::Image => {
                let container = sniff_container(payload)?;
                let mime = container_mime(container);
                let img = decode_image_bytes(mime, payload, &self.limits)?;
                self.encode_image(&img)
            }
            MediaModality::Video => Err(EngError::BadRequest(
                "mmproj: raw video byte decoding requires a FrameSource; call encode_video_frames (#174)".to_owned(),
            )),
        }
    }

    fn encode_video_frames(
        &self,
        spec: &MmprojSpec,
        source: &dyn FrameSource,
    ) -> Result<EncodedMedia, EngError> {
        if spec.header_sha256 != self.weights.header_sha256 {
            return Err(EngError::BadRequest(
                "mmproj: spec header_sha256 does not match loaded encoder weights".to_owned(),
            ));
        }
        Self::encode_video_frames(self, source)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::NamedTempFile;

    use super::*;
    use crate::family::mem::HostFacts;
    use crate::family::mem::resource_ledger::ResourceOwnerKind;
    use crate::weights::{GgufType, encode_q8_0, sha256_hex};

    const GIB: u64 = 1024 * 1024 * 1024;

    #[derive(Clone, Copy)]
    enum KvVal<'a> {
        Str(&'a str),
        U32(u32),
        F32(f32),
        Bool(bool),
        F32Arr(&'a [f32]),
        U32Arr(&'a [u32]),
    }

    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        ty: GgufType,
        bytes: Vec<u8>,
    }

    impl TensorSpec {
        fn f32(name: &str, dims: &[u64], values: &[f32]) -> Self {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Self {
                name: name.to_owned(),
                dims: dims.to_vec(),
                ty: GgufType::F32,
                bytes,
            }
        }

        fn f16(name: &str, dims: &[u64], values: &[f32]) -> Self {
            let bytes = values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            Self {
                name: name.to_owned(),
                dims: dims.to_vec(),
                ty: GgufType::F16,
                bytes,
            }
        }

        fn q8_0(name: &str, dims: &[u64], values: &[f32]) -> Self {
            let bytes = encode_q8_0(values).expect("encode q8_0");
            Self {
                name: name.to_owned(),
                dims: dims.to_vec(),
                ty: GgufType::Q80,
                bytes,
            }
        }
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_gguf(kvs: &[(&str, KvVal<'_>)], tensors: &[TensorSpec]) -> NamedTempFile {
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, val) in kvs {
            push_str(&mut header, key);
            match *val {
                KvVal::U32(v) => {
                    header.extend_from_slice(&4u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::F32(v) => {
                    header.extend_from_slice(&6u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::Bool(v) => {
                    header.extend_from_slice(&7u32.to_le_bytes());
                    header.push(u8::from(v));
                }
                KvVal::Str(s) => {
                    header.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut header, s);
                }
                KvVal::F32Arr(vals) => {
                    header.extend_from_slice(&9u32.to_le_bytes());
                    header.extend_from_slice(&6u32.to_le_bytes());
                    header.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for v in vals {
                        header.extend_from_slice(&v.to_le_bytes());
                    }
                }
                KvVal::U32Arr(vals) => {
                    header.extend_from_slice(&9u32.to_le_bytes());
                    header.extend_from_slice(&4u32.to_le_bytes());
                    header.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                    for v in vals {
                        header.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let mut offset = 0u64;
        for t in tensors {
            push_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ty.id().to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            offset += (t.bytes.len() as u64).next_multiple_of(32);
        }
        let pad_header = header.len().next_multiple_of(32) - header.len();
        header.resize(header.len() + pad_header, 0);

        let mut file = NamedTempFile::new().expect("temp gguf");
        file.write_all(&header).expect("write header");
        for t in tensors {
            file.write_all(&t.bytes).expect("write tensor");
            let pad = t.bytes.len().next_multiple_of(32) - t.bytes.len();
            if pad > 0 {
                file.write_all(&vec![0u8; pad]).expect("write pad");
            }
        }
        file.flush().expect("flush gguf");
        file
    }

    fn make_ledger(device_bytes: u64) -> (Arc<ResourceLedger>, ResourceOwnerId) {
        let facts = HostFacts::from_meminfo(
            "vit gguf test",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (16 * GIB) >> 10,
                (12 * GIB) >> 10
            ),
            None,
        )
        .expect("meminfo");
        let ledger = Arc::new(ResourceLedger::from_host_facts(
            &facts,
            device_bytes,
            device_bytes,
            0,
        ));
        let owner = crate::family::mmproj::register_mmproj_owner(&ledger, "vit-gguf-test");
        (ledger, owner)
    }

    fn qwen_muse_fixture() -> (Vec<(&'static str, KvVal<'static>)>, Vec<TensorSpec>) {
        // patch=2, temporal=2 -> patch_dim=3*2*2*2=24; hidden=32, ffn=64, merge=2 -> merged=128, text=16.
        let kvs = vec![
            ("general.architecture", KvVal::Str("clip")),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.projector_type", KvVal::Str("qwen2.5vl_merger")),
            ("clip.vision.image_size", KvVal::U32(4)),
            ("clip.vision.patch_size", KvVal::U32(2)),
            ("clip.vision.embedding_length", KvVal::U32(32)),
            ("clip.vision.feed_forward_length", KvVal::U32(64)),
            ("clip.vision.block_count", KvVal::U32(1)),
            ("clip.vision.attention.head_count", KvVal::U32(4)),
            ("clip.vision.projection_dim", KvVal::U32(16)),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
            ("clip.vision.spatial_merge_size", KvVal::U32(2)),
            ("clip.vision.temporal_patch_size", KvVal::U32(2)),
            ("clip.vision.attention.rope_theta", KvVal::F32(10000.0)),
            ("clip.vision.use_rms_norm", KvVal::Bool(true)),
        ];
        let qkv_w: Vec<f32> = (0..(32 * 96))
            .map(|i| {
                if i < 32 * 32 {
                    1.0
                } else if i < 2 * 32 * 32 {
                    2.0
                } else {
                    3.0
                }
            })
            .collect();
        let qkv_b: Vec<f32> = (0..96)
            .map(|i| {
                if i < 32 {
                    0.5
                } else if i < 64 {
                    1.5
                } else {
                    2.5
                }
            })
            .collect();
        let tensors = vec![
            TensorSpec::f32("v.patch_embd.weight", &[2, 2, 6, 32], &vec![0.25; 24 * 32]),
            TensorSpec::f32("v.blk.0.ln1.weight", &[32], &[1.0; 32]),
            TensorSpec::f16("v.blk.0.attn_qkv.weight", &[32, 96], &qkv_w),
            TensorSpec::f32("v.blk.0.attn_qkv.bias", &[96], &qkv_b),
            TensorSpec::f32("v.blk.0.attn_out.weight", &[32, 32], &vec![0.5; 32 * 32]),
            TensorSpec::f32("v.blk.0.ln2.weight", &[32], &[1.0; 32]),
            TensorSpec::q8_0("v.blk.0.ffn_gate.weight", &[32, 64], &vec![0.5; 32 * 64]),
            TensorSpec::q8_0("v.blk.0.ffn_up.weight", &[32, 64], &vec![0.25; 32 * 64]),
            TensorSpec::q8_0("v.blk.0.ffn_down.weight", &[64, 32], &vec![-0.25; 64 * 32]),
            TensorSpec::f32("v.post_ln.weight", &[32], &[1.0; 32]),
            TensorSpec::f32("mm.0.weight", &[128, 24], &vec![0.125; 128 * 24]),
            TensorSpec::f32("mm.0.bias", &[24], &[0.0; 24]),
            TensorSpec::f32("mm.2.weight", &[24, 16], &vec![0.25; 24 * 16]),
            TensorSpec::f32("mm.2.bias", &[16], &[0.5; 16]),
        ];
        (kvs, tensors)
    }

    fn siglip_fixture() -> (Vec<(&'static str, KvVal<'static>)>, Vec<TensorSpec>) {
        // patch=2, temporal=1 -> patch_dim=3*1*2*2=12; hidden=8, ffn=16, merge=1 -> merged=8, text=4.
        let kvs = vec![
            ("general.architecture", KvVal::Str("clip")),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.projector_type", KvVal::Str("siglip")),
            ("clip.vision.image_size", KvVal::U32(4)),
            ("clip.vision.patch_size", KvVal::U32(2)),
            ("clip.vision.embedding_length", KvVal::U32(8)),
            ("clip.vision.feed_forward_length", KvVal::U32(16)),
            ("clip.vision.block_count", KvVal::U32(1)),
            ("clip.vision.attention.head_count", KvVal::U32(2)),
            ("clip.vision.projection_dim", KvVal::U32(4)),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-5)),
        ];
        let tensors = vec![
            TensorSpec::f32("v.patch_embd.weight", &[2, 2, 3, 8], &vec![0.5; 12 * 8]),
            TensorSpec::f32("v.patch_embd.bias", &[8], &[0.1; 8]),
            TensorSpec::f32("v.position_embd.weight", &[8, 4], &[0.2; 32]),
            TensorSpec::f32("v.pre_ln.weight", &[8], &[1.0; 8]),
            TensorSpec::f32("v.pre_ln.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("v.blk.0.ln1.weight", &[8], &[1.0; 8]),
            TensorSpec::f32("v.blk.0.ln1.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("v.blk.0.attn_q.weight", &[8, 8], &vec![1.0; 64]),
            TensorSpec::f32("v.blk.0.attn_q.bias", &[8], &[0.25; 8]),
            TensorSpec::f32("v.blk.0.attn_k.weight", &[8, 8], &vec![2.0; 64]),
            TensorSpec::f32("v.blk.0.attn_k.bias", &[8], &[0.5; 8]),
            TensorSpec::f32("v.blk.0.attn_v.weight", &[8, 8], &vec![3.0; 64]),
            TensorSpec::f32("v.blk.0.attn_v.bias", &[8], &[0.75; 8]),
            TensorSpec::f32("v.blk.0.attn_out.weight", &[8, 8], &vec![0.5; 64]),
            TensorSpec::f32("v.blk.0.attn_out.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("v.blk.0.ln2.weight", &[8], &[1.0; 8]),
            TensorSpec::f32("v.blk.0.ln2.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("v.blk.0.ffn_up.weight", &[8, 16], &vec![0.25; 128]),
            TensorSpec::f32("v.blk.0.ffn_up.bias", &[16], &[0.0; 16]),
            TensorSpec::f32("v.blk.0.ffn_down.weight", &[16, 8], &vec![0.25; 128]),
            TensorSpec::f32("v.blk.0.ffn_down.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("mm.ln.weight", &[8], &[1.0; 8]),
            TensorSpec::f32("mm.ln.bias", &[8], &[0.0; 8]),
            TensorSpec::f32("mm.0.weight", &[8, 12], &vec![0.5; 96]),
            TensorSpec::f32("mm.2.weight", &[12, 4], &[0.25; 48]),
        ];
        (kvs, tensors)
    }

    #[test]
    fn loads_qwen_muse_style_fused_qkv_swiglu_mixed_quant_and_tracks_ledger() {
        let (kvs, tensors) = qwen_muse_fixture();
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        let loaded = load_vit_gguf(
            file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect("load qwen/muse vit gguf");

        assert_eq!(loaded.meta.projector_type(), "qwen2.5vl_merger");
        assert_eq!(loaded.meta.image_size(), 4);
        assert_eq!(loaded.meta.spatial_merge_size(), 2);
        assert_eq!(loaded.meta.temporal_patch_size(), 2);
        assert_eq!(loaded.patch_embed.in_dim, 24);
        assert_eq!(loaded.patch_embed.out_dim, 32);
        assert_eq!(loaded.blocks.len(), 1);
        let blk = &loaded.blocks[0];
        assert_eq!(blk.norm1.kind, OwnedNormKind::Rms);
        assert_eq!(blk.norm2.kind, OwnedNormKind::Rms);
        assert!(blk.attn.q.weight.iter().all(|&v| v == 1.0));
        assert!(blk.attn.k.weight.iter().all(|&v| v == 2.0));
        assert!(blk.attn.v.weight.iter().all(|&v| v == 3.0));
        assert!(
            blk.attn
                .q
                .bias
                .as_deref()
                .unwrap()
                .iter()
                .all(|&v| v == 0.5)
        );
        assert!(
            blk.attn
                .k
                .bias
                .as_deref()
                .unwrap()
                .iter()
                .all(|&v| v == 1.5)
        );
        assert!(
            blk.attn
                .v
                .bias
                .as_deref()
                .unwrap()
                .iter()
                .all(|&v| v == 2.5)
        );
        assert!(matches!(blk.mlp, OwnedMlp::SwiGlu { .. }));
        assert_eq!(loaded.merger.spatial_merge_size, 2);
        assert_eq!(loaded.merger.fc1.in_dim, 128);
        assert_eq!(loaded.merger.fc1.out_dim, 24);
        assert_eq!(loaded.merger.fc2.out_dim, 16);
        assert_eq!(
            loaded.merger.pre_norm.as_ref().unwrap().kind,
            OwnedNormKind::Rms
        );
        assert_eq!(loaded.host_f32_bytes, 14_696 * 4);

        let snap = ledger.owner_snapshot(owner).expect("owner snap");
        assert_eq!(snap.reserved_credits_bytes, 0);
        assert_eq!(snap.backed_bytes, loaded.host_f32_bytes);
        drop(loaded);
        let snap_after = ledger.owner_snapshot(owner).expect("owner snap after drop");
        assert_eq!(snap_after.backed_bytes, 0);
    }

    #[test]
    fn loads_siglip_style_split_qkv_gelu_layernorm_with_pos_and_pre_ln() {
        let (kvs, tensors) = siglip_fixture();
        let file = write_gguf(&kvs, &tensors);
        let loaded = load_vit_gguf(file.path(), None, None).expect("load siglip vit gguf");

        assert_eq!(loaded.meta.projector_type(), "siglip");
        assert_eq!(loaded.meta.spatial_merge_size(), 1);
        assert_eq!(loaded.meta.temporal_patch_size(), 1);
        assert_eq!(loaded.pos_embed_rows, Some(4));
        assert_eq!(loaded.pos_embed.as_deref(), Some(&[0.2_f32; 32][..]));
        assert_eq!(loaded.pre_norm.as_ref().unwrap().kind, OwnedNormKind::Layer);
        let blk = &loaded.blocks[0];
        assert_eq!(blk.norm1.kind, OwnedNormKind::Layer);
        assert_eq!(blk.attn.q.bias.as_deref().unwrap(), &[0.25; 8]);
        assert_eq!(blk.attn.k.bias.as_deref().unwrap(), &[0.5; 8]);
        assert_eq!(blk.attn.v.bias.as_deref().unwrap(), &[0.75; 8]);
        assert!(matches!(blk.mlp, OwnedMlp::Gelu { .. }));
        assert_eq!(
            loaded.merger.pre_norm.as_ref().unwrap().kind,
            OwnedNormKind::Layer
        );
        assert_eq!(loaded.merger.fc2.out_dim, 4);
    }

    #[test]
    fn rejects_malformed_headers_mixed_qkv_and_bad_dims_fail_closed() {
        let (mut kvs, tensors) = siglip_fixture();
        kvs[0] = ("general.architecture", KvVal::Str("llama"));
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (mut kvs, tensors) = siglip_fixture();
        kvs[1] = ("clip.has_vision_encoder", KvVal::Bool(false));
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (kvs, mut tensors) = siglip_fixture();
        tensors.push(TensorSpec::f32(
            "v.blk.0.attn_qkv.weight",
            &[8, 24],
            &vec![0.0; 8 * 24],
        ));
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (kvs, mut tensors) = siglip_fixture();
        tensors.retain(|t| t.name != "v.blk.0.attn_v.weight");
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (kvs, mut tensors) = siglip_fixture();
        let idx = tensors
            .iter()
            .position(|t| t.name == "mm.2.weight")
            .unwrap();
        tensors[idx] = TensorSpec::f32("mm.2.weight", &[12, 5], &vec![0.0; 60]);
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (mut kvs, tensors) = siglip_fixture();
        kvs.push(("clip.vision.use_rms_norm", KvVal::Bool(true)));
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (kvs, mut tensors) = siglip_fixture();
        tensors.push(TensorSpec::f32("v.blk.1.ln1.weight", &[8], &[1.0; 8]));
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());

        let (kvs, mut tensors) = siglip_fixture();
        let idx = tensors
            .iter()
            .position(|t| t.name == "mm.0.weight")
            .unwrap();
        let mut vals = vec![0.5_f32; 96];
        vals[7] = f32::NAN;
        tensors[idx] = TensorSpec::f32("mm.0.weight", &[8, 12], &vals);
        assert!(load_vit_gguf(write_gguf(&kvs, &tensors).path(), None, None).is_err());
    }

    #[test]
    fn rejects_over_budget_ledger_before_allocating_and_checks_header_sha256() {
        let (kvs, tensors) = qwen_muse_fixture();
        let file = write_gguf(&kvs, &tensors);
        let (tiny_ledger, owner) = make_ledger(1024);
        let err = load_vit_gguf(
            file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &tiny_ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect_err("over-budget load must fail");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        let snap = tiny_ledger.owner_snapshot(owner).expect("owner snap");
        assert_eq!(snap.reserved_credits_bytes, 0);
        assert_eq!(snap.backed_bytes, 0);

        let loaded = load_vit_gguf(file.path(), None, None).expect("baseline load");
        let good_hex = sha256_hex(&loaded.header_sha256);
        assert!(load_vit_gguf(file.path(), Some(&good_hex), None).is_ok());
        assert!(load_vit_gguf(file.path(), Some(&"0".repeat(64)), None).is_err());

        let (kvs, mut nan_tensors) = qwen_muse_fixture();
        let idx = nan_tensors
            .iter()
            .position(|t| t.name == "mm.0.weight")
            .unwrap();
        let mut nan_vals = vec![0.125_f32; 128 * 24];
        nan_vals[19] = f32::NAN;
        nan_tensors[idx] = TensorSpec::f32("mm.0.weight", &[128, 24], &nan_vals);
        let nan_file = write_gguf(&kvs, &nan_tensors);
        let (ok_ledger, ok_owner) = make_ledger(64 * 1024 * 1024);
        let nan_err = load_vit_gguf(
            nan_file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &ok_ledger,
                owner: ok_owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect_err("NaN load must fail and roll back reservation");
        assert!(
            matches!(nan_err, EngError::Checkpoint(_)),
            "got {nan_err:?}"
        );
        let snap_nan = ok_ledger.owner_snapshot(ok_owner).expect("owner snap");
        assert_eq!(snap_nan.reserved_credits_bytes, 0);
        assert_eq!(snap_nan.backed_bytes, 0);
    }

    fn make_ppm_p6(width: u32, height: u32, seed: u8) -> Vec<u8> {
        let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
        let pixels = (width * height) as usize;
        for i in 0..pixels {
            out.push(seed.wrapping_add((i * 17) as u8));
            out.push(seed.wrapping_add((i * 31) as u8));
            out.push(seed.wrapping_add((i * 47) as u8));
        }
        out
    }

    #[test]
    fn encodes_ppm_image_and_video_frames_through_mmproj_vit_ref_and_prompt_span() {
        use crate::family::media_input::{CLIP_MEAN, CLIP_STD, SIGLIP_MEAN, SIGLIP_STD};
        use crate::family::mmproj::{PromptSpan, prompt_span_cache_key_digest};

        let (kvs, tensors) = qwen_muse_fixture();
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        assert_eq!(
            ledger.owner_snapshot(owner).expect("owner snap").kind,
            Some(ResourceOwnerKind::VisionEncoder)
        );
        let loaded = load_vit_gguf(
            file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect("load qwen/muse");
        let spec = loaded.meta.spec.clone();
        let cfg = PreprocessConfig {
            patch_size: 2,
            spatial_merge_size: 2,
            min_pixels: 16,
            max_pixels: 16,
            mean: CLIP_MEAN,
            std: CLIP_STD,
        };
        let bad_cfg = PreprocessConfig {
            patch_size: 4,
            ..cfg
        };
        assert!(
            GgufMmprojEncoder::new(
                load_vit_gguf(file.path(), None, None).unwrap(),
                bad_cfg,
                MediaLimits::default(),
            )
            .is_err()
        );

        let encoder = GgufMmprojEncoder::new(loaded, cfg, MediaLimits::default()).expect("encoder");
        assert_eq!(encoder.weights().meta.spec, spec);
        let ppm_a = make_ppm_p6(4, 4, 11);
        let ppm_b = make_ppm_p6(4, 4, 83);
        let enc_a1 = encoder
            .encode(&spec, MediaModality::Image, &ppm_a)
            .expect("encode ppm a1");
        let enc_a2 = encoder
            .encode(&spec, MediaModality::Image, &ppm_a)
            .expect("encode ppm a2");
        let enc_b = encoder
            .encode(&spec, MediaModality::Image, &ppm_b)
            .expect("encode ppm b");

        assert_eq!(enc_a1.grid(), (1, 1, 1));
        assert_eq!(enc_a1.n_rows(), 1);
        assert_eq!(enc_a1.row_width(), 16);
        assert_eq!(enc_a1, enc_a2);
        assert_ne!(enc_a1.content_digest(), enc_b.content_digest());

        let k_a = prompt_span_cache_key_digest(&[
            PromptSpan::Tokens(&[1, 2]),
            PromptSpan::from_encoded(&enc_a1),
        ])
        .expect("digest a");
        let k_b = prompt_span_cache_key_digest(&[
            PromptSpan::Tokens(&[1, 2]),
            PromptSpan::from_encoded(&enc_b),
        ])
        .expect("digest b");
        assert_ne!(k_a, k_b);

        let img_a =
            decode_image_bytes(MediaMime::Ppm, &ppm_a, &MediaLimits::default()).expect("decode a");
        let vid_same = encoder
            .encode_video_frames(&ImageFrameSequence::new(vec![img_a.clone(), img_a]))
            .expect("encode 2-frame video");
        assert_eq!(vid_same.grid(), (1, 1, 1));
        assert_eq!(vid_same.rows(), enc_a1.rows());

        assert!(encoder.encode(&spec, MediaModality::Video, &ppm_a).is_err());
        let mut wrong_spec = spec.clone();
        wrong_spec.header_sha256[0] ^= 0xff;
        assert!(
            encoder
                .encode(&wrong_spec, MediaModality::Image, &ppm_a)
                .is_err()
        );

        let (s_kvs, s_tensors) = siglip_fixture();
        let s_file = write_gguf(&s_kvs, &s_tensors);
        let s_loaded = load_vit_gguf(s_file.path(), None, None).expect("load siglip");
        let s_spec = s_loaded.meta.spec.clone();
        let s_cfg = PreprocessConfig {
            patch_size: 2,
            spatial_merge_size: 1,
            min_pixels: 16,
            max_pixels: 16,
            mean: SIGLIP_MEAN,
            std: SIGLIP_STD,
        };
        let s_encoder =
            GgufMmprojEncoder::new(s_loaded, s_cfg, MediaLimits::default()).expect("siglip enc");
        let s_enc = s_encoder
            .encode(&s_spec, MediaModality::Image, &ppm_a)
            .expect("encode siglip");
        assert_eq!(s_enc.grid(), (1, 2, 2));
        assert_eq!(s_enc.n_rows(), 4);
        assert_eq!(s_enc.row_width(), 4);

        struct CaptureStepper {
            tokens: Vec<u32>,
            embeds: Vec<(usize, Vec<f32>)>,
        }
        impl crate::family::session::TokenStepper for CaptureStepper {
            const OPERATION: &'static str = "vit_gguf capture stepper";
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.feed_rows(&[token])
            }
            fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
                self.tokens.extend_from_slice(tokens);
                Ok(())
            }
            fn supports_embed_rows(&self) -> bool {
                true
            }
            fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
                self.embeds.push((row_width, rows.to_vec()));
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
                Err(EngError::BadRequest("unused".to_owned()))
            }
            fn fed(&self) -> usize {
                self.tokens.len()
                    + self
                        .embeds
                        .iter()
                        .map(|(width, rows)| rows.len() / width)
                        .sum::<usize>()
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.tokens.clear();
                self.embeds.clear();
                Ok(())
            }
        }
        let mut capture = CaptureStepper {
            tokens: Vec::new(),
            embeds: Vec::new(),
        };
        let summary = crate::family::mmproj::feed_prompt_spans(
            &mut capture,
            &[
                PromptSpan::Tokens(&[7, 8]),
                PromptSpan::from_encoded(&enc_a1),
                PromptSpan::Tokens(&[9]),
            ],
            Some(spec.header_sha256),
        )
        .expect("end-to-end splice");
        assert_eq!(capture.tokens, vec![7, 8, 9]);
        assert_eq!(capture.embeds, vec![(16, enc_a1.rows().to_vec())]);
        assert_eq!(summary.total_rows, 4);
        assert_eq!(summary.token_rows, 3);
        assert_eq!(summary.embed_rows, 1);
        assert!(!summary.allow_token_only_prefix_reuse);
        assert!(summary.prefix_cache_key.is_some());
    }

    #[test]
    fn assemble_prompt_spans_end_to_end_image_and_video_matches_direct_encoding() {
        use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
        use serde_json::json;

        use crate::family::media_input::{
            CLIP_MEAN, CLIP_STD, MediaCapability, parse_multimodal_parts,
        };
        use crate::family::mmproj::{MediaBoundaryTokens, assemble_prompt_spans};

        let (kvs, tensors) = qwen_muse_fixture();
        let file = write_gguf(&kvs, &tensors);
        let loaded = load_vit_gguf(file.path(), None, None).expect("load qwen/muse");
        let spec = loaded.meta.spec.clone();
        let cfg = PreprocessConfig {
            patch_size: 2,
            spatial_merge_size: 2,
            min_pixels: 16,
            max_pixels: 16,
            mean: CLIP_MEAN,
            std: CLIP_STD,
        };
        let encoder = GgufMmprojEncoder::new(loaded, cfg, MediaLimits::default()).expect("encoder");
        let ppm_img = make_ppm_p6(4, 4, 17);
        let ppm_v1 = make_ppm_p6(4, 4, 29);
        let ppm_v2 = make_ppm_p6(4, 4, 41);
        let mut ppm_v2_alt = ppm_v2.clone();
        let last = ppm_v2_alt.len() - 1;
        ppm_v2_alt[last] ^= 0x01;

        let data_uri = |bytes: &[u8]| {
            format!(
                "data:image/x-portable-pixmap;base64,{}",
                BASE64_STD.encode(bytes)
            )
        };
        let raw_parts = vec![
            json!({"type": "text", "text": "a"}),
            json!({"type": "image_url", "image_url": {"url": data_uri(&ppm_img)}}),
            json!({"type": "text", "text": "b"}),
            json!({"type": "video_frames", "video_frames": [data_uri(&ppm_v1), data_uri(&ppm_v2)]}),
            json!({"type": "text", "text": "c"}),
        ];
        let parsed = parse_multimodal_parts(
            &raw_parts,
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::default(),
        )
        .expect("parse multimodal parts");
        let boundaries = MediaBoundaryTokens {
            image_start: vec![101],
            image_end: vec![102],
            video_start: vec![201, 202],
            video_end: vec![203],
        };
        let assembled = assemble_prompt_spans(
            &parsed,
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::default(),
            Some(&spec),
            Some(&encoder),
            &boundaries,
            |text| match text {
                "a" => Ok(vec![1]),
                "b" => Ok(vec![2]),
                "c" => Ok(vec![3]),
                other => Err(EngError::BadRequest(format!("unexpected text {other}"))),
            },
        )
        .expect("assemble image+video spans");

        assert_eq!(assembled.image_count, 1);
        assert_eq!(assembled.video_count, 1);
        assert_eq!(assembled.mmproj_header_sha256, Some(spec.header_sha256));

        struct CaptureStepper {
            tokens: Vec<u32>,
            embeds: Vec<(usize, Vec<f32>)>,
        }
        impl crate::family::session::TokenStepper for CaptureStepper {
            const OPERATION: &'static str = "vit_gguf assemble stepper";
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.feed_rows(&[token])
            }
            fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
                self.tokens.extend_from_slice(tokens);
                Ok(())
            }
            fn supports_embed_rows(&self) -> bool {
                true
            }
            fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
                self.embeds.push((row_width, rows.to_vec()));
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
                Err(EngError::BadRequest("unused".to_owned()))
            }
            fn fed(&self) -> usize {
                self.tokens.len()
                    + self
                        .embeds
                        .iter()
                        .map(|(width, rows)| rows.len() / width)
                        .sum::<usize>()
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.tokens.clear();
                self.embeds.clear();
                Ok(())
            }
        }
        let mut capture = CaptureStepper {
            tokens: Vec::new(),
            embeds: Vec::new(),
        };
        let summary = assembled.feed_into(&mut capture).expect("feed assembled");
        assert!(!summary.allow_token_only_prefix_reuse);
        assert_eq!(capture.tokens, vec![1, 101, 102, 2, 201, 202, 203, 3]);

        let direct_img = encoder
            .encode(&spec, MediaModality::Image, &ppm_img)
            .expect("direct img");
        let f1 = decode_image_bytes(MediaMime::Ppm, &ppm_v1, &MediaLimits::default())
            .expect("decode v1");
        let f2 = decode_image_bytes(MediaMime::Ppm, &ppm_v2, &MediaLimits::default())
            .expect("decode v2");
        let direct_vid = encoder
            .encode_video_frames(&ImageFrameSequence::new(vec![f1.clone(), f2]))
            .expect("direct vid");
        assert_eq!(
            capture.embeds,
            vec![
                (direct_img.row_width(), direct_img.rows().to_vec()),
                (direct_vid.row_width(), direct_vid.rows().to_vec()),
            ]
        );

        let f2_alt = decode_image_bytes(MediaMime::Ppm, &ppm_v2_alt, &MediaLimits::default())
            .expect("decode v2 alt");
        assert!(
            MmprojEncoder::encode_video_frames(
                &encoder,
                &{
                    let mut bad = spec.clone();
                    bad.header_sha256[0] ^= 0xff;
                    bad
                },
                &ImageFrameSequence::new(vec![f1.clone(), f2_alt.clone()]),
            )
            .is_err()
        );
        let alt_vid = encoder
            .encode_video_frames(&ImageFrameSequence::new(vec![f1, f2_alt]))
            .expect("direct alt vid");
        let key_orig = summary.prefix_cache_key.expect("orig key");
        let mut alt_assembled = assembled.clone();
        assert!(matches!(
            alt_assembled.spans[3],
            crate::family::mmproj::OwnedPromptSpan::Embeds(_)
        ));
        alt_assembled.spans[3] = crate::family::mmproj::OwnedPromptSpan::Embeds(alt_vid);
        let key_vid_alt = crate::family::mmproj::prompt_span_cache_key_with_mmproj(
            &alt_assembled.as_spans(),
            alt_assembled.mmproj_header_sha256,
        )
        .expect("alt vid key");
        assert_ne!(key_orig, key_vid_alt);
        let mut wrong_sha = spec.header_sha256;
        wrong_sha[0] ^= 0x01;
        let key_sha_alt = crate::family::mmproj::prompt_span_cache_key_with_mmproj(
            &assembled.as_spans(),
            Some(wrong_sha),
        )
        .expect("alt sha key");
        assert_ne!(key_orig, key_sha_alt);
    }

    #[test]
    fn open_path_validates_text_hidden_before_allocating_and_assembles_image_video() {
        use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
        use serde_json::json;

        use crate::family::media_input::{MediaCapability, parse_multimodal_parts};
        use crate::family::mmproj::{
            MediaBoundaryNames, MediaBoundaryTokens, assemble_prompt_spans,
        };

        let (kvs, tensors) = qwen_muse_fixture();
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);

        let mismatch = GgufMmprojEncoder::open_path(
            file.path(),
            999,
            None,
            MediaLimits::default(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        );
        let err = match mismatch {
            Ok(_) => panic!("mismatched text_hidden must fail"),
            Err(err) => err,
        };
        assert!(err.describe().contains("does not match text hidden width"));
        let snap = ledger.owner_snapshot(owner).expect("owner snap");
        assert_eq!(snap.reserved_credits_bytes, 0);
        assert_eq!(snap.backed_bytes, 0);

        let encoder = GgufMmprojEncoder::open_path(
            file.path(),
            16,
            None,
            MediaLimits::default(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect("open_path valid");
        let spec = encoder.weights().meta.spec.clone();
        let capability = spec.media_capability();
        assert_eq!(capability, MediaCapability::IMAGE_AND_VIDEO);

        let boundaries = MediaBoundaryTokens::resolve_with(
            &MediaBoundaryNames {
                image_start: Some("<img_s>"),
                image_end: Some("<img_e>"),
                video_start: Some("<vid_s>"),
                video_end: Some("<vid_e>"),
            },
            capability,
            |tok| match tok {
                "<img_s>" => Some(101),
                "<img_e>" => Some(102),
                "<vid_s>" => Some(201),
                "<vid_e>" => Some(202),
                _ => None,
            },
        )
        .expect("resolve boundaries");

        let data_uri = |bytes: &[u8]| {
            format!(
                "data:image/x-portable-pixmap;base64,{}",
                BASE64_STD.encode(bytes)
            )
        };
        let img = make_ppm_p6(4, 4, 13);
        let v1 = make_ppm_p6(4, 4, 21);
        let v2 = make_ppm_p6(4, 4, 34);
        let parts = parse_multimodal_parts(
            &[
                json!({"type": "text", "text": "go"}),
                json!({"type": "image_url", "image_url": {"url": data_uri(&img)}}),
                json!({"type": "video_frames", "video_frames": [data_uri(&v1), data_uri(&v2)]}),
            ],
            capability,
            &MediaLimits::default(),
        )
        .expect("parse multimodal parts");
        let assembled = assemble_prompt_spans(
            &parts,
            capability,
            &MediaLimits::default(),
            Some(&spec),
            Some(&encoder),
            &boundaries,
            |_| Ok(vec![7]),
        )
        .expect("assemble via open_path encoder");
        assert_eq!(assembled.image_count, 1);
        assert_eq!(assembled.video_count, 1);
        assert!(assembled.has_media());
        assert_eq!(assembled.mmproj_header_sha256, Some(spec.header_sha256));

        let snap_after = ledger.owner_snapshot(owner).expect("owner snap after");
        assert!(snap_after.backed_bytes > 0);
        assert_eq!(snap_after.backed_bytes, encoder.weights().host_f32_bytes);
    }

    #[test]
    fn open_path_preprocess_meta_and_sha_pinning_fail_closed() {
        let assert_zero = |ledger: &Arc<ResourceLedger>, owner: ResourceOwnerId| {
            let snap = ledger.owner_snapshot(owner).expect("owner snap");
            assert_eq!(snap.reserved_credits_bytes, 0);
            assert_eq!(snap.backed_bytes, 0);
        };
        fn budget(
            ledger: &Arc<ResourceLedger>,
            owner: ResourceOwnerId,
        ) -> Option<VitLedgerBudget<'_>> {
            Some(VitLedgerBudget {
                ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            })
        }

        let custom_mean = [0.1f32, 0.2, 0.3];
        let custom_std = [0.4f32, 0.5, 0.6];

        // Unknown projector without explicit mean/std must fail closed before reserving.
        let (mut kvs, tensors) = siglip_fixture();
        kvs[2] = ("clip.projector_type", KvVal::Str("custom_vit"));
        let unknown_bare = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        assert!(
            GgufMmprojEncoder::open_path(
                unknown_bare.path(),
                4,
                None,
                MediaLimits::default(),
                None,
                budget(&ledger, owner),
            )
            .is_err()
        );
        assert_zero(&ledger, owner);

        // Unknown projector with explicit valid mean/std succeeds and preserves values.
        let mut with_stats = kvs.clone();
        with_stats.push(("clip.vision.image_mean", KvVal::F32Arr(&custom_mean)));
        with_stats.push(("clip.vision.image_std", KvVal::F32Arr(&custom_std)));
        let unknown_ok = write_gguf(&with_stats, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        let enc = GgufMmprojEncoder::open_path(
            unknown_ok.path(),
            4,
            None,
            MediaLimits::default(),
            None,
            budget(&ledger, owner),
        )
        .expect("unknown projector with explicit stats");
        assert_eq!(enc.preprocess.mean, custom_mean);
        assert_eq!(enc.preprocess.std, custom_std);
        let expected_sha = sha256_hex(&enc.weights().header_sha256);

        // Header SHA-256 pinning accepts matching digest and rejects mismatch before reservation.
        let (ledger_ok, owner_ok) = make_ledger(64 * 1024 * 1024);
        assert!(
            GgufMmprojEncoder::open_path(
                unknown_ok.path(),
                4,
                Some(expected_sha.as_str()),
                MediaLimits::default(),
                None,
                budget(&ledger_ok, owner_ok),
            )
            .is_ok()
        );
        let (ledger_bad, owner_bad) = make_ledger(64 * 1024 * 1024);
        let wrong_sha = "0".repeat(64);
        assert!(
            GgufMmprojEncoder::open_path(
                unknown_ok.path(),
                4,
                Some(wrong_sha.as_str()),
                MediaLimits::default(),
                None,
                budget(&ledger_bad, owner_bad),
            )
            .is_err()
        );
        assert_zero(&ledger_bad, owner_bad);

        // Bad explicit preprocess fails closed before reserving weights.
        let (ledger_pre, owner_pre) = make_ledger(64 * 1024 * 1024);
        let bad_cfg = PreprocessConfig {
            patch_size: 4,
            spatial_merge_size: 1,
            min_pixels: 16,
            max_pixels: 16,
            mean: custom_mean,
            std: custom_std,
        };
        assert!(
            GgufMmprojEncoder::open_path(
                unknown_ok.path(),
                4,
                None,
                MediaLimits::default(),
                Some(bad_cfg),
                budget(&ledger_pre, owner_pre),
            )
            .is_err()
        );
        assert_zero(&ledger_pre, owner_pre);

        // Half-specified, wrong length, wrong elem_type, NaN mean, and zero std all fail closed.
        let bad_cases: Vec<Vec<(&str, KvVal<'_>)>> = vec![
            {
                let mut v = kvs.clone();
                v.push(("clip.vision.image_mean", KvVal::F32Arr(&custom_mean)));
                v
            },
            {
                let mut v = kvs.clone();
                v.push(("clip.vision.image_mean", KvVal::F32Arr(&[0.5, 0.5])));
                v.push(("clip.vision.image_std", KvVal::F32Arr(&custom_std)));
                v
            },
            {
                let mut v = kvs.clone();
                v.push(("clip.vision.image_mean", KvVal::U32Arr(&[1, 2, 3])));
                v.push(("clip.vision.image_std", KvVal::F32Arr(&custom_std)));
                v
            },
            {
                let mut v = kvs.clone();
                v.push((
                    "clip.vision.image_mean",
                    KvVal::F32Arr(&[f32::NAN, 0.5, 0.5]),
                ));
                v.push(("clip.vision.image_std", KvVal::F32Arr(&custom_std)));
                v
            },
            {
                let mut v = kvs.clone();
                v.push(("clip.vision.image_mean", KvVal::F32Arr(&custom_mean)));
                v.push(("clip.vision.image_std", KvVal::F32Arr(&[0.5, 0.0, 0.5])));
                v
            },
        ];
        for case_kvs in bad_cases {
            let file = write_gguf(&case_kvs, &tensors);
            let (l, o) = make_ledger(64 * 1024 * 1024);
            assert!(
                GgufMmprojEncoder::open_path(
                    file.path(),
                    4,
                    None,
                    MediaLimits::default(),
                    None,
                    budget(&l, o),
                )
                .is_err()
            );
            assert_zero(&l, o);
        }
    }

    #[test]
    fn muse_glimmer_15_fallback_preprocess_uses_siglip_stats() {
        let (mut kvs, tensors) = siglip_fixture();
        kvs[2] = ("clip.vision.projector_type", KvVal::Str("muse-glimmer-1.5"));
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        let enc = GgufMmprojEncoder::open_path(
            file.path(),
            4,
            None,
            MediaLimits::default(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect("muse-glimmer-1.5 fallback preprocess");
        assert_eq!(enc.weights().meta.projector_type(), "muse-glimmer-1.5");
        assert_eq!(enc.preprocess.mean, SIGLIP_MEAN);
        assert_eq!(enc.preprocess.std, SIGLIP_STD);
    }

    #[test]
    fn load_vit_gguf_rejects_extra_mm_projector_tensor_mm1() {
        let (mut kvs, mut tensors) = siglip_fixture();
        kvs[2] = ("clip.vision.projector_type", KvVal::Str("muse-glimmer-1.5"));
        tensors.push(TensorSpec::f32("mm.1.weight", &[12, 12], &[0.1; 144]));
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        let err = load_vit_gguf(
            file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect_err("mm.1.weight must fail closed");
        assert!(err.describe().contains("mm.1.weight"));
        let snap = ledger.owner_snapshot(owner).expect("owner snap");
        assert_eq!(snap.reserved_credits_bytes, 0);
        assert_eq!(snap.backed_bytes, 0);
    }

    #[test]
    fn load_vit_gguf_rejects_split_temporal_patch_embed_weight_1() {
        let (mut kvs, mut tensors) = siglip_fixture();
        kvs[2] = ("clip.vision.projector_type", KvVal::Str("muse-glimmer-1.5"));
        tensors.push(TensorSpec::f32(
            "v.patch_embd.weight.1",
            &[2, 2, 3, 8],
            &vec![0.25; 12 * 8],
        ));
        let file = write_gguf(&kvs, &tensors);
        let (ledger, owner) = make_ledger(64 * 1024 * 1024);
        let err = load_vit_gguf(
            file.path(),
            None,
            Some(VitLedgerBudget {
                ledger: &ledger,
                owner,
                domain: PhysicalMemoryDomain::DiscreteDevice,
            }),
        )
        .expect_err("v.patch_embd.weight.1 must fail closed");
        assert!(err.describe().contains("v.patch_embd.weight.1"));
        let snap = ledger.owner_snapshot(owner).expect("owner snap");
        assert_eq!(snap.reserved_credits_bytes, 0);
        assert_eq!(snap.backed_bytes, 0);
    }
}
