//! Shared GGUF multimodal projector (`mmproj`) metadata, embedding splice, and budget contract.
//!
//! Keeps vision and video contracts independent of model families, HTTP handlers, and accelerator
//! backends. Concrete media decoding and vision encoder kernels attach behind [`MmprojEncoder`]
//! in follow-up slices of `#174`.

use std::sync::Arc;

use crate::EngError;
use crate::digest::FastSha256;
use crate::family::gguf_model::expect_architecture;
use crate::family::mem::resource_ledger::{
    CommittedAllocation, LedgerReservation, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
    ResourceOwnerId, ResourceOwnerKind,
};
use crate::weights::{GgufHeader, MetaValue};

const CLIP_ARCH: &str = "clip";
const VISION_PREFIX: &str = "clip.vision";
const VISION_ATTN_PREFIX: &str = "clip.vision.attention";
const PROMPT_SPAN_DOMAIN_TAG: &[u8] = b"fifi.mmproj.prompt_span.v1\0";

/// Projector family declared by `clip.projector_type` in a GGUF `mmproj` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MmprojProjector {
    Clip,
    Qwen2Vl,
    Qwen25Vl,
    Siglip,
    Pixtral,
    Gemma3,
    Unknown(String),
}

impl MmprojProjector {
    /// Parses a `clip.projector_type` string into a typed projector tag.
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(EngError::Checkpoint(
                "clip: clip.projector_type is empty".to_owned(),
            ));
        }
        let parsed = match trimmed {
            "mlp" | "clip" | "ldp" | "ldpv2" => Self::Clip,
            "qwen2vl_merger" | "qwen2vl" => Self::Qwen2Vl,
            "qwen2.5vl_merger" | "qwen2.5vl" => Self::Qwen25Vl,
            "siglip" => Self::Siglip,
            "pixtral" => Self::Pixtral,
            "gemma3" => Self::Gemma3,
            other => Self::Unknown(other.to_owned()),
        };
        Ok(parsed)
    }

    /// Returns a stable human-readable projector name.
    pub(crate) fn label(&self) -> &str {
        match self {
            Self::Clip => "clip",
            Self::Qwen2Vl => "qwen2vl_merger",
            Self::Qwen25Vl => "qwen2.5vl_merger",
            Self::Siglip => "siglip",
            Self::Pixtral => "pixtral",
            Self::Gemma3 => "gemma3",
            Self::Unknown(name) => name.as_str(),
        }
    }
}

/// Validated geometry parsed from a GGUF `clip` vision encoder header.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VisionGeometry {
    pub(crate) image_size: usize,
    pub(crate) patch_size: usize,
    pub(crate) embedding_length: usize,
    pub(crate) feed_forward_length: usize,
    pub(crate) block_count: usize,
    pub(crate) head_count: usize,
    pub(crate) projection_dim: usize,
    pub(crate) layer_norm_epsilon: f32,
    pub(crate) spatial_merge_size: Option<usize>,
    pub(crate) temporal_patch_size: Option<usize>,
}

impl VisionGeometry {
    /// Number of patches along one spatial side of a square input image.
    pub(crate) fn patches_per_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Number of projected tokens produced for one square input image.
    pub(crate) fn tokens_per_image(&self) -> Result<usize, EngError> {
        let side = self.patches_per_side();
        let merged_side = match self.spatial_merge_size {
            Some(merge) => side / merge,
            None => side,
        };
        merged_side
            .checked_mul(merged_side)
            .ok_or_else(|| EngError::Checkpoint("clip: tokens_per_image overflows usize".into()))
    }
}

/// Tensor inventory summary verified against a GGUF `mmproj` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MmprojTensorInventory {
    pub(crate) patch_embed_name: String,
    pub(crate) block_count: usize,
    pub(crate) has_position_embed: bool,
    pub(crate) has_pre_ln: bool,
    pub(crate) has_post_ln: bool,
    pub(crate) projector_tensors: usize,
    pub(crate) total_tensors: usize,
    pub(crate) weight_bytes: u64,
}

/// Validated descriptor for one GGUF `mmproj` vision or video encoder file.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MmprojSpec {
    pub(crate) projector: MmprojProjector,
    pub(crate) geometry: VisionGeometry,
    pub(crate) inventory: MmprojTensorInventory,
    pub(crate) header_sha256: [u8; 32],
}

fn read_opt_positive_u32(header: &GgufHeader, key: &str) -> Result<Option<usize>, EngError> {
    match header.meta(key) {
        None => Ok(None),
        Some(MetaValue::U32(v)) if *v > 0 => Ok(Some(*v as usize)),
        Some(_) => Err(EngError::Checkpoint(format!(
            "clip: {key} is not a positive u32"
        ))),
    }
}

fn parse_vision_geometry(header: &GgufHeader) -> Result<VisionGeometry, EngError> {
    let image_size = header.meta_arch_nonzero_usize(VISION_PREFIX, "image_size")?;
    let patch_size = header.meta_arch_nonzero_usize(VISION_PREFIX, "patch_size")?;
    let embedding_length = header.meta_arch_nonzero_usize(VISION_PREFIX, "embedding_length")?;
    let feed_forward_length =
        header.meta_arch_nonzero_usize(VISION_PREFIX, "feed_forward_length")?;
    let block_count = header.meta_arch_nonzero_usize(VISION_PREFIX, "block_count")?;
    let head_count = header.meta_arch_nonzero_usize(VISION_ATTN_PREFIX, "head_count")?;
    let projection_dim = header.meta_arch_nonzero_usize(VISION_PREFIX, "projection_dim")?;
    let layer_norm_epsilon =
        header.meta_arch_positive_f32(VISION_ATTN_PREFIX, "layer_norm_epsilon")?;
    let spatial_merge_size = read_opt_positive_u32(header, "clip.vision.spatial_merge_size")?;
    let temporal_patch_size = read_opt_positive_u32(header, "clip.vision.temporal_patch_size")?;

    if !embedding_length.is_multiple_of(head_count) {
        return Err(EngError::Checkpoint(format!(
            "clip: embedding_length {embedding_length} is not divisible by head_count {head_count}"
        )));
    }
    if !image_size.is_multiple_of(patch_size) {
        return Err(EngError::Checkpoint(format!(
            "clip: image_size {image_size} is not divisible by patch_size {patch_size}"
        )));
    }
    if let Some(merge) = spatial_merge_size {
        let side = image_size / patch_size;
        if !side.is_multiple_of(merge) {
            return Err(EngError::Checkpoint(format!(
                "clip: patch grid side {side} is not divisible by spatial_merge_size {merge}"
            )));
        }
    }

    Ok(VisionGeometry {
        image_size,
        patch_size,
        embedding_length,
        feed_forward_length,
        block_count,
        head_count,
        projection_dim,
        layer_norm_epsilon,
        spatial_merge_size,
        temporal_patch_size,
    })
}

pub(crate) fn parse_block_index(name: &str) -> Result<Option<usize>, EngError> {
    let Some(rest) = name.strip_prefix("v.blk.") else {
        return Ok(None);
    };
    let Some((idx_str, _)) = rest.split_once('.') else {
        return Ok(None);
    };
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    let idx = idx_str.parse::<usize>().map_err(|_| {
        EngError::Checkpoint(format!("clip: block tensor {name} index overflows usize"))
    })?;
    Ok(Some(idx))
}

fn inventory_mmproj_tensors(
    header: &GgufHeader,
    block_count: usize,
) -> Result<MmprojTensorInventory, EngError> {
    let mut patch_embed_name: Option<String> = None;
    let mut seen_blocks = vec![false; block_count];
    let mut has_position_embed = false;
    let mut has_pre_ln = false;
    let mut has_post_ln = false;
    let mut projector_tensors = 0usize;
    let mut weight_bytes = 0u64;

    for tensor in header.tensors() {
        let name = tensor.name();
        weight_bytes = weight_bytes
            .checked_add(tensor.byte_len())
            .ok_or_else(|| EngError::Checkpoint("clip: tensor byte total overflows u64".into()))?;
        if patch_embed_name.is_none()
            && matches!(
                name,
                "v.patch_embd.weight" | "v.patch_embd.0.weight" | "v.patch_embd.0"
            )
        {
            patch_embed_name = Some(name.to_owned());
            continue;
        }
        if name.starts_with("v.position_embd.") {
            has_position_embed = true;
            continue;
        }
        if name.starts_with("v.pre_ln.") {
            has_pre_ln = true;
            continue;
        }
        if name.starts_with("v.post_ln.") {
            has_post_ln = true;
            continue;
        }
        if name.starts_with("mm.") {
            projector_tensors = projector_tensors.saturating_add(1);
            continue;
        }
        if let Some(idx) = parse_block_index(name)? {
            let Some(slot) = seen_blocks.get_mut(idx) else {
                return Err(EngError::Checkpoint(format!(
                    "clip: block tensor {name} index {idx} exceeds block_count {block_count}"
                )));
            };
            *slot = true;
        }
    }

    let patch_embed_name = patch_embed_name.ok_or_else(|| {
        EngError::Checkpoint("clip: missing patch embedding tensor v.patch_embd.weight".to_owned())
    })?;
    if let Some(missing) = seen_blocks.iter().position(|seen| !*seen) {
        return Err(EngError::Checkpoint(format!(
            "clip: missing vision block tensors for v.blk.{missing}.*"
        )));
    }
    if projector_tensors == 0 {
        return Err(EngError::Checkpoint(
            "clip: missing projector tensors with prefix mm.".to_owned(),
        ));
    }

    Ok(MmprojTensorInventory {
        patch_embed_name,
        block_count,
        has_position_embed,
        has_pre_ln,
        has_post_ln,
        projector_tensors,
        total_tensors: header.tensors().len(),
        weight_bytes,
    })
}

impl MmprojSpec {
    /// Parses and verifies a GGUF `clip` vision projector header fail-closed.
    pub(crate) fn from_header(header: &GgufHeader) -> Result<Self, EngError> {
        expect_architecture(header, CLIP_ARCH, EngError::Checkpoint)?;
        if !matches!(
            header.meta("clip.has_vision_encoder"),
            Some(MetaValue::Bool(true))
        ) {
            return Err(EngError::Checkpoint(
                "clip: clip.has_vision_encoder must be true".to_owned(),
            ));
        }
        let projector_raw = match header.meta("clip.projector_type") {
            Some(MetaValue::String(s)) => s.as_str(),
            _ => {
                return Err(EngError::Checkpoint(
                    "clip: clip.projector_type is missing or not a string".to_owned(),
                ));
            }
        };
        let projector = MmprojProjector::parse(projector_raw)?;
        let geometry = parse_vision_geometry(header)?;
        let inventory = inventory_mmproj_tensors(header, geometry.block_count)?;
        Ok(Self {
            projector,
            geometry,
            inventory,
            header_sha256: header.header_sha256(),
        })
    }

    /// Verifies that the projector output width matches the text trunk hidden width.
    pub(crate) fn validate_text_hidden(&self, text_hidden: usize) -> Result<(), EngError> {
        if self.geometry.projection_dim != text_hidden {
            return Err(EngError::Checkpoint(format!(
                "clip: projection_dim {} does not match text hidden width {text_hidden}",
                self.geometry.projection_dim
            )));
        }
        Ok(())
    }
}

/// Supported media input modalities for multimodal encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MediaModality {
    Image,
    Video,
}

impl MediaModality {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }
}

/// Precomputed projected visual embedding rows ready to splice into a text trunk.
///
/// `grid` stores the post-merge `(t, h, w)` token grid shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EncodedMedia {
    rows: Vec<f32>,
    n_rows: usize,
    row_width: usize,
    grid: (usize, usize, usize),
    content_digest: [u8; 32],
}

impl EncodedMedia {
    /// Verifies shape, finiteness, and non-zero media digest before constructing encoded rows.
    pub(crate) fn new(
        rows: Vec<f32>,
        n_rows: usize,
        row_width: usize,
        grid: (usize, usize, usize),
        content_digest: [u8; 32],
    ) -> Result<Self, EngError> {
        if n_rows == 0 || row_width == 0 {
            return Err(EngError::BadRequest(
                "mmproj: encoded media requires positive n_rows and row_width".to_owned(),
            ));
        }
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Err(EngError::BadRequest(
                "mmproj: encoded media requires positive (t, h, w) grid dimensions".to_owned(),
            ));
        }
        let expected = n_rows
            .checked_mul(row_width)
            .ok_or_else(|| EngError::BadRequest("mmproj: encoded media size overflow".into()))?;
        if rows.len() != expected {
            return Err(EngError::BadRequest(format!(
                "mmproj: encoded media row length {} does not match {expected}",
                rows.len()
            )));
        }
        if content_digest == [0u8; 32] {
            return Err(EngError::BadRequest(
                "mmproj: encoded media requires a non-zero content digest".to_owned(),
            ));
        }
        if let Some((idx, &val)) = rows.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngError::BadRequest(format!(
                "mmproj: encoded media contains non-finite value {val} at element {idx}"
            )));
        }
        Ok(Self {
            rows,
            n_rows,
            row_width,
            grid,
            content_digest,
        })
    }

    pub(crate) fn rows(&self) -> &[f32] {
        &self.rows
    }

    pub(crate) fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub(crate) fn row_width(&self) -> usize {
        self.row_width
    }

    pub(crate) fn grid(&self) -> (usize, usize, usize) {
        self.grid
    }

    pub(crate) fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
}

/// One contiguous span of token IDs or precomputed multimodal embedding rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PromptSpan<'a> {
    Tokens(&'a [u32]),
    Embeds {
        rows: &'a [f32],
        n_rows: usize,
        row_width: usize,
        content_digest: [u8; 32],
    },
}

impl<'a> PromptSpan<'a> {
    /// Builds an embedded media span from a verified [`EncodedMedia`] value.
    pub(crate) fn from_encoded(media: &'a EncodedMedia) -> Self {
        Self::Embeds {
            rows: media.rows(),
            n_rows: media.n_rows(),
            row_width: media.row_width(),
            content_digest: media.content_digest(),
        }
    }
}

/// Computes a domain-separated SHA-256 cache key digest over mixed token and media spans.
///
/// Requires a non-zero `content_digest` on each embedded media span so prefix caches never
/// collide across distinct media with shared placeholder IDs. Callers must also bind
/// `MmprojSpec.header_sha256` in higher-level cache keys so distinct projector weights do not
/// collide on identical media bytes.
pub(crate) fn prompt_span_cache_key_digest(spans: &[PromptSpan<'_>]) -> Result<[u8; 32], EngError> {
    let mut hasher = FastSha256::new();
    hasher.update(PROMPT_SPAN_DOMAIN_TAG);
    hasher.update(&(spans.len() as u64).to_le_bytes());
    for span in spans {
        match *span {
            PromptSpan::Tokens(tokens) => {
                hasher.update(&[0u8]);
                hasher.update(&(tokens.len() as u64).to_le_bytes());
                for &tok in tokens {
                    hasher.update(&tok.to_le_bytes());
                }
            }
            PromptSpan::Embeds {
                rows,
                n_rows,
                row_width,
                content_digest,
            } => {
                let expected = n_rows.checked_mul(row_width).ok_or_else(|| {
                    EngError::BadRequest("mmproj: prompt span embed size overflow".into())
                })?;
                if n_rows == 0 || row_width == 0 || rows.len() != expected {
                    return Err(EngError::BadRequest(format!(
                        "mmproj: prompt span embed length {} does not match {n_rows}x{row_width}",
                        rows.len()
                    )));
                }
                if content_digest == [0u8; 32] {
                    return Err(EngError::BadRequest(
                        "mmproj: prompt span embed requires a non-zero content digest".to_owned(),
                    ));
                }
                hasher.update(&[1u8]);
                hasher.update(&(n_rows as u64).to_le_bytes());
                hasher.update(&(row_width as u64).to_le_bytes());
                hasher.update(&content_digest);
            }
        }
    }
    Ok(hasher.finalize())
}

/// Active RAII reservations for one multimodal projector under [`ResourceLedger`].
pub(crate) struct MmprojReservation {
    weights: Option<LedgerReservation>,
    workspace: Option<LedgerReservation>,
}

/// Committed allocations for one multimodal projector under [`ResourceLedger`].
pub(crate) struct MmprojCommitted {
    pub(crate) weights: Option<CommittedAllocation>,
    pub(crate) workspace: Option<CommittedAllocation>,
}

impl MmprojReservation {
    /// Transitions active weight and workspace reservations to committed allocations.
    pub(crate) fn commit(self) -> MmprojCommitted {
        MmprojCommitted {
            weights: self.weights.map(LedgerReservation::commit),
            workspace: self.workspace.map(LedgerReservation::commit),
        }
    }
}

/// Registers a multimodal projector owner with the authoritative [`ResourceLedger`].
pub(crate) fn register_mmproj_owner(ledger: &ResourceLedger, label: &str) -> ResourceOwnerId {
    ledger.register_owner(ResourceOwnerKind::VisionEncoder, label)
}

/// Reserves multimodal projector weight and optional workspace bytes in [`ResourceLedger`].
pub(crate) fn reserve_mmproj_budget(
    ledger: &Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    weight_bytes: u64,
    workspace_bytes: u64,
) -> Result<MmprojReservation, EngError> {
    if weight_bytes == 0 && workspace_bytes == 0 {
        return Err(EngError::BadRequest(
            "mmproj: budget reservation requires positive weight or workspace bytes".to_owned(),
        ));
    }
    let weights = if weight_bytes > 0 {
        Some(
            ledger
                .try_reserve(owner, domain, ResourceCategory::DenseWeights, weight_bytes)
                .map_err(|err| {
                    EngError::MemoryPlan(format!(
                        "mmproj: failed to reserve {weight_bytes} B weights: {}",
                        err.reason
                    ))
                })?,
        )
    } else {
        None
    };
    let workspace = if workspace_bytes > 0 {
        Some(
            ledger
                .try_reserve(
                    owner,
                    domain,
                    ResourceCategory::ExecutionWorkspace,
                    workspace_bytes,
                )
                .map_err(|err| {
                    EngError::MemoryPlan(format!(
                        "mmproj: failed to reserve {workspace_bytes} B workspace: {}",
                        err.reason
                    ))
                })?,
        )
    } else {
        None
    };
    Ok(MmprojReservation { weights, workspace })
}

/// Backend-agnostic multimodal encoder interface shared across model families.
pub(crate) trait MmprojEncoder {
    /// Encodes one raw image or video payload into projected rows matching `spec`.
    fn encode(
        &self,
        spec: &MmprojSpec,
        modality: MediaModality,
        payload: &[u8],
    ) -> Result<EncodedMedia, EngError>;
}

/// Fail-closed CPU reference placeholder until media decoding and ViT execution land.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CpuReferenceMmprojEncoder;

impl MmprojEncoder for CpuReferenceMmprojEncoder {
    fn encode(
        &self,
        spec: &MmprojSpec,
        modality: MediaModality,
        payload: &[u8],
    ) -> Result<EncodedMedia, EngError> {
        let _ = payload;
        Err(EngError::BadRequest(format!(
            "mmproj: CPU reference encoder does not yet execute projector '{}' for {} input (#174)",
            spec.projector.label(),
            modality.label()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::HostFacts;

    const GIB: u64 = 1024 * 1024 * 1024;

    enum KvVal<'a> {
        Str(&'a str),
        U32(u32),
        F32(f32),
        Bool(bool),
    }

    fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_header(kvs: &[(&str, KvVal<'_>)], tensors: &[(&str, &[u64], u32)]) -> GgufHeader {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, val) in kvs {
            push_gguf_str(&mut bytes, key);
            match *val {
                KvVal::U32(v) => {
                    bytes.extend_from_slice(&4u32.to_le_bytes());
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::F32(v) => {
                    bytes.extend_from_slice(&6u32.to_le_bytes());
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::Bool(v) => {
                    bytes.extend_from_slice(&7u32.to_le_bytes());
                    bytes.push(u8::from(v));
                }
                KvVal::Str(s) => {
                    bytes.extend_from_slice(&8u32.to_le_bytes());
                    push_gguf_str(&mut bytes, s);
                }
            }
        }
        let mut offset = 0u64;
        let mut payload = 0u64;
        for (name, dims, ggml_type) in tensors {
            push_gguf_str(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            let mut elems = 1u64;
            for &d in *dims {
                bytes.extend_from_slice(&d.to_le_bytes());
                elems = elems.checked_mul(d).expect("dims mul");
            }
            bytes.extend_from_slice(&ggml_type.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
            let t_bytes = elems * 4;
            let aligned = t_bytes.next_multiple_of(32);
            offset += aligned;
            payload = offset;
        }
        let data_start = (bytes.len() as u64).next_multiple_of(32);
        let file_len = data_start + payload;
        GgufHeader::from_bytes(&bytes, file_len, 1024 * 1024).expect("synthetic clip header")
    }

    fn valid_clip_kvs() -> Vec<(&'static str, KvVal<'static>)> {
        vec![
            ("general.architecture", KvVal::Str("clip")),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.projector_type", KvVal::Str("qwen2.5vl_merger")),
            ("clip.vision.image_size", KvVal::U32(56)),
            ("clip.vision.patch_size", KvVal::U32(14)),
            ("clip.vision.embedding_length", KvVal::U32(64)),
            ("clip.vision.feed_forward_length", KvVal::U32(128)),
            ("clip.vision.block_count", KvVal::U32(2)),
            ("clip.vision.attention.head_count", KvVal::U32(4)),
            ("clip.vision.projection_dim", KvVal::U32(32)),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
            ("clip.vision.spatial_merge_size", KvVal::U32(2)),
        ]
    }

    fn valid_clip_tensors() -> Vec<(&'static str, &'static [u64], u32)> {
        vec![
            ("v.patch_embd.weight", &[14, 14, 3, 64], 0),
            ("v.position_embd.weight", &[16, 64], 0),
            ("v.pre_ln.weight", &[64], 0),
            ("v.blk.0.attn_qkv.weight", &[64, 192], 0),
            ("v.blk.1.attn_qkv.weight", &[64, 192], 0),
            ("v.post_ln.weight", &[64], 0),
            ("mm.0.weight", &[64, 32], 0),
        ]
    }

    #[test]
    fn mmproj_spec_parses_valid_header_and_checks_text_hidden() {
        let header = build_gguf_header(&valid_clip_kvs(), &valid_clip_tensors());
        let spec = MmprojSpec::from_header(&header).expect("valid spec");
        assert_eq!(spec.projector, MmprojProjector::Qwen25Vl);
        assert_eq!(spec.geometry.patches_per_side(), 4);
        assert_eq!(spec.geometry.tokens_per_image().expect("tokens"), 4);
        assert_eq!(spec.inventory.patch_embed_name, "v.patch_embd.weight");
        assert_eq!(spec.inventory.block_count, 2);
        assert_eq!(spec.inventory.projector_tensors, 1);
        assert!(spec.inventory.has_position_embed);
        assert!(spec.inventory.has_pre_ln);
        assert!(spec.inventory.has_post_ln);
        assert!(spec.inventory.weight_bytes > 0);
        assert!(spec.validate_text_hidden(32).is_ok());
        assert!(spec.validate_text_hidden(64).is_err());
    }

    #[test]
    fn mmproj_spec_rejects_malformed_headers_fail_closed() {
        let mut wrong_arch = valid_clip_kvs();
        wrong_arch[0] = ("general.architecture", KvVal::Str("llama"));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&wrong_arch, &valid_clip_tensors()))
                .is_err()
        );

        let mut no_vision = valid_clip_kvs();
        no_vision[1] = ("clip.has_vision_encoder", KvVal::Bool(false));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&no_vision, &valid_clip_tensors())).is_err()
        );

        let mut bad_heads = valid_clip_kvs();
        bad_heads[8] = ("clip.vision.attention.head_count", KvVal::U32(3));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&bad_heads, &valid_clip_tensors())).is_err()
        );

        let mut bad_patch = valid_clip_kvs();
        bad_patch[4] = ("clip.vision.patch_size", KvVal::U32(15));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&bad_patch, &valid_clip_tensors())).is_err()
        );

        let mut missing_block = valid_clip_tensors();
        missing_block.retain(|(name, _, _)| !name.starts_with("v.blk.1."));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&valid_clip_kvs(), &missing_block)).is_err()
        );

        let mut missing_mm = valid_clip_tensors();
        missing_mm.retain(|(name, _, _)| !name.starts_with("mm."));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&valid_clip_kvs(), &missing_mm)).is_err()
        );

        let mut extra_block = valid_clip_tensors();
        extra_block.push(("v.blk.2.attn_qkv.weight", &[64, 192], 0));
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&valid_clip_kvs(), &extra_block)).is_err()
        );

        let mut non_canonical = valid_clip_tensors();
        non_canonical[3] = ("v.blk.+0.attn_qkv.weight", &[64, 192], 0);
        assert!(
            MmprojSpec::from_header(&build_gguf_header(&valid_clip_kvs(), &non_canonical)).is_err()
        );
    }

    #[test]
    fn encoded_media_and_prompt_span_digest_prevent_placeholder_collisions() {
        let rows = vec![1.0f32, 2.0, 3.0, 4.0];
        let digest_a = [0xAAu8; 32];
        let digest_b = [0xBBu8; 32];
        let media = EncodedMedia::new(rows.clone(), 2, 2, (1, 1, 2), digest_a).expect("media");
        assert_eq!(media.n_rows(), 2);
        assert_eq!(media.row_width(), 2);
        assert_eq!(media.grid(), (1, 1, 2));
        assert_eq!(media.content_digest(), digest_a);

        assert!(EncodedMedia::new(rows.clone(), 2, 2, (1, 1, 2), [0u8; 32]).is_err());
        assert!(
            EncodedMedia::new(vec![1.0, f32::NAN, 3.0, 4.0], 2, 2, (1, 1, 2), digest_a).is_err()
        );
        assert!(EncodedMedia::new(vec![1.0, 2.0], 2, 2, (1, 1, 2), digest_a).is_err());

        let prefix = [10u32, 11];
        let suffix = [12u32, 13];
        let key_a = prompt_span_cache_key_digest(&[
            PromptSpan::Tokens(&prefix),
            PromptSpan::from_encoded(&media),
            PromptSpan::Tokens(&suffix),
        ])
        .expect("key a");
        let key_b = prompt_span_cache_key_digest(&[
            PromptSpan::Tokens(&prefix),
            PromptSpan::Embeds {
                rows: &rows,
                n_rows: 2,
                row_width: 2,
                content_digest: digest_b,
            },
            PromptSpan::Tokens(&suffix),
        ])
        .expect("key b");
        assert_ne!(key_a, key_b);
        assert!(
            prompt_span_cache_key_digest(&[PromptSpan::Embeds {
                rows: &rows,
                n_rows: 2,
                row_width: 2,
                content_digest: [0u8; 32],
            }])
            .is_err()
        );
    }

    #[test]
    fn resource_ledger_vision_encoder_owner_reserves_commits_and_releases() {
        let facts = HostFacts::from_meminfo(
            "mmproj test",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (16 * GIB) >> 10,
                (12 * GIB) >> 10
            ),
            None,
        )
        .expect("meminfo");
        let ledger = Arc::new(ResourceLedger::from_host_facts(&facts, 8 * GIB, 4 * GIB, 0));
        let owner = register_mmproj_owner(&ledger, "mmproj-test");
        let snap0 = ledger.owner_snapshot(owner).expect("owner snapshot");
        assert_eq!(snap0.kind, Some(ResourceOwnerKind::VisionEncoder));

        let res = reserve_mmproj_budget(
            &ledger,
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            256 * 1024 * 1024,
            64 * 1024 * 1024,
        )
        .expect("reserve fits");
        let snap_res = ledger.owner_snapshot(owner).expect("reserved snapshot");
        assert_eq!(snap_res.reserved_credits_bytes, 320 * 1024 * 1024);

        drop(res);
        let snap_drop = ledger.owner_snapshot(owner).expect("dropped snapshot");
        assert_eq!(snap_drop.reserved_credits_bytes, 0);

        let committed = reserve_mmproj_budget(
            &ledger,
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            128 * 1024 * 1024,
            32 * 1024 * 1024,
        )
        .expect("reserve for commit")
        .commit();
        let snap_com = ledger.owner_snapshot(owner).expect("committed snapshot");
        assert_eq!(snap_com.backed_bytes, 160 * 1024 * 1024);
        drop(committed);

        assert!(
            reserve_mmproj_budget(
                &ledger,
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                8 * GIB,
                0,
            )
            .is_err()
        );

        assert!(
            reserve_mmproj_budget(
                &ledger,
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                256 * 1024 * 1024,
                8 * GIB,
            )
            .is_err()
        );
        let snap_rollback = ledger.owner_snapshot(owner).expect("rollback snapshot");
        assert_eq!(snap_rollback.reserved_credits_bytes, 0);
    }

    #[test]
    fn cpu_reference_mmproj_encoder_refuses_unimplemented_projector_fail_closed() {
        let header = build_gguf_header(&valid_clip_kvs(), &valid_clip_tensors());
        let spec = MmprojSpec::from_header(&header).expect("valid spec");
        let enc = CpuReferenceMmprojEncoder;
        let err = enc
            .encode(&spec, MediaModality::Video, b"stub")
            .expect_err("must fail closed");
        let msg = err.describe();
        assert!(msg.contains("qwen2.5vl_merger"), "msg={msg}");
        assert!(msg.contains("video"), "msg={msg}");
    }
}
