//! Shared GGUF multimodal projector (`mmproj`) metadata, embedding splice, and budget contract.
//!
//! Keeps vision and video contracts independent of model families, HTTP handlers, and accelerator
//! backends. Concrete media decoding and vision encoder kernels attach behind [`MmprojEncoder`]
//! in follow-up slices of `#174`.

use std::sync::Arc;

use crate::EngError;
use crate::digest::FastSha256;
use crate::family::gguf_model::expect_architecture;
use crate::family::media_input::{
    FrameSource, ImageFrameSequence, MAX_VIDEO_PREPROCESS_BYTES, MediaCapability, MediaContentPart,
    MediaLimits, decode_image_bytes, precheck_image_bytes,
};
use crate::family::mem::resource_ledger::{
    CommittedAllocation, LedgerReservation, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
    ResourceOwnerId, ResourceOwnerKind,
};
use crate::family::session::TokenStepper;
use crate::weights::{GgufHeader, MetaValue};

const CLIP_ARCH: &str = "clip";
const VISION_PREFIX: &str = "clip.vision";
const VISION_ATTN_PREFIX: &str = "clip.vision.attention";
const PROMPT_SPAN_DOMAIN_TAG: &[u8] = b"fifi.mmproj.prompt_span.v1\0";
const PROMPT_SPAN_MMPROJ_DOMAIN_TAG: &[u8] = b"fifi.mmproj.prompt_span_with_mmproj.v1\0";

/// Projector family declared by `clip.projector_type` or `clip.vision.projector_type`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MmprojProjector {
    Clip,
    Qwen2Vl,
    Qwen25Vl,
    Siglip,
    Pixtral,
    Gemma3,
    MuseGlimmer,
    MuseGlimmer15,
    Unknown(String),
}

impl MmprojProjector {
    /// Parses a projector type string into a typed projector tag.
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(EngError::Checkpoint(
                "clip: projector type is empty".to_owned(),
            ));
        }
        let parsed = match trimmed {
            "mlp" | "clip" | "ldp" | "ldpv2" => Self::Clip,
            "qwen2vl_merger" | "qwen2vl" => Self::Qwen2Vl,
            "qwen2.5vl_merger" | "qwen2.5vl" => Self::Qwen25Vl,
            "siglip" => Self::Siglip,
            "pixtral" => Self::Pixtral,
            "gemma3" => Self::Gemma3,
            "muse-glimmer" => Self::MuseGlimmer,
            "muse-glimmer-1.5" => Self::MuseGlimmer15,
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
            Self::MuseGlimmer => "muse-glimmer",
            Self::MuseGlimmer15 => "muse-glimmer-1.5",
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

fn read_projector_type(header: &GgufHeader) -> Result<&str, EngError> {
    let primary = match header.meta("clip.projector_type") {
        None => None,
        Some(MetaValue::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(EngError::Checkpoint(
                "clip: clip.projector_type is not a string".to_owned(),
            ));
        }
    };
    let vision = match header.meta("clip.vision.projector_type") {
        None => None,
        Some(MetaValue::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(EngError::Checkpoint(
                "clip: clip.vision.projector_type is not a string".to_owned(),
            ));
        }
    };
    match (primary, vision) {
        (Some(p), Some(v)) if p.trim() != v.trim() => Err(EngError::Checkpoint(format!(
            "clip: conflicting clip.projector_type '{p}' and clip.vision.projector_type '{v}'"
        ))),
        (Some(p), _) => Ok(p),
        (None, Some(v)) => Ok(v),
        (None, None) => Err(EngError::Checkpoint(
            "clip: missing clip.projector_type or clip.vision.projector_type".to_owned(),
        )),
    }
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
        let projector_raw = read_projector_type(header)?;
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

    /// Derives accepted modalities from projector type and temporal patch geometry.
    pub(crate) fn media_capability(&self) -> MediaCapability {
        let accepts_video = self.geometry.temporal_patch_size.is_some_and(|t| t > 1)
            || matches!(
                self.projector,
                MmprojProjector::Qwen2Vl
                    | MmprojProjector::Qwen25Vl
                    | MmprojProjector::MuseGlimmer
                    | MmprojProjector::MuseGlimmer15
            );
        MediaCapability {
            accepts_images: true,
            accepts_video,
        }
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
                validate_embed_header(rows, n_rows, row_width, content_digest)?;
                hasher.update(&[1u8]);
                hasher.update(&(n_rows as u64).to_le_bytes());
                hasher.update(&(row_width as u64).to_le_bytes());
                hasher.update(&content_digest);
            }
        }
    }
    Ok(hasher.finalize())
}

/// Summary returned by [`feed_prompt_spans`] after splicing token and media spans into a stepper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptSpanFeedSummary {
    pub(crate) total_rows: usize,
    pub(crate) token_rows: usize,
    pub(crate) embed_rows: usize,
    pub(crate) has_embeds: bool,
    pub(crate) prefix_cache_key: Option<[u8; 32]>,
    pub(crate) allow_token_only_prefix_reuse: bool,
}

/// Computes a domain-separated cache key digest binding mixed prompt spans to an optional projector
/// header SHA-256 so distinct projectors never collide on identical media bytes.
pub(crate) fn prompt_span_cache_key_with_mmproj(
    spans: &[PromptSpan<'_>],
    mmproj_header_sha256: Option<[u8; 32]>,
) -> Result<[u8; 32], EngError> {
    if mmproj_header_sha256 == Some([0u8; 32]) {
        return Err(EngError::BadRequest(
            "mmproj: projector header digest must be non-zero when supplied".to_owned(),
        ));
    }
    let span_digest = prompt_span_cache_key_digest(spans)?;
    let mut hasher = FastSha256::new();
    hasher.update(PROMPT_SPAN_MMPROJ_DOMAIN_TAG);
    match mmproj_header_sha256 {
        Some(sha) => {
            hasher.update(&[1u8]);
            hasher.update(&sha);
        }
        None => {
            hasher.update(&[0u8]);
        }
    }
    hasher.update(&span_digest);
    Ok(hasher.finalize())
}

fn validate_embed_header(
    rows: &[f32],
    n_rows: usize,
    row_width: usize,
    content_digest: [u8; 32],
) -> Result<(), EngError> {
    let expected = n_rows
        .checked_mul(row_width)
        .ok_or_else(|| EngError::BadRequest("mmproj: prompt span embed size overflow".into()))?;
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
    Ok(())
}

fn validate_embed_span(
    rows: &[f32],
    n_rows: usize,
    row_width: usize,
    content_digest: [u8; 32],
) -> Result<(), EngError> {
    validate_embed_header(rows, n_rows, row_width, content_digest)?;
    if let Some((idx, &val)) = rows.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(EngError::BadRequest(format!(
            "mmproj: prompt span embed contains non-finite value {val} at element {idx}"
        )));
    }
    Ok(())
}

/// Verifies all spans, digests, finite elements, and stepper support first.
///
/// Pre-verification failures leave `stepper` unchanged. Runtime backend failures during the feed
/// loop can leave earlier spans fed. With `allow_token_only_prefix_reuse == false`, callers
/// disable token-ID-only prefix reuse and key reuse on `prefix_cache_key`.
pub(crate) fn feed_prompt_spans(
    stepper: &mut impl TokenStepper,
    spans: &[PromptSpan<'_>],
    mmproj_header_sha256: Option<[u8; 32]>,
) -> Result<PromptSpanFeedSummary, EngError> {
    let mut token_rows = 0usize;
    let mut embed_rows = 0usize;
    let mut has_embeds = false;
    for span in spans {
        match *span {
            PromptSpan::Tokens(tokens) => {
                token_rows = token_rows.checked_add(tokens.len()).ok_or_else(|| {
                    EngError::BadRequest("mmproj: prompt span token count overflow".into())
                })?;
            }
            PromptSpan::Embeds {
                rows,
                n_rows,
                row_width,
                content_digest,
            } => {
                validate_embed_span(rows, n_rows, row_width, content_digest)?;
                has_embeds = true;
                embed_rows = embed_rows.checked_add(n_rows).ok_or_else(|| {
                    EngError::BadRequest("mmproj: prompt span embed count overflow".into())
                })?;
            }
        }
    }
    let total_rows = token_rows
        .checked_add(embed_rows)
        .ok_or_else(|| EngError::BadRequest("mmproj: prompt span total row overflow".into()))?;
    let prefix_cache_key = if has_embeds {
        if !stepper.supports_embed_rows() {
            return Err(EngError::BadRequest(format!(
                "{}: stepper does not support precomputed embedding rows",
                stepper_operation_label(stepper)
            )));
        }
        Some(prompt_span_cache_key_with_mmproj(
            spans,
            mmproj_header_sha256,
        )?)
    } else {
        None
    };
    for span in spans {
        match *span {
            PromptSpan::Tokens(tokens) => {
                if !tokens.is_empty() {
                    stepper.feed_rows(tokens)?;
                }
            }
            PromptSpan::Embeds {
                rows, row_width, ..
            } => {
                stepper.feed_embed_rows(rows, row_width)?;
            }
        }
    }
    Ok(PromptSpanFeedSummary {
        total_rows,
        token_rows,
        embed_rows,
        has_embeds,
        prefix_cache_key,
        allow_token_only_prefix_reuse: !has_embeds,
    })
}

fn stepper_operation_label<S: TokenStepper>(_: &S) -> &'static str {
    S::OPERATION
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

    /// Encodes one decoded video frame sequence into projected rows matching `spec`.
    fn encode_video_frames(
        &self,
        spec: &MmprojSpec,
        source: &dyn FrameSource,
    ) -> Result<EncodedMedia, EngError> {
        let _ = source;
        Err(EngError::BadRequest(format!(
            "mmproj: encoder does not support video frame sequences for projector '{}'",
            spec.projector.label()
        )))
    }
}

/// Family-supplied delimiter token strings placed around encoded image or video spans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MediaBoundaryNames<'a> {
    pub(crate) image_start: Option<&'a str>,
    pub(crate) image_end: Option<&'a str>,
    pub(crate) video_start: Option<&'a str>,
    pub(crate) video_end: Option<&'a str>,
}

/// Family-supplied delimiter tokens placed around each encoded image or video span.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MediaBoundaryTokens {
    pub(crate) image_start: Vec<u32>,
    pub(crate) image_end: Vec<u32>,
    pub(crate) video_start: Vec<u32>,
    pub(crate) video_end: Vec<u32>,
}

fn resolve_required_boundary_token<F>(
    field: &str,
    name: Option<&str>,
    lookup: &mut F,
) -> Result<Vec<u32>, EngError>
where
    F: FnMut(&str) -> Option<u32>,
{
    let token = name.filter(|s| !s.is_empty()).ok_or_else(|| {
        EngError::BadRequest(format!("mmproj: missing boundary token name '{field}'"))
    })?;
    let id = lookup(token).ok_or_else(|| {
        EngError::BadRequest(format!(
            "mmproj: boundary token '{token}' for '{field}' is absent from vocabulary"
        ))
    })?;
    Ok(vec![id])
}

impl MediaBoundaryTokens {
    /// Resolves required delimiter tokens for each modality accepted by `capability`.
    ///
    /// Returns `BadRequest` for missing names or unmapped tokens on an accepted modality.
    pub(crate) fn resolve_with<F>(
        names: &MediaBoundaryNames<'_>,
        capability: MediaCapability,
        mut lookup: F,
    ) -> Result<Self, EngError>
    where
        F: FnMut(&str) -> Option<u32>,
    {
        let (image_start, image_end) = if capability.accepts_images {
            (
                resolve_required_boundary_token("image_start", names.image_start, &mut lookup)?,
                resolve_required_boundary_token("image_end", names.image_end, &mut lookup)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let (video_start, video_end) = if capability.accepts_video {
            (
                resolve_required_boundary_token("video_start", names.video_start, &mut lookup)?,
                resolve_required_boundary_token("video_end", names.video_end, &mut lookup)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            image_start,
            image_end,
            video_start,
            video_end,
        })
    }
}

/// One owned contiguous span of token IDs or encoded multimodal embedding rows.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OwnedPromptSpan {
    Tokens(Vec<u32>),
    Embeds(EncodedMedia),
}

/// Verified sequence of token and media spans ready to splice into a [`TokenStepper`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AssembledPromptSpans {
    pub(crate) spans: Vec<OwnedPromptSpan>,
    pub(crate) mmproj_header_sha256: Option<[u8; 32]>,
    pub(crate) image_count: usize,
    pub(crate) video_count: usize,
}

impl AssembledPromptSpans {
    /// Borrows owned spans as [`PromptSpan`] slices for feeding or cache-key hashing.
    pub(crate) fn as_spans(&self) -> Vec<PromptSpan<'_>> {
        self.spans
            .iter()
            .map(|span| match span {
                OwnedPromptSpan::Tokens(tokens) => PromptSpan::Tokens(tokens),
                OwnedPromptSpan::Embeds(media) => PromptSpan::from_encoded(media),
            })
            .collect()
    }

    /// Reports whether at least one encoded image or video span is present.
    pub(crate) fn has_media(&self) -> bool {
        self.image_count > 0 || self.video_count > 0
    }

    /// Splices the assembled spans into `stepper` using [`feed_prompt_spans`].
    pub(crate) fn feed_into(
        &self,
        stepper: &mut impl TokenStepper,
    ) -> Result<PromptSpanFeedSummary, EngError> {
        let borrowed = self.as_spans();
        feed_prompt_spans(stepper, &borrowed, self.mmproj_header_sha256)
    }
}

fn push_tokens(spans: &mut Vec<OwnedPromptSpan>, tokens: &[u32]) {
    if tokens.is_empty() {
        return;
    }
    if let Some(OwnedPromptSpan::Tokens(existing)) = spans.last_mut() {
        existing.extend_from_slice(tokens);
    } else {
        spans.push(OwnedPromptSpan::Tokens(tokens.to_vec()));
    }
}

fn check_video_decoded_rgb_budget(
    idx: usize,
    acc: &mut u64,
    frame_rgb_bytes: u64,
    max_bytes: u64,
) -> Result<(), EngError> {
    let next = acc.checked_add(frame_rgb_bytes).ok_or_else(|| {
        EngError::BadRequest(format!(
            "content[{idx}].video_frames cumulative decoded RGB byte size overflows"
        ))
    })?;
    if next > max_bytes {
        return Err(EngError::BadRequest(format!(
            "content[{idx}].video_frames cumulative decoded RGB size {next} bytes exceeds limit {max_bytes} bytes"
        )));
    }
    *acc = next;
    Ok(())
}

fn precheck_multimodal_parts(
    parts: &[MediaContentPart],
    capability: MediaCapability,
    limits: &MediaLimits,
    has_spec: bool,
    has_encoder: bool,
) -> Result<(), EngError> {
    for (idx, part) in parts.iter().enumerate() {
        match part {
            MediaContentPart::Text(_) => {}
            MediaContentPart::Image(uri) => {
                if !capability.accepts_images {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}]: model endpoint does not accept image inputs"
                    )));
                }
                let _ = precheck_image_bytes(uri.mime, &uri.bytes, limits)?;
                if !has_spec || !has_encoder {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}]: image input requires a loaded mmproj spec and encoder"
                    )));
                }
            }
            MediaContentPart::VideoFrames(frames) => {
                if !capability.accepts_video {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}]: model endpoint does not accept video inputs"
                    )));
                }
                if frames.is_empty() {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}].video_frames must not be empty"
                    )));
                }
                if frames.len() > limits.max_frames {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}].video_frames length {} exceeds limit {}",
                        frames.len(),
                        limits.max_frames
                    )));
                }
                let mut video_rgb_bytes = 0u64;
                for frame in frames {
                    let frame_rgb_bytes = precheck_image_bytes(frame.mime, &frame.bytes, limits)?;
                    check_video_decoded_rgb_budget(
                        idx,
                        &mut video_rgb_bytes,
                        frame_rgb_bytes,
                        MAX_VIDEO_PREPROCESS_BYTES,
                    )?;
                }
                if !has_spec || !has_encoder {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}]: video input requires a loaded mmproj spec and encoder"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn verify_encoded_width(encoded: &EncodedMedia, spec: &MmprojSpec) -> Result<(), EngError> {
    let expected = spec.geometry.projection_dim;
    if encoded.row_width() != expected {
        return Err(EngError::BadRequest(format!(
            "mmproj: encoded row_width {} does not match projection_dim {expected}",
            encoded.row_width()
        )));
    }
    Ok(())
}

/// Validates multimodal parts upfront, tokenizes text, encodes media, and inserts boundary tokens.
///
/// Precheck failures return before invoking `tokenize` or `encoder`.
pub(crate) fn assemble_prompt_spans<F>(
    parts: &[MediaContentPart],
    capability: MediaCapability,
    limits: &MediaLimits,
    spec: Option<&MmprojSpec>,
    encoder: Option<&dyn MmprojEncoder>,
    boundaries: &MediaBoundaryTokens,
    mut tokenize: F,
) -> Result<AssembledPromptSpans, EngError>
where
    F: FnMut(&str) -> Result<Vec<u32>, EngError>,
{
    limits.validate()?;
    precheck_multimodal_parts(parts, capability, limits, spec.is_some(), encoder.is_some())?;
    let mut spans = Vec::new();
    let mut image_count = 0usize;
    let mut video_count = 0usize;
    for part in parts {
        match part {
            MediaContentPart::Text(text) => push_tokens(&mut spans, &tokenize(text)?),
            MediaContentPart::Image(uri) => {
                let spec = spec.expect("prechecked media spec");
                let encoder = encoder.expect("prechecked media encoder");
                let encoded = encoder.encode(spec, MediaModality::Image, &uri.bytes)?;
                verify_encoded_width(&encoded, spec)?;
                push_tokens(&mut spans, &boundaries.image_start);
                spans.push(OwnedPromptSpan::Embeds(encoded));
                push_tokens(&mut spans, &boundaries.image_end);
                image_count = image_count.saturating_add(1);
            }
            MediaContentPart::VideoFrames(frames) => {
                let spec = spec.expect("prechecked media spec");
                let encoder = encoder.expect("prechecked media encoder");
                let mut decoded = Vec::with_capacity(frames.len());
                for frame in frames {
                    decoded.push(decode_image_bytes(frame.mime, &frame.bytes, limits)?);
                }
                let seq = ImageFrameSequence::new(decoded);
                let encoded = encoder.encode_video_frames(spec, &seq)?;
                verify_encoded_width(&encoded, spec)?;
                push_tokens(&mut spans, &boundaries.video_start);
                spans.push(OwnedPromptSpan::Embeds(encoded));
                push_tokens(&mut spans, &boundaries.video_end);
                video_count = video_count.saturating_add(1);
            }
        }
    }
    let mmproj_header_sha256 = (image_count > 0 || video_count > 0)
        .then(|| spec.expect("prechecked media spec").header_sha256);
    Ok(AssembledPromptSpans {
        spans,
        mmproj_header_sha256,
        image_count,
        video_count,
    })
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

    #[derive(Debug, PartialEq)]
    enum RecordedFeed {
        Tokens(Vec<u32>),
        Embeds { row_width: usize, rows: Vec<f32> },
    }

    struct MockStepper {
        supports_embeds: bool,
        events: Vec<RecordedFeed>,
    }

    impl TokenStepper for MockStepper {
        const OPERATION: &'static str = "mock mmproj stepper";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.feed_rows(&[token])
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            self.events.push(RecordedFeed::Tokens(tokens.to_vec()));
            Ok(())
        }

        fn supports_embed_rows(&self) -> bool {
            self.supports_embeds
        }

        fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
            if !self.supports_embeds {
                return Err(EngError::BadRequest(format!(
                    "{}: precomputed embedding row feeds are not supported",
                    Self::OPERATION
                )));
            }
            self.events.push(RecordedFeed::Embeds {
                row_width,
                rows: rows.to_vec(),
            });
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Err(EngError::BadRequest("unused".to_owned()))
        }

        fn fed(&self) -> usize {
            self.events
                .iter()
                .map(|ev| match ev {
                    RecordedFeed::Tokens(t) => t.len(),
                    RecordedFeed::Embeds { row_width, rows } => rows.len() / row_width,
                })
                .sum()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.events.clear();
            Ok(())
        }
    }

    struct DefaultTraitStepper;

    impl TokenStepper for DefaultTraitStepper {
        const OPERATION: &'static str = "default trait stepper";

        fn feed(&mut self, _token: u32) -> Result<(), EngError> {
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Err(EngError::BadRequest("unused".to_owned()))
        }

        fn fed(&self) -> usize {
            0
        }

        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }
    }

    #[test]
    fn default_token_stepper_refuses_embed_rows_and_text_only_spans_succeed() {
        let mut stepper = DefaultTraitStepper;
        assert!(!stepper.supports_embed_rows());
        let err = stepper
            .feed_embed_rows(&[1.0, 2.0], 2)
            .expect_err("default refuses embeds");
        assert!(matches!(err, EngError::BadRequest(_)));

        let summary = feed_prompt_spans(
            &mut stepper,
            &[PromptSpan::Tokens(&[3, 4]), PromptSpan::Tokens(&[])],
            None,
        )
        .expect("text only succeeds");
        assert_eq!(
            summary,
            PromptSpanFeedSummary {
                total_rows: 2,
                token_rows: 2,
                embed_rows: 0,
                has_embeds: false,
                prefix_cache_key: None,
                allow_token_only_prefix_reuse: true,
            }
        );
    }

    #[test]
    fn feed_prompt_spans_splices_in_order_and_binds_mmproj_digest() {
        let rows_a = [1.0f32, 2.0, 3.0, 4.0];
        let digest_a = [0x11u8; 32];
        let digest_b = [0x22u8; 32];
        let proj_a = [0xAAu8; 32];
        let proj_b = [0xBBu8; 32];
        let mut stepper = MockStepper {
            supports_embeds: true,
            events: Vec::new(),
        };
        let spans_a = [
            PromptSpan::Tokens(&[10, 11]),
            PromptSpan::Embeds {
                rows: &rows_a,
                n_rows: 2,
                row_width: 2,
                content_digest: digest_a,
            },
            PromptSpan::Tokens(&[12]),
        ];
        let sum_a = feed_prompt_spans(&mut stepper, &spans_a, Some(proj_a)).expect("splice ok");
        assert_eq!(
            stepper.events,
            vec![
                RecordedFeed::Tokens(vec![10, 11]),
                RecordedFeed::Embeds {
                    row_width: 2,
                    rows: rows_a.to_vec(),
                },
                RecordedFeed::Tokens(vec![12]),
            ]
        );
        assert_eq!(sum_a.total_rows, 5);
        assert_eq!(sum_a.token_rows, 3);
        assert_eq!(sum_a.embed_rows, 2);
        assert!(sum_a.has_embeds);
        assert!(!sum_a.allow_token_only_prefix_reuse);
        let key_proj_a = sum_a.prefix_cache_key.expect("cache key");

        let key_proj_b = prompt_span_cache_key_with_mmproj(&spans_a, Some(proj_b)).expect("proj b");
        let spans_b = [
            PromptSpan::Tokens(&[10, 11]),
            PromptSpan::Embeds {
                rows: &rows_a,
                n_rows: 2,
                row_width: 2,
                content_digest: digest_b,
            },
            PromptSpan::Tokens(&[12]),
        ];
        let key_img_b = prompt_span_cache_key_with_mmproj(&spans_b, Some(proj_a)).expect("img b");
        assert_ne!(key_proj_a, key_proj_b);
        assert_ne!(key_proj_a, key_img_b);
    }

    #[test]
    fn feed_prompt_spans_prevalidates_before_feeding_any_span() {
        let valid_rows = [1.0f32, 2.0];
        let mut unsupported = MockStepper {
            supports_embeds: false,
            events: Vec::new(),
        };
        let err = feed_prompt_spans(
            &mut unsupported,
            &[
                PromptSpan::Tokens(&[1, 2]),
                PromptSpan::Embeds {
                    rows: &valid_rows,
                    n_rows: 1,
                    row_width: 2,
                    content_digest: [0x33u8; 32],
                },
            ],
            None,
        )
        .expect_err("unsupported must fail");
        assert!(matches!(err, EngError::BadRequest(_)));
        assert!(unsupported.events.is_empty());

        let mut supported = MockStepper {
            supports_embeds: true,
            events: Vec::new(),
        };
        for bad in [
            PromptSpan::Embeds {
                rows: &valid_rows,
                n_rows: 1,
                row_width: 2,
                content_digest: [0u8; 32],
            },
            PromptSpan::Embeds {
                rows: &[1.0, f32::NAN],
                n_rows: 1,
                row_width: 2,
                content_digest: [0x44u8; 32],
            },
            PromptSpan::Embeds {
                rows: &[1.0],
                n_rows: 1,
                row_width: 2,
                content_digest: [0x44u8; 32],
            },
        ] {
            let err = feed_prompt_spans(&mut supported, &[PromptSpan::Tokens(&[9]), bad], None)
                .expect_err("bad embed must fail");
            assert!(matches!(err, EngError::BadRequest(_)));
            assert!(supported.events.is_empty());
        }
        let zero_proj_err = feed_prompt_spans(
            &mut supported,
            &[
                PromptSpan::Tokens(&[9]),
                PromptSpan::Embeds {
                    rows: &valid_rows,
                    n_rows: 1,
                    row_width: 2,
                    content_digest: [0x55u8; 32],
                },
            ],
            Some([0u8; 32]),
        )
        .expect_err("zero projector digest must fail");
        assert!(matches!(zero_proj_err, EngError::BadRequest(_)));
        assert!(supported.events.is_empty());
    }

    #[test]
    fn assemble_prompt_spans_coalesces_text_and_validates_before_side_effects() {
        use crate::family::media_input::{DataUri, MediaMime};
        use std::cell::Cell;

        let text_parts = vec![
            MediaContentPart::Text("hi ".to_owned()),
            MediaContentPart::Text(String::new()),
            MediaContentPart::Text("there".to_owned()),
        ];
        let assembled = assemble_prompt_spans(
            &text_parts,
            MediaCapability::TEXT_ONLY,
            &MediaLimits::DEFAULT,
            None,
            None,
            &MediaBoundaryTokens::default(),
            |s| Ok(s.bytes().map(u32::from).collect()),
        )
        .expect("text-only assembly");
        assert!(!assembled.has_media());
        assert_eq!(assembled.mmproj_header_sha256, None);
        assert_eq!(assembled.spans.len(), 1);
        let mut stepper = MockStepper {
            supports_embeds: false,
            events: Vec::new(),
        };
        let summary = assembled.feed_into(&mut stepper).expect("feed text-only");
        assert!(summary.allow_token_only_prefix_reuse);
        assert_eq!(summary.total_rows, 8);
        assert_eq!(summary.prefix_cache_key, None);

        let header = build_gguf_header(
            &valid_clip_kvs(),
            &[
                ("v.patch_embd.weight", &[14, 14, 3, 64], 0),
                ("v.blk.0.attn_qkv.weight", &[64, 192], 0),
                ("v.blk.1.attn_qkv.weight", &[64, 192], 0),
                ("mm.0.weight", &[64, 32], 0),
            ],
        );
        let spec = MmprojSpec::from_header(&header).expect("spec");
        let ppm = b"P6\n1 1\n255\n\x01\x02\x03".to_vec();
        let uri = DataUri {
            mime: MediaMime::Ppm,
            bytes: ppm.clone(),
            digest: [0x11u8; 32],
        };
        let bad_uri = DataUri {
            mime: MediaMime::Png,
            bytes: ppm,
            digest: [0x22u8; 32],
        };

        let ref_enc = CpuReferenceMmprojEncoder;
        let vid_err = ref_enc
            .encode_video_frames(&spec, &ImageFrameSequence::new(Vec::new()))
            .expect_err("default encode_video_frames must fail");
        assert!(matches!(vid_err, EngError::BadRequest(_)));

        struct CountingEncoder {
            calls: Cell<usize>,
            width: usize,
        }
        impl MmprojEncoder for CountingEncoder {
            fn encode(
                &self,
                _spec: &MmprojSpec,
                _modality: MediaModality,
                _payload: &[u8],
            ) -> Result<EncodedMedia, EngError> {
                self.calls.set(self.calls.get() + 1);
                EncodedMedia::new(
                    vec![0.5f32; self.width],
                    1,
                    self.width,
                    (1, 1, 1),
                    [0x77u8; 32],
                )
            }
        }

        let enc_ok = CountingEncoder {
            calls: Cell::new(0),
            width: spec.geometry.projection_dim,
        };
        let tok_calls = Cell::new(0usize);
        let fail_cases = [
            (
                vec![
                    MediaContentPart::Text("a".to_owned()),
                    MediaContentPart::Image(uri.clone()),
                ],
                MediaCapability::TEXT_ONLY,
                Some(&spec),
                Some(&enc_ok as &dyn MmprojEncoder),
            ),
            (
                vec![
                    MediaContentPart::Text("a".to_owned()),
                    MediaContentPart::Image(uri.clone()),
                ],
                MediaCapability::IMAGE_ONLY,
                None,
                None,
            ),
            (
                vec![
                    MediaContentPart::Text("a".to_owned()),
                    MediaContentPart::Image(bad_uri),
                ],
                MediaCapability::IMAGE_ONLY,
                Some(&spec),
                Some(&enc_ok as &dyn MmprojEncoder),
            ),
            (
                vec![
                    MediaContentPart::Text("a".to_owned()),
                    MediaContentPart::VideoFrames(Vec::new()),
                ],
                MediaCapability::IMAGE_AND_VIDEO,
                Some(&spec),
                Some(&enc_ok as &dyn MmprojEncoder),
            ),
        ];
        for (parts, cap, sp, en) in fail_cases {
            let err = assemble_prompt_spans(
                &parts,
                cap,
                &MediaLimits::DEFAULT,
                sp,
                en,
                &MediaBoundaryTokens::default(),
                |_| {
                    tok_calls.set(tok_calls.get() + 1);
                    Ok(vec![1])
                },
            )
            .expect_err("precheck must fail");
            assert!(matches!(err, EngError::BadRequest(_)));
        }
        assert_eq!(tok_calls.get(), 0);
        assert_eq!(enc_ok.calls.get(), 0);

        let wrong_width_enc = CountingEncoder {
            calls: Cell::new(0),
            width: spec.geometry.projection_dim + 1,
        };
        let width_err = assemble_prompt_spans(
            &[MediaContentPart::Image(uri)],
            MediaCapability::IMAGE_ONLY,
            &MediaLimits::DEFAULT,
            Some(&spec),
            Some(&wrong_width_enc),
            &MediaBoundaryTokens::default(),
            |_| Ok(Vec::new()),
        )
        .expect_err("row_width mismatch must fail");
        assert!(
            width_err
                .describe()
                .contains("does not match projection_dim")
        );
    }

    #[test]
    fn media_capability_derives_video_support_from_temporal_patch_or_projector() {
        let base_header = |projector: &'static str, temporal: Option<u32>| {
            let mut kvs = valid_clip_kvs();
            kvs[2] = ("clip.projector_type", KvVal::Str(projector));
            if let Some(t) = temporal {
                kvs.push(("clip.vision.temporal_patch_size", KvVal::U32(t)));
            }
            MmprojSpec::from_header(&build_gguf_header(&kvs, &valid_clip_tensors())).expect("spec")
        };

        assert_eq!(
            base_header("siglip", None).media_capability(),
            MediaCapability::IMAGE_ONLY
        );
        assert_eq!(
            base_header("clip", Some(1)).media_capability(),
            MediaCapability::IMAGE_ONLY
        );
        assert_eq!(
            base_header("siglip", Some(2)).media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );
        assert_eq!(
            base_header("qwen2vl_merger", None).media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );
        assert_eq!(
            base_header("qwen2.5vl_merger", None).media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );
        assert_eq!(
            base_header("muse-glimmer", None).media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );
        assert_eq!(
            base_header("muse-glimmer-1.5", None).media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );
    }

    #[test]
    fn mmproj_projector_type_supports_vision_fallback_and_rejects_conflicts() {
        let mut fallback_kvs = valid_clip_kvs();
        fallback_kvs[2] = ("clip.vision.projector_type", KvVal::Str("muse-glimmer-1.5"));
        let fallback_spec =
            MmprojSpec::from_header(&build_gguf_header(&fallback_kvs, &valid_clip_tensors()))
                .expect("vision projector_type fallback");
        assert_eq!(fallback_spec.projector, MmprojProjector::MuseGlimmer15);
        assert_eq!(fallback_spec.projector.label(), "muse-glimmer-1.5");
        assert_eq!(
            fallback_spec.media_capability(),
            MediaCapability::IMAGE_AND_VIDEO
        );

        let mut matching_kvs = valid_clip_kvs();
        matching_kvs[2] = ("clip.projector_type", KvVal::Str("muse-glimmer"));
        matching_kvs.push(("clip.vision.projector_type", KvVal::Str("muse-glimmer")));
        let matching_spec =
            MmprojSpec::from_header(&build_gguf_header(&matching_kvs, &valid_clip_tensors()))
                .expect("matching projector keys");
        assert_eq!(matching_spec.projector, MmprojProjector::MuseGlimmer);
        assert_eq!(matching_spec.projector.label(), "muse-glimmer");

        let mut conflict_kvs = valid_clip_kvs();
        conflict_kvs[2] = ("clip.projector_type", KvVal::Str("muse-glimmer"));
        conflict_kvs.push(("clip.vision.projector_type", KvVal::Str("muse-glimmer-1.5")));
        let conflict_err =
            MmprojSpec::from_header(&build_gguf_header(&conflict_kvs, &valid_clip_tensors()))
                .expect_err("conflicting projector keys must fail");
        assert!(conflict_err.describe().contains("conflicting"));

        let mut bad_type_kvs = valid_clip_kvs();
        bad_type_kvs.remove(2);
        bad_type_kvs.push(("clip.vision.projector_type", KvVal::U32(7)));
        let bad_type_err =
            MmprojSpec::from_header(&build_gguf_header(&bad_type_kvs, &valid_clip_tensors()))
                .expect_err("non-string vision projector_type must fail");
        assert!(
            bad_type_err
                .describe()
                .contains("clip.vision.projector_type is not a string")
        );

        let mut missing_kvs = valid_clip_kvs();
        missing_kvs.remove(2);
        let missing_err =
            MmprojSpec::from_header(&build_gguf_header(&missing_kvs, &valid_clip_tensors()))
                .expect_err("missing projector keys must fail");
        assert!(missing_err.describe().contains("missing"));
    }

    #[test]
    fn media_boundary_tokens_resolve_with_checks_accepted_modalities() {
        let lookup = |token: &str| match token {
            "<img_start>" => Some(10),
            "<img_end>" => Some(11),
            "<vid_start>" => Some(20),
            "<vid_end>" => Some(21),
            _ => None,
        };
        let names = MediaBoundaryNames {
            image_start: Some("<img_start>"),
            image_end: Some("<img_end>"),
            video_start: Some("<vid_start>"),
            video_end: Some("<vid_end>"),
        };

        let text_only = MediaBoundaryTokens::resolve_with(
            &MediaBoundaryNames::default(),
            MediaCapability::TEXT_ONLY,
            lookup,
        )
        .expect("text-only needs no delimiters");
        assert_eq!(text_only, MediaBoundaryTokens::default());

        let img_only = MediaBoundaryTokens::resolve_with(
            &MediaBoundaryNames {
                image_start: Some("<img_start>"),
                image_end: Some("<img_end>"),
                video_start: None,
                video_end: None,
            },
            MediaCapability::IMAGE_ONLY,
            lookup,
        )
        .expect("image-only resolves image tokens");
        assert_eq!(img_only.image_start, vec![10]);
        assert_eq!(img_only.image_end, vec![11]);
        assert!(img_only.video_start.is_empty());
        assert!(img_only.video_end.is_empty());

        let both =
            MediaBoundaryTokens::resolve_with(&names, MediaCapability::IMAGE_AND_VIDEO, lookup)
                .expect("image+video resolves all tokens");
        assert_eq!(both.video_start, vec![20]);
        assert_eq!(both.video_end, vec![21]);

        let missing_name = MediaBoundaryTokens::resolve_with(
            &MediaBoundaryNames {
                image_start: Some("<img_start>"),
                image_end: Some(""),
                ..MediaBoundaryNames::default()
            },
            MediaCapability::IMAGE_ONLY,
            lookup,
        )
        .expect_err("empty image_end must fail");
        assert!(missing_name.describe().contains("image_end"));

        let missing_vocab = MediaBoundaryTokens::resolve_with(
            &MediaBoundaryNames {
                image_start: Some("<img_start>"),
                image_end: Some("<img_end>"),
                video_start: Some("<unknown_vid>"),
                video_end: Some("<vid_end>"),
            },
            MediaCapability::IMAGE_AND_VIDEO,
            lookup,
        )
        .expect_err("unmapped video_start must fail");
        assert!(missing_vocab.describe().contains("<unknown_vid>"));
    }

    #[test]
    fn assemble_prompt_spans_prechecks_codecs_limits_video_budget_and_tokenize_errors() {
        use crate::family::media_input::{DataUri, MediaMime};
        use std::cell::Cell;

        let header = build_gguf_header(
            &valid_clip_kvs(),
            &[
                ("v.patch_embd.weight", &[14, 14, 3, 64], 0),
                ("v.blk.0.attn_qkv.weight", &[64, 192], 0),
                ("v.blk.1.attn_qkv.weight", &[64, 192], 0),
                ("mm.0.weight", &[64, 32], 0),
            ],
        );
        let spec = MmprojSpec::from_header(&header).expect("spec");

        struct VideoCountingEncoder {
            calls: Cell<usize>,
            width: usize,
        }
        impl MmprojEncoder for VideoCountingEncoder {
            fn encode(
                &self,
                _spec: &MmprojSpec,
                _modality: MediaModality,
                _payload: &[u8],
            ) -> Result<EncodedMedia, EngError> {
                self.calls.set(self.calls.get() + 1);
                EncodedMedia::new(
                    vec![0.25f32; self.width],
                    1,
                    self.width,
                    (1, 1, 1),
                    [0x55u8; 32],
                )
            }

            fn encode_video_frames(
                &self,
                _spec: &MmprojSpec,
                frames: &dyn FrameSource,
            ) -> Result<EncodedMedia, EngError> {
                self.calls.set(self.calls.get() + 1);
                let n = frames.frame_count();
                EncodedMedia::new(
                    vec![0.5f32; n * self.width],
                    n,
                    self.width,
                    (n, 1, 1),
                    [n as u8; 32],
                )
            }
        }

        let ppm_ok = b"P6\n1 1\n255\n\x01\x02\x03".to_vec();
        let ppm_bad = b"P6\n2 1\n255\n\x01".to_vec();
        let mut png_bytes = Vec::new();
        png_bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png_bytes.extend_from_slice(&13u32.to_be_bytes());
        png_bytes.extend_from_slice(b"IHDR");
        png_bytes.extend_from_slice(&1u32.to_be_bytes());
        png_bytes.extend_from_slice(&1u32.to_be_bytes());

        let ok_uri = DataUri {
            mime: MediaMime::Ppm,
            bytes: ppm_ok,
            digest: [0x11u8; 32],
        };
        let bad_ppm_uri = DataUri {
            mime: MediaMime::Ppm,
            bytes: ppm_bad,
            digest: [0x22u8; 32],
        };
        let png_uri = DataUri {
            mime: MediaMime::Png,
            bytes: png_bytes,
            digest: [0x33u8; 32],
        };
        let enc = VideoCountingEncoder {
            calls: Cell::new(0),
            width: spec.geometry.projection_dim,
        };
        let boundaries = MediaBoundaryTokens {
            image_start: vec![10],
            image_end: vec![11],
            video_start: vec![20],
            video_end: vec![21],
        };

        // Multi-video assembly produces video_count == 2 with boundary tokens around both spans.
        let multi_video = vec![
            MediaContentPart::Text("a".to_owned()),
            MediaContentPart::VideoFrames(vec![ok_uri.clone()]),
            MediaContentPart::VideoFrames(vec![ok_uri.clone(), ok_uri.clone()]),
        ];
        let assembled = assemble_prompt_spans(
            &multi_video,
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::DEFAULT,
            Some(&spec),
            Some(&enc),
            &boundaries,
            |_| Ok(vec![1]),
        )
        .expect("multi-video assembly");
        assert_eq!(assembled.video_count, 2);
        assert_eq!(assembled.image_count, 0);
        assert!(assembled.has_media());
        assert_eq!(assembled.mmproj_header_sha256, Some(spec.header_sha256));
        assert_eq!(enc.calls.get(), 2);

        // Precheck rejects PNG image, PNG frame, oversized payload, bad PPM frame, and max_frames
        // before calling tokenize or encoder.
        enc.calls.set(0);
        let tok_calls = Cell::new(0usize);
        let tight_bytes = MediaLimits {
            max_encoded_bytes: 4,
            ..MediaLimits::DEFAULT
        };
        let one_frame = MediaLimits {
            max_frames: 1,
            ..MediaLimits::DEFAULT
        };
        let fail_cases = [
            (
                vec![
                    MediaContentPart::Text("x".to_owned()),
                    MediaContentPart::Image(png_uri.clone()),
                ],
                MediaLimits::DEFAULT,
                "png decoding is not compiled",
            ),
            (
                vec![
                    MediaContentPart::Text("x".to_owned()),
                    MediaContentPart::VideoFrames(vec![png_uri]),
                ],
                MediaLimits::DEFAULT,
                "png decoding is not compiled",
            ),
            (
                vec![
                    MediaContentPart::Text("x".to_owned()),
                    MediaContentPart::Image(ok_uri.clone()),
                ],
                tight_bytes,
                "exceeds limit 4 bytes",
            ),
            (
                vec![
                    MediaContentPart::Text("x".to_owned()),
                    MediaContentPart::VideoFrames(vec![bad_ppm_uri]),
                ],
                MediaLimits::DEFAULT,
                "does not match expected 6",
            ),
            (
                vec![
                    MediaContentPart::Text("x".to_owned()),
                    MediaContentPart::VideoFrames(vec![ok_uri.clone(), ok_uri.clone()]),
                ],
                one_frame,
                "exceeds limit 1",
            ),
        ];
        for (parts, limits, expected) in fail_cases {
            let err = assemble_prompt_spans(
                &parts,
                MediaCapability::IMAGE_AND_VIDEO,
                &limits,
                Some(&spec),
                Some(&enc),
                &boundaries,
                |_| {
                    tok_calls.set(tok_calls.get() + 1);
                    Ok(vec![1])
                },
            )
            .expect_err("upfront precheck must fail");
            assert!(
                err.describe().contains(expected),
                "expected {expected:?}, got {:?}",
                err.describe()
            );
        }
        assert_eq!(tok_calls.get(), 0);
        assert_eq!(enc.calls.get(), 0);

        // tokenize error propagates before subsequent encoder calls run.
        let tok_err = assemble_prompt_spans(
            &[
                MediaContentPart::Text("fail".to_owned()),
                MediaContentPart::Image(ok_uri),
            ],
            MediaCapability::IMAGE_ONLY,
            &MediaLimits::DEFAULT,
            Some(&spec),
            Some(&enc),
            &boundaries,
            |_| Err(EngError::BadRequest("tokenizer boom".to_owned())),
        )
        .expect_err("tokenize error must propagate");
        assert!(tok_err.describe().contains("tokenizer boom"));
        assert_eq!(enc.calls.get(), 0);

        // Cumulative decoded RGB byte budget boundary and overflow checks.
        let mut acc = 0u64;
        check_video_decoded_rgb_budget(0, &mut acc, 100, 100).expect("exact cap ok");
        assert_eq!(acc, 100);
        let over =
            check_video_decoded_rgb_budget(0, &mut acc, 1, 100).expect_err("cap + 1 must fail");
        assert!(over.describe().contains("exceeds limit 100 bytes"));
        let mut max_acc = u64::MAX - 2;
        let ovf = check_video_decoded_rgb_budget(1, &mut max_acc, 10, u64::MAX)
            .expect_err("overflow must fail");
        assert!(ovf.describe().contains("overflows"));
    }
}
