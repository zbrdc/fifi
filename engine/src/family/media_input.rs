//! Shared pure-Rust multimodal input validation, container sniffing, PPM decoding, resizing,
//! patch packing, video frame sampling, and capability-gated content-part parsing.
//!
//! No external image codec crate or `unsafe` code is required. Non-PPM containers (`PNG`, `JPEG`,
//! `WebP`) undergo magic and header validation and fail closed with an explicit unsupported-codec
//! error until a codec backend is wired.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
use serde_json::Value;

use crate::EngError;
use crate::digest::FastSha256;

const RAW_DIGEST_DOMAIN: &[u8] = b"fifi.media_input.raw.v1\0";
const RGB8_DIGEST_DOMAIN: &[u8] = b"fifi.media_input.rgb8.v1\0";
const IMAGE_PATCH_DOMAIN: &[u8] = b"fifi.media_input.patch.v1\0";
const VIDEO_PATCH_DOMAIN: &[u8] = b"fifi.media_input.video.v1\0";
const MAX_ASPECT_RATIO: u64 = 200;
pub(crate) const MAX_VIDEO_PREPROCESS_BYTES: u64 = 512 * 1024 * 1024;
const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const JPEG_MAGIC: &[u8; 3] = b"\xFF\xD8\xFF";

/// CLIP channel normalization mean (`RGB`).
pub(crate) const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// CLIP channel normalization standard deviation (`RGB`).
pub(crate) const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
/// SigLIP channel normalization mean (`RGB`).
pub(crate) const SIGLIP_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// SigLIP channel normalization standard deviation (`RGB`).
pub(crate) const SIGLIP_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Resource ceilings enforced before decoding media payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaLimits {
    pub(crate) max_encoded_bytes: usize,
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
    pub(crate) max_pixels: u64,
    pub(crate) max_frames: usize,
}

impl MediaLimits {
    /// Default ceilings (`16 MiB`, `4096 x 4096`, `16,777,216` pixels, `64` frames).
    pub(crate) const DEFAULT: Self = Self {
        max_encoded_bytes: 16 * 1024 * 1024,
        max_width: 4096,
        max_height: 4096,
        max_pixels: 4096 * 4096,
        max_frames: 64,
    };

    /// Rejects zero ceilings.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.max_encoded_bytes == 0
            || self.max_width == 0
            || self.max_height == 0
            || self.max_pixels == 0
            || self.max_frames == 0
        {
            return Err(EngError::BadRequest(
                "media limits must all be positive".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_dimensions(
        &self,
        label: &str,
        width: u32,
        height: u32,
    ) -> Result<u64, EngError> {
        self.validate()?;
        if width == 0 || height == 0 {
            return Err(EngError::BadRequest(format!(
                "{label}: image dimensions must be positive, got {width}x{height}"
            )));
        }
        if width > self.max_width || height > self.max_height {
            return Err(EngError::BadRequest(format!(
                "{label}: image dimensions {width}x{height} exceed limit {}x{}",
                self.max_width, self.max_height
            )));
        }
        let pixels = u64::from(width) * u64::from(height);
        if pixels > self.max_pixels {
            return Err(EngError::BadRequest(format!(
                "{label}: image pixel count {pixels} exceeds limit {}",
                self.max_pixels
            )));
        }
        Ok(pixels)
    }
}

impl Default for MediaLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Modalities accepted by a loaded model endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaCapability {
    pub(crate) accepts_images: bool,
    pub(crate) accepts_video: bool,
}

impl MediaCapability {
    /// Text-only endpoint that rejects image and video parts.
    pub(crate) const TEXT_ONLY: Self = Self {
        accepts_images: false,
        accepts_video: false,
    };
    /// Endpoint that accepts image inputs only.
    pub(crate) const IMAGE_ONLY: Self = Self {
        accepts_images: true,
        accepts_video: false,
    };
    /// Endpoint that accepts both image and video inputs.
    pub(crate) const IMAGE_AND_VIDEO: Self = Self {
        accepts_images: true,
        accepts_video: true,
    };
}

/// Allowlisted image MIME types for inline `data:` URIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaMime {
    Ppm,
    Png,
    Jpeg,
    Webp,
}

impl MediaMime {
    /// Canonical lowercase MIME string.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ppm => "image/x-portable-pixmap",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }

    /// Parses an allowlisted MIME string in lowercase ASCII.
    pub(crate) fn parse_mime(raw: &str) -> Result<Self, EngError> {
        match raw {
            "image/x-portable-pixmap" => Ok(Self::Ppm),
            "image/png" => Ok(Self::Png),
            "image/jpeg" => Ok(Self::Jpeg),
            "image/webp" => Ok(Self::Webp),
            other => Err(EngError::BadRequest(format!(
                "unsupported media MIME type '{other}'"
            ))),
        }
    }

    const fn expected_container(self) -> ImageContainer {
        match self {
            Self::Ppm => ImageContainer::PpmP6,
            Self::Png => ImageContainer::Png,
            Self::Jpeg => ImageContainer::Jpeg,
            Self::Webp => ImageContainer::Webp,
        }
    }
}

/// Sniffed image container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageContainer {
    PpmP6,
    Png,
    Jpeg,
    Webp,
}

impl ImageContainer {
    const fn label(self) -> &'static str {
        match self {
            Self::PpmP6 => "ppm-p6",
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
        }
    }
}

/// Validated decoded bytes from an inline base64 `data:` URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DataUri {
    pub(crate) mime: MediaMime,
    pub(crate) bytes: Vec<u8>,
    pub(crate) digest: [u8; 32],
}

/// Decoded row-major `RGB8` image with domain-separated SHA-256 content digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RgbImage {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<u8>,
    pub(crate) content_digest: [u8; 32],
}

impl RgbImage {
    /// Builds an `RgbImage` from validated dimensions and exact `width * height * 3` bytes.
    pub(crate) fn from_rgb8(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, EngError> {
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| EngError::BadRequest("rgb8 image byte size overflows".to_owned()))?;
        if width == 0 || height == 0 || u64::try_from(pixels.len()).ok() != Some(expected) {
            return Err(EngError::BadRequest(format!(
                "rgb8 image buffer length {} does not match {width}x{height}x3",
                pixels.len()
            )));
        }
        let content_digest = rgb8_digest(width, height, &pixels);
        Ok(Self {
            width,
            height,
            pixels,
            content_digest,
        })
    }
}

/// Vision preprocessing configuration matching ViT patch and spatial-merge layouts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreprocessConfig {
    pub(crate) patch_size: u32,
    pub(crate) spatial_merge_size: u32,
    pub(crate) min_pixels: u64,
    pub(crate) max_pixels: u64,
    pub(crate) mean: [f32; 3],
    pub(crate) std: [f32; 3],
}

impl PreprocessConfig {
    /// Validates patch geometry, pixel bounds, and normalization statistics.
    pub(crate) fn validate(&self) -> Result<u32, EngError> {
        if self.patch_size == 0 || self.spatial_merge_size == 0 {
            return Err(EngError::BadRequest(
                "preprocess patch_size and spatial_merge_size must be positive".to_owned(),
            ));
        }
        let factor = self
            .patch_size
            .checked_mul(self.spatial_merge_size)
            .ok_or_else(|| EngError::BadRequest("preprocess factor overflows".to_owned()))?;
        let factor_sq = u64::from(factor) * u64::from(factor);
        if self.min_pixels == 0 || self.max_pixels < self.min_pixels {
            return Err(EngError::BadRequest(format!(
                "invalid preprocess pixel range {}..={}",
                self.min_pixels, self.max_pixels
            )));
        }
        if self.max_pixels < factor_sq {
            return Err(EngError::BadRequest(format!(
                "preprocess max_pixels {} is smaller than one merged tile ({factor_sq})",
                self.max_pixels
            )));
        }
        for c in 0..3 {
            if !self.mean[c].is_finite() || !self.std[c].is_finite() || self.std[c] <= 0.0 {
                return Err(EngError::BadRequest(
                    "preprocess mean must be finite and std must be finite positive".to_owned(),
                ));
            }
        }
        Ok(factor)
    }
}

/// Normalized vision patches packed in spatial-merge-grouped order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PatchTensor {
    pub(crate) grid_t: u32,
    pub(crate) grid_h: u32,
    pub(crate) grid_w: u32,
    pub(crate) patch_dim: usize,
    pub(crate) values: Vec<f32>,
    pub(crate) content_digest: [u8; 32],
}

/// Frame provider for video preprocessing pipelines.
pub(crate) trait FrameSource {
    /// Returns the total frame count available in this source.
    fn frame_count(&self) -> usize;
    /// Reads one decoded frame by zero-based index.
    fn read_frame(&self, index: usize) -> Result<RgbImage, EngError>;
}

/// In-memory [`FrameSource`] backed by decoded `RgbImage` frames.
#[derive(Debug, Clone)]
pub(crate) struct ImageFrameSequence {
    frames: Vec<RgbImage>,
}

impl ImageFrameSequence {
    /// Wraps decoded frames as a [`FrameSource`].
    pub(crate) fn new(frames: Vec<RgbImage>) -> Self {
        Self { frames }
    }
}

impl FrameSource for ImageFrameSequence {
    fn frame_count(&self) -> usize {
        self.frames.len()
    }

    fn read_frame(&self, index: usize) -> Result<RgbImage, EngError> {
        self.frames.get(index).cloned().ok_or_else(|| {
            EngError::BadRequest(format!(
                "video frame index {index} out of range ({} frames)",
                self.frames.len()
            ))
        })
    }
}

/// Parsed multimodal content part from an OpenAI-style `content` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MediaContentPart {
    Text(String),
    Image(DataUri),
    VideoFrames(Vec<DataUri>),
}

fn raw_digest(mime: MediaMime, bytes: &[u8]) -> [u8; 32] {
    let mut h = FastSha256::new();
    h.update(RAW_DIGEST_DOMAIN);
    let m = mime.as_str().as_bytes();
    h.update(&(m.len() as u64).to_le_bytes());
    h.update(m);
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
    h.finalize()
}

fn rgb8_digest(width: u32, height: u32, pixels: &[u8]) -> [u8; 32] {
    let mut h = FastSha256::new();
    h.update(RGB8_DIGEST_DOMAIN);
    h.update(&width.to_le_bytes());
    h.update(&height.to_le_bytes());
    h.update(pixels);
    h.finalize()
}

fn reject_disallowed_scheme(raw: &str) -> Result<(), EngError> {
    let lower = raw
        .get(..raw.len().min(12))
        .unwrap_or(raw)
        .to_ascii_lowercase();
    for scheme in ["http://", "https://", "file://", "ftp://"] {
        if lower.starts_with(scheme) {
            return Err(EngError::BadRequest(format!(
                "remote or local URI scheme '{scheme}' is refused; supply an inline data URI"
            )));
        }
    }
    Ok(())
}

/// Parses and decodes a strict `data:<mime>;base64,<payload>` URI within `limits`.
pub(crate) fn parse_data_uri(raw: &str, limits: &MediaLimits) -> Result<DataUri, EngError> {
    limits.validate()?;
    let trimmed = raw.trim();
    reject_disallowed_scheme(trimmed)?;
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Err(EngError::BadRequest(
            "media URL must be an inline data:<mime>;base64,<payload> URI".to_owned(),
        ));
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(EngError::BadRequest(
            "media data URI is missing ',' separator".to_owned(),
        ));
    };
    let Some(mime_str) = header.strip_suffix(";base64") else {
        return Err(EngError::BadRequest(
            "media data URI must specify ';base64' encoding".to_owned(),
        ));
    };
    let mime = MediaMime::parse_mime(mime_str)?;
    if payload.is_empty() {
        return Err(EngError::BadRequest(
            "media data URI payload must not be empty".to_owned(),
        ));
    }
    if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(EngError::BadRequest(
            "media data URI base64 payload must not contain whitespace".to_owned(),
        ));
    }
    if !payload.len().is_multiple_of(4) {
        return Err(EngError::BadRequest(
            "media data URI base64 length must be a multiple of 4".to_owned(),
        ));
    }
    let padding = if payload.ends_with("==") {
        2
    } else if payload.ends_with('=') {
        1
    } else {
        0
    };
    let estimated_bytes = (payload.len() / 4)
        .checked_mul(3)
        .and_then(|n| n.checked_sub(padding))
        .ok_or_else(|| EngError::BadRequest("media data URI size overflows".to_owned()))?;
    if estimated_bytes > limits.max_encoded_bytes {
        return Err(EngError::BadRequest(format!(
            "media data URI size {estimated_bytes} bytes exceeds limit {} bytes",
            limits.max_encoded_bytes
        )));
    }
    let bytes = BASE64_STD
        .decode(payload.as_bytes())
        .map_err(|err| EngError::BadRequest(format!("invalid base64 media payload: {err}")))?;
    if bytes.is_empty() || bytes.len() > limits.max_encoded_bytes {
        return Err(EngError::BadRequest(format!(
            "decoded media payload size {} bytes exceeds limit {} bytes",
            bytes.len(),
            limits.max_encoded_bytes
        )));
    }
    let digest = raw_digest(mime, &bytes);
    Ok(DataUri {
        mime,
        bytes,
        digest,
    })
}

/// Sniffs the image container magic bytes without decoding compressed pixels.
pub(crate) fn sniff_container(bytes: &[u8]) -> Result<ImageContainer, EngError> {
    if bytes.len() >= 3 && &bytes[..2] == b"P6" && bytes[2].is_ascii_whitespace() {
        return Ok(ImageContainer::PpmP6);
    }
    if bytes.starts_with(PNG_MAGIC) {
        return Ok(ImageContainer::Png);
    }
    if bytes.starts_with(JPEG_MAGIC) {
        return Ok(ImageContainer::Jpeg);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok(ImageContainer::Webp);
    }
    Err(EngError::BadRequest(
        "unrecognized image container header".to_owned(),
    ))
}

fn validate_png_ihdr(bytes: &[u8], limits: &MediaLimits) -> Result<(), EngError> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return Err(EngError::BadRequest(
            "png container is truncated or missing IHDR chunk".to_owned(),
        ));
    }
    let chunk_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if chunk_len != 13 {
        return Err(EngError::BadRequest(format!(
            "png IHDR chunk length must be 13, got {chunk_len}"
        )));
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    limits.validate_dimensions("png", width, height)?;
    Ok(())
}

fn next_ppm_token<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a [u8], EngError> {
    loop {
        while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        if *cursor < bytes.len() && bytes[*cursor] == b'#' {
            while *cursor < bytes.len() && bytes[*cursor] != b'\n' {
                *cursor += 1;
            }
            continue;
        }
        break;
    }
    let start = *cursor;
    while *cursor < bytes.len() && !bytes[*cursor].is_ascii_whitespace() && bytes[*cursor] != b'#' {
        *cursor += 1;
    }
    if *cursor == start {
        return Err(EngError::BadRequest(
            "ppm-p6 header ended unexpectedly".to_owned(),
        ));
    }
    Ok(&bytes[start..*cursor])
}

fn parse_ppm_u32(token: &[u8], field: &str) -> Result<u32, EngError> {
    let text = std::str::from_utf8(token)
        .map_err(|_| EngError::BadRequest(format!("ppm-p6 {field} is not ASCII")))?;
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(EngError::BadRequest(format!(
            "ppm-p6 {field} must contain ASCII digits"
        )));
    }
    text.parse::<u32>()
        .map_err(|_| EngError::BadRequest(format!("ppm-p6 {field} overflows u32")))
}

fn parse_ppm_p6_header(
    bytes: &[u8],
    limits: &MediaLimits,
) -> Result<(u32, u32, usize, usize), EngError> {
    let mut cursor = 0usize;
    let magic = next_ppm_token(bytes, &mut cursor)?;
    if magic != b"P6" {
        return Err(EngError::BadRequest("ppm-p6 magic must be P6".to_owned()));
    }
    let width = parse_ppm_u32(next_ppm_token(bytes, &mut cursor)?, "width")?;
    let height = parse_ppm_u32(next_ppm_token(bytes, &mut cursor)?, "height")?;
    let maxval = parse_ppm_u32(next_ppm_token(bytes, &mut cursor)?, "maxval")?;
    if maxval != 255 {
        return Err(EngError::BadRequest(format!(
            "ppm-p6 maxval must be 255, got {maxval}"
        )));
    }
    let pixels = limits.validate_dimensions("ppm-p6", width, height)?;
    if cursor >= bytes.len() || !bytes[cursor].is_ascii_whitespace() {
        return Err(EngError::BadRequest(
            "ppm-p6 header is missing whitespace separator before pixels".to_owned(),
        ));
    }
    cursor += 1;
    let expected = usize::try_from(
        pixels
            .checked_mul(3)
            .ok_or_else(|| EngError::BadRequest("ppm-p6 pixel byte size overflows".to_owned()))?,
    )
    .map_err(|_| EngError::BadRequest("ppm-p6 pixel byte size overflows usize".to_owned()))?;
    let body = &bytes[cursor..];
    if body.len() != expected {
        return Err(EngError::BadRequest(format!(
            "ppm-p6 payload length {} does not match expected {expected}",
            body.len()
        )));
    }
    Ok((width, height, cursor, expected))
}

/// Decodes a binary `P6` PPM image with `maxval == 255` within `limits`.
pub(crate) fn decode_ppm_p6(bytes: &[u8], limits: &MediaLimits) -> Result<RgbImage, EngError> {
    let (width, height, pixel_offset, _expected) = parse_ppm_p6_header(bytes, limits)?;
    RgbImage::from_rgb8(width, height, bytes[pixel_offset..].to_vec())
}

fn validate_container_mime(declared: MediaMime, bytes: &[u8]) -> Result<ImageContainer, EngError> {
    let sniffed = sniff_container(bytes)?;
    if sniffed != declared.expected_container() {
        return Err(EngError::BadRequest(format!(
            "declared media MIME '{}' does not match sniffed container '{}'",
            declared.as_str(),
            sniffed.label()
        )));
    }
    Ok(sniffed)
}

/// Verifies that sniffed container magic matches the declared MIME type of a [`DataUri`].
#[cfg(test)]
pub(crate) fn validate_data_uri_container(uri: &DataUri) -> Result<ImageContainer, EngError> {
    validate_container_mime(uri.mime, &uri.bytes)
}

/// Validates limits, container MIME, and header geometry before allocating decoded pixels.
///
/// Returns the expected decoded RGB8 byte count for supported `P6` PPM inputs.
/// Compressed formats (`PNG`, `JPEG`, `WebP`) fail closed without allocating pixel buffers.
pub(crate) fn precheck_image_bytes(
    declared: MediaMime,
    bytes: &[u8],
    limits: &MediaLimits,
) -> Result<u64, EngError> {
    limits.validate()?;
    if bytes.len() > limits.max_encoded_bytes {
        return Err(EngError::BadRequest(format!(
            "encoded image size {} bytes exceeds limit {} bytes",
            bytes.len(),
            limits.max_encoded_bytes
        )));
    }
    let sniffed = validate_container_mime(declared, bytes)?;
    match sniffed {
        ImageContainer::PpmP6 => Ok(parse_ppm_p6_header(bytes, limits)?.3 as u64),
        ImageContainer::Png => {
            validate_png_ihdr(bytes, limits)?;
            Err(EngError::BadRequest(
                "png decoding is not compiled in this build".to_owned(),
            ))
        }
        ImageContainer::Jpeg => Err(EngError::BadRequest(
            "jpeg decoding is not compiled in this build".to_owned(),
        )),
        ImageContainer::Webp => Err(EngError::BadRequest(
            "webp decoding is not compiled in this build".to_owned(),
        )),
    }
}

/// Validates container magic against `declared` and decodes `P6` PPM payloads.
///
/// Compressed formats (`PNG`, `JPEG`, `WebP`) fail closed with an explicit unsupported-codec error.
pub(crate) fn decode_image_bytes(
    declared: MediaMime,
    bytes: &[u8],
    limits: &MediaLimits,
) -> Result<RgbImage, EngError> {
    let _ = precheck_image_bytes(declared, bytes, limits)?;
    decode_ppm_p6(bytes, limits)
}

fn round_to_factor(value: u64, factor: u64) -> u64 {
    ((value + factor / 2) / factor).max(1) * factor
}

/// Computes resized `(width, height)` aligned to `patch_size * spatial_merge_size`.
///
/// The returned area never exceeds `cfg.max_pixels`. It can sit below `cfg.min_pixels` only where no
/// factor-aligned box with this aspect ratio fits inside `[min_pixels, max_pixels]`.
pub(crate) fn smart_resize_dims(
    width: u32,
    height: u32,
    cfg: &PreprocessConfig,
) -> Result<(u32, u32), EngError> {
    let factor = u64::from(cfg.validate()?);
    if width == 0 || height == 0 {
        return Err(EngError::BadRequest(format!(
            "smart_resize_dims requires positive dimensions, got {width}x{height}"
        )));
    }
    let (w, h) = (u64::from(width), u64::from(height));
    let (lo, hi) = (w.min(h), w.max(h));
    if hi > lo.saturating_mul(MAX_ASPECT_RATIO) {
        return Err(EngError::BadRequest(format!(
            "image aspect ratio {hi}:{lo} exceeds maximum {MAX_ASPECT_RATIO}:1"
        )));
    }
    let mut h_bar = round_to_factor(h, factor);
    let mut w_bar = round_to_factor(w, factor);
    if h_bar.saturating_mul(w_bar) > cfg.max_pixels {
        let beta = ((h.saturating_mul(w)) as f64 / cfg.max_pixels as f64).sqrt();
        h_bar = ((h as f64 / beta) / factor as f64).floor().max(1.0) as u64 * factor;
        w_bar = ((w as f64 / beta) / factor as f64).floor().max(1.0) as u64 * factor;
    } else if h_bar.saturating_mul(w_bar) < cfg.min_pixels {
        let beta = (cfg.min_pixels as f64 / (h.saturating_mul(w)) as f64).sqrt();
        h_bar = ((h as f64 * beta) / factor as f64).ceil().max(1.0) as u64 * factor;
        w_bar = ((w as f64 * beta) / factor as f64).ceil().max(1.0) as u64 * factor;
    }
    while h_bar.saturating_mul(w_bar) > cfg.max_pixels && (h_bar > factor || w_bar > factor) {
        if h_bar >= w_bar && h_bar > factor {
            h_bar -= factor;
        } else if w_bar > factor {
            w_bar -= factor;
        }
    }
    let out_w = u32::try_from(w_bar)
        .map_err(|_| EngError::BadRequest("resized width overflows u32".to_owned()))?;
    let out_h = u32::try_from(h_bar)
        .map_err(|_| EngError::BadRequest("resized height overflows u32".to_owned()))?;
    Ok((out_w, out_h))
}

/// Resizes an `RgbImage` to `(dst_w, dst_h)` using pixel-center bilinear sampling in `[0.0, 1.0]`.
pub(crate) fn resize_rgb_bilinear(
    img: &RgbImage,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<f32>, EngError> {
    if dst_w == 0 || dst_h == 0 {
        return Err(EngError::BadRequest(
            "resize target dimensions must be positive".to_owned(),
        ));
    }
    let out_len = usize::try_from(
        u64::from(dst_w)
            .checked_mul(u64::from(dst_h))
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                EngError::BadRequest("resized image buffer size overflows".to_owned())
            })?,
    )
    .map_err(|_| EngError::BadRequest("resized image buffer size overflows usize".to_owned()))?;
    let mut out = vec![0.0_f32; out_len];
    let (sw, sh) = (img.width as usize, img.height as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    for dy in 0..dh {
        let sy = (((dy as f32 + 0.5) * sh as f32) / dh as f32 - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sy - y0 as f32;
        for dx in 0..dw {
            let sx = (((dx as f32 + 0.5) * sw as f32) / dw as f32 - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = sx - x0 as f32;
            let dst_base = (dy * dw + dx) * 3;
            for c in 0..3 {
                let p00 = f32::from(img.pixels[(y0 * sw + x0) * 3 + c]) / 255.0;
                let p01 = f32::from(img.pixels[(y0 * sw + x1) * 3 + c]) / 255.0;
                let p10 = f32::from(img.pixels[(y1 * sw + x0) * 3 + c]) / 255.0;
                let p11 = f32::from(img.pixels[(y1 * sw + x1) * 3 + c]) / 255.0;
                let top = p00 + (p01 - p00) * wx;
                let bot = p10 + (p11 - p10) * wx;
                out[dst_base + c] = top + (bot - top) * wy;
            }
        }
    }
    Ok(out)
}

fn normalize_rgb(pixels: &mut [f32], cfg: &PreprocessConfig) {
    for px in pixels.as_chunks_mut::<3>().0 {
        for (c, val) in px.iter_mut().enumerate() {
            *val = (*val - cfg.mean[c]) / cfg.std[c];
        }
    }
}

fn push_one_patch(
    out: &mut Vec<f32>,
    frames: &[Vec<f32>],
    width: usize,
    row0: usize,
    col0: usize,
    p: usize,
) {
    for c in 0..3 {
        for frame in frames {
            for py in 0..p {
                for px in 0..p {
                    out.push(frame[((row0 + py) * width + (col0 + px)) * 3 + c]);
                }
            }
        }
    }
}

fn pack_spatial_patches(
    frames: &[Vec<f32>],
    width: usize,
    height: usize,
    cfg: &PreprocessConfig,
) -> Result<Vec<f32>, EngError> {
    let p = cfg.patch_size as usize;
    let m = cfg.spatial_merge_size as usize;
    let t = frames.len();
    let grid_h = height / p;
    let grid_w = width / p;
    let merged_h = grid_h / m;
    let merged_w = grid_w / m;
    let patch_dim = 3usize
        .checked_mul(t)
        .and_then(|v| v.checked_mul(p))
        .and_then(|v| v.checked_mul(p))
        .ok_or_else(|| EngError::BadRequest("patch dimension overflows".to_owned()))?;
    let cap = merged_h
        .checked_mul(merged_w)
        .and_then(|v| v.checked_mul(m))
        .and_then(|v| v.checked_mul(m))
        .and_then(|v| v.checked_mul(patch_dim))
        .ok_or_else(|| EngError::BadRequest("patch buffer capacity overflows".to_owned()))?;
    let mut out = Vec::with_capacity(cap);
    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for sy in 0..m {
                for sx in 0..m {
                    let row0 = (mh * m + sy) * p;
                    let col0 = (mw * m + sx) * p;
                    push_one_patch(&mut out, frames, width, row0, col0, p);
                }
            }
        }
    }
    Ok(out)
}

fn patch_digest(
    domain: &[u8],
    grid: [u32; 3],
    patch_dim: usize,
    frame_digests: &[[u8; 32]],
) -> [u8; 32] {
    let mut h = FastSha256::new();
    h.update(domain);
    for d in grid {
        h.update(&d.to_le_bytes());
    }
    h.update(&(patch_dim as u64).to_le_bytes());
    h.update(&(frame_digests.len() as u64).to_le_bytes());
    for digest in frame_digests {
        h.update(digest);
    }
    h.finalize()
}

/// Resizes, normalizes, and packs one decoded `RgbImage` into merge-grouped vision patches.
pub(crate) fn preprocess_image(
    img: &RgbImage,
    cfg: &PreprocessConfig,
) -> Result<PatchTensor, EngError> {
    let (dst_w, dst_h) = smart_resize_dims(img.width, img.height, cfg)?;
    let mut rgb = resize_rgb_bilinear(img, dst_w, dst_h)?;
    normalize_rgb(&mut rgb, cfg);
    let p = cfg.patch_size;
    let grid_h = dst_h / p;
    let grid_w = dst_w / p;
    let patch_dim = 3 * (p as usize) * (p as usize);
    let values = pack_spatial_patches(&[rgb], dst_w as usize, dst_h as usize, cfg)?;
    let content_digest = patch_digest(
        IMAGE_PATCH_DOMAIN,
        [1, grid_h, grid_w],
        patch_dim,
        &[img.content_digest],
    );
    Ok(PatchTensor {
        grid_t: 1,
        grid_h,
        grid_w,
        patch_dim,
        values,
        content_digest,
    })
}

/// Uniformly samples up to `max_frames` indices and pads the tail to a `temporal_patch_size` multiple.
///
/// Tail padding can yield up to `max_frames + temporal_patch_size - 1` indices for `max_frames`
/// values that are not a multiple of `temporal_patch_size`.
pub(crate) fn sample_frame_indices(
    total_frames: usize,
    max_frames: usize,
    temporal_patch_size: usize,
) -> Result<Vec<usize>, EngError> {
    if total_frames == 0 {
        return Err(EngError::BadRequest(
            "video source must contain at least one frame".to_owned(),
        ));
    }
    if max_frames == 0 || temporal_patch_size == 0 {
        return Err(EngError::BadRequest(
            "max_frames and temporal_patch_size must be positive".to_owned(),
        ));
    }
    let take = total_frames.min(max_frames);
    let mut indices = Vec::with_capacity(take + temporal_patch_size);
    if take == 1 {
        indices.push(0);
    } else {
        for i in 0..take {
            let pos = (i as u128 * (total_frames - 1) as u128) / (take - 1) as u128;
            indices.push(pos as usize);
        }
    }
    let last = *indices.last().expect("non-empty sampled indices");
    while !indices.len().is_multiple_of(temporal_patch_size) {
        indices.push(last);
    }
    Ok(indices)
}

/// Samples, resizes, normalizes, and packs video frames into temporal merge-grouped patches.
///
/// Rejects combined resized `f32` frame buffers exceeding `512 MiB` before allocation.
pub(crate) fn preprocess_video(
    source: &dyn FrameSource,
    temporal_patch_size: usize,
    limits: &MediaLimits,
    cfg: &PreprocessConfig,
) -> Result<PatchTensor, EngError> {
    limits.validate()?;
    cfg.validate()?;
    let indices =
        sample_frame_indices(source.frame_count(), limits.max_frames, temporal_patch_size)?;
    let first = source.read_frame(indices[0])?;
    limits.validate_dimensions("video-frame", first.width, first.height)?;
    let (dst_w, dst_h) = smart_resize_dims(first.width, first.height, cfg)?;
    let frame_f32_bytes = u64::from(dst_w)
        .checked_mul(u64::from(dst_h))
        .and_then(|px| px.checked_mul(3))
        .and_then(|ch| ch.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| EngError::BadRequest("video frame buffer size overflows".to_owned()))?;
    let total_f32_bytes = frame_f32_bytes
        .checked_mul(indices.len() as u64)
        .ok_or_else(|| EngError::BadRequest("video preprocess buffer size overflows".to_owned()))?;
    if total_f32_bytes > MAX_VIDEO_PREPROCESS_BYTES {
        return Err(EngError::BadRequest(format!(
            "video preprocess buffer {total_f32_bytes} bytes exceeds limit {MAX_VIDEO_PREPROCESS_BYTES} bytes"
        )));
    }
    let mut resized_frames = Vec::with_capacity(indices.len());
    let mut frame_digests = Vec::with_capacity(indices.len());
    for (slot, &idx) in indices.iter().enumerate() {
        let frame = if slot == 0 {
            first.clone()
        } else {
            source.read_frame(idx)?
        };
        limits.validate_dimensions("video-frame", frame.width, frame.height)?;
        let mut rgb = resize_rgb_bilinear(&frame, dst_w, dst_h)?;
        normalize_rgb(&mut rgb, cfg);
        frame_digests.push(frame.content_digest);
        resized_frames.push(rgb);
    }
    let p = cfg.patch_size;
    let grid_t = (indices.len() / temporal_patch_size) as u32;
    let grid_h = dst_h / p;
    let grid_w = dst_w / p;
    let patch_dim = 3 * temporal_patch_size * (p as usize) * (p as usize);
    let total_values = (grid_t as usize)
        .checked_mul(grid_h as usize)
        .and_then(|v| v.checked_mul(grid_w as usize))
        .and_then(|v| v.checked_mul(patch_dim))
        .ok_or_else(|| EngError::BadRequest("video patch tensor capacity overflows".to_owned()))?;
    let mut values = Vec::with_capacity(total_values);
    for group in resized_frames.chunks_exact(temporal_patch_size) {
        values.extend(pack_spatial_patches(
            group,
            dst_w as usize,
            dst_h as usize,
            cfg,
        )?);
    }
    let content_digest = patch_digest(
        VIDEO_PATCH_DOMAIN,
        [grid_t, grid_h, grid_w],
        patch_dim,
        &frame_digests,
    );
    Ok(PatchTensor {
        grid_t,
        grid_h,
        grid_w,
        patch_dim,
        values,
        content_digest,
    })
}

fn parse_video_frames_part(
    obj: &serde_json::Map<String, Value>,
    idx: usize,
    capability: MediaCapability,
    limits: &MediaLimits,
) -> Result<MediaContentPart, EngError> {
    if !capability.accepts_video {
        return Err(EngError::BadRequest(format!(
            "content[{idx}]: model endpoint does not accept video inputs"
        )));
    }
    let frames = obj
        .get("video_frames")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            EngError::BadRequest(format!("content[{idx}].video_frames must be an array"))
        })?;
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
    let mut parsed = Vec::with_capacity(frames.len());
    for (frame_idx, frame) in frames.iter().enumerate() {
        let url = frame.as_str().ok_or_else(|| {
            EngError::BadRequest(format!(
                "content[{idx}].video_frames[{frame_idx}] must be a string"
            ))
        })?;
        parsed.push(parse_data_uri(url, limits)?);
    }
    Ok(MediaContentPart::VideoFrames(parsed))
}

/// Parses OpenAI-style `content` part objects gated by `capability`.
///
/// Rejects image and video parts with `BadRequest` on endpoints lacking the required capability.
pub(crate) fn parse_multimodal_parts(
    parts: &[Value],
    capability: MediaCapability,
    limits: &MediaLimits,
) -> Result<Vec<MediaContentPart>, EngError> {
    limits.validate()?;
    let mut out = Vec::with_capacity(parts.len());
    for (idx, part) in parts.iter().enumerate() {
        let obj = part
            .as_object()
            .ok_or_else(|| EngError::BadRequest(format!("content[{idx}] must be an object")))?;
        let ty = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| EngError::BadRequest(format!("content[{idx}].type must be a string")))?;
        match ty {
            "text" => {
                let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                    EngError::BadRequest(format!("content[{idx}].text must be a string"))
                })?;
                out.push(MediaContentPart::Text(text.to_owned()));
            }
            "image_url" => {
                if !capability.accepts_images {
                    return Err(EngError::BadRequest(format!(
                        "content[{idx}]: model endpoint does not accept image inputs"
                    )));
                }
                let url = obj
                    .get("image_url")
                    .and_then(Value::as_object)
                    .and_then(|o| o.get("url"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "content[{idx}].image_url.url must be a string"
                        ))
                    })?;
                out.push(MediaContentPart::Image(parse_data_uri(url, limits)?));
            }
            "video_frames" => {
                out.push(parse_video_frames_part(obj, idx, capability, limits)?);
            }
            other => {
                return Err(EngError::BadRequest(format!(
                    "content[{idx}].type '{other}' is not supported"
                )));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_ppm(width: u32, height: u32, comment: Option<&str>, pixels: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"P6\n");
        if let Some(c) = comment {
            out.extend_from_slice(b"# ");
            out.extend_from_slice(c.as_bytes());
            out.push(b'\n');
        }
        out.extend_from_slice(format!("{width} {height}\n255\n").as_bytes());
        out.extend_from_slice(pixels);
        out
    }

    fn make_png_header(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(PNG_MAGIC);
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out
    }

    #[test]
    fn parse_data_uri_validates_scheme_mime_and_size_before_decode() {
        let ppm = make_ppm(1, 1, None, &[10, 20, 30]);
        let uri = format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64_STD.encode(&ppm)
        );
        let parsed = parse_data_uri(&uri, &MediaLimits::DEFAULT).expect("valid ppm data uri");
        assert_eq!(parsed.mime, MediaMime::Ppm);
        assert_eq!(parsed.bytes, ppm);
        let parsed_again = parse_data_uri(&uri, &MediaLimits::DEFAULT).expect("repeat");
        assert_eq!(parsed.digest, parsed_again.digest);

        for bad_url in [
            "http://example.com/a.png",
            "https://example.com/a.png",
            "file:///etc/passwd",
            "ftp://example.com/a.png",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:image/png,raw-not-base64",
            "data:image/png;base64,AA BB",
            "data:image/png;base64,AAA",
        ] {
            assert!(
                parse_data_uri(bad_url, &MediaLimits::DEFAULT).is_err(),
                "{bad_url}"
            );
        }

        let tiny = MediaLimits {
            max_encoded_bytes: 4,
            ..MediaLimits::DEFAULT
        };
        let err = parse_data_uri(&uri, &tiny).expect_err("oversized rejected before decode");
        assert!(err.describe().contains("exceeds limit 4 bytes"), "{err:?}");
    }

    #[test]
    fn decode_image_bytes_handles_ppm_comments_mismatches_and_compressed_headers() {
        let pixels = vec![255, 0, 0, 0, 128, 255];
        let ppm = make_ppm(2, 1, Some("test comment"), &pixels);
        let img = decode_image_bytes(MediaMime::Ppm, &ppm, &MediaLimits::DEFAULT)
            .expect("decode valid ppm");
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.pixels, pixels);

        let truncated = &ppm[..ppm.len() - 1];
        assert!(decode_image_bytes(MediaMime::Ppm, truncated, &MediaLimits::DEFAULT).is_err());

        let bad_maxval = b"P6\n1 1\n65535\n\x00\x01\x02";
        assert!(decode_image_bytes(MediaMime::Ppm, bad_maxval, &MediaLimits::DEFAULT).is_err());

        let mismatch = decode_image_bytes(MediaMime::Png, &ppm, &MediaLimits::DEFAULT)
            .expect_err("mime/magic mismatch");
        assert!(
            mismatch.describe().contains("does not match sniffed"),
            "{mismatch:?}"
        );

        let ok_png = make_png_header(16, 16);
        let png_err = decode_image_bytes(MediaMime::Png, &ok_png, &MediaLimits::DEFAULT)
            .expect_err("png unsupported");
        assert!(
            png_err.describe().contains("png decoding is not compiled"),
            "{png_err:?}"
        );

        let huge_png = make_png_header(9999, 16);
        let dim_err = decode_image_bytes(MediaMime::Png, &huge_png, &MediaLimits::DEFAULT)
            .expect_err("png dimensions rejected");
        assert!(
            dim_err.describe().contains("exceed limit 4096x4096"),
            "{dim_err:?}"
        );

        let mut bad_len_png = make_png_header(16, 16);
        bad_len_png[8..12].copy_from_slice(&12u32.to_be_bytes());
        let len_err = decode_image_bytes(MediaMime::Png, &bad_len_png, &MediaLimits::DEFAULT)
            .expect_err("bad IHDR length rejected");
        assert!(
            len_err.describe().contains("IHDR chunk length must be 13"),
            "{len_err:?}"
        );

        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        let jpg_err = decode_image_bytes(MediaMime::Jpeg, &jpeg, &MediaLimits::DEFAULT)
            .expect_err("jpeg unsupported");
        assert!(
            jpg_err.describe().contains("jpeg decoding is not compiled"),
            "{jpg_err:?}"
        );

        let webp = b"RIFF\x10\x00\x00\x00WEBP";
        let webp_err = decode_image_bytes(MediaMime::Webp, webp, &MediaLimits::DEFAULT)
            .expect_err("webp unsupported");
        assert!(
            webp_err
                .describe()
                .contains("webp decoding is not compiled"),
            "{webp_err:?}"
        );
    }

    #[test]
    fn smart_resize_dims_aligns_to_merge_factor_and_clamps_bounds() {
        let cfg = PreprocessConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 112 * 112,
            mean: SIGLIP_MEAN,
            std: SIGLIP_STD,
        };
        let (w_up, h_up) = smart_resize_dims(8, 12, &cfg).expect("upscale small");
        assert_eq!((w_up % 28, h_up % 28), (0, 0));
        assert!(u64::from(w_up) * u64::from(h_up) >= cfg.min_pixels);

        let (w_dn, h_dn) = smart_resize_dims(400, 200, &cfg).expect("downscale large");
        assert_eq!((w_dn % 28, h_dn % 28), (0, 0));
        assert!(u64::from(w_dn) * u64::from(h_dn) <= cfg.max_pixels);

        assert!(smart_resize_dims(0, 28, &cfg).is_err());
        assert!(smart_resize_dims(201, 1, &cfg).is_err());

        // Regression: extreme aspect ratios in both downscale and upscale branches must stay <= max_pixels.
        let down_cfg = PreprocessConfig {
            max_pixels: 784,
            ..cfg
        };
        let (wd, hd) = smart_resize_dims(1, 100, &down_cfg).expect("downscale clamp");
        assert_eq!((wd % 28, hd % 28), (0, 0));
        assert!(u64::from(wd) * u64::from(hd) <= down_cfg.max_pixels);

        let up_cfg = PreprocessConfig {
            min_pixels: 5000,
            max_pixels: 8000,
            ..cfg
        };
        let (wu, hu) = smart_resize_dims(1, 100, &up_cfg).expect("upscale clamp");
        assert_eq!((wu % 28, hu % 28), (0, 0));
        assert!(u64::from(wu) * u64::from(hu) <= up_cfg.max_pixels);
    }

    #[test]
    fn preprocess_image_packs_constant_color_with_exact_normalization() {
        let cfg = PreprocessConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 28 * 28,
            mean: CLIP_MEAN,
            std: CLIP_STD,
        };
        let rgb = [64u8, 128u8, 192u8];
        let pixels: Vec<u8> = std::iter::repeat_n(rgb, 28 * 28).flatten().collect();
        let img = RgbImage::from_rgb8(28, 28, pixels).expect("constant image");
        let tensor = preprocess_image(&img, &cfg).expect("preprocess constant");
        assert_eq!((tensor.grid_t, tensor.grid_h, tensor.grid_w), (1, 2, 2));
        assert_eq!(tensor.patch_dim, 588);
        assert_eq!(tensor.values.len(), 4 * 588);
        for patch in tensor.values.as_chunks::<588>().0 {
            for c in 0..3 {
                let expected = (f32::from(rgb[c]) / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
                for &v in &patch[c * 196..(c + 1) * 196] {
                    assert!((v - expected).abs() < 1e-6, "got {v}, expected {expected}");
                }
            }
        }
    }

    #[test]
    fn video_sampling_pads_single_frame_and_tracks_frame_order_in_digest() {
        assert_eq!(sample_frame_indices(1, 8, 2).expect("pad 1"), vec![0, 0]);
        assert_eq!(
            sample_frame_indices(5, 4, 2).expect("uniform"),
            vec![0, 1, 2, 4]
        );
        assert_eq!(
            sample_frame_indices(5, 3, 2).expect("pad 3"),
            vec![0, 2, 4, 4]
        );
        assert!(sample_frame_indices(0, 4, 2).is_err());

        let cfg = PreprocessConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 28 * 28,
            mean: SIGLIP_MEAN,
            std: SIGLIP_STD,
        };
        let red = RgbImage::from_rgb8(
            28,
            28,
            std::iter::repeat_n([255, 0, 0], 28 * 28)
                .flatten()
                .collect(),
        )
        .unwrap();
        let blue = RgbImage::from_rgb8(
            28,
            28,
            std::iter::repeat_n([0, 0, 255], 28 * 28)
                .flatten()
                .collect(),
        )
        .unwrap();
        let seq_rb = ImageFrameSequence::new(vec![red.clone(), blue.clone()]);
        let seq_br = ImageFrameSequence::new(vec![blue, red]);
        let v_rb = preprocess_video(&seq_rb, 2, &MediaLimits::DEFAULT, &cfg).expect("video rb");
        let v_br = preprocess_video(&seq_br, 2, &MediaLimits::DEFAULT, &cfg).expect("video br");
        assert_eq!((v_rb.grid_t, v_rb.grid_h, v_rb.grid_w), (1, 2, 2));
        assert_eq!(v_rb.patch_dim, 1176);
        assert_eq!(v_rb.values.len(), 4 * 1176);
        assert_ne!(v_rb.content_digest, v_br.content_digest);
    }

    #[test]
    fn parse_multimodal_parts_fails_closed_on_text_only_and_remote_urls() {
        let ppm = make_ppm(1, 1, None, &[5, 10, 15]);
        let data_uri = format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64_STD.encode(&ppm)
        );
        let parts = vec![
            json!({"type": "text", "text": "describe"}),
            json!({"type": "image_url", "image_url": {"url": data_uri}}),
        ];
        let refused =
            parse_multimodal_parts(&parts, MediaCapability::TEXT_ONLY, &MediaLimits::DEFAULT)
                .expect_err("text-only must reject image_url");
        assert!(
            refused.describe().contains("does not accept image"),
            "{refused:?}"
        );

        let parsed =
            parse_multimodal_parts(&parts, MediaCapability::IMAGE_ONLY, &MediaLimits::DEFAULT)
                .expect("image-capable accepts");
        assert_eq!(parsed.len(), 2);
        assert!(matches!(&parsed[0], MediaContentPart::Text(t) if t == "describe"));
        assert!(matches!(&parsed[1], MediaContentPart::Image(d) if d.bytes == ppm));

        let remote =
            vec![json!({"type": "image_url", "image_url": {"url": "https://example.com/x.png"}})];
        assert!(
            parse_multimodal_parts(
                &remote,
                MediaCapability::IMAGE_AND_VIDEO,
                &MediaLimits::DEFAULT
            )
            .is_err()
        );
    }

    #[test]
    fn spatial_merge_packing_orders_sub_patches_per_merged_tile() {
        let cfg = PreprocessConfig {
            patch_size: 1,
            spatial_merge_size: 2,
            min_pixels: 4,
            max_pixels: 4,
            mean: [0.0; 3],
            std: [1.0; 3],
        };
        let pixels = vec![
            255, 0, 0, // (0, 0) red
            0, 255, 0, // (1, 0) green
            0, 0, 255, // (0, 1) blue
            255, 255, 0, // (1, 1) yellow
        ];
        let img = RgbImage::from_rgb8(2, 2, pixels).expect("2x2 image");
        let tensor = preprocess_image(&img, &cfg).expect("preprocess 2x2");
        assert_eq!((tensor.grid_t, tensor.grid_h, tensor.grid_w), (1, 2, 2));
        assert_eq!(tensor.patch_dim, 3);
        assert_eq!(
            tensor.values,
            vec![
                1.0, 0.0, 0.0, // sub (0, 0)
                0.0, 1.0, 0.0, // sub (0, 1)
                0.0, 0.0, 1.0, // sub (1, 0)
                1.0, 1.0, 0.0, // sub (1, 1)
            ]
        );
    }

    #[test]
    fn limits_and_preprocess_config_reject_invalid_bounds() {
        let bad_limit = MediaLimits {
            max_frames: 0,
            ..MediaLimits::DEFAULT
        };
        assert!(bad_limit.validate().is_err());

        let base = PreprocessConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 28 * 28,
            mean: SIGLIP_MEAN,
            std: SIGLIP_STD,
        };
        assert!(
            PreprocessConfig {
                max_pixels: 28 * 28 - 1,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            PreprocessConfig {
                std: [0.5, 0.0, 0.5],
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            PreprocessConfig {
                mean: [f32::NAN, 0.5, 0.5],
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            PreprocessConfig {
                patch_size: 0,
                ..base
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn parse_video_frames_validates_capability_bounds_and_container() {
        let ppm_a = make_ppm(1, 1, None, &[10, 20, 30]);
        let ppm_b = make_ppm(1, 1, None, &[40, 50, 60]);
        let uri_a = format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64_STD.encode(&ppm_a)
        );
        let uri_b = format!(
            "data:image/x-portable-pixmap;base64,{}",
            BASE64_STD.encode(&ppm_b)
        );
        let parts = vec![json!({"type": "video_frames", "video_frames": [uri_a, uri_b]})];

        for cap in [MediaCapability::TEXT_ONLY, MediaCapability::IMAGE_ONLY] {
            let err = parse_multimodal_parts(&parts, cap, &MediaLimits::DEFAULT)
                .expect_err("cap without video must reject");
            assert!(err.describe().contains("does not accept video"), "{err:?}");
        }

        let parsed = parse_multimodal_parts(
            &parts,
            MediaCapability::IMAGE_AND_VIDEO,
            &MediaLimits::DEFAULT,
        )
        .expect("video-capable accepts");
        assert_eq!(parsed.len(), 1);
        let MediaContentPart::VideoFrames(frames) = &parsed[0] else {
            panic!("expected VideoFrames");
        };
        assert_eq!(frames.len(), 2);
        assert_eq!(
            validate_data_uri_container(&frames[0]).expect("matching ppm"),
            ImageContainer::PpmP6
        );
        let mismatched = DataUri {
            mime: MediaMime::Png,
            bytes: ppm_a.clone(),
            digest: frames[0].digest,
        };
        let mismatch_err =
            validate_data_uri_container(&mismatched).expect_err("mismatched mime must fail");
        assert!(
            mismatch_err.describe().contains("does not match sniffed"),
            "{mismatch_err:?}"
        );

        let empty = vec![json!({"type": "video_frames", "video_frames": []})];
        assert!(
            parse_multimodal_parts(
                &empty,
                MediaCapability::IMAGE_AND_VIDEO,
                &MediaLimits::DEFAULT
            )
            .is_err()
        );
        let non_array = vec![json!({"type": "video_frames", "video_frames": "bad"})];
        assert!(
            parse_multimodal_parts(
                &non_array,
                MediaCapability::IMAGE_AND_VIDEO,
                &MediaLimits::DEFAULT
            )
            .is_err()
        );
        let non_string = vec![json!({"type": "video_frames", "video_frames": [123]})];
        assert!(
            parse_multimodal_parts(
                &non_string,
                MediaCapability::IMAGE_AND_VIDEO,
                &MediaLimits::DEFAULT
            )
            .is_err()
        );
        let one_frame_limit = MediaLimits {
            max_frames: 1,
            ..MediaLimits::DEFAULT
        };
        let limit_err =
            parse_multimodal_parts(&parts, MediaCapability::IMAGE_AND_VIDEO, &one_frame_limit)
                .expect_err("exceeding max_frames must fail");
        assert!(
            limit_err.describe().contains("exceeds limit 1"),
            "{limit_err:?}"
        );
    }

    #[test]
    fn precheck_image_bytes_validates_geometry_limits_and_codecs() {
        let ppm = b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06";
        assert_eq!(
            precheck_image_bytes(MediaMime::Ppm, ppm, &MediaLimits::DEFAULT).expect("valid ppm"),
            6
        );

        let tiny = MediaLimits {
            max_encoded_bytes: 8,
            ..MediaLimits::DEFAULT
        };
        let size_err =
            precheck_image_bytes(MediaMime::Ppm, ppm, &tiny).expect_err("encoded byte cap");
        assert!(size_err.describe().contains("exceeds limit 8 bytes"));

        let short_ppm = b"P6\n2 1\n255\n\x01\x02";
        let len_err = precheck_image_bytes(MediaMime::Ppm, short_ppm, &MediaLimits::DEFAULT)
            .expect_err("truncated payload");
        assert!(len_err.describe().contains("does not match expected 6"));

        let mut png = Vec::new();
        png.extend_from_slice(PNG_MAGIC);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&2u32.to_be_bytes());
        png.extend_from_slice(&2u32.to_be_bytes());
        let png_err = precheck_image_bytes(MediaMime::Png, &png, &MediaLimits::DEFAULT)
            .expect_err("png codec absent");
        assert!(png_err.describe().contains("png decoding is not compiled"));

        let jpeg_err =
            precheck_image_bytes(MediaMime::Jpeg, b"\xFF\xD8\xFF\xE0", &MediaLimits::DEFAULT)
                .expect_err("jpeg codec absent");
        assert!(
            jpeg_err
                .describe()
                .contains("jpeg decoding is not compiled")
        );

        let webp_err = precheck_image_bytes(
            MediaMime::Webp,
            b"RIFF\x04\x00\x00\x00WEBP",
            &MediaLimits::DEFAULT,
        )
        .expect_err("webp codec absent");
        assert!(
            webp_err
                .describe()
                .contains("webp decoding is not compiled")
        );
    }
}
