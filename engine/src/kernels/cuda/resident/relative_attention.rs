//! One F32 decode step for grouped attention with learned relative logits.
//!
//! Q and relative coefficients arrive scaled and clipped, K arrives convolved and
//! clipped, and V arrives convolved and RMS-normalized. Attention adds a learned bias
//! by distance from the current token, includes one zero-value sink per query head,
//! and applies a sigmoid gate per output channel. Softmax uses the sum of the
//! scaled QK logit and the learned bias directly.
//!
//! The caller owns and orders the rings. Before position p, the previous
//! `min(p, capacity - 1)` rows must be present at their modulo-capacity slots.
//! The step writes p's slot in both rings. Prefix snapshots and rollback across
//! overwritten slots must preserve their own copies of the cache rows.

use crate::EngError;
#[cfg(test)]
use crate::family::kv_format::KvRowShape;
use crate::family::kv_format::{KvFormat, KvTransformMeta};
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceBuffer, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::relative_attention::{
    RelativeAttentionRaw, clip_queries, relative_attention_launch, relative_attention_split_launch,
};

pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const MAX_SPLITS: usize = 128;
pub(crate) const SPLIT_MIN_COUNT: usize = 128;
const SPLIT_FLOATS_PER_HEAD_SPLIT: usize = 2 + HEAD_DIM;
const INT8_GROUP: usize = 32;
const INT8_GROUPS: usize = HEAD_DIM / INT8_GROUP;
pub(crate) const INT8_HEAD_CODES_BYTES: usize = HEAD_DIM;
pub(crate) const INT8_HEAD_SCALES_BYTES: usize = INT8_GROUPS * 2;
const INT8_HEAD_BYTES: usize = INT8_HEAD_CODES_BYTES + INT8_HEAD_SCALES_BYTES;

/// The storage format of the relative-attention K and V rings (`native/resident/relative_attention.h`).
/// Staged inputs and outputs stay F32; only the ring cells narrow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum RelativeKvFormat {
    #[default]
    F32 = 0,
    F16 = 1,
    /// Symmetric per-32-element int8 codes and four FP16 scales per head (136 B/head total),
    /// stored slot-major in split planes per K/V ring: `[capacity][kv_heads][128]` codes followed
    /// by `[capacity][kv_heads][8]` scales.
    Int8 = 2,
}

impl RelativeKvFormat {
    pub(crate) const fn head_bytes(self) -> usize {
        match self {
            Self::F32 => HEAD_DIM * 4,
            Self::F16 => HEAD_DIM * 2,
            Self::Int8 => INT8_HEAD_BYTES,
        }
    }

    pub(crate) const fn row_bytes(self, kv_heads: usize) -> usize {
        kv_heads * self.head_bytes()
    }

    pub(crate) const fn park_plane_layout(
        self,
        kv_heads: usize,
    ) -> crate::family::session_park::DeviceRingPlaneLayout {
        use crate::family::session_park::DeviceRingPlaneLayout;
        match self {
            Self::Int8 => DeviceRingPlaneLayout::SplitInt8 {
                codes_row_bytes: kv_heads * INT8_HEAD_CODES_BYTES,
                scales_row_bytes: kv_heads * INT8_HEAD_SCALES_BYTES,
            },
            Self::F32 | Self::F16 => DeviceRingPlaneLayout::Contiguous {
                row_bytes: self.row_bytes(kv_heads),
            },
        }
    }

    pub(crate) const fn kv_format(self) -> KvFormat {
        match self {
            Self::F32 => KvFormat::F32,
            Self::F16 => KvFormat::F16,
            Self::Int8 => KvFormat::Int8 {
                group: INT8_GROUP as u32,
                scale_bytes: 2,
            },
        }
    }

    pub(crate) const fn f32_copy_divisor(self) -> u64 {
        match self {
            Self::F32 => 1,
            Self::F16 => 2,
            Self::Int8 => 3,
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Int8 => "q8",
        }
    }

    /// Parses a ring format override (`""` or `"auto"` -> `None`; `"f32"`, `"f16"`, `"q8"`/`"int8"`).
    pub(crate) fn parse_override(raw: &str) -> Option<Option<Self>> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(None),
            "f32" | "fp32" => Some(Some(Self::F32)),
            "f16" | "fp16" => Some(Some(Self::F16)),
            "q8" | "int8" | "i8" => Some(Some(Self::Int8)),
            _ => None,
        }
    }

    /// Encodes one F32 K or V row (`kv_heads * HEAD_DIM` floats) into split-plane Int8 codes
    /// (`kv_heads * 128` bytes) and FP16 scales (`kv_heads * 8` bytes), appending to each buffer.
    pub(crate) fn encode_int8_row_split(
        row: &[f32],
        codes_out: &mut Vec<u8>,
        scales_out: &mut Vec<u8>,
    ) {
        debug_assert_eq!(row.len() % HEAD_DIM, 0);
        for head in row.as_chunks::<HEAD_DIM>().0 {
            for group in head.as_chunks::<INT8_GROUP>().0 {
                let amax = group.iter().fold(0.0f32, |m, &x| {
                    let a = x.abs();
                    if a.is_nan() || m.is_nan() {
                        f32::NAN
                    } else {
                        m.max(a)
                    }
                });
                let hs = half::f16::from_f32(amax / 127.0);
                scales_out.extend_from_slice(&hs.to_ne_bytes());
                let bits = hs.to_bits();
                let s = hs.to_f32();
                for &x in group {
                    let code = if bits == 0 {
                        0i8
                    } else {
                        (x / s).round_ties_even().clamp(-127.0, 127.0) as i8
                    };
                    codes_out.push(code as u8);
                }
            }
        }
    }

    /// Decodes one split-plane Int8 row (`kv_heads * 128` code bytes + `kv_heads * 8` scale bytes)
    /// into `kv_heads * HEAD_DIM` F32 values.
    pub(crate) fn decode_int8_row_split(codes: &[u8], scales: &[u8]) -> Vec<f32> {
        debug_assert_eq!(codes.len() % INT8_HEAD_CODES_BYTES, 0);
        debug_assert_eq!(
            scales.len(),
            (codes.len() / INT8_HEAD_CODES_BYTES) * INT8_HEAD_SCALES_BYTES
        );
        let mut out = Vec::with_capacity(codes.len());
        for (head_codes, head_scales) in codes
            .as_chunks::<INT8_HEAD_CODES_BYTES>()
            .0
            .iter()
            .zip(scales.as_chunks::<INT8_HEAD_SCALES_BYTES>().0)
        {
            for (g, group) in head_codes.as_chunks::<INT8_GROUP>().0.iter().enumerate() {
                let s =
                    half::f16::from_ne_bytes([head_scales[2 * g], head_scales[2 * g + 1]]).to_f32();
                for &c in group {
                    out.push(f32::from(c as i8) * s);
                }
            }
        }
        out
    }

    /// Encodes one F32 K or V row (`kv_heads * HEAD_DIM` floats) into this ring format, appending
    /// to `out`. For `Int8`, appends packed `[codes][scales]` per head; use
    /// [`Self::encode_int8_row_split`] when addressing the split-plane device ring directly.
    pub(crate) fn encode_row(self, row: &[f32], out: &mut Vec<u8>) {
        debug_assert_eq!(row.len() % HEAD_DIM, 0);
        match self {
            Self::F32 => out.extend(row.iter().flat_map(|v| v.to_ne_bytes())),
            Self::F16 => out.extend(
                row.iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_ne_bytes()),
            ),
            Self::Int8 => {
                let mut codes = Vec::with_capacity(row.len());
                let mut scales =
                    Vec::with_capacity((row.len() / HEAD_DIM) * INT8_HEAD_SCALES_BYTES);
                Self::encode_int8_row_split(row, &mut codes, &mut scales);
                for (c, s) in codes
                    .as_chunks::<INT8_HEAD_CODES_BYTES>()
                    .0
                    .iter()
                    .zip(scales.as_chunks::<INT8_HEAD_SCALES_BYTES>().0)
                {
                    out.extend_from_slice(c);
                    out.extend_from_slice(s);
                }
            }
        }
    }

    /// Decodes one ring row into `kv_heads * HEAD_DIM` F32 values.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn decode_row(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_ne_bytes(*w))
                .collect(),
            Self::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|w| half::f16::from_ne_bytes(*w).to_f32())
                .collect(),
            Self::Int8 => {
                let mut out = Vec::with_capacity((bytes.len() / INT8_HEAD_BYTES) * HEAD_DIM);
                for head in bytes.as_chunks::<INT8_HEAD_BYTES>().0 {
                    let (codes, scale_bytes) = head.split_at(HEAD_DIM);
                    out.extend(Self::decode_int8_row_split(codes, scale_bytes));
                }
                out
            }
        }
    }

    /// Downloads `rows` rows of one K or V ring plane (`capacity` slots) at `base` across up to
    /// two contiguous ring spans `splits` and decodes them into canonical F32 rows.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_ring_plane(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        splits: [(usize, usize); 2],
        rows: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.download_ring_plane_transformed(
            stream, arena, base, capacity, kv_heads, splits, rows, None,
        )
    }

    /// Variant of [`Self::download_ring_plane`] that applies inverse `D_l * H_128` after
    /// dequantization when `hadamard_sign_seed` is present so host snapshots keep canonical rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_ring_plane_transformed(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        splits: [(usize, usize); 2],
        rows: usize,
        hadamard_sign_seed: Option<u64>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let mut out = if self == Self::Int8 {
            let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
            let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
            let scales_base = base + capacity * codes_row;
            let mut codes = vec![0u8; rows * codes_row];
            let mut scales = vec![0u8; rows * scales_row];
            let (mut read_c, mut read_s) = (0, 0);
            for (at, count) in splits {
                if count > 0 {
                    let (clen, slen) = (count * codes_row, count * scales_row);
                    arena.read_at(
                        stream,
                        base + at * codes_row,
                        &mut codes[read_c..read_c + clen],
                    )?;
                    arena.read_at(
                        stream,
                        scales_base + at * scales_row,
                        &mut scales[read_s..read_s + slen],
                    )?;
                    read_c += clen;
                    read_s += slen;
                }
            }
            codes
                .chunks_exact(codes_row)
                .zip(scales.chunks_exact(scales_row))
                .map(|(c, s)| Self::decode_int8_row_split(c, s))
                .collect::<Vec<_>>()
        } else {
            let row_bytes = self.row_bytes(kv_heads);
            let mut bytes = vec![0u8; rows * row_bytes];
            let mut read = 0;
            for (at, count) in splits {
                if count > 0 {
                    arena.read_at(
                        stream,
                        base + at * row_bytes,
                        &mut bytes[read..read + count * row_bytes],
                    )?;
                    read += count * row_bytes;
                }
            }
            bytes
                .chunks_exact(row_bytes)
                .map(|row| self.decode_row(row))
                .collect::<Vec<_>>()
        };
        if hadamard_sign_seed.is_some() {
            for row in &mut out {
                transform_128_row_in_place(row, hadamard_sign_seed, false);
            }
        }
        Ok(out)
    }

    /// Encodes and uploads F32 rows into one K or V ring plane (`capacity` slots) at `base` across
    /// up to two contiguous ring spans `splits`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_ring_plane<'a>(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        splits: [(usize, usize); 2],
        rows: impl ExactSizeIterator<Item = &'a [f32]>,
        rewind: bool,
        scratch: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        self.upload_ring_plane_transformed(
            stream, arena, base, capacity, kv_heads, splits, rows, rewind, scratch, None,
        )
    }

    /// Variant of [`Self::upload_ring_plane`] applying forward `H_128 * D_l` before quantization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_ring_plane_transformed<'a>(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        splits: [(usize, usize); 2],
        rows: impl ExactSizeIterator<Item = &'a [f32]>,
        rewind: bool,
        scratch: &mut Vec<u8>,
        hadamard_sign_seed: Option<u64>,
    ) -> Result<(), EngError> {
        let row_words = kv_heads * HEAD_DIM;
        let write_slice = |offset: usize, slice: &[u8]| -> Result<(), EngError> {
            if rewind {
                arena.write_at_enqueue(stream, offset, slice)
            } else {
                arena.write_at(stream, offset, slice)
            }
        };
        scratch.clear();
        let mut rotated = Vec::new();
        let mut encode_into = |row: &[f32], scratch: &mut Vec<u8>, scales: &mut Vec<u8>| {
            let src = if hadamard_sign_seed.is_some() {
                rotated.clear();
                rotated.extend_from_slice(row);
                transform_128_row_in_place(&mut rotated, hadamard_sign_seed, true);
                rotated.as_slice()
            } else {
                row
            };
            if self == Self::Int8 {
                Self::encode_int8_row_split(src, scratch, scales);
            } else {
                self.encode_row(src, scratch);
            }
        };
        if self == Self::Int8 {
            let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
            let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
            let scales_base = base + capacity * codes_row;
            let mut scales = Vec::with_capacity(rows.len() * scales_row);
            for row in rows {
                if row.len() != row_words {
                    return Err(EngError::BadRequest(
                        "invalid host row for CUDA relative attention restore".into(),
                    ));
                }
                encode_into(row, scratch, &mut scales);
            }
            let (mut read_c, mut read_s) = (0, 0);
            for (at, count) in splits {
                if count == 0 {
                    continue;
                }
                let (clen, slen) = (count * codes_row, count * scales_row);
                write_slice(base + at * codes_row, &scratch[read_c..read_c + clen])?;
                write_slice(
                    scales_base + at * scales_row,
                    &scales[read_s..read_s + slen],
                )?;
                read_c += clen;
                read_s += slen;
            }
        } else {
            let row_bytes = self.row_bytes(kv_heads);
            let mut unused = Vec::new();
            for row in rows {
                if row.len() != row_words {
                    return Err(EngError::BadRequest(
                        "invalid host row for CUDA relative attention restore".into(),
                    ));
                }
                encode_into(row, scratch, &mut unused);
            }
            let mut read = 0;
            for (at, count) in splits {
                if count == 0 {
                    continue;
                }
                let len = count * row_bytes;
                write_slice(base + at * row_bytes, &scratch[read..read + len])?;
                read += len;
            }
        }
        Ok(())
    }

    fn raw_ring_spans(first_pos: usize, count: usize, capacity: usize) -> [(usize, usize); 2] {
        let start = first_pos % capacity;
        let first = count.min(capacity - start);
        [(start, first), (0, count - first)]
    }

    /// Reads `count` raw native rows (`first_pos..first_pos + count`) from a K or V device ring
    /// into canonical per-row bytes (`[codes(128)|scales(8)]` per head for `Int8`; raw native
    /// elements for `F16`/`F32`), without dequantization or inverse transform.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_ring_raw_range(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        position: usize,
        first_pos: usize,
        count: usize,
        dst: &mut [u8],
    ) -> Result<(), EngError> {
        if capacity == 0 {
            return Err(EngError::Checkpoint(
                "relative raw ring read: zero capacity".into(),
            ));
        }
        let row_bytes = self.row_bytes(kv_heads);
        let need = count
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("relative raw ring read overflows".into()))?;
        if dst.len() != need {
            return Err(EngError::Checkpoint(format!(
                "relative raw ring read len {} != expected {need}",
                dst.len()
            )));
        }
        let oldest = position.saturating_sub(capacity);
        let end = first_pos
            .checked_add(count)
            .ok_or_else(|| EngError::Checkpoint("relative raw ring range overflows".into()))?;
        if first_pos < oldest || end > position {
            return Err(EngError::Checkpoint(format!(
                "relative raw ring read {first_pos}..{end} outside active {oldest}..{position}"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let splits = Self::raw_ring_spans(first_pos, count, capacity);
        if self == Self::Int8 {
            let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
            let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
            let scales_base = base + capacity * codes_row;
            let mut codes = vec![0u8; count * codes_row];
            let mut scales = vec![0u8; count * scales_row];
            let (mut read_c, mut read_s) = (0usize, 0usize);
            for (at, n) in splits {
                if n > 0 {
                    let (clen, slen) = (n * codes_row, n * scales_row);
                    arena.read_at(
                        stream,
                        base + at * codes_row,
                        &mut codes[read_c..read_c + clen],
                    )?;
                    arena.read_at(
                        stream,
                        scales_base + at * scales_row,
                        &mut scales[read_s..read_s + slen],
                    )?;
                    read_c += clen;
                    read_s += slen;
                }
            }
            for ((dst_row, code_row), scale_row) in dst
                .chunks_exact_mut(row_bytes)
                .zip(codes.chunks_exact(codes_row))
                .zip(scales.chunks_exact(scales_row))
            {
                for ((out_h, ch), sh) in dst_row
                    .as_chunks_mut::<INT8_HEAD_BYTES>()
                    .0
                    .iter_mut()
                    .zip(code_row.as_chunks::<INT8_HEAD_CODES_BYTES>().0.iter())
                    .zip(scale_row.as_chunks::<INT8_HEAD_SCALES_BYTES>().0.iter())
                {
                    out_h[..INT8_HEAD_CODES_BYTES].copy_from_slice(ch);
                    out_h[INT8_HEAD_CODES_BYTES..].copy_from_slice(sh);
                }
            }
        } else {
            let mut read = 0usize;
            for (at, n) in splits {
                if n > 0 {
                    let len = n * row_bytes;
                    arena.read_at(stream, base + at * row_bytes, &mut dst[read..read + len])?;
                    read += len;
                }
            }
        }
        Ok(())
    }

    /// Writes `count` raw canonical rows (`first_pos..first_pos + count`) directly into one K or V
    /// device ring without forward rotation or re-quantization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_ring_raw_slice(
        self,
        stream: &DeviceStream,
        arena: &DeviceBuffer,
        base: usize,
        capacity: usize,
        kv_heads: usize,
        first_pos: usize,
        count: usize,
        src: &[u8],
    ) -> Result<(), EngError> {
        if capacity == 0 || count > capacity {
            return Err(EngError::Checkpoint(format!(
                "relative raw ring write: count {count} invalid for capacity {capacity}"
            )));
        }
        let row_bytes = self.row_bytes(kv_heads);
        let need = count
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("relative raw ring write overflows".into()))?;
        if src.len() != need {
            return Err(EngError::Checkpoint(format!(
                "relative raw ring write len {} != expected {need}",
                src.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let splits = Self::raw_ring_spans(first_pos, count, capacity);
        if self == Self::Int8 {
            let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
            let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
            let scales_base = base + capacity * codes_row;
            let mut codes = vec![0u8; count * codes_row];
            let mut scales = vec![0u8; count * scales_row];
            for ((src_row, code_row), scale_row) in src
                .chunks_exact(row_bytes)
                .zip(codes.chunks_exact_mut(codes_row))
                .zip(scales.chunks_exact_mut(scales_row))
            {
                for ((in_h, ch), sh) in src_row
                    .as_chunks::<INT8_HEAD_BYTES>()
                    .0
                    .iter()
                    .zip(
                        code_row
                            .as_chunks_mut::<INT8_HEAD_CODES_BYTES>()
                            .0
                            .iter_mut(),
                    )
                    .zip(
                        scale_row
                            .as_chunks_mut::<INT8_HEAD_SCALES_BYTES>()
                            .0
                            .iter_mut(),
                    )
                {
                    ch.copy_from_slice(&in_h[..INT8_HEAD_CODES_BYTES]);
                    sh.copy_from_slice(&in_h[INT8_HEAD_CODES_BYTES..]);
                }
            }
            let (mut read_c, mut read_s) = (0usize, 0usize);
            for (at, n) in splits {
                if n > 0 {
                    let (clen, slen) = (n * codes_row, n * scales_row);
                    arena.write_at(stream, base + at * codes_row, &codes[read_c..read_c + clen])?;
                    arena.write_at(
                        stream,
                        scales_base + at * scales_row,
                        &scales[read_s..read_s + slen],
                    )?;
                    read_c += clen;
                    read_s += slen;
                }
            }
        } else {
            let mut read = 0usize;
            for (at, n) in splits {
                if n > 0 {
                    let len = n * row_bytes;
                    arena.write_at(stream, base + at * row_bytes, &src[read..read + len])?;
                    read += len;
                }
            }
        }
        Ok(())
    }

    /// Copies the leading `populated_rows` of an unwrapped K or V ring plane (`0..populated_rows`)
    /// directly device-to-device from `src` (capacity `old_capacity`) into `dst` (capacity
    /// `new_capacity`), preserving bit-exact `F32`, `F16`, or split-plane `Int8` codes and scales
    /// without host bounce or re-quantization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_ring_plane_d2d(
        self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        src: &DeviceBuffer,
        src_base: usize,
        old_capacity: usize,
        dst: &DeviceBuffer,
        dst_base: usize,
        new_capacity: usize,
        kv_heads: usize,
        populated_rows: usize,
    ) -> Result<(), EngError> {
        if populated_rows == 0 {
            return Ok(());
        }
        if populated_rows > old_capacity || populated_rows > new_capacity {
            return Err(EngError::BadRequest(format!(
                "copy_ring_plane_d2d: populated_rows {populated_rows} exceeds capacity ({old_capacity} -> {new_capacity})"
            )));
        }
        if self == Self::Int8 {
            let codes_row = kv_heads * INT8_HEAD_CODES_BYTES;
            let scales_row = kv_heads * INT8_HEAD_SCALES_BYTES;
            let codes_len = populated_rows * codes_row;
            let scales_len = populated_rows * scales_row;
            ctx.copy_device(
                stream,
                src.range(src_base, codes_len)?,
                dst.range(dst_base, codes_len)?,
            )?;
            let src_scales = src_base + old_capacity * codes_row;
            let dst_scales = dst_base + new_capacity * codes_row;
            ctx.copy_device(
                stream,
                src.range(src_scales, scales_len)?,
                dst.range(dst_scales, scales_len)?,
            )?;
        } else {
            let row_bytes = self.row_bytes(kv_heads);
            let len = populated_rows * row_bytes;
            ctx.copy_device(stream, src.range(src_base, len)?, dst.range(dst_base, len)?)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn plane_bytes_matches_shared(self, kv_heads: usize) -> bool {
        let shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: HEAD_DIM as u64,
        };
        self.kv_format().plane_position_bytes(shape).ok() == Some(self.row_bytes(kv_heads) as u64)
    }
}

/// The factor a long-context attention applies to its clipped query and relative coefficients
/// at a position (`native/resident/log_query_scale.cuh`): `1 + alpha * ln((pos + 1) / floor)`
/// past `floor`, and exactly 1 through it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogScale {
    pub(crate) floor: u32,
    pub(crate) alpha: f32,
}

impl LogScale {
    pub(crate) fn valid(self) -> bool {
        (1..=MAX_WORD as u32).contains(&self.floor) && self.alpha.is_finite() && self.alpha >= 0.0
    }
}
const MAX_HEADS: usize = 64;
const MAX_WORD: usize = (1 << 30) - 1;
const MAX_STRIDE: usize = 1 << 20;
pub(crate) const QUERY_TILE_LIMIT: usize = 512;

#[derive(Clone, Copy)]
pub(crate) struct RelativeAttentionShape {
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) relative_dims: usize,
    pub(crate) relative_extent: usize,
    pub(crate) capacity: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct RelativeAttentionTile {
    pub(crate) first: usize,
    pub(crate) count: usize,
    // Byte strides, or zero for packed planes. Output/status are always packed.
    pub(crate) input_stride: usize, // K, V, position
    pub(crate) query_stride: usize, // Q, relative coefficients
    pub(crate) side_stride: usize,  // sinks, gates
}

impl RelativeAttentionTile {
    #[cfg(test)]
    pub(crate) fn region_bytes(self, shape: RelativeAttentionShape) -> Option<[usize; RANGES]> {
        self.region_bytes_for(shape, RelativeKvFormat::F32)
    }

    pub(crate) fn region_bytes_for(
        self,
        shape: RelativeAttentionShape,
        kv_format: RelativeKvFormat,
    ) -> Option<[usize; RANGES]> {
        let mut bytes = shape.region_bytes_for(kv_format)?;
        if !(2..=QUERY_TILE_LIMIT).contains(&self.count)
            || self.first.checked_add(self.count)? > MAX_WORD
            || [
                (self.input_stride, bytes[5]),
                (self.query_stride, bytes[4]),
                (self.side_stride, bytes[10]),
            ]
            .into_iter()
            .any(|(stride, width)| {
                stride != 0 && (!(width..=MAX_STRIDE).contains(&stride) || stride % 4 != 0)
            })
        {
            return None;
        }
        // Strided read-only bounds may overlap each other, but cannot cover any writer.
        for (i, width) in bytes.iter_mut().enumerate() {
            let stride = match i {
                0 | 3 => *width,
                4 | 7 => self.query_stride.max(*width),
                5 | 6 | 11 => self.input_stride.max(*width),
                9 | 10 => self.side_stride.max(*width),
                _ => continue, // the two rings and the bias table are not batched
            };
            *width += (self.count - 1) * stride;
        }
        Some(bytes)
    }
}

pub(crate) const KV_DTYPE_ENV: &str = "FIFI_INKLING_CUDA_KV_DTYPE";
pub(crate) const KV_HADAMARD_ENV: &str = "FIFI_KV_HADAMARD";

#[cfg(test)]
thread_local! {
    static TEST_KV_DTYPE_OVERRIDE: std::cell::Cell<Option<RelativeKvFormat>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_kv_dtype_for_test<T>(fmt: RelativeKvFormat, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<RelativeKvFormat>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_KV_DTYPE_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_KV_DTYPE_OVERRIDE.with(|cell| cell.replace(Some(fmt)));
    let _reset = Reset(prev);
    f()
}

pub(crate) fn kv_dtype_override() -> Result<Option<RelativeKvFormat>, EngError> {
    #[cfg(test)]
    if let Some(fmt) = TEST_KV_DTYPE_OVERRIDE.with(std::cell::Cell::get) {
        return Ok(Some(fmt));
    }
    let Some(raw) = std::env::var_os(KV_DTYPE_ENV) else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| EngError::BadRequest(format!("{KV_DTYPE_ENV} must be valid UTF-8")))?;
    RelativeKvFormat::parse_override(text).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{KV_DTYPE_ENV} must be auto, f32, f16 or q8 (got {text:?})"
        ))
    })
}

pub(crate) fn admit_relative_kv_hadamard(
    tx: KvTransformMeta,
    kv_format: RelativeKvFormat,
) -> Result<(), EngError> {
    if tx.is_none() {
        return Ok(());
    }
    let fmt = kv_format.kv_format();
    tx.validate_for_formats(fmt, Some(fmt), HEAD_DIM as u64)?;
    let expected = KvTransformMeta::for_head_dim(HEAD_DIM as u64);
    if Some(tx) != expected || kv_format != RelativeKvFormat::Int8 {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_ENV}={} requires Int8 KV for head_dim={HEAD_DIM} (got {})",
            tx.tag(),
            kv_format.name()
        )));
    }
    Ok(())
}

/// Returns ordered candidate [`RelativeKvFormat`] values for admission given resolved
/// [`KvTransformMeta`]. Rejects incompatible explicit `(dtype, transform)` pairs fail-closed.
pub(crate) fn inkling_kv_candidates(
    tx: KvTransformMeta,
) -> Result<Vec<RelativeKvFormat>, EngError> {
    let requested = kv_dtype_override()?;
    if tx.uses_hadamard() {
        if let Some(fmt) = requested {
            admit_relative_kv_hadamard(tx, fmt)?;
        }
        return Ok(vec![RelativeKvFormat::Int8]);
    }
    Ok(match requested {
        Some(fmt) => vec![fmt],
        None => vec![
            RelativeKvFormat::F32,
            RelativeKvFormat::F16,
            RelativeKvFormat::Int8,
        ],
    })
}

/// Minimum F32-equivalent host prefix copies needed for `prefix_copies` packed snapshots.
pub(crate) fn f32_copy_equiv_for_prefix(
    head_dim: u64,
    prefix_copies: u64,
) -> Result<u64, EngError> {
    if prefix_copies == 0 {
        return Ok(0);
    }
    let tx = KvTransformMeta::parse_env_for_head_dim("FIFI_KV_HADAMARD", head_dim, false)?;
    Ok(inkling_kv_candidates(tx)?
        .iter()
        .map(|cand| prefix_copies.div_ceil(cand.f32_copy_divisor()))
        .min()
        .unwrap_or(prefix_copies))
}

#[inline]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    if seed == 0 || seed == u64::MAX {
        return 1.0;
    }
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul((idx as u64) + 1));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if (z & 1) != 0 { -1.0 } else { 1.0 }
}

/// Host reference for `D_l * H_128`, matching `resident/hadamard_fwht.cuh`.
pub(crate) fn transform_128_row_in_place(row: &mut [f32], sign_seed: Option<u64>, forward: bool) {
    let Some(seed) = sign_seed else {
        return;
    };
    if seed == u64::MAX {
        return;
    }
    debug_assert_eq!(row.len() % HEAD_DIM, 0);
    const NORM: f32 = 0.088_388_346;
    for head in row.as_chunks_mut::<HEAD_DIM>().0 {
        if forward {
            for (i, x) in head.iter_mut().enumerate() {
                *x *= rademacher_sign(seed, i);
            }
        }
        let mut stride = 1;
        while stride < HEAD_DIM {
            for base in (0..HEAD_DIM).step_by(stride * 2) {
                for j in 0..stride {
                    let a = head[base + j];
                    let b = head[base + j + stride];
                    head[base + j] = a + b;
                    head[base + j + stride] = a - b;
                }
            }
            stride <<= 1;
        }
        for (i, x) in head.iter_mut().enumerate() {
            *x *= NORM;
            if !forward {
                *x *= rademacher_sign(seed, i);
            }
        }
    }
}

pub(crate) struct RelativeAttentionCall<'a> {
    pub(crate) shape: RelativeAttentionShape,
    pub(crate) kv_format: RelativeKvFormat,
    pub(crate) hadamard_sign_seed: Option<u64>,
    pub(crate) q: DeviceRange<'a>,
    pub(crate) k: DeviceRange<'a>,
    pub(crate) v: DeviceRange<'a>,
    pub(crate) relative: DeviceRange<'a>,
    // [relative_dims][relative_extent], with distance zero representing the current token.
    pub(crate) table: DeviceRange<'a>,
    pub(crate) sinks: DeviceRange<'a>,
    pub(crate) gates: DeviceRange<'a>,
    // `[capacity][kv_heads]` cells encoded as `kv_format` for each plane.
    pub(crate) k_cache: DeviceRange<'a>,
    pub(crate) v_cache: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) pos: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

pub(in crate::kernels::cuda) const WRITTEN: usize = 4;
pub(in crate::kernels::cuda) const RANGES: usize = 12;

/// Scratch bytes needed by [`CudaContext::relative_attention_split`] for `query_heads` and
/// `splits` (`2..=MAX_SPLITS`).
pub(crate) fn split_scratch_bytes(query_heads: usize, splits: usize) -> Option<usize> {
    if !(1..=MAX_HEADS).contains(&query_heads) || !(2..=MAX_SPLITS).contains(&splits) {
        return None;
    }
    query_heads
        .checked_mul(splits)?
        .checked_mul(SPLIT_FLOATS_PER_HEAD_SPLIT)?
        .checked_mul(4)
}

/// Split-K count for local-window and long-context decode (`1` when capacity does not exceed
/// [`SPLIT_MIN_COUNT`]).
pub(crate) fn decode_splits(shape: RelativeAttentionShape) -> usize {
    if shape.capacity <= SPLIT_MIN_COUNT
        || !(1..=MAX_HEADS).contains(&shape.query_heads)
        || shape.kv_heads == 0
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
    {
        return 1;
    }
    let group = shape.query_heads / shape.kv_heads;
    let head_blocks = (1..=4)
        .rev()
        .find(|&h| group.is_multiple_of(h))
        .unwrap_or(1);
    let head_groups = (shape.query_heads / head_blocks).max(1);
    let target_blocks = if shape.capacity >= 262_144 {
        1024
    } else if shape.capacity >= 65_536 {
        256
    } else {
        128
    };
    (target_blocks / head_groups).clamp(2, MAX_SPLITS)
}

impl RelativeAttentionShape {
    pub(crate) fn region_bytes(self) -> Option<[usize; RANGES]> {
        self.region_bytes_for(RelativeKvFormat::F32)
    }

    pub(crate) fn region_bytes_for(self, kv_format: RelativeKvFormat) -> Option<[usize; RANGES]> {
        if !(1..=MAX_HEADS).contains(&self.kv_heads)
            || !(self.kv_heads..=MAX_HEADS).contains(&self.query_heads)
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || !(1..=32).contains(&self.relative_dims)
            || !(1..=MAX_WORD).contains(&self.relative_extent)
            || !(1..=MAX_WORD).contains(&self.capacity)
        {
            return None;
        }
        let q = self.query_heads * HEAD_DIM * 4;
        let kv = self.kv_heads * HEAD_DIM * 4;
        let cache = self
            .capacity
            .checked_mul(kv_format.row_bytes(self.kv_heads))?;
        let relative = self.query_heads * self.relative_dims * 4;
        let table = (self.relative_dims * 4).checked_mul(self.relative_extent)?;
        let sinks = self.query_heads * 4;
        // Order matches the ranges below and the ABI. The written ranges come first.
        Some([q, cache, cache, 4, q, kv, kv, relative, table, sinks, q, 4])
    }
}

impl CudaContext {
    /// Clips Q and relative coefficients in the packed prefill sidecar in place; with a `log`
    /// scale and the first row's position, scales them by each row's position.
    pub(crate) fn relative_attention_clip_queries(
        &self,
        stream: &DeviceStream,
        shape: RelativeAttentionShape,
        [rows, gap]: [usize; 2],
        (limits, log): ([f32; 2], Option<(LogScale, usize)>),
        [side, scales, status]: [DeviceRange<'_>; 3],
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let bad_shape =
            || EngError::BadRequest("invalid relative attention query clip geometry".into());
        let [_, _, _, _, q, _, _, rel, _, sink, gate, _] =
            shape.region_bytes().ok_or_else(bad_shape)?;
        if !(1..=512).contains(&rows) || !limits.iter().all(|x| x.is_finite() && *x > 0.0) {
            return Err(bad_shape());
        }
        let spans = [
            (
                "relative attention sidecar",
                side,
                (q + gap + rel + sink + gate) * rows,
            ),
            ("relative attention clip scales", scales, q + rel),
            ("relative attention clip status", status, rows * 4),
        ];
        for (i, &(name, range, bytes)) in spans.iter().enumerate() {
            if range.bytes() != bytes {
                return Err(bad_shape());
            }
            require_fit(name, &range, bytes, 4)?;
            let claim = Claim::of(name, &range, bytes);
            for &(other, range, bytes) in &spans[i + 1..] {
                require_apart(&claim, &Claim::of(other, &range, bytes))?;
            }
        }
        let ranges = [
            self.raw_range(&side)?,
            self.raw_range(&scales)?,
            self.raw_range(&status)?,
        ];
        self.launch_on(stream, |raw| {
            clip_queries(raw, ranges, shape, [rows, gap], limits, log)
        })
    }

    /// Queues the relative-attention step in one launch, with no copies or waits.
    /// The device position (`StepParams.pos`) can change between graph replays.
    /// An invalid position writes only the status word, adding
    /// `STATUS_INVALID_STEP_STATE`. Check that status before publishing a result.
    pub(crate) fn relative_attention(
        &self,
        stream: &DeviceStream,
        call: RelativeAttentionCall<'_>,
    ) -> Result<(), EngError> {
        self.relative_attention_dispatch(stream, call, None, None)
    }

    /// Split-K decode launch over local-window and long-context rings: parallelizes the K/V scan
    /// across `splits` blocks per head group using `split_scratch`, then merges into `out`.
    pub(crate) fn relative_attention_split(
        &self,
        stream: &DeviceStream,
        call: RelativeAttentionCall<'_>,
        split_scratch: DeviceRange<'_>,
        splits: usize,
    ) -> Result<(), EngError> {
        self.relative_attention_dispatch(stream, call, None, Some((split_scratch, splits)))
    }

    /// Queues all queries and then the status-guarded ring commit on one stream.
    /// The caller must exclusively own the visit's ring and certify `tile.first`
    /// against its lineage before launch. Not a graph-replay or decode entry point.
    pub(crate) fn relative_attention_tile(
        &self,
        stream: &DeviceStream,
        call: RelativeAttentionCall<'_>,
        tile: RelativeAttentionTile,
    ) -> Result<(), EngError> {
        self.ensure_uncaptured("a relative attention query tile")?;
        self.relative_attention_dispatch(stream, call, Some(tile), None)
    }

    fn relative_attention_dispatch(
        &self,
        stream: &DeviceStream,
        call: RelativeAttentionCall<'_>,
        tile: Option<RelativeAttentionTile>,
        split: Option<(DeviceRange<'_>, usize)>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let bytes = match tile {
            Some(tile) => tile.region_bytes_for(call.shape, call.kv_format),
            None => call.shape.region_bytes_for(call.kv_format),
        }
        .ok_or_else(|| {
            EngError::BadRequest("relative attention: invalid geometry or overflow".into())
        })?;
        let ranges = [
            ("relative attention output", call.out),
            ("relative attention key cache", call.k_cache),
            ("relative attention value cache", call.v_cache),
            ("relative attention step status", call.status),
            ("relative attention query", call.q),
            ("relative attention key", call.k),
            ("relative attention value", call.v),
            ("relative attention coefficients", call.relative),
            ("relative attention bias table", call.table),
            ("relative attention sinks", call.sinks),
            ("relative attention gates", call.gates),
            ("relative attention step position", call.pos),
        ];
        for (i, (name, range)) in ranges.iter().enumerate() {
            require_fit(name, range, bytes[i], 4)?;
            if i < WRITTEN {
                let claim = Claim::of(name, range, bytes[i]);
                for (j, (other, range)) in ranges.iter().enumerate().skip(i + 1) {
                    require_apart(&claim, &Claim::of(other, range, bytes[j]))?;
                }
            }
        }
        let mut raw_ranges = [self.raw_range(&ranges[0].1)?; RANGES];
        for (raw, (_, range)) in raw_ranges[1..].iter_mut().zip(&ranges[1..]) {
            *raw = self.raw_range(range)?;
        }
        let raw = RelativeAttentionRaw {
            ranges: raw_ranges,
            shape: call.shape,
            kv_format: call.kv_format,
            hadamard_sign_seed: call.hadamard_sign_seed,
            tile,
        };
        if let Some((scratch, splits)) = split {
            let need = split_scratch_bytes(call.shape.query_heads, splits).ok_or_else(|| {
                EngError::BadRequest("relative attention: invalid split count".into())
            })?;
            require_fit("relative attention split scratch", &scratch, need, 4)?;
            let claim = Claim::of("relative attention split scratch", &scratch, need);
            for (j, (other, range)) in ranges.iter().enumerate() {
                require_apart(&claim, &Claim::of(other, range, bytes[j]))?;
            }
            let raw_scratch = self.raw_range(&scratch)?;
            return self.launch_on(stream, |stream| {
                relative_attention_split_launch(stream, &raw, raw_scratch, splits)
            });
        }
        self.launch_on(stream, |stream| relative_attention_launch(stream, &raw))
    }
}

#[cfg(test)]
mod tests;
