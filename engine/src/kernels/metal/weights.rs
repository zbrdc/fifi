//! The tensors of a GGUF file on the device, over the file's pages with no copy.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::{DenseDtype, DeviceBuffer, DeviceRange, MetalContext, MetalQuantType};
use crate::EngError;
use crate::family::mapped_file::MappedFile;
use crate::weights::{
    GgufHeader, GgufLimits, GgufType, GgufWeights,
    query_gate::{GateFuse, fused_shape, merge_per_head},
};

/// Upper bound on a single tensor byte span for opening a GGUF header through `GgufWeights`.
const WEIGHT_MAP_MAX_TENSOR_BYTES: u64 = 1 << 40;

/// One zero-copy mapped whole-page slice of a GGUF file.
struct PageSlice {
    offset: usize,
    buffer: DeviceBuffer,
}

fn slice_index_in(slices: &[PageSlice], start: usize, bytes: usize) -> Option<usize> {
    let end = start.checked_add(bytes)?;
    slices
        .iter()
        .position(|slice| start >= slice.offset && end <= slice.offset + slice.buffer.bytes())
}

/// Maps a half-split query/key row to its interleaved-RoPE source row in a GGUF tensor.
fn uninterleave_qk_row(row: usize, head_dim: usize) -> usize {
    let head = row / head_dim;
    let local = row % head_dim;
    let half = head_dim / 2;
    let source = if local < half {
        2 * local
    } else {
        2 * (local - half) + 1
    };
    head * head_dim + source
}

fn permute_qk_rows(
    bytes: &[u8],
    rows: usize,
    head_dim: usize,
    name: &str,
) -> Result<Vec<u8>, EngError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(EngError::Checkpoint(format!(
            "{name}: query/key head dimension {head_dim} must be a positive even number"
        )));
    }
    if rows == 0 || !rows.is_multiple_of(head_dim) {
        return Err(EngError::Checkpoint(format!(
            "{name}: {rows} rows do not hold whole {head_dim}-row query/key heads"
        )));
    }
    let row_bytes = bytes.len() / rows;
    if row_bytes == 0 || row_bytes * rows != bytes.len() {
        return Err(EngError::Checkpoint(format!(
            "{name}: unusable row length for a query/key row reorder"
        )));
    }
    let mut out = vec![0u8; bytes.len()];
    for row in 0..rows {
        let source = uninterleave_qk_row(row, head_dim);
        out[row * row_bytes..(row + 1) * row_bytes]
            .copy_from_slice(&bytes[source * row_bytes..(source + 1) * row_bytes]);
    }
    Ok(out)
}

/// One mapped GGUF shard. Buffers precede `file` so every Metal handle drops before unmapping.
struct MappedShard {
    pages: Vec<PageSlice>,
    cut: Vec<(u64, DeviceBuffer)>,
    file: MappedFile,
}

/// Maps `[iv_lo, iv_hi)` in whole-page slices capped at `chunk_cap`, splitting on tensor edges.
#[allow(clippy::too_many_arguments)]
fn split_interval_pages(
    context: &MetalContext,
    bytes: &[u8],
    iv_lo: usize,
    iv_hi: usize,
    chunk_cap: usize,
    page: usize,
    spans: &[(usize, usize)],
    pages: &mut Vec<PageSlice>,
) -> Result<(), EngError> {
    let mut cursor = iv_lo;
    while cursor < iv_hi {
        let limit = cursor.saturating_add(chunk_cap).min(iv_hi);
        let (chunk_end, next_cursor) = if limit == iv_hi {
            (iv_hi, iv_hi)
        } else if let Some(&(t_start, _)) = spans
            .iter()
            .find(|&&(t_start, t_end)| t_start < limit && t_end > limit)
            && t_start >= cursor + page
        {
            let split_at = t_start - (t_start % page);
            let earlier_crosses = spans
                .iter()
                .any(|&(p_start, p_end)| p_start < split_at && p_end > split_at);
            let end = if earlier_crosses {
                (split_at + page).min(limit)
            } else {
                split_at
            };
            (end, split_at)
        } else {
            (limit, limit)
        };
        let buffer = context.wrap_mapped(&bytes[cursor..chunk_end])?;
        context.read_pages(&buffer)?;
        pages.push(PageSlice {
            offset: cursor,
            buffer,
        });
        cursor = next_cursor;
    }
    Ok(())
}

/// Merges page-aligned intervals covering `spans` clipped to `full_page_end`.
fn merged_page_intervals(
    spans: &[(usize, usize)],
    page: usize,
    full_page_end: usize,
) -> Vec<(usize, usize)> {
    let mut raw: Vec<(usize, usize)> = spans
        .iter()
        .filter_map(|&(start, end)| {
            let lo = start - (start % page);
            let hi = end.div_ceil(page).saturating_mul(page).min(full_page_end);
            (lo < hi).then_some((lo, hi))
        })
        .collect();
    raw.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (lo, hi) in raw {
        if let Some(last) = merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

/// Maps only the non-excluded tensor spans of one shard into Metal page slices and tail copies.
fn map_shard_pages(
    context: &MetalContext,
    file: MappedFile,
    page: usize,
    chunk_cap: usize,
    spans: &[(usize, usize)],
    has_exclusions: bool,
) -> Result<MappedShard, EngError> {
    if spans.is_empty() {
        return Ok(MappedShard {
            pages: Vec::new(),
            cut: Vec::new(),
            file,
        });
    }
    let bytes: &[u8] = file.as_ref();
    let mut pages = Vec::new();
    let full_page_end = bytes.len() - (bytes.len() % page);
    if !has_exclusions && bytes.len() <= chunk_cap {
        let buffer = context.wrap_mapped(bytes)?;
        context.read_pages(&buffer)?;
        pages.push(PageSlice { offset: 0, buffer });
    } else if !has_exclusions {
        if full_page_end == 0 {
            let _ = context.wrap_mapped(bytes)?;
        }
        split_interval_pages(
            context,
            bytes,
            0,
            full_page_end,
            chunk_cap,
            page,
            spans,
            &mut pages,
        )?;
    } else {
        for (iv_lo, iv_hi) in merged_page_intervals(spans, page, full_page_end) {
            split_interval_pages(
                context, bytes, iv_lo, iv_hi, chunk_cap, page, spans, &mut pages,
            )?;
        }
    }
    let mut cut = Vec::new();
    for &(start, end) in spans {
        if slice_index_in(&pages, start, end - start).is_none() {
            let copy = context.upload(&bytes[start..end])?;
            cut.push((start as u64, copy));
        }
    }
    Ok(MappedShard { pages, cut, file })
}

/// The tensors of one or more mapped GGUF shards. Whole pages become zero-copy Metal buffers
/// capped at `maxBufferLength`. Partial tail or boundary tensors upload as separate copies.
/// Excluded tensors stay mapped for host reads only.
pub(crate) struct WeightMap {
    shards: Vec<MappedShard>,
    excluded: HashSet<String>,
    header: GgufHeader,
}

impl WeightMap {
    /// Maps `path` (single file or split shard set) and reads each mapped page once.
    pub(crate) fn open(
        context: &MetalContext,
        path: &Path,
        max_header_bytes: u64,
    ) -> Result<Self, EngError> {
        Self::open_excluding(context, path, max_header_bytes, &[])
    }

    /// Maps `path` while keeping tensors listed in `exclude` out of Metal device buffers.
    pub(crate) fn open_excluding(
        context: &MetalContext,
        path: &Path,
        max_header_bytes: u64,
        exclude: &[&str],
    ) -> Result<Self, EngError> {
        let longest = context.max_buffer_length()?;
        Self::open_excluding_with_max_buffer(context, path, max_header_bytes, longest, exclude)
    }

    #[cfg(test)]
    fn open_with_max_buffer(
        context: &MetalContext,
        path: &Path,
        max_header_bytes: u64,
        longest: usize,
    ) -> Result<Self, EngError> {
        Self::open_excluding_with_max_buffer(context, path, max_header_bytes, longest, &[])
    }

    fn open_excluding_with_max_buffer(
        context: &MetalContext,
        path: &Path,
        max_header_bytes: u64,
        longest: usize,
        exclude: &[&str],
    ) -> Result<Self, EngError> {
        let limits = GgufLimits {
            max_header_bytes,
            max_tensor_bytes: WEIGHT_MAP_MAX_TENSOR_BYTES,
        };
        let gguf = GgufWeights::open_any_type(path, limits, None)?;
        let header = gguf.header().clone();
        let page = context.page_size()?;
        let chunk_cap = longest - (longest % page);
        if chunk_cap < page {
            return Err(EngError::BadRequest(format!(
                "the device's longest buffer {longest} is smaller than one page ({page} bytes)"
            )));
        }
        let excluded: HashSet<String> = exclude.iter().map(|name| (*name).to_owned()).collect();
        let has_exclusions = !excluded.is_empty();
        let mut shards = Vec::with_capacity(gguf.paths().len());
        for (shard_idx, shard_path) in gguf.paths().iter().enumerate() {
            crate::storage_guard::require_local(shard_path, "model weights")?;
            let len = std::fs::metadata(shard_path)
                .map_err(|error| {
                    EngError::Checkpoint(format!("stat {}: {error}", shard_path.display()))
                })?
                .len();
            let file = MappedFile::open(shard_path, len).map_err(|error| {
                EngError::Checkpoint(format!("map {}: {error}", shard_path.display()))
            })?;
            let mut spans: Vec<(usize, usize)> = header
                .tensors()
                .iter()
                .filter(|t| t.shard() == shard_idx && !excluded.contains(t.name()))
                .map(|t| (t.abs_offset() as usize, t.abs_range().end as usize))
                .collect();
            spans.sort_unstable();
            shards.push(map_shard_pages(
                context,
                file,
                page,
                chunk_cap,
                &spans,
                has_exclusions,
            )?);
        }
        Ok(Self {
            shards,
            excluded,
            header,
        })
    }

    #[cfg(test)]
    fn mapped_bytes(&self) -> usize {
        self.shards
            .iter()
            .flat_map(|shard| shard.pages.iter())
            .map(|slice| slice.buffer.bytes())
            .sum()
    }

    /// The parsed header: the tensors with their types and dimensions.
    pub(crate) fn header(&self) -> &GgufHeader {
        &self.header
    }

    /// Raw mapped bytes of shard 0 (read-only).
    pub(crate) fn file_bytes(&self) -> &[u8] {
        self.shards[0].file.as_ref()
    }

    /// Raw mapped bytes of tensor `name` in its backing shard (works for excluded tensors).
    pub(crate) fn tensor_bytes(&self, name: &str) -> Result<&[u8], EngError> {
        let tensor = self
            .header
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("no tensor {name} in the mapped file")))?;
        let shard = self.shards.get(tensor.shard()).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "tensor {name} references missing shard {}",
                tensor.shard()
            ))
        })?;
        let start = usize::try_from(tensor.abs_offset())
            .map_err(|_| EngError::Checkpoint(format!("tensor {name} offset overflows usize")))?;
        let len = usize::try_from(tensor.byte_len())
            .map_err(|_| EngError::Checkpoint(format!("tensor {name} length overflows usize")))?;
        let end = start.checked_add(len).ok_or_else(|| {
            EngError::Checkpoint(format!("tensor {name} byte range overflows usize"))
        })?;
        shard.file.as_ref().get(start..end).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "tensor {name} range {start}..{end} exceeds shard {} length {}",
                tensor.shard(),
                shard.file.as_ref().len()
            ))
        })
    }

    /// The storage of tensor `name` in its backing shard.
    pub(crate) fn range(&self, name: &str) -> Result<DeviceRange<'_>, EngError> {
        if self.excluded.contains(name) {
            return Err(EngError::BadRequest(format!(
                "tensor {name} is excluded from device mapping"
            )));
        }
        let tensor = self
            .header
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("no tensor {name} in the mapped file")))?;
        let shard = &self.shards[tensor.shard()];
        let start = tensor.abs_offset();
        // The ranges lie inside the shard, whose length fits a usize.
        let bytes = tensor.byte_len() as usize;
        if let Some((_, copy)) = shard.cut.iter().find(|(offset, _)| *offset == start) {
            return copy.range(0, bytes);
        }
        let start_usize = start as usize;
        let idx =
            super::weights::slice_index_in(&shard.pages, start_usize, bytes).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "mapped tensor {name} ({start}..{}) has no backing slice",
                    start_usize.saturating_add(bytes)
                ))
            })?;
        let slice = &shard.pages[idx];
        slice.buffer.range(start_usize - slice.offset, bytes)
    }

    /// Reads and dequantizes a single row `row` of a 2-D tensor `name` `[cols, rows]` directly
    /// from its backing shard without loading the rest of the tensor.
    pub(crate) fn dequantize_row(&self, name: &str, row: usize) -> Result<Vec<f32>, EngError> {
        let tensor = self
            .header
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("no tensor {name} in the mapped file")))?;
        let [cols, rows] = *tensor.dims() else {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is not 2-D (dims {:?})",
                tensor.dims()
            )));
        };
        let (cols, rows) = (cols as usize, rows as usize);
        if row >= rows {
            return Err(EngError::BadRequest(format!(
                "row {row} out of range for {name} ({rows} rows)"
            )));
        }
        let tensor_data = self.tensor_bytes(name)?;
        let total_bytes = tensor_data.len();
        if rows == 0 || !total_bytes.is_multiple_of(rows) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} byte length {total_bytes} is not divisible by {rows} rows"
            )));
        }
        let row_bytes = total_bytes / rows;
        let start = row * row_bytes;
        let end = start + row_bytes;
        let values = crate::weights::dequantize(tensor.ggml_type(), &tensor_data[start..end])?;
        if values.len() != cols {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} row {row} decoded {} values, expected {cols}",
                values.len()
            )));
        }
        Ok(values)
    }

    /// Reads and dequantizes an entire 2-D tensor `name` `[cols, rows]` in row-major `[rows, cols]`
    /// order directly from its backing shard.
    #[cfg_attr(
        not(feature = "native-ane"),
        allow(dead_code, reason = "used by Metal+ANE co-execution")
    )]
    pub(crate) fn dequantize_matrix(
        &self,
        name: &str,
    ) -> Result<(usize, usize, Vec<f32>), EngError> {
        let tensor = self
            .header
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("no tensor {name} in the mapped file")))?;
        let [cols, rows] = *tensor.dims() else {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is not 2-D (dims {:?})",
                tensor.dims()
            )));
        };
        let (cols, rows) = (cols as usize, rows as usize);
        let tensor_data = self.tensor_bytes(name)?;
        let values = crate::weights::dequantize(tensor.ggml_type(), tensor_data)?;
        if values.len() != rows * cols {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} decoded {} values, expected {} ({rows}x{cols})",
                values.len(),
                rows * cols
            )));
        }
        Ok((rows, cols, values))
    }
}

/// Storage encoding of a [`MetalWeight`]: dense half-precision or native GGUF quantized blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalWeightEncoding {
    Dense(DenseDtype),
    Quant(MetalQuantType),
}

/// One weight matrix or 3-D expert stack `[rows, cols]` held by [`MetalWeights`].
pub(crate) struct MetalWeight {
    rows: usize,
    cols: usize,
    encoding: MetalWeightEncoding,
    storage: MetalWeightStorage,
}

enum MetalWeightStorage {
    Mapped {
        shard_index: usize,
        slice_index: usize,
        offset_in_slice: usize,
        bytes: usize,
        cut_index: Option<usize>,
    },
    Owned(DeviceBuffer),
}

impl MetalWeight {
    pub(crate) fn n_rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn k(&self) -> usize {
        self.cols
    }

    pub(crate) fn encoding(&self) -> MetalWeightEncoding {
        self.encoding
    }
}

/// Resident weights for a Metal step: mapped GGUF tensors plus any uploaded raw or dense tensors.
#[derive(Default)]
pub(crate) struct MetalWeights {
    map: Option<WeightMap>,
    dense: HashMap<String, MetalWeight>,
    raw: HashMap<String, DeviceBuffer>,
    raw_types: HashMap<String, GgufType>,
}

impl MetalWeights {
    /// Indexes every 2-D or 3-D F16/BF16 or supported GGUF quantized weight tensor of a mapped
    /// GGUF file as a [`MetalWeight`]. A 3-D expert stack `[cols, rows, n_expert]` is stored with
    /// `rows = dims[1] * dims[2]` and `cols = dims[0]`, matching CUDA's `NativeWeight` convention.
    pub(crate) fn from_map(map: WeightMap) -> Self {
        let mut dense = HashMap::new();
        for tensor in map.header().tensors() {
            if map.excluded.contains(tensor.name()) {
                continue;
            }
            let encoding = match tensor.ggml_type() {
                GgufType::F16 => MetalWeightEncoding::Dense(DenseDtype::F16),
                GgufType::Bf16 => MetalWeightEncoding::Dense(DenseDtype::Bf16),
                other => match MetalQuantType::from_gguf(other) {
                    Some(quant) => MetalWeightEncoding::Quant(quant),
                    None => continue,
                },
            };
            let dims = tensor.dims();
            let (cols, rows) = match dims {
                [cols, rows] => (*cols as usize, *rows as usize),
                [cols, rows, experts] => {
                    let Some(total_rows) = (*rows as usize).checked_mul(*experts as usize) else {
                        continue;
                    };
                    (*cols as usize, total_rows)
                }
                _ => continue,
            };
            let shard_index = tensor.shard();
            let shard = &map.shards[shard_index];
            let start = tensor.abs_offset();
            let bytes = tensor.byte_len() as usize;
            let cut_index = shard.cut.iter().position(|(offset, _)| *offset == start);
            let (slice_index, offset_in_slice) = if cut_index.is_some() {
                (0, 0)
            } else {
                let start_usize = start as usize;
                let Some(idx) = slice_index_in(&shard.pages, start_usize, bytes) else {
                    continue;
                };
                (idx, start_usize - shard.pages[idx].offset)
            };
            dense.insert(
                tensor.name().to_owned(),
                MetalWeight {
                    rows,
                    cols,
                    encoding,
                    storage: MetalWeightStorage::Mapped {
                        shard_index,
                        slice_index,
                        offset_in_slice,
                        bytes,
                        cut_index,
                    },
                },
            );
        }
        Self {
            map: Some(map),
            dense,
            raw: HashMap::new(),
            raw_types: HashMap::new(),
        }
    }

    pub(crate) fn insert_raw(&mut self, name: impl Into<String>, buffer: DeviceBuffer) {
        let name = name.into();
        self.raw_types.remove(&name);
        self.raw.insert(name, buffer);
    }

    /// Inserts an uploaded raw tensor with its explicit GGUF element type.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by synthetic BF16 Metal tests and typed raw callers"
        )
    )]
    pub(crate) fn insert_raw_typed(
        &mut self,
        name: impl Into<String>,
        ty: GgufType,
        buffer: DeviceBuffer,
    ) {
        let name = name.into();
        self.raw_types.insert(name.clone(), ty);
        self.raw.insert(name, buffer);
    }

    /// Multiplies an F32 raw tensor by `scale` on the host and uploads the scaled copy, matching
    /// CUDA's `scale_raw_f32` fold of `logit_scale` into `output_norm.weight`.
    pub(crate) fn scale_raw_f32(
        &mut self,
        ctx: &MetalContext,
        family: &str,
        name: &str,
        scale: f32,
    ) -> Result<(), EngError> {
        let mut bytes = if let Some(buffer) = self.raw.get(name) {
            buffer.read(0, buffer.bytes())?
        } else if let Some(map) = &self.map {
            map.range(name)?.read()?
        } else {
            return Err(EngError::Checkpoint(format!(
                "{family}: tensor {name} is not resident as a raw tensor"
            )));
        };
        if !bytes.len().is_multiple_of(4) {
            return Err(EngError::Checkpoint(format!(
                "{family}: raw tensor {name} is not F32-sized"
            )));
        }
        for chunk in bytes.as_chunks_mut::<4>().0 {
            let value = f32::from_le_bytes(*chunk) * scale;
            *chunk = value.to_le_bytes();
        }
        let buffer = ctx.upload(&bytes)?;
        self.raw.insert(name.to_string(), buffer);
        Ok(())
    }

    /// Merges the gate of each pair into its query per head, as [`crate::weights::query_gate`]
    /// defines it: ONE resident matrix under the query name. The gate never becomes resident. The
    /// function reads the sources from the mapped file. The only copy the function holds is the
    /// merged matrix, and only for as long as its upload takes.
    pub(crate) fn fuse_gates(
        &mut self,
        ctx: &MetalContext,
        fuses: &[GateFuse],
    ) -> Result<(), EngError> {
        self.fuse_gates_with_qk_permute(ctx, fuses, false)
    }

    /// Like [`Self::fuse_gates`] for checkpoints whose query rows are stored in interleaved-RoPE
    /// order (`muse-glimmer`). The function permutes each query head's rows to half-split order
    /// before the gate rows merge behind them.
    pub(crate) fn fuse_gates_uninterleave_qk(
        &mut self,
        ctx: &MetalContext,
        fuses: &[GateFuse],
    ) -> Result<(), EngError> {
        self.fuse_gates_with_qk_permute(ctx, fuses, true)
    }

    fn fuse_gates_with_qk_permute(
        &mut self,
        ctx: &MetalContext,
        fuses: &[GateFuse],
        permute_q: bool,
    ) -> Result<(), EngError> {
        let map = self.map.as_ref().ok_or_else(|| {
            EngError::Checkpoint("a query/gate merge needs the mapped GGUF file".into())
        })?;
        for fuse in fuses {
            let source = |name: &str| -> Result<(&crate::weights::GgufTensor, &[u8]), EngError> {
                let tensor = map.header().tensor(name).ok_or_else(|| {
                    EngError::Checkpoint(format!("tensor {name} is fused but not in the file"))
                })?;
                let bytes = map.tensor_bytes(name)?;
                Ok((tensor, bytes))
            };
            let (query, q_bytes) = source(&fuse.query)?;
            let (gate, g_bytes) = source(&fuse.gate)?;
            let (rows, cols) = fused_shape(
                (query.ggml_type(), query.dims()),
                (gate.ggml_type(), gate.dims()),
                fuse.head_dim,
            )?;
            let Some(encoding) = self.dense.get(&fuse.query).map(|weight| weight.encoding) else {
                return Err(EngError::Checkpoint(format!(
                    "tensor {} is fused but is not a resident Metal weight",
                    fuse.query
                )));
            };
            let permuted = if permute_q {
                let q_rows = match query.dims() {
                    [_, rows] => usize::try_from(*rows).map_err(|_| {
                        EngError::Checkpoint(format!("tensor {} rows overflow", fuse.query))
                    })?,
                    _ => {
                        return Err(EngError::Checkpoint(format!(
                            "tensor {} is not a 2-D query",
                            fuse.query
                        )));
                    }
                };
                Some(permute_qk_rows(
                    q_bytes,
                    q_rows,
                    fuse.head_dim,
                    &fuse.query,
                )?)
            } else {
                None
            };
            let q_slice = permuted.as_deref().unwrap_or(q_bytes);
            let merged =
                merge_per_head(q_slice, g_bytes, q_slice.len() / (rows / 2), fuse.head_dim)?;
            self.dense.remove(&fuse.gate);
            self.dense.insert(
                fuse.query.clone(),
                MetalWeight {
                    rows,
                    cols,
                    encoding,
                    storage: MetalWeightStorage::Owned(ctx.upload(&merged)?),
                },
            );
        }
        Ok(())
    }

    /// Replaces named query/key tensors whose rows are stored in interleaved-RoPE order with
    /// half-split resident copies.
    pub(crate) fn uninterleave_qk_rows(
        &mut self,
        ctx: &MetalContext,
        names: &[String],
        head_dim: usize,
    ) -> Result<(), EngError> {
        let replacements = {
            let map = self.map.as_ref().ok_or_else(|| {
                EngError::Checkpoint("a query/key row reorder needs the mapped GGUF file".into())
            })?;
            let mut out = Vec::with_capacity(names.len());
            for name in names {
                let tensor = map.header().tensor(name).ok_or_else(|| {
                    EngError::Checkpoint(format!("tensor {name} is reordered but not in the file"))
                })?;
                let rows = match tensor.dims() {
                    [_, rows] => usize::try_from(*rows).map_err(|_| {
                        EngError::Checkpoint(format!("tensor {name} rows overflow"))
                    })?,
                    _ => {
                        return Err(EngError::Checkpoint(format!(
                            "tensor {name} is not a 2-D query/key"
                        )));
                    }
                };
                let Some(weight) = self.dense.get(name) else {
                    return Err(EngError::Checkpoint(format!(
                        "tensor {name} is reordered but is not a resident Metal weight"
                    )));
                };
                let bytes = map.tensor_bytes(name)?;
                let permuted = permute_qk_rows(bytes, rows, head_dim, name)?;
                out.push((
                    name.clone(),
                    rows,
                    weight.cols,
                    weight.encoding,
                    ctx.upload(&permuted)?,
                ));
            }
            out
        };
        for (name, rows, cols, encoding, buffer) in replacements {
            self.dense.insert(
                name,
                MetalWeight {
                    rows,
                    cols,
                    encoding,
                    storage: MetalWeightStorage::Owned(buffer),
                },
            );
        }
        Ok(())
    }

    pub(crate) fn insert_dense(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        dtype: DenseDtype,
        buffer: DeviceBuffer,
    ) {
        self.dense.insert(
            name.into(),
            MetalWeight {
                rows,
                cols,
                encoding: MetalWeightEncoding::Dense(dtype),
                storage: MetalWeightStorage::Owned(buffer),
            },
        );
    }

    pub(crate) fn insert_quant(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        quant: MetalQuantType,
        buffer: DeviceBuffer,
    ) {
        self.dense.insert(
            name.into(),
            MetalWeight {
                rows,
                cols,
                encoding: MetalWeightEncoding::Quant(quant),
                storage: MetalWeightStorage::Owned(buffer),
            },
        );
    }

    pub(crate) fn native(&self, family: &str, name: &str) -> Result<&MetalWeight, EngError> {
        self.dense.get(name).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "{family}: tensor {name} is not resident as a Metal dense weight"
            ))
        })
    }

    pub(crate) fn raw(&self, family: &str, name: &str) -> Result<DeviceRange<'_>, EngError> {
        if let Some(buffer) = self.raw.get(name) {
            return buffer.range(0, buffer.bytes());
        }
        if let Some(map) = &self.map {
            return map.range(name);
        }
        Err(EngError::Checkpoint(format!(
            "{family}: tensor {name} is not resident as a Metal raw tensor"
        )))
    }

    /// Returns a raw F16 or BF16 tensor together with its stored GGUF type.
    pub(crate) fn raw_half(
        &self,
        family: &str,
        name: &str,
    ) -> Result<(DeviceRange<'_>, GgufType), EngError> {
        if let Some(buffer) = self.raw.get(name) {
            let ty = self
                .raw_types
                .get(name)
                .copied()
                .or_else(|| {
                    self.map
                        .as_ref()
                        .and_then(|map| map.header().tensor(name).map(|t| t.ggml_type()))
                })
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "{family}: tensor {name} has no recorded raw element type"
                    ))
                })?;
            if !matches!(ty, GgufType::F16 | GgufType::Bf16) {
                return Err(EngError::Checkpoint(format!(
                    "{family}: tensor {name} has raw type {ty:?}, expected F16 or BF16"
                )));
            }
            return Ok((buffer.range(0, buffer.bytes())?, ty));
        }
        if let Some(map) = &self.map {
            let ty = map
                .header()
                .tensor(name)
                .map(|t| t.ggml_type())
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "{family}: tensor {name} is not resident as a Metal raw tensor"
                    ))
                })?;
            if !matches!(ty, GgufType::F16 | GgufType::Bf16) {
                return Err(EngError::Checkpoint(format!(
                    "{family}: tensor {name} has raw type {ty:?}, expected F16 or BF16"
                )));
            }
            return Ok((map.range(name)?, ty));
        }
        Err(EngError::Checkpoint(format!(
            "{family}: tensor {name} is not resident as a Metal raw tensor"
        )))
    }

    pub(crate) fn has_raw(&self, name: &str) -> bool {
        self.raw.contains_key(name)
            || self.map.as_ref().is_some_and(|map| {
                !map.excluded.contains(name) && map.header().tensor(name).is_some()
            })
    }

    pub(crate) fn dequantize_row(
        &self,
        family: &str,
        name: &str,
        row: usize,
    ) -> Result<Vec<f32>, EngError> {
        let Some(map) = &self.map else {
            return Err(EngError::Checkpoint(format!(
                "{family}: MetalWeights has no mapped GGUF file to read {name}"
            )));
        };
        map.dequantize_row(name, row)
    }

    #[cfg_attr(
        not(feature = "native-ane"),
        allow(dead_code, reason = "used by Metal+ANE co-execution")
    )]
    pub(crate) fn dequantize_matrix(
        &self,
        family: &str,
        name: &str,
    ) -> Result<(usize, usize, Vec<f32>), EngError> {
        let Some(map) = &self.map else {
            return Err(EngError::Checkpoint(format!(
                "{family}: MetalWeights has no mapped GGUF file to read {name}"
            )));
        };
        map.dequantize_matrix(name)
    }

    /// Storage range of a [`MetalWeight`] owned by this map (or its own uploaded buffer).
    pub(crate) fn weight_range<'a>(
        &'a self,
        weight: &'a MetalWeight,
    ) -> Result<DeviceRange<'a>, EngError> {
        match &weight.storage {
            MetalWeightStorage::Owned(buffer) => buffer.range(0, buffer.bytes()),
            MetalWeightStorage::Mapped {
                shard_index,
                slice_index,
                offset_in_slice,
                bytes,
                cut_index,
            } => {
                let map = self.map.as_ref().ok_or_else(|| {
                    EngError::BadRequest(
                        "mapped Metal weight used without its backing WeightMap".to_owned(),
                    )
                })?;
                let shard = &map.shards[*shard_index];
                if let Some(index) = *cut_index {
                    return shard.cut[index].1.range(0, *bytes);
                }
                shard.pages[*slice_index]
                    .buffer
                    .range(*offset_in_slice, *bytes)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::time::Instant;

    use half::bf16;

    use super::{WeightMap, permute_qk_rows};
    use crate::EngError;
    use crate::family::mapped_file::MappedFile;
    use crate::kernels::metal::testkit::{Rig, f32_bytes, floats};
    use crate::kernels::metal::{
        DenseDtype, DenseGemvCall, DenseGemvShape, DeviceBuffer, DeviceRange, dense_gemv_bytes,
    };
    use crate::weights::GgufType;

    fn elements(dims: &[u64]) -> usize {
        dims.iter().product::<u64>() as usize
    }

    fn payload_bytes(ty: GgufType, dims: &[u64]) -> u64 {
        match ty {
            GgufType::F32 => 4 * elements(dims) as u64,
            GgufType::Bf16 => 2 * elements(dims) as u64,
            _ => unreachable!("the types the tests write"),
        }
    }

    /// A finite BF16 weight from its index: -64 to 64 in steps of 1/32.
    fn weight(i: usize) -> bf16 {
        bf16::from_f32(((i % 4096) as f32 - 2048.0) * 0.03125)
    }

    /// A GGUF file of tensors and no key: 24 bytes, then `8 + name + 4 + 8 * dims + 4 + 8`
    /// bytes a tensor. The data start at the next multiple of 32 and every payload is padded
    /// to one, as the parser requires. An F32 payload counts up from 0.
    fn gguf_file(tensors: &[(&str, GgufType, &[u64])]) -> Vec<u8> {
        let mut out = vec![0x47, 0x47, 0x55, 0x46];
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut offset = 0u64;
        for (name, ty, dims) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in *dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += payload_bytes(*ty, dims).div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.reserve(offset as usize);
        for (_, ty, dims) in tensors {
            for i in 0..elements(dims) {
                match ty {
                    GgufType::F32 => out.extend_from_slice(&(i as f32).to_le_bytes()),
                    GgufType::Bf16 => {
                        out.extend_from_slice(&weight(i).to_bits().to_le_bytes());
                    }
                    _ => unreachable!("the types the tests write"),
                }
            }
            out.resize(out.len().div_ceil(32) * 32, 0);
        }
        out
    }

    fn written(bytes: &[u8]) -> tempfile::NamedTempFile {
        let mut file = tempfile::Builder::new()
            .prefix("metal-map-")
            .tempfile()
            .expect("a temp file");
        file.write_all(bytes).expect("the write");
        file.flush().expect("the flush");
        file
    }

    /// A dense matvec of the weight `w` in BF16: the activation and the result give the call
    /// its bytes.
    fn gemv<'b>(
        shape: DenseGemvShape,
        w: DeviceRange<'b>,
        x: &'b DeviceBuffer,
        y: &'b DeviceBuffer,
    ) -> DenseGemvCall<'b> {
        let need = dense_gemv_bytes(shape, DenseDtype::Bf16).expect("the call's bytes");
        DenseGemvCall {
            shape,
            dtype: DenseDtype::Bf16,
            w,
            x: x.range(0, need.x).expect("the activation's range"),
            y: y.range(0, need.y).expect("the result's range"),
        }
    }

    #[test]
    fn a_tensor_is_a_range_of_the_file_pages_until_the_last_page_cuts_it() {
        // 128 + 8,192 + 8,224 + 96 bytes: the last page is partial at 4 KiB and at 16 KiB.
        let bytes = gguf_file(&[
            ("a", GgufType::F32, &[2048]),
            ("b", GgufType::F32, &[2056]),
            ("c", GgufType::F32, &[24]),
        ]);
        assert_eq!(bytes.len(), 16640);
        let file = written(&bytes);
        let rig = Rig::new();
        let map = WeightMap::open(&rig.ctx, file.path(), 1 << 20).expect("the map");
        assert_eq!(map.header().tensors().len(), 3);
        assert_eq!(map.mapped_bytes(), 16384);
        let base = map.shards[0].file.as_ref().as_ptr() as usize;

        // `a` ends in the whole pages: its storage is the file's own, and no host write.
        let a = map.range("a").expect("a");
        assert_eq!(a.address(), base + 128);
        assert_eq!(a.read().expect("the read"), bytes[128..8320]);
        assert!(matches!(
            a.write(&bytes[128..8320]),
            Err(EngError::BadRequest(_))
        ));

        // `b` and `c` end in the last partial page: copies that hold the file's bytes.
        for (name, range) in [("b", 8320..16544usize), ("c", 16544..16640)] {
            let found = map.range(name).expect("a cut tensor");
            assert_ne!(found.address(), base + range.start);
            assert_eq!(found.read().expect("the read"), bytes[range]);
        }
        assert_eq!(map.shards[0].cut.len(), 2);
        assert!(matches!(map.range("d"), Err(EngError::BadRequest(_))));
        assert_eq!(rig.ctx.live_buffers(), 3);
    }

    #[test]
    fn the_dense_matvec_from_the_file_pages_gives_the_bits_an_upload_gives() {
        // `w` is BF16 [1024, 512], 1 MiB, and ends inside the whole pages; `tail` ends in the
        // last partial page. At 4 KiB and at 16 KiB pages the covered pages end at 1,064,960.
        let bytes = gguf_file(&[
            ("w", GgufType::Bf16, &[512, 1024]),
            ("tail", GgufType::F32, &[4096]),
        ]);
        assert_eq!(bytes.len(), 128 + 1_048_576 + 16_384);
        let file = written(&bytes);
        let rig = Rig::new();
        let map = WeightMap::open(&rig.ctx, file.path(), 1 << 20).expect("the map");
        assert_eq!(map.mapped_bytes(), 1_064_960);
        assert_eq!(map.shards[0].cut.len(), 1, "only the tail is a copy");
        let drawn: Vec<f32> = (0..2 * 512)
            .map(|i| (i % 997) as f32 * 0.001 - 0.5)
            .collect();
        let x = rig.ctx.upload(&f32_bytes(&drawn)).expect("the activation");
        let result = || {
            rig.ctx
                .upload(&vec![0u8; 2 * 1024 * 4])
                .expect("a result buffer")
        };
        let (y_upload, y_pages) = (result(), result());
        let uploaded = rig
            .ctx
            .upload(&bytes[128..128 + 1_048_576])
            .expect("the uploaded weight");
        let w_pages = map.range("w").expect("the weight from the pages");
        let w_upload = uploaded
            .range(0, 1_048_576)
            .expect("the uploaded weight's range");
        assert_eq!(
            w_pages.address(),
            map.shards[0].file.as_ref().as_ptr() as usize + 128
        );
        let shape = DenseGemvShape::packed(2, 1024, 512);

        rig.ctx
            .dense_gemv(gemv(shape, w_upload, &x, &y_upload))
            .expect("the upload's matvec");
        rig.ctx
            .dense_gemv(gemv(shape, w_pages, &x, &y_pages))
            .expect("the pages' matvec");
        let waited = y_upload.read(0, 2 * 1024 * 4).expect("the read");
        assert!(
            floats(&waited).iter().any(|value| *value != 0.0),
            "the results were written"
        );
        assert_eq!(
            y_pages.read(0, 2 * 1024 * 4).expect("the read"),
            waited,
            "one waited launch"
        );

        let mut frame = rig.ctx.frame_of(3);
        for _ in 0..5 {
            frame
                .dense_gemv(gemv(shape, w_pages, &x, &y_pages))
                .expect("a dispatch");
        }
        frame.drain().expect("the drain");
        assert_eq!(
            y_pages.read(0, 2 * 1024 * 4).expect("the read"),
            waited,
            "a frame of five dispatches"
        );
        assert_eq!(
            w_pages.read().expect("the read"),
            bytes[128..128 + 1_048_576],
            "the calls changed the file's pages"
        );
    }

    #[test]
    #[ignore = "prints the dense matvec's time from the file's pages against an upload"]
    fn the_dense_matvec_from_the_file_pages_is_timed() {
        // The vocabulary's projection, BF16 [200,058, 2304]: 921.9 MB on the pages, the tail
        // in the last partial page.
        const ROWS: usize = 200_058;
        const COLS: usize = 2304;
        const BYTES: usize = 2 * ROWS * COLS;
        let bytes = gguf_file(&[
            ("w", GgufType::Bf16, &[COLS as u64, ROWS as u64]),
            ("tail", GgufType::F32, &[4096]),
        ]);
        assert_eq!(bytes.len(), 128 + BYTES + 16_384);
        let file = written(&bytes);
        let rig = Rig::new();
        let map = WeightMap::open(&rig.ctx, file.path(), 1 << 20).expect("the map");
        assert_eq!(map.shards[0].cut.len(), 1, "only the tail is a copy");
        let drawn: Vec<f32> = (0..COLS).map(|i| (i % 997) as f32 * 0.001 - 0.5).collect();
        let x = rig.ctx.upload(&f32_bytes(&drawn)).expect("the activation");
        let y = rig
            .ctx
            .upload(&vec![0u8; ROWS * 4])
            .expect("a result buffer");
        let uploaded = rig
            .ctx
            .upload(&bytes[128..128 + BYTES])
            .expect("the uploaded weight");
        let pages = map.range("w").expect("the weight from the pages");
        let upload = uploaded
            .range(0, BYTES)
            .expect("the uploaded weight's range");
        let shape = DenseGemvShape::packed(1, ROWS, COLS);
        let rate = |us: f64| BYTES as f64 / us / 1e3;

        // The first launch from the pages, after the pass at open.
        let start = Instant::now();
        rig.ctx
            .dense_gemv(gemv(shape, pages, &x, &y))
            .expect("the first launch from the pages");
        println!(
            "mapped GEMV [{ROWS}, {COLS}] {:.1} MB: the first launch from the pages, wall {:.3} ms",
            BYTES as f64 / 1e6,
            start.elapsed().as_secs_f64() * 1e3
        );
        for round in 1..=2 {
            for (label, w) in [("an upload", upload), ("the file's pages", pages)] {
                let gpu_ns = rig
                    .ctx
                    .dense_gemv_timed(gemv(shape, w, &x, &y), 16)
                    .expect("sixteen launches");
                let each = gpu_ns as f64 / 1e3 / 16.0;
                println!(
                    "mapped GEMV round {round}, {label}: sixteen waited launches, {each:.3} us a launch, {:.1} GB/s",
                    rate(each)
                );
                let mut frame = rig.ctx.frame_of(64);
                for _ in 0..128 {
                    frame
                        .dense_gemv(gemv(shape, w, &x, &y))
                        .expect("a dispatch");
                }
                let each = frame.drain().expect("the drain") as f64 / 1e3 / 128.0;
                println!(
                    "mapped GEMV round {round}, {label}: 128 dispatches in a frame of 64, {each:.3} us a dispatch, {:.1} GB/s",
                    rate(each)
                );
            }
        }

        // The bits are the same from both storages.
        rig.ctx
            .dense_gemv(gemv(shape, upload, &x, &y))
            .expect("the upload's launch");
        let from_upload = y.read(0, ROWS * 4).expect("the read");
        rig.ctx
            .dense_gemv(gemv(shape, pages, &x, &y))
            .expect("the pages' launch");
        assert_eq!(
            y.read(0, ROWS * 4).expect("the read"),
            from_upload,
            "the pages give the upload's bits"
        );
    }

    #[test]
    #[ignore = "prints the first read of the file's pages: no pass, a GPU pass, a host read"]
    fn the_first_read_of_the_file_pages_is_timed() {
        // The vocabulary's projection again, BF16 [200,058, 2304]: 921.9 MB on the pages. One
        // file a pass: a file mapped before keeps whatever its first launch paid for.
        const ROWS: usize = 200_058;
        const COLS: usize = 2304;
        const BYTES: usize = 2 * ROWS * COLS;
        let bytes = gguf_file(&[
            ("w", GgufType::Bf16, &[COLS as u64, ROWS as u64]),
            ("tail", GgufType::F32, &[4096]),
        ]);
        let rig = Rig::new();
        let drawn: Vec<f32> = (0..COLS).map(|i| (i % 997) as f32 * 0.001 - 0.5).collect();
        let x = rig.ctx.upload(&f32_bytes(&drawn)).expect("the activation");
        let y = rig
            .ctx
            .upload(&vec![0u8; ROWS * 4])
            .expect("a result buffer");
        let shape = DenseGemvShape::packed(1, ROWS, COLS);
        let ms = |from: Instant| from.elapsed().as_secs_f64() * 1e3;
        let megabytes = 2.0 * ROWS as f64 * COLS as f64 / 1e6;

        for pass in [
            "no pass",
            "the GPU's pass",
            "a host read",
            "the GPU's pass, again",
        ] {
            let file = written(&bytes);
            // The map without its pass: `WeightMap::open` reads the pages, and that is the
            // pass the variants add or leave out.
            let mapped = MappedFile::open(file.path(), bytes.len() as u64).expect("the mapping");
            let buffer = rig.ctx.wrap_mapped(mapped.as_ref()).expect("the wrap");
            let pages = buffer.range(128, BYTES).expect("the weight from the pages");
            let start = Instant::now();
            let gpu_ms = match pass {
                "the GPU's pass" | "the GPU's pass, again" => {
                    Some(rig.ctx.read_pages(&buffer).expect("the pass") as f64 / 1e6)
                }
                "a host read" => {
                    // One byte a page of 16 KiB, read by the host.
                    let storage: &[u8] = mapped.as_ref();
                    let mut sum = 0u8;
                    for at in (0..storage.len()).step_by(16_384) {
                        sum ^= storage[at];
                    }
                    std::hint::black_box(sum);
                    None
                }
                _ => None,
            };
            let pass_ms = ms(start);
            let gpu = match gpu_ms {
                Some(value) => format!("{value:.3} ms"),
                None => "none".to_owned(),
            };
            let first = Instant::now();
            rig.ctx
                .dense_gemv(gemv(shape, pages, &x, &y))
                .expect("the first launch from the pages");
            let first_ms = ms(first);
            let second = Instant::now();
            rig.ctx
                .dense_gemv(gemv(shape, pages, &x, &y))
                .expect("the second launch from the pages");
            let second_ms = ms(second);
            println!(
                "page touch {megabytes:.1} MB, {pass}: the pass {pass_ms:.3} ms wall, the GPU {gpu}; the first launch {first_ms:.3} ms wall, the second {second_ms:.3} ms"
            );
        }
    }

    #[test]
    fn a_file_without_a_whole_page_or_without_a_header_is_refused_and_the_backend_lives() {
        let rig = Rig::new();
        // 128 + 1,024 bytes.
        let short = written(&gguf_file(&[("a", GgufType::F32, &[256])]));
        assert!(matches!(
            WeightMap::open(&rig.ctx, short.path(), 1 << 20),
            Err(EngError::BadRequest(_))
        ));
        let plain = written(&vec![0u8; 16640]);
        assert!(WeightMap::open(&rig.ctx, plain.path(), 1 << 20).is_err());

        // Each refusal made no buffer and did not fail the backend: an upload still works.
        assert_eq!(rig.ctx.live_buffers(), 0);
        let kept = rig
            .ctx
            .upload(&[7u8; 16])
            .expect("an upload after the refusals");
        assert_eq!(rig.ctx.live_buffers(), 1);
        drop(kept);
        assert_eq!(rig.ctx.live_buffers(), 0);
    }

    #[test]
    fn multi_slice_mapping_wraps_files_exceeding_longest_buffer_limit() {
        let bytes = gguf_file(&[
            ("a", GgufType::F32, &[4096]), // 16 KiB
            ("b", GgufType::F32, &[4096]), // 16 KiB
            ("c", GgufType::F32, &[4096]), // 16 KiB
            ("tail", GgufType::F32, &[64]),
        ]);
        let file = written(&bytes);
        let rig = Rig::new();
        let page = rig.ctx.page_size().expect("page size");
        let map = WeightMap::open_with_max_buffer(&rig.ctx, file.path(), 1 << 20, page * 2)
            .expect("multi-slice map");
        assert!(
            map.shards[0].pages.len() >= 2,
            "expected multiple zero-copy page slices, got {}",
            map.shards[0].pages.len()
        );
        for (i, name) in ["a", "b", "c", "tail"].into_iter().enumerate() {
            let range = map.range(name).expect(name);
            let t = map.header().tensor(name).expect("header tensor");
            let off = t.abs_offset() as usize;
            let want = &bytes[off..off + t.byte_len() as usize];
            assert_eq!(range.read().expect("read"), want, "tensor {i} ({name})");
        }
    }

    #[test]
    fn read_pages_touches_mapped_pages_and_passes_metal_debug_layer() {
        // Three 16 KiB Apple Silicon pages (49,152 bytes = 12 * 4 KiB strides).
        const PAGE_BYTES: usize = 3 * 16_384;
        let payload: Vec<u8> = (0..PAGE_BYTES)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8)
            .collect();
        let file = written(&payload);
        {
            let rig = Rig::new();
            let mapped =
                MappedFile::open(file.path(), payload.len() as u64).expect("open mapped file");
            let buffer = rig
                .ctx
                .wrap_mapped(mapped.as_ref())
                .expect("wrap mapped pages");
            assert_eq!(rig.ctx.live_buffers(), 1);
            let _gpu_ns = rig.ctx.read_pages(&buffer).expect("read mapped pages");
            assert_eq!(rig.ctx.live_buffers(), 1);
            assert_eq!(
                buffer.read(0, PAGE_BYTES).expect("read back mapped bytes"),
                payload
            );
        }

        if std::env::var_os("FIFI_METAL_READ_PAGES_DEBUG_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test binary path");
            let output = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "kernels::metal::weights::tests::read_pages_touches_mapped_pages_and_passes_metal_debug_layer",
                    "--nocapture",
                ])
                .env("MTL_DEBUG_LAYER", "1")
                .env("FIFI_METAL_READ_PAGES_DEBUG_CHILD", "1")
                .output()
                .expect("spawn MTL_DEBUG_LAYER=1 read_pages child");
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "MTL_DEBUG_LAYER=1 read_pages child exited with {}: stdout={stdout} stderr={stderr}",
                output.status
            );
            assert!(
                !stderr.contains("failed assertion") && !stderr.contains("Read-only bytes"),
                "MTL_DEBUG_LAYER=1 reported validation diagnostics: {stderr}"
            );
        }
    }

    #[test]
    fn permute_qk_rows_restores_half_split_order_per_head() {
        let rows = 16usize;
        let head_dim = 8usize;
        let source: Vec<u8> = (0..rows as u8).collect();
        let permuted =
            permute_qk_rows(&source, rows, head_dim, "blk.0.attn_k.weight").expect("permute rows");
        let head = &permuted[..head_dim];
        assert_eq!(head, &[0, 2, 4, 6, 1, 3, 5, 7]);
        assert_eq!(&permuted[head_dim..], &[8, 10, 12, 14, 9, 11, 13, 15]);
        assert!(permute_qk_rows(&source, 15, head_dim, "x").is_err());
    }

    fn split_gguf_shard(
        split_no: u16,
        split_count: u16,
        total_tensors: u64,
        tensors: &[(&str, GgufType, &[u64])],
    ) -> Vec<u8> {
        let mut out = vec![0x47, 0x47, 0x55, 0x46];
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut out, "split.no");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&split_no.to_le_bytes());
        push_str(&mut out, "split.count");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&split_count.to_le_bytes());
        push_str(&mut out, "split.tensors.count");
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&total_tensors.to_le_bytes());
        let mut offset = 0u64;
        for (name, ty, dims) in tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in *dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += payload_bytes(*ty, dims).div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.reserve(offset as usize);
        for (_, ty, dims) in tensors {
            for i in 0..elements(dims) {
                let seed = i + usize::from(split_no) * 1000;
                match ty {
                    GgufType::F32 => out.extend_from_slice(&(seed as f32).to_le_bytes()),
                    GgufType::Bf16 => {
                        out.extend_from_slice(&weight(seed).to_bits().to_le_bytes());
                    }
                    _ => unreachable!("the types the tests write"),
                }
            }
            out.resize(out.len().div_ceil(32) * 32, 0);
        }
        out
    }

    #[test]
    fn weight_map_opens_split_two_shard_gguf_and_reads_both_shards() {
        let dir = tempfile::tempdir().expect("tempdir");
        let s0_path = dir.path().join("split-00001-of-00002.gguf");
        let s1_path = dir.path().join("split-00002-of-00002.gguf");
        let s0 = split_gguf_shard(
            0,
            2,
            4,
            &[
                ("blk.0.attn_q.weight", GgufType::Bf16, &[32, 64]),
                ("pad0", GgufType::F32, &[4096]),
            ],
        );
        let s1 = split_gguf_shard(
            1,
            2,
            4,
            &[
                ("blk.0.attn_q_gate.weight", GgufType::Bf16, &[32, 64]),
                ("pad1", GgufType::F32, &[4096]),
            ],
        );
        std::fs::write(&s0_path, &s0).expect("write shard 0");
        std::fs::write(&s1_path, &s1).expect("write shard 1");

        let rig = Rig::new();
        let map = WeightMap::open(&rig.ctx, &s0_path, 1 << 20).expect("open split map");
        assert_eq!(map.shards.len(), 2);
        let q_bytes = map.tensor_bytes("blk.0.attn_q.weight").expect("q bytes");
        let g_bytes = map
            .tensor_bytes("blk.0.attn_q_gate.weight")
            .expect("g bytes");
        assert_eq!(
            map.range("blk.0.attn_q.weight")
                .expect("q range")
                .read()
                .expect("q read"),
            q_bytes
        );
        assert_eq!(
            map.range("blk.0.attn_q_gate.weight")
                .expect("g range")
                .read()
                .expect("g read"),
            g_bytes
        );
        let row = map
            .dequantize_row("blk.0.attn_q_gate.weight", 3)
            .expect("dequantize row from shard 1");
        assert_eq!(row.len(), 32);
        for (c, &got) in row.iter().enumerate() {
            assert_eq!(got, weight(1000 + 3 * 32 + c).to_f32());
        }

        let mut weights = super::MetalWeights::from_map(map);
        weights
            .fuse_gates(
                &rig.ctx,
                &[crate::weights::query_gate::GateFuse {
                    query: "blk.0.attn_q.weight".to_owned(),
                    gate: "blk.0.attn_q_gate.weight".to_owned(),
                    head_dim: 16,
                }],
            )
            .expect("cross-shard fuse_gates");
        let fused = weights
            .native("test", "blk.0.attn_q.weight")
            .expect("fused weight");
        assert_eq!(fused.n_rows(), 128);
        assert_eq!(fused.k(), 32);
    }

    #[test]
    fn weight_map_open_excluding_skips_mapping_excluded_tensor() {
        let bytes = gguf_file(&[
            ("blk.0.weight", GgufType::F32, &[16_384]),
            ("per_layer_token_embd.weight", GgufType::F32, &[16_384]),
        ]);
        let file = written(&bytes);
        let rig = Rig::new();
        let page = rig.ctx.page_size().expect("page size");
        let map = WeightMap::open_excluding(
            &rig.ctx,
            file.path(),
            1 << 20,
            &["per_layer_token_embd.weight"],
        )
        .expect("open excluding");
        assert!(
            map.header().tensor("per_layer_token_embd.weight").is_some(),
            "excluded tensor remains in header"
        );
        let excl_bytes = map
            .tensor_bytes("per_layer_token_embd.weight")
            .expect("host tensor_bytes for excluded tensor");
        assert_eq!(excl_bytes.len(), 65_536);
        assert!(matches!(
            map.range("per_layer_token_embd.weight"),
            Err(EngError::BadRequest(_))
        ));
        assert!(
            map.mapped_bytes() <= 65_536 + page,
            "excluded pages must stay unmapped: mapped={} page={page}",
            map.mapped_bytes()
        );
        let normal = map.range("blk.0.weight").expect("normal tensor mapped");
        assert_eq!(
            normal.read().expect("read normal"),
            map.tensor_bytes("blk.0.weight").expect("normal bytes")
        );
        let weights = super::MetalWeights::from_map(map);
        assert!(!weights.has_raw("per_layer_token_embd.weight"));
        assert!(weights.has_raw("blk.0.weight"));
    }
}
