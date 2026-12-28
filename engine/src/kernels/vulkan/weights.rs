//! Chunked device-local weight slab store for Vulkan compute kernels.
//!
//! [`VulkanWeights`] packs tensors on a 256-byte grid into `DEVICE_LOCAL` slabs sized at most
//! `min(max_storage_buffer_range, 2 GiB)`. Packing avoids hitting `max_memory_allocation_count`
//! across hundreds of model tensors while honoring strict storage-buffer range limits on software
//! drivers. A single reusable staging buffer streams bytes from disk or host memory.
//!
//! A [`VulkanWeights`] store must not outlive its [`VulkanContext`].

use std::collections::{HashMap, HashSet};

use super::buffer::VulkanBuffer;
use super::context::VulkanContext;
use super::device::VulkanRange;
use crate::EngError;
use crate::weights::{GgufType, GgufWeights};

/// Byte alignment between packed tensors inside one slab.
pub const WEIGHT_ALIGN: u64 = 256;

/// Upper cap on a single weight slab (2 GiB), further clamped by `max_storage_buffer_range`.
pub const MAX_SLAB_BYTES: u64 = 2 << 30;

/// Default reusable staging buffer capacity (64 MiB), clamped by `max_storage_buffer_range`.
pub const STAGING_CHUNK_BYTES: u64 = 64 << 20;

/// Supported matrix weight encodings inside [`VulkanWeights`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanWeightEncoding {
    /// Row-major `f32` values.
    F32,
    /// GGUF `Q8_0` blocks (34 bytes per 32 elements).
    Q80,
    /// GGUF `Q4_K` blocks (144 bytes per 256 elements).
    Q4K,
    /// GGUF `Q6_K` blocks (210 bytes per 256 elements).
    Q6K,
}

impl VulkanWeightEncoding {
    /// Maps a [`GgufType`] into a Vulkan weight encoding.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for unsupported GGUF tensor types.
    pub fn from_gguf(ty: GgufType) -> Result<Self, EngError> {
        match ty {
            GgufType::F32 => Ok(Self::F32),
            GgufType::Q80 => Ok(Self::Q80),
            GgufType::Q4K => Ok(Self::Q4K),
            GgufType::Q6K => Ok(Self::Q6K),
            other => Err(EngError::BadRequest(format!(
                "Vulkan backend does not support weight type {other:?}"
            ))),
        }
    }

    /// Returns the number of elements in one storage block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::Q80 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Returns the byte length of one storage block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Q80 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// Computes the exact byte size of a `[rows, k]` matrix in this encoding.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an unaligned `k` or an overflowing byte size.
    pub fn byte_len(self, rows: usize, k: usize) -> Result<u64, EngError> {
        let block = self.block_elems();
        if !k.is_multiple_of(block) {
            return Err(EngError::BadRequest(format!(
                "weight width {k} is not a multiple of {block} for {self:?}"
            )));
        }
        let blocks = k / block;
        rows.checked_mul(blocks)
            .and_then(|v| v.checked_mul(self.block_bytes()))
            .map(|v| v as u64)
            .ok_or_else(|| EngError::BadRequest("weight byte size overflows usize".to_owned()))
    }
}

/// One packed matrix tensor inside a [`VulkanWeights`] slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanWeight {
    slab: usize,
    offset: u64,
    bytes: u64,
    n_rows: usize,
    k: usize,
    encoding: VulkanWeightEncoding,
}

impl VulkanWeight {
    /// Returns the output row count (`n_rows`).
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns the input column width (`k`).
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Returns the matrix storage encoding.
    pub const fn encoding(&self) -> VulkanWeightEncoding {
        self.encoding
    }

    /// Returns the packed byte length.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Slab-backed `DEVICE_LOCAL` weight store for Vulkan step execution.
pub struct VulkanWeights {
    slabs: Vec<VulkanBuffer>,
    native: HashMap<String, VulkanWeight>,
    raw: HashMap<String, (usize, u64, u64)>,
}

/// Returns the required slab offset alignment for a device reporting `min_offset_align`.
pub fn effective_weight_align(min_offset_align: u64) -> u64 {
    WEIGHT_ALIGN.max(min_offset_align.max(1))
}

/// Aligns `offset` up to `align`, failing on zero alignment or overflow.
fn align_up(offset: u64, align: u64) -> Result<u64, EngError> {
    if align == 0 {
        return Err(EngError::BadRequest(
            "slab alignment must be above zero".to_owned(),
        ));
    }
    offset
        .checked_next_multiple_of(align)
        .ok_or_else(|| EngError::BadRequest("slab offset alignment overflow".to_owned()))
}

/// Slab placement list `(slab_index, byte_offset)` paired with per-slab byte sizes.
pub type SlabPlan = (Vec<(usize, u64)>, Vec<u64>);

/// Computes `(placements, slab_sizes)` packing each tensor at [`WEIGHT_ALIGN`] inside slabs no
/// larger than `slab_limit`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a zero `slab_limit` or a tensor larger than `slab_limit`.
pub fn plan_weight_slabs(sizes: &[(&str, u64)], slab_limit: u64) -> Result<SlabPlan, EngError> {
    plan_weight_slabs_aligned(sizes, slab_limit, WEIGHT_ALIGN)
}

/// Computes `(placements, slab_sizes)` packing each tensor at `align` inside slabs no larger than
/// `slab_limit`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a zero `slab_limit`, zero `align`, or a tensor larger
/// than `slab_limit`.
pub fn plan_weight_slabs_aligned(
    sizes: &[(&str, u64)],
    slab_limit: u64,
    align: u64,
) -> Result<SlabPlan, EngError> {
    if slab_limit == 0 {
        return Err(EngError::BadRequest(
            "slab limit must be above zero".to_owned(),
        ));
    }
    if align == 0 {
        return Err(EngError::BadRequest(
            "slab alignment must be above zero".to_owned(),
        ));
    }
    let mut placements = Vec::with_capacity(sizes.len());
    let mut slabs: Vec<u64> = Vec::new();
    for &(name, byte_len) in sizes {
        let alloc_size = byte_len
            .max(4)
            .checked_next_multiple_of(4)
            .ok_or_else(|| EngError::BadRequest("slab tensor size overflow".to_owned()))?;
        if alloc_size > slab_limit {
            return Err(EngError::BadRequest(format!(
                "tensor {name} ({alloc_size} bytes) exceeds slab limit ({slab_limit} bytes)"
            )));
        }
        let place_new = match slabs.last_mut() {
            Some(used) => {
                let start = align_up(*used, align)?;
                match start.checked_add(alloc_size) {
                    Some(end) if end <= slab_limit => {
                        *used = end;
                        placements.push((slabs.len() - 1, start));
                        false
                    }
                    _ => true,
                }
            }
            None => true,
        };
        if place_new {
            slabs.push(alloc_size);
            placements.push((slabs.len() - 1, 0));
        }
    }
    Ok((placements, slabs))
}

impl VulkanWeights {
    /// Creates an empty weight store holding no slabs or tensors.
    pub fn empty() -> Self {
        Self {
            slabs: Vec::new(),
            native: HashMap::new(),
            raw: HashMap::new(),
        }
    }

    /// Returns the number of allocated device-local slabs.
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Returns the total bytes allocated across all slabs.
    pub fn total_bytes(&self) -> u64 {
        self.slabs
            .iter()
            .fold(0u64, |acc, slab| acc.saturating_add(slab.size()))
    }

    /// Returns the native matrix metadata for `name`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an absent `name`.
    pub fn native(&self, family: &str, name: &str) -> Result<&VulkanWeight, EngError> {
        self.native
            .get(name)
            .ok_or_else(|| EngError::BadRequest(format!("{family}: missing Vulkan weight {name}")))
    }

    /// Returns the byte range for a native matrix weight inside its slab.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an invalid weight slab or out-of-bounds offset.
    pub fn weight_range(&self, weight: &VulkanWeight) -> Result<VulkanRange<'_>, EngError> {
        let slab = self
            .slabs
            .get(weight.slab)
            .ok_or_else(|| EngError::BadRequest("weight slab index out of range".to_owned()))?;
        let padded = weight
            .bytes
            .max(4)
            .checked_next_multiple_of(4)
            .ok_or_else(|| {
                EngError::BadRequest("weight padded byte length overflows u64".to_owned())
            })?;
        let bytes = usize::try_from(padded)
            .map_err(|_| EngError::BadRequest("weight byte length overflows usize".to_owned()))?;
        let offset = usize::try_from(weight.offset)
            .map_err(|_| EngError::BadRequest("weight offset overflows usize".to_owned()))?;
        VulkanRange::whole(slab)
            .slice(offset, bytes)
            .ok_or_else(|| EngError::BadRequest("weight range lies outside its slab".to_owned()))
    }

    /// Reports whether `raw` contains `name`.
    pub fn has_raw(&self, name: &str) -> bool {
        self.raw.contains_key(name)
    }

    /// Returns the byte range for raw tensor `name` inside its slab.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an absent `name` or out-of-bounds offset.
    pub fn raw(&self, family: &str, name: &str) -> Result<VulkanRange<'_>, EngError> {
        let &(slab_idx, offset, bytes) = self.raw.get(name).ok_or_else(|| {
            EngError::BadRequest(format!("{family}: missing Vulkan raw tensor {name}"))
        })?;
        let slab = self
            .slabs
            .get(slab_idx)
            .ok_or_else(|| EngError::BadRequest("raw slab index out of range".to_owned()))?;
        let len = usize::try_from(bytes)
            .map_err(|_| EngError::BadRequest("raw byte length overflows usize".to_owned()))?;
        let off = usize::try_from(offset)
            .map_err(|_| EngError::BadRequest("raw offset overflows usize".to_owned()))?;
        VulkanRange::whole(slab)
            .slice(off, len)
            .ok_or_else(|| EngError::BadRequest("raw range lies outside its slab".to_owned()))
    }

    /// Uploads in-memory raw and native tensors into packed device-local slabs.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] on invalid sizes or slab overflow, or
    /// [`EngError::Backend`] for failed Vulkan allocations or copies.
    pub fn from_host_tensors(
        context: &VulkanContext,
        raw_tensors: &[(&str, &[u8])],
        native_tensors: &[(&str, VulkanWeightEncoding, usize, usize, &[u8])],
    ) -> Result<Self, EngError> {
        let mut seen = HashSet::new();
        let mut sizes: Vec<(&str, u64)> =
            Vec::with_capacity(raw_tensors.len() + native_tensors.len());
        for &(name, bytes) in raw_tensors {
            if !seen.insert(name) {
                return Err(EngError::BadRequest(format!(
                    "duplicate Vulkan tensor name {name}"
                )));
            }
            sizes.push((name, bytes.len() as u64));
        }
        for &(name, encoding, rows, k, bytes) in native_tensors {
            if !seen.insert(name) {
                return Err(EngError::BadRequest(format!(
                    "duplicate Vulkan tensor name {name}"
                )));
            }
            let expected = encoding.byte_len(rows, k)?;
            if bytes.len() as u64 != expected {
                return Err(EngError::BadRequest(format!(
                    "tensor {name} has {} bytes, expected {expected} for [{rows}, {k}] {encoding:?}",
                    bytes.len()
                )));
            }
            sizes.push((name, expected));
        }
        let caps = context.capabilities();
        let slab_limit = caps.max_storage_buffer_range.min(MAX_SLAB_BYTES);
        let align = effective_weight_align(caps.min_storage_buffer_offset_alignment);
        let (placements, slab_sizes) = plan_weight_slabs_aligned(&sizes, slab_limit, align)?;
        let slabs = allocate_slabs(context, &slab_sizes)?;
        if slabs.is_empty() {
            return Ok(Self::empty());
        }
        let max_bytes = sizes.iter().map(|&(_, b)| b).max().unwrap_or(4);
        let staging_bytes = max_bytes.min(STAGING_CHUNK_BYTES).min(slab_limit).max(4);
        let staging = VulkanBuffer::staging(context, staging_bytes)?;

        let mut raw = HashMap::with_capacity(raw_tensors.len());
        for (idx, &(name, bytes)) in raw_tensors.iter().enumerate() {
            let (slab, offset) = placements[idx];
            if !bytes.is_empty() {
                VulkanBuffer::upload_with_staging(context, &staging, &slabs[slab], offset, bytes)?;
            }
            raw.insert(name.to_owned(), (slab, offset, bytes.len() as u64));
        }

        let mut native = HashMap::with_capacity(native_tensors.len());
        let base = raw_tensors.len();
        for (idx, &(name, encoding, n_rows, k, bytes)) in native_tensors.iter().enumerate() {
            let (slab, offset) = placements[base + idx];
            if !bytes.is_empty() {
                VulkanBuffer::upload_with_staging(context, &staging, &slabs[slab], offset, bytes)?;
            }
            native.insert(
                name.to_owned(),
                VulkanWeight {
                    slab,
                    offset,
                    bytes: bytes.len() as u64,
                    n_rows,
                    k,
                    encoding,
                },
            );
        }

        Ok(Self { slabs, native, raw })
    }

    /// Streams selected GGUF tensors into packed device-local slabs in `(shard, abs_offset)`
    /// order using one reusable staging buffer.
    ///
    /// One-dimensional tensors enter the raw map (`F32` required). Two-dimensional tensors enter
    /// the native matrix map (`F32`, `Q8_0`, `Q4_K`, or `Q6_K`).
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for missing tensors, unsupported dtypes, or tensors larger
    /// than `max_storage_buffer_range`, and [`EngError::Backend`] for Vulkan errors.
    pub(crate) fn load_gguf(
        context: &VulkanContext,
        weights: &GgufWeights,
        raw_names: &[&str],
        native_names: &[&str],
    ) -> Result<Self, EngError> {
        enum Entry<'a> {
            Raw(&'a str),
            Native(&'a str, VulkanWeightEncoding, usize, usize),
        }
        let mut seen = HashSet::new();
        let mut items: Vec<(usize, u64, u64, Entry<'_>)> = Vec::new();
        for &name in raw_names {
            if !seen.insert(name) {
                return Err(EngError::BadRequest(format!(
                    "gguf: duplicate Vulkan tensor name {name}"
                )));
            }
            let tensor = weights
                .header()
                .tensor(name)
                .ok_or_else(|| EngError::BadRequest(format!("gguf: missing raw tensor {name}")))?;
            if tensor.ggml_type() != GgufType::F32 || tensor.dims().len() != 1 {
                return Err(EngError::BadRequest(format!(
                    "gguf: raw tensor {name} must be 1D F32, got rank {} {:?}",
                    tensor.dims().len(),
                    tensor.ggml_type()
                )));
            }
            items.push((
                tensor.shard(),
                tensor.abs_offset(),
                tensor.byte_len(),
                Entry::Raw(name),
            ));
        }
        for &name in native_names {
            if !seen.insert(name) {
                return Err(EngError::BadRequest(format!(
                    "gguf: duplicate Vulkan tensor name {name}"
                )));
            }
            let tensor = weights.header().tensor(name).ok_or_else(|| {
                EngError::BadRequest(format!("gguf: missing native tensor {name}"))
            })?;
            let encoding = VulkanWeightEncoding::from_gguf(tensor.ggml_type())?;
            let dims = tensor.dims();
            if dims.len() != 2 {
                return Err(EngError::BadRequest(format!(
                    "gguf: native matrix {name} has rank {}, expected 2",
                    dims.len()
                )));
            }
            let k = usize::try_from(dims[0])
                .map_err(|_| EngError::BadRequest(format!("tensor {name} k overflows usize")))?;
            let n_rows = usize::try_from(dims[1])
                .map_err(|_| EngError::BadRequest(format!("tensor {name} rows overflows usize")))?;
            let expected = encoding.byte_len(n_rows, k)?;
            if tensor.byte_len() != expected {
                return Err(EngError::BadRequest(format!(
                    "gguf: native matrix {name} has {} bytes, expected {expected}",
                    tensor.byte_len()
                )));
            }
            items.push((
                tensor.shard(),
                tensor.abs_offset(),
                tensor.byte_len(),
                Entry::Native(name, encoding, n_rows, k),
            ));
        }
        items.sort_by_key(|&(shard, abs_off, _, _)| (shard, abs_off));

        let sizes: Vec<(&str, u64)> = items
            .iter()
            .map(|&(_, _, byte_len, ref entry)| match entry {
                Entry::Raw(name) | Entry::Native(name, _, _, _) => (*name, byte_len),
            })
            .collect();
        let caps = context.capabilities();
        let slab_limit = caps.max_storage_buffer_range.min(MAX_SLAB_BYTES);
        let align = effective_weight_align(caps.min_storage_buffer_offset_alignment);
        let (placements, slab_sizes) = plan_weight_slabs_aligned(&sizes, slab_limit, align)?;
        let slabs = allocate_slabs(context, &slab_sizes)?;
        if slabs.is_empty() {
            return Ok(Self::empty());
        }
        let max_bytes = sizes.iter().map(|&(_, b)| b).max().unwrap_or(4);
        let staging_bytes = max_bytes.min(STAGING_CHUNK_BYTES).min(slab_limit).max(4);
        let staging = VulkanBuffer::staging(context, staging_bytes)?;
        let mut scratch = vec![0u8; staging_bytes as usize];

        let mut raw = HashMap::new();
        let mut native = HashMap::new();
        for (idx, (_, _, byte_len, entry)) in items.into_iter().enumerate() {
            let (slab, dst_offset) = placements[idx];
            let name = match entry {
                Entry::Raw(n) | Entry::Native(n, _, _, _) => n,
            };
            let mut file_off = 0u64;
            while file_off < byte_len {
                let take = (byte_len - file_off).min(staging_bytes) as usize;
                weights.read_range(name, file_off, &mut scratch[..take])?;
                VulkanBuffer::upload_with_staging(
                    context,
                    &staging,
                    &slabs[slab],
                    dst_offset + file_off,
                    &scratch[..take],
                )?;
                file_off += take as u64;
            }
            match entry {
                Entry::Raw(n) => {
                    raw.insert(n.to_owned(), (slab, dst_offset, byte_len));
                }
                Entry::Native(n, encoding, n_rows, k) => {
                    native.insert(
                        n.to_owned(),
                        VulkanWeight {
                            slab,
                            offset: dst_offset,
                            bytes: byte_len,
                            n_rows,
                            k,
                            encoding,
                        },
                    );
                }
            }
        }
        Ok(Self { slabs, native, raw })
    }
}

fn allocate_slabs(
    context: &VulkanContext,
    slab_sizes: &[u64],
) -> Result<Vec<VulkanBuffer>, EngError> {
    let mut slabs = Vec::with_capacity(slab_sizes.len());
    for &size in slab_sizes {
        slabs.push(VulkanBuffer::device_local(context, size)?);
    }
    Ok(slabs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_weight_align_and_custom_slab_alignment() {
        assert_eq!(effective_weight_align(0), WEIGHT_ALIGN);
        assert_eq!(effective_weight_align(64), WEIGHT_ALIGN);
        assert_eq!(effective_weight_align(256), 256);
        assert_eq!(effective_weight_align(512), 512);
        assert_eq!(effective_weight_align(1024), 1024);

        let (places, slabs) =
            plan_weight_slabs_aligned(&[("a", 100), ("b", 200)], 2048, 512).expect("512 align");
        assert_eq!(places, vec![(0, 0), (0, 512)]);
        assert_eq!(slabs, vec![712]);

        let (places_1k, slabs_1k) =
            plan_weight_slabs_aligned(&[("a", 100), ("b", 200)], 2048, 1024).expect("1024 align");
        assert_eq!(places_1k, vec![(0, 0), (0, 1024)]);
        assert_eq!(slabs_1k, vec![1224]);

        assert!(matches!(
            plan_weight_slabs_aligned(&[("a", 100)], 2048, 0),
            Err(EngError::BadRequest(_))
        ));
    }
}
