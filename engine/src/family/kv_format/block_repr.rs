//! Authoritative representation-to-physical-backing layout contract (`KvBlockReprDesc`) derived
//! from [`KvFormat`], [`KvPlanePair`], and [`KvRowShape`].
//!
//! Coordinates Group C physical backing (`GpuKvBlockPool`, `StepProgressiveKvCoordinator`,
//! `Honeycomb`, `TierPlan`, `ResourceLedger`, and CUDA VMM) without assuming fixed `Int8G32`
//! plane strides or a fixed physical mapping granularity. Every physical byte count distinguishes:
//! - `numerical_bytes`: unpadded mathematical payload + scales + zero-points + global scales +
//!   residual bits.
//! - `allocated_bytes`: aligned sub-plane allocations inside each logical block.
//! - `physically_backed_bytes`: actual device/VMM backing rounded to the runtime driver
//!   granularity (`cuMemGetAllocationGranularity`).
//! - `occupied_bytes`: live token bytes currently populated plus any sink sidecar.

use sha2::{Digest, Sha256};

use super::{KvFormat, KvPlanePair, KvRowShape, KvSinkPolicy};
use crate::EngError;

/// Default intra-block sub-plane alignment (16 bytes for 128-bit coalesced vector loads).
pub(crate) const DEFAULT_PLANE_ALIGN: usize = 16;

/// Size in bytes of one logical-to-physical block-table entry (`u32`).
pub(crate) const BLOCK_TABLE_ENTRY_BYTES: usize = 4;

fn align_up(value: usize, align: usize) -> Result<usize, EngError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(EngError::BadRequest(format!(
            "kv block repr: alignment {align} must be a non-zero power of two"
        )));
    }
    value
        .checked_next_multiple_of(align)
        .ok_or_else(|| EngError::MemoryPlan("kv block repr: aligned size overflows usize".into()))
}

fn checked_mul(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::MemoryPlan("kv block repr: byte product overflows usize".into()))
}

fn checked_add(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_add(b)
        .ok_or_else(|| EngError::MemoryPlan("kv block repr: byte sum overflows usize".into()))
}

fn u64_to_usize(v: u64) -> Result<usize, EngError> {
    usize::try_from(v)
        .map_err(|_| EngError::MemoryPlan("kv block repr: u64 byte count overflows usize".into()))
}

/// Physical sub-plane layout of one K or V plane for one logical KV block of `block_tokens`
/// positions and one attention visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPlaneLayout {
    pub(crate) format: KvFormat,
    /// Primary code payload (`[kv_head][block_tokens][primary_row_bytes]`).
    pub(crate) primary_offset: usize,
    pub(crate) primary_payload_bytes: usize,
    /// Secondary split-plane payload (`hi2` for `Int6`, `hi1` for `Int5`, `qjl` for `Int3Qjl`,
    /// `0` for single-plane formats).
    pub(crate) secondary_offset: usize,
    pub(crate) secondary_payload_bytes: usize,
    /// Group scale or affine `(scale, zero)` parameter sub-plane.
    pub(crate) scale_offset: usize,
    pub(crate) scale_param_bytes: usize,
    /// Optional block-amortized second-level scale (e.g., `NvFp4` with `global_scale_bytes == 0`
    /// per row uses one FP32 scale per `(kv_head, block)` = `4 * heads_kv` bytes).
    pub(crate) block_global_scale_offset: usize,
    pub(crate) block_global_scale_bytes: usize,
    /// Exact unpadded numerical bytes (`primary + secondary + scale_param + block_global_scale`).
    pub(crate) numerical_bytes: usize,
    /// Metadata bytes (`scale_param + block_global_scale`).
    pub(crate) metadata_bytes: usize,
    /// Total aligned allocation bytes for this plane inside one block.
    pub(crate) aligned_bytes: usize,
}

impl KvPlaneLayout {
    pub(crate) fn build(
        format: KvFormat,
        row: KvRowShape,
        block_tokens: usize,
        plane_align: usize,
    ) -> Result<Self, EngError> {
        if block_tokens == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: block_tokens must be positive".into(),
            ));
        }
        let (primary_row_u64, secondary_row_u64) = format.split_plane_bytes(row)?;
        let scale_row_u64 = format.scale_bytes(row)?;
        let primary_payload_bytes = checked_mul(u64_to_usize(primary_row_u64)?, block_tokens)?;
        let secondary_payload_bytes = checked_mul(u64_to_usize(secondary_row_u64)?, block_tokens)?;
        let scale_param_bytes = checked_mul(u64_to_usize(scale_row_u64)?, block_tokens)?;
        let block_global_scale_bytes = match format {
            KvFormat::NvFp4 {
                global_scale_bytes: 0,
                ..
            } => checked_mul(u64_to_usize(row.heads_kv)?, 4)?,
            _ => 0,
        };

        let primary_offset = 0;
        let secondary_offset = align_up(primary_payload_bytes, plane_align)?;
        let scale_offset = if secondary_payload_bytes > 0 {
            align_up(
                checked_add(secondary_offset, secondary_payload_bytes)?,
                plane_align,
            )?
        } else {
            secondary_offset
        };
        let block_global_scale_offset = if scale_param_bytes > 0 {
            align_up(checked_add(scale_offset, scale_param_bytes)?, plane_align)?
        } else {
            scale_offset
        };
        let tail_end = checked_add(block_global_scale_offset, block_global_scale_bytes)?;
        let aligned_bytes = align_up(tail_end, plane_align)?;

        let payload_total = checked_add(primary_payload_bytes, secondary_payload_bytes)?;
        let metadata_bytes = checked_add(scale_param_bytes, block_global_scale_bytes)?;
        let numerical_bytes = checked_add(payload_total, metadata_bytes)?;

        Ok(Self {
            format,
            primary_offset,
            primary_payload_bytes,
            secondary_offset,
            secondary_payload_bytes,
            scale_offset,
            scale_param_bytes,
            block_global_scale_offset,
            block_global_scale_bytes,
            numerical_bytes,
            metadata_bytes,
            aligned_bytes,
        })
    }
}

/// Optional per-sequence high-precision leading sink sidecar layout (stored once per sequence
/// across all attention visits, not repeated per block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvSinkSidecarLayout {
    pub(crate) sink_tokens: usize,
    pub(crate) format: KvFormat,
    pub(crate) k_bytes_per_visit: usize,
    pub(crate) v_bytes_per_visit: usize,
    pub(crate) total_aligned_bytes: usize,
}

impl KvSinkSidecarLayout {
    pub(crate) fn from_policy(
        policy: KvSinkPolicy,
        row: KvRowShape,
        attend_slots: usize,
        plane_align: usize,
    ) -> Result<Option<Self>, EngError> {
        let (tokens, format) = match policy {
            KvSinkPolicy::None => return Ok(None),
            KvSinkPolicy::PreserveF16 { tokens } => (usize::from(tokens), KvFormat::F16),
            KvSinkPolicy::PreserveInt8 { tokens } => (usize::from(tokens), KvFormat::INT8_G32),
        };
        if tokens == 0 {
            return Ok(None);
        }
        let plane_pos = u64_to_usize(format.plane_position_bytes(row)?)?;
        let raw_plane = checked_mul(plane_pos, tokens)?;
        let k_bytes_per_visit = align_up(raw_plane, plane_align)?;
        let v_bytes_per_visit = k_bytes_per_visit;
        let per_visit = checked_add(k_bytes_per_visit, v_bytes_per_visit)?;
        let total_aligned_bytes = checked_mul(per_visit, attend_slots)?;
        Ok(Some(Self {
            sink_tokens: tokens,
            format,
            k_bytes_per_visit,
            v_bytes_per_visit,
            total_aligned_bytes,
        }))
    }
}

/// Four-category physical storage accounting report separating numerical bytes, allocated bytes,
/// physically backed bytes (at runtime VMM/driver granularity), and occupied bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KvStorageFootprintReport {
    /// Exact unpadded mathematical bytes for the requested block count (payload + scales/params).
    pub(crate) numerical_bytes: usize,
    /// Metadata subset (group scales, zero-points, global scales, sink sidecar, block-table entries).
    pub(crate) metadata_bytes: usize,
    /// Sink sidecar bytes (once per sequence across visits).
    pub(crate) sink_sidecar_bytes: usize,
    /// Total allocator bytes across `allocated_blocks` + sink sidecar + block table.
    pub(crate) allocated_bytes: usize,
    /// Actual physical backing bytes rounded to runtime `backing_granularity` (e.g. CUDA VMM).
    pub(crate) physically_backed_bytes: usize,
    /// Occupied bytes for `live_tokens` active positions (plus sink sidecar).
    pub(crate) occupied_bytes: usize,
    /// Transient workspace bytes reserved for conversion/split-KV scratch.
    pub(crate) workspace_bytes: usize,
}

/// Authoritative physical block descriptor derived from [`KvPlanePair`] and geometry for Group C
/// physical backing (`GpuKvBlockPool`, `StepProgressiveKvCoordinator`, CUDA VMM, and `Honeycomb`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvBlockReprDesc {
    pub(crate) pair: KvPlanePair,
    pub(crate) row: KvRowShape,
    pub(crate) attend_slots: usize,
    pub(crate) block_tokens: usize,
    pub(crate) plane_align: usize,
    pub(crate) k_plane: KvPlaneLayout,
    pub(crate) v_plane: KvPlaneLayout,
    pub(crate) sink_sidecar: Option<KvSinkSidecarLayout>,
}

impl KvBlockReprDesc {
    /// Derives a checked physical block layout descriptor from authoritative [`KvPlanePair`]
    /// semantics.
    pub(crate) fn derive(
        pair: KvPlanePair,
        row: KvRowShape,
        attend_slots: usize,
        block_tokens: usize,
        plane_align: usize,
    ) -> Result<Self, EngError> {
        if attend_slots == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: attend_slots must be positive".into(),
            ));
        }
        pair.validate(row)?;
        let k_plane = KvPlaneLayout::build(pair.k, row, block_tokens, plane_align)?;
        let v_plane = KvPlaneLayout::build(pair.v, row, block_tokens, plane_align)?;
        let sink_sidecar =
            KvSinkSidecarLayout::from_policy(pair.transform.sink, row, attend_slots, plane_align)?;
        Ok(Self {
            pair,
            row,
            attend_slots,
            block_tokens,
            plane_align,
            k_plane,
            v_plane,
            sink_sidecar,
        })
    }

    /// Unpadded numerical bytes per logical block across all `attend_slots` (K + V).
    pub(crate) fn numerical_bytes_per_block(&self) -> Result<usize, EngError> {
        let per_visit = checked_add(self.k_plane.numerical_bytes, self.v_plane.numerical_bytes)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Metadata bytes per logical block across all `attend_slots` (scales + zero-points +
    /// block-amortized global scales + one 4-byte block-table entry).
    pub(crate) fn metadata_bytes_per_block(&self) -> Result<usize, EngError> {
        let per_visit = checked_add(self.k_plane.metadata_bytes, self.v_plane.metadata_bytes)?;
        let visit_meta = checked_mul(per_visit, self.attend_slots)?;
        checked_add(visit_meta, BLOCK_TABLE_ENTRY_BYTES)
    }

    /// Allocated bytes per logical block across all `attend_slots` (aligned K + V sub-planes).
    pub(crate) fn allocated_bytes_per_block(&self) -> Result<usize, EngError> {
        let per_visit = checked_add(self.k_plane.aligned_bytes, self.v_plane.aligned_bytes)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Total aligned bytes of the optional per-sequence sink sidecar (`0` if `KvSinkPolicy::None`).
    pub(crate) fn sink_sidecar_bytes(&self) -> usize {
        self.sink_sidecar
            .map_or(0, |sidecar| sidecar.total_aligned_bytes)
    }

    /// Storage pages required to persist one logical block at `page_bytes` alignment (e.g. 4096).
    pub(crate) fn storage_pages_per_block(&self, page_bytes: usize) -> Result<usize, EngError> {
        if page_bytes == 0 || !page_bytes.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "kv block repr: storage page size {page_bytes} must be a power of two"
            )));
        }
        let alloc = self.allocated_bytes_per_block()?;
        Ok(alloc.div_ceil(page_bytes))
    }

    /// Computes a complete 4-category storage accounting report for a pool or sequence with
    /// `allocated_blocks`, `live_tokens`, runtime `backing_granularity` (queried from CUDA VMM or
    /// host allocator — never hardcoded), and `workspace_bytes`.
    pub(crate) fn footprint_report(
        &self,
        allocated_blocks: usize,
        live_tokens: usize,
        backing_granularity: usize,
        workspace_bytes: usize,
    ) -> Result<KvStorageFootprintReport, EngError> {
        if backing_granularity == 0 || !backing_granularity.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "kv block repr: backing_granularity {backing_granularity} must be a power of two"
            )));
        }
        let num_per_block = self.numerical_bytes_per_block()?;
        let meta_per_block = self.metadata_bytes_per_block()?;
        let alloc_per_block = self.allocated_bytes_per_block()?;
        let sink_sidecar_bytes = self.sink_sidecar_bytes();
        let table_bytes = checked_mul(allocated_blocks, BLOCK_TABLE_ENTRY_BYTES)?;

        let numerical_bytes = checked_add(
            checked_mul(num_per_block, allocated_blocks)?,
            sink_sidecar_bytes,
        )?;
        let metadata_bytes = checked_add(
            checked_mul(meta_per_block, allocated_blocks)?,
            sink_sidecar_bytes,
        )?;
        let raw_alloc = checked_add(
            checked_mul(alloc_per_block, allocated_blocks)?,
            checked_add(sink_sidecar_bytes, table_bytes)?,
        )?;
        let physically_backed_bytes = if raw_alloc == 0 {
            0
        } else {
            align_up(raw_alloc, backing_granularity)?
        };
        let pos_bytes = u64_to_usize(self.pair.layer_position_bytes(self.row)?)?;
        let live_raw = checked_mul(checked_mul(pos_bytes, live_tokens)?, self.attend_slots)?;
        let occupied_bytes = checked_add(live_raw, sink_sidecar_bytes)?;

        Ok(KvStorageFootprintReport {
            numerical_bytes,
            metadata_bytes,
            sink_sidecar_bytes,
            allocated_bytes: raw_alloc,
            physically_backed_bytes,
            occupied_bytes,
            workspace_bytes,
        })
    }

    /// Deterministic domain-separated SHA-256 identity of this physical block representation for
    /// Group C backing-generation checks and Honeycomb prefix compatibility.
    pub(crate) fn repr_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"fifi-kv-block-repr-v1");
        h.update(self.pair.k.canonical_name().as_bytes());
        h.update([0u8]);
        h.update(self.pair.v.canonical_name().as_bytes());
        h.update([0u8]);
        h.update(self.pair.transform.encode_bytes());
        h.update(self.row.heads_kv.to_le_bytes());
        h.update(self.row.head_dim.to_le_bytes());
        h.update((self.attend_slots as u64).to_le_bytes());
        h.update((self.block_tokens as u64).to_le_bytes());
        h.update((self.plane_align as u64).to_le_bytes());
        h.finalize().into()
    }
}
