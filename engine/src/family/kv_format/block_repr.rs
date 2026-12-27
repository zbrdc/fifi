//! Authoritative representation-to-physical-backing layout contract (`KvBlockReprDesc`, Contract B)
//! derived from [`KvFormat`], [`KvPlanePair`], [`KvTransformMeta`], and [`KvRowShape`].
//!
//! Coordinates Group C physical backing (`GpuKvBlockPool`, `StepProgressiveKvCoordinator`,
//! `Honeycomb`, `TierPlan`, `ResourceLedger`, and landed C1 CUDA VMM in `kernels::vmm_core`)
//! without assuming fixed `Int8G32` plane strides, symmetrical K/V planes, or a fixed physical
//! mapping granularity.
//!
//! Strict ownership and identity boundaries:
//! - `KvBlockReprDesc` owns pure deterministic numerical and sub-plane layout geometry, addressing
//!   layout, alignment requirements, provenance, precision-pinning policy, and versioned SHA-256
//!   identities ([`Self::numerical_repr_digest`] and [`Self::binary_layout_digest`]). Both digests
//!   are strictly independent of transient VA addresses, `State::epoch()`, R2c
//!   `State::backing_generation()`, `precision_pinned`, and qualification policy.
//! - Planning estimates ([`KvStorageFootprintReport`]) are strictly distinct from measured runtime
//!   physical commitments. Runtime `reserved_va_bytes`, `committed_physical_bytes`,
//!   `quarantined_bytes`, `outstanding_credits`, and `reclaimable_bytes` remain owned exclusively
//!   by `ResourceLedger` (Contract A) and the physical backing owner (and `reclaimable_bytes` is
//!   never derived from `committed - occupied`).
//! - Every footprint report separates mutually exclusive planning categories mapping 1:1 to
//!   Contract A's `PooledKvVmmTelemetryInput`:
//!   - `numerical_payload_bytes`: unpadded quantized/exact code payload (`primary + secondary`).
//!   - `metadata_bytes`: group scales, zero-points, and block-global scales.
//!   - `padding_bytes`: intra-block sub-plane alignment padding.
//!   - `sidecar_bytes`: fixed per-sequence sink sidecar bytes.
//!   - `block_table_bytes`: logical-to-physical block-table index entries.
//!   - `allocated_bytes`: exact disjoint sum of the five categories above.
//!   - `vmm_backed_bytes` & `estimated_vmm_stranded_bytes`: per-region VMM granularity rounding
//!     over `independent_vmm_regions`, leaving fixed conventional allocations unrounded.
//!   - `physically_backed_bytes`: `vmm_backed_bytes` plus unrounded fixed conventional allocations.
//!   - `occupied_bytes`: strictly `0` for `live_tokens == 0`. The field scales active rows
//!     (including QSA `ratio` pooling) and active sink occupancy `live_tokens.min(sink_tokens)`.

use sha2::{Digest, Sha256};

use super::{KvFormat, KvPlanePair, KvRowShape, KvSinkPolicy, KvTransformMeta};
use crate::EngError;
use crate::kernels::vmm_core::VmmDeviceCapabilities;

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

/// Logical state topology described by a [`KvBlockReprDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvBlockKind {
    /// Standard or asymmetric dual-plane attention K/V block (global, sliding-window, or relative).
    AttentionKv,
    /// Single-plane compressed latent state for Multi-Head Latent Attention
    /// (MLA, `v_plane = None`).
    MlaLatent,
    /// Single-plane sparse attention index keys (QSA `IndexKeys`, `v_plane = None`), storing one
    /// pooled index row per `ratio` logical tokens (`ratio >= 1`).
    QsaIndex { ratio: u32 },
}

impl KvBlockKind {
    const fn tag(self) -> u8 {
        match self {
            Self::AttentionKv => 1,
            Self::MlaLatent => 2,
            Self::QsaIndex { .. } => 3,
        }
    }

    const fn qsa_ratio(self) -> u32 {
        match self {
            Self::QsaIndex { ratio } => ratio,
            Self::AttentionKv | Self::MlaLatent => 1,
        }
    }
}

/// Semantic role of one contiguous sub-plane inside a logical KV/latent/index block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvPlaneRole {
    KeyPayload,
    KeySecondaryPayload,
    KeyScaleOrMeta,
    KeyBlockGlobalScale,
    ValuePayload,
    ValueSecondaryPayload,
    ValueScaleOrMeta,
    ValueBlockGlobalScale,
    LatentPayload,
    LatentSecondaryPayload,
    LatentScaleOrMeta,
    SparseIndexPayload,
    SparseIndexScale,
    AuxDerived,
}

/// Intra-plane tensor axis order of elements within a sub-plane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum KvAxisOrder {
    /// Interleaved rows `[token][head][dim]`.
    RowMajorInterleaved,
    /// Head-major split `[head][token][dim]` (default for `LoopStep` / `GpuKvBlockPool`).
    #[default]
    HeadMajorSplit,
    /// Position-major split `[token][head][dim]` with separate scale plane.
    PositionMajorSplit,
    /// Backend-defined packed contiguous block storage.
    PackedContiguous,
}

impl KvAxisOrder {
    const fn tag(self) -> u8 {
        match self {
            Self::RowMajorInterleaved => 1,
            Self::HeadMajorSplit => 2,
            Self::PositionMajorSplit => 3,
            Self::PackedContiguous => 4,
        }
    }
}

/// Outer addressing layout distinguishing fixed-VA head-major stride addressing from block-major
/// slab addressing without mandating either for Group C C2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvAddressingLayout {
    /// Fixed virtual-address stride `[n_kv_head][virtual_stride_rows][row_bytes]`.
    HeadMajorFixedVaStride { virtual_stride_rows: usize },
    /// Paged block-major slab `[block_idx][n_kv_head][block_tokens][row_bytes]`.
    BlockMajorSlab { block_tokens: usize },
}

impl KvAddressingLayout {
    const fn tag(self) -> u8 {
        match self {
            Self::HeadMajorFixedVaStride { .. } => 1,
            Self::BlockMajorSlab { .. } => 2,
        }
    }

    /// Address stride in rows (`virtual_stride_rows` for fixed-VA, `block_tokens` for slabs).
    pub(crate) const fn address_stride_rows(self) -> usize {
        match self {
            Self::HeadMajorFixedVaStride {
                virtual_stride_rows,
            } => virtual_stride_rows,
            Self::BlockMajorSlab { block_tokens } => block_tokens,
        }
    }

    fn validate(self) -> Result<(), EngError> {
        if self.address_stride_rows() == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: addressing stride rows must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Explicit separation of logical capacity, physical backing capacity, outer address stride,
/// kernel-visible mapped row bounds, and occupied live cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvCapacityBounds {
    /// Logical context ceiling permitted for the session/state.
    pub(crate) logical_capacity_tokens: usize,
    /// Currently backed physical row capacity (`<= logical_capacity_tokens` for elastic backing).
    pub(crate) physical_backing_tokens: usize,
    /// Addressing stride (`virtual_stride_rows` for fixed-VA or `block_tokens` for slabs).
    pub(crate) address_stride_rows: usize,
    /// Kernel-visible mapped row bound (`<= physical_backing_tokens`).
    pub(crate) mapped_rows: usize,
    /// Live populated token positions (`<= mapped_rows`).
    pub(crate) live_tokens: usize,
}

impl KvCapacityBounds {
    /// Validates monotonic invariant `live_tokens <= mapped_rows <= physical_backing_tokens <= logical_capacity_tokens`
    /// and `address_stride_rows > 0`.
    pub(crate) fn validate(self) -> Result<(), EngError> {
        if self.address_stride_rows == 0 {
            return Err(EngError::BadRequest(
                "kv capacity bounds: address_stride_rows must be positive".into(),
            ));
        }
        if self.live_tokens > self.mapped_rows
            || self.mapped_rows > self.physical_backing_tokens
            || self.physical_backing_tokens > self.logical_capacity_tokens
        {
            return Err(EngError::BadRequest(format!(
                "kv capacity bounds invariant violated: live={} mapped={} backed={} logical={}",
                self.live_tokens,
                self.mapped_rows,
                self.physical_backing_tokens,
                self.logical_capacity_tokens
            )));
        }
        Ok(())
    }
}

/// Physical placement of per-sequence high-precision attention-sink sidecars.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum KvSidecarPlacement {
    /// Inline tail inside each standalone plane buffer (`StandalonePlaneSubregions`).
    #[default]
    InlineTail,
    /// Separately backed fixed-size sidecar buffer outside VMM granularity rounding (matching
    /// `inference_cuda_kv_packed_slot_row`'s separate `k_sink`/`v_sink` pointers).
    SeparateFixedBuffer,
}

impl KvSidecarPlacement {
    const fn tag(self) -> u8 {
        match self {
            Self::InlineTail => 1,
            Self::SeparateFixedBuffer => 2,
        }
    }
}

/// Provenance of a cached block's numerical representation, guarding against silent lossy
/// conversion or treating up-casting of quantized blocks as information recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvReprProvenance {
    /// Exact reference floating-point representation (`F16`, `BF16`, `F32`).
    CanonicalExact,
    /// Authoritative lossy quantized representation (`Int8`, `Int6`, `Int5`, `Int4`, `FP8`, `MXFP4`,
    /// `NVFP4`, etc.). Up-casting does not recover lost precision.
    CanonicalQuantized,
    /// Regenerable auxiliary / derived side-representation backed by canonical state.
    DerivedRegenerable,
}

impl KvReprProvenance {
    const fn tag(self) -> u8 {
        match self {
            Self::CanonicalExact => 1,
            Self::CanonicalQuantized => 2,
            Self::DerivedRegenerable => 3,
        }
    }

    /// Derives default provenance from one authoritative [`KvFormat`].
    pub(crate) const fn from_format(format: KvFormat) -> Self {
        match format {
            KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32 => Self::CanonicalExact,
            _ => Self::CanonicalQuantized,
        }
    }

    /// Derives combined provenance for a K/V pair (`CanonicalExact` only for two exact planes).
    pub(crate) const fn from_pair(pair: KvPlanePair) -> Self {
        match (Self::from_format(pair.k), Self::from_format(pair.v)) {
            (Self::CanonicalExact, Self::CanonicalExact) => Self::CanonicalExact,
            _ => Self::CanonicalQuantized,
        }
    }
}

/// Persisted representation-digest wire version for fail-closed Honeycomb / snapshot migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum KvReprDigestVersion {
    /// Legacy Phase C Slice 1–2 single-hash `"fifi-kv-block-repr-v1"` digest (attention K/V only).
    V1 = 1,
    /// Contract B versioned binary-layout digest `"fifi-kv-bin-layout-v2"` layered atop
    /// `"fifi-kv-num-repr-v2"`.
    V2 = 2,
}

impl KvReprDigestVersion {
    /// Parses a persisted digest version byte, failing closed on any unknown tag.
    pub(crate) fn from_u8(raw: u8) -> Result<Self, EngError> {
        match raw {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            _ => Err(EngError::Checkpoint(format!(
                "kv block repr: unsupported persisted digest version {raw}"
            ))),
        }
    }
}

/// Parses a `[version_byte, 32-byte digest]` record, failing closed on wrong length or unknown
/// version.
pub(crate) fn parse_versioned_repr_digest(
    bytes: &[u8],
) -> Result<(KvReprDigestVersion, [u8; 32]), EngError> {
    if bytes.len() != 33 {
        return Err(EngError::Checkpoint(format!(
            "kv block repr: expected 33-byte versioned digest record, got {}",
            bytes.len()
        )));
    }
    let version = KvReprDigestVersion::from_u8(bytes[0])?;
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&bytes[1..33]);
    Ok((version, digest))
}

/// One typed sub-plane entry emitted by [`KvBlockReprDesc::subplanes_per_visit`] for opaque
/// consumption by Group C physical pools, CoW copies, VMM slabs, and Honeycomb NVMe extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvBlockSubplane {
    pub(crate) role: KvPlaneRole,
    pub(crate) byte_offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) element_align: u32,
    pub(crate) axis_order: KvAxisOrder,
}

/// Physical sub-plane layout of one K, V, latent, or sparse-index plane for `block_tokens`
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
    /// Unpadded code payload bytes (`primary_payload_bytes + secondary_payload_bytes`).
    pub(crate) payload_bytes: usize,
    /// Metadata bytes (`scale_param_bytes + block_global_scale_bytes`).
    pub(crate) metadata_bytes: usize,
    /// Exact unpadded numerical bytes (`payload_bytes + metadata_bytes`).
    pub(crate) numerical_bytes: usize,
    /// End byte offset after the last non-empty sub-plane without trailing block-tail padding.
    pub(crate) unaligned_tail_bytes: usize,
    /// Total aligned allocation bytes for this plane inside one block.
    pub(crate) aligned_bytes: usize,
    /// Intra-plane alignment padding (`aligned_bytes - numerical_bytes`).
    pub(crate) padding_bytes: usize,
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
        let secondary_offset = if secondary_payload_bytes == 0 {
            primary_payload_bytes
        } else {
            align_up(primary_payload_bytes, plane_align)?
        };
        let after_secondary = checked_add(secondary_offset, secondary_payload_bytes)?;
        let scale_offset = if scale_param_bytes == 0 {
            after_secondary
        } else {
            align_up(after_secondary, plane_align)?
        };
        let after_scales = checked_add(scale_offset, scale_param_bytes)?;
        let block_global_scale_offset = if block_global_scale_bytes == 0 {
            after_scales
        } else {
            align_up(after_scales, plane_align)?
        };
        let unaligned_tail_bytes =
            checked_add(block_global_scale_offset, block_global_scale_bytes)?;
        let aligned_bytes = align_up(unaligned_tail_bytes, plane_align)?;

        let payload_bytes = checked_add(primary_payload_bytes, secondary_payload_bytes)?;
        let metadata_bytes = checked_add(scale_param_bytes, block_global_scale_bytes)?;
        let numerical_bytes = checked_add(payload_bytes, metadata_bytes)?;
        let padding_bytes = aligned_bytes.saturating_sub(numerical_bytes);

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
            payload_bytes,
            metadata_bytes,
            numerical_bytes,
            unaligned_tail_bytes,
            aligned_bytes,
            padding_bytes,
        })
    }

    fn append_subplanes(
        &self,
        base_offset: usize,
        element_align: u32,
        axis_order: KvAxisOrder,
        roles: (KvPlaneRole, KvPlaneRole, KvPlaneRole, KvPlaneRole),
        out: &mut Vec<KvBlockSubplane>,
    ) {
        let (r_pri, r_sec, r_scale, r_global) = roles;
        if self.primary_payload_bytes > 0 {
            out.push(KvBlockSubplane {
                role: r_pri,
                byte_offset: base_offset.saturating_add(self.primary_offset) as u64,
                byte_len: self.primary_payload_bytes as u64,
                element_align,
                axis_order,
            });
        }
        if self.secondary_payload_bytes > 0 {
            out.push(KvBlockSubplane {
                role: r_sec,
                byte_offset: base_offset.saturating_add(self.secondary_offset) as u64,
                byte_len: self.secondary_payload_bytes as u64,
                element_align,
                axis_order,
            });
        }
        if self.scale_param_bytes > 0 {
            out.push(KvBlockSubplane {
                role: r_scale,
                byte_offset: base_offset.saturating_add(self.scale_offset) as u64,
                byte_len: self.scale_param_bytes as u64,
                element_align,
                axis_order,
            });
        }
        if self.block_global_scale_bytes > 0 {
            out.push(KvBlockSubplane {
                role: r_global,
                byte_offset: base_offset.saturating_add(self.block_global_scale_offset) as u64,
                byte_len: self.block_global_scale_bytes as u64,
                element_align,
                axis_order,
            });
        }
    }
}

/// Optional per-sequence high-precision leading sink sidecar layout (stored once per sequence
/// across all attention visits, not repeated per block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvSinkSidecarLayout {
    pub(crate) sink_tokens: usize,
    pub(crate) format: KvFormat,
    pub(crate) placement: KvSidecarPlacement,
    pub(crate) k_bytes_per_visit: usize,
    pub(crate) v_bytes_per_visit: usize,
    pub(crate) total_aligned_bytes: usize,
}

impl KvSinkSidecarLayout {
    /// Unaligned per-visit single-plane sink bytes for `policy` (supports both `PreserveF16` and
    /// `PreserveInt8`), shared between [`KvSinkSidecarLayout`] and `StandalonePlaneSubregions`.
    pub(crate) fn plane_bytes_for_policy(
        policy: KvSinkPolicy,
        row: KvRowShape,
    ) -> Result<usize, EngError> {
        let (tokens, format) = match policy {
            KvSinkPolicy::None => return Ok(0),
            KvSinkPolicy::PreserveF16 { tokens } => (usize::from(tokens), KvFormat::F16),
            KvSinkPolicy::PreserveInt8 { tokens } => (usize::from(tokens), KvFormat::INT8_G32),
        };
        if tokens == 0 {
            return Ok(0);
        }
        let plane_pos = u64_to_usize(format.plane_position_bytes(row)?)?;
        checked_mul(plane_pos, tokens)
    }

    pub(crate) fn from_policy(
        policy: KvSinkPolicy,
        row: KvRowShape,
        attend_slots: usize,
        has_v_plane: bool,
        plane_align: usize,
        placement: KvSidecarPlacement,
    ) -> Result<Option<Self>, EngError> {
        let (tokens, format) = match policy {
            KvSinkPolicy::None => return Ok(None),
            KvSinkPolicy::PreserveF16 { tokens } => (usize::from(tokens), KvFormat::F16),
            KvSinkPolicy::PreserveInt8 { tokens } => (usize::from(tokens), KvFormat::INT8_G32),
        };
        if tokens == 0 {
            return Ok(None);
        }
        let raw_plane = Self::plane_bytes_for_policy(policy, row)?;
        let k_bytes_per_visit = align_up(raw_plane, plane_align)?;
        let v_bytes_per_visit = if has_v_plane { k_bytes_per_visit } else { 0 };
        let per_visit = checked_add(k_bytes_per_visit, v_bytes_per_visit)?;
        let total_aligned_bytes = checked_mul(per_visit, attend_slots)?;
        Ok(Some(Self {
            sink_tokens: tokens,
            format,
            placement,
            k_bytes_per_visit,
            v_bytes_per_visit,
            total_aligned_bytes,
        }))
    }

    /// Occupied sink sidecar bytes for `live_tokens` active positions (`0` for `live_tokens == 0`,
    /// scaling linearly up to `sink_tokens`).
    pub(crate) fn occupied_bytes(
        &self,
        row: KvRowShape,
        attend_slots: usize,
        live_tokens: usize,
    ) -> Result<usize, EngError> {
        let active_sinks = live_tokens.min(self.sink_tokens);
        if active_sinks == 0 {
            return Ok(0);
        }
        let plane_pos = u64_to_usize(self.format.plane_position_bytes(row)?)?;
        let planes = if self.v_bytes_per_visit > 0 { 2 } else { 1 };
        let per_visit = checked_mul(checked_mul(plane_pos, active_sinks)?, planes)?;
        checked_mul(per_visit, attend_slots)
    }
}

/// Mutually exclusive deterministic physical storage planning estimate derived from
/// [`KvBlockReprDesc`], mapping 1:1 to Contract A's `PooledKvVmmTelemetryInput` (`occupied_bytes`,
/// `sidecar_bytes`, `padding_bytes`).
///
/// Strictly a planning estimate: runtime `reserved_va_bytes`, `committed_physical_bytes`,
/// `quarantined_bytes`, `outstanding_credits`, and `reclaimable_bytes` remain owned exclusively by
/// `ResourceLedger` and the physical backing owner (never derived from `committed - occupied`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KvStorageFootprintReport {
    /// Unpadded code payload bytes across `allocated_blocks` (`primary + secondary`, disjoint).
    pub(crate) numerical_payload_bytes: usize,
    /// Unpadded metadata bytes across `allocated_blocks` (scales + zero-points + block-global
    /// scales, disjoint from `numerical_payload_bytes`, `sidecar_bytes`, and `block_table_bytes`).
    pub(crate) metadata_bytes: usize,
    /// Intra-block sub-plane alignment padding bytes across `allocated_blocks` (disjoint).
    pub(crate) padding_bytes: usize,
    /// Fixed per-sequence sink sidecar bytes (once per sequence across visits, disjoint).
    pub(crate) sidecar_bytes: usize,
    /// Fixed logical-to-physical block-table index bytes (`allocated_blocks * 4`, disjoint).
    pub(crate) block_table_bytes: usize,
    /// Exact disjoint allocator total:
    /// `numerical_payload_bytes + metadata_bytes + padding_bytes + sidecar_bytes + block_table_bytes`.
    pub(crate) allocated_bytes: usize,
    /// Number of independently mapped VMM backing regions used to compute `vmm_backed_bytes`.
    pub(crate) independent_vmm_regions: usize,
    /// Estimated VMM-backed physical bytes rounded per independent VMM region to runtime
    /// `backing_granularity` (never rounding `SeparateFixedBuffer` sidecars or `block_table_bytes`).
    pub(crate) vmm_backed_bytes: usize,
    /// Estimated physical bytes stranded by per-region VMM granularity rounding.
    pub(crate) estimated_vmm_stranded_bytes: usize,
    /// Estimated total physical backing (`vmm_backed_bytes` + unrounded fixed conventional buffers).
    pub(crate) physically_backed_bytes: usize,
    /// Occupied bytes for `live_tokens` active positions (`0` for `live_tokens == 0`, honoring QSA
    /// `ratio` row pooling and active sink occupancy `live_tokens.min(sink_tokens)`).
    pub(crate) occupied_bytes: usize,
    /// Transient workspace bytes estimated for conversion or split-KV scratch.
    pub(crate) workspace_bytes: usize,
}

impl KvStorageFootprintReport {
    /// Exact unpadded numerical total (`numerical_payload_bytes + metadata_bytes`, excluding
    /// padding, block tables, and separate sidecars).
    pub(crate) const fn numerical_bytes(&self) -> usize {
        self.numerical_payload_bytes
            .saturating_add(self.metadata_bytes)
    }
}

/// Storage-page alignment summary for one logical KV block at a queried direct-I/O page size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPageAlignedBlockPlan {
    pub(crate) block_tokens: usize,
    pub(crate) payload_bytes: usize,
    pub(crate) disk_extent_bytes: usize,
    pub(crate) storage_pages: usize,
    pub(crate) padding_bytes: usize,
}

impl KvPageAlignedBlockPlan {
    /// Reports whether one logical block fills an exact integer count of storage pages.
    pub(crate) const fn is_page_exact(&self) -> bool {
        self.padding_bytes == 0
    }
}

fn select_page_aligned_with<F>(
    page_bytes: usize,
    min_block_tokens: usize,
    max_block_tokens: usize,
    mut build_plan: F,
) -> Result<KvPageAlignedBlockPlan, EngError>
where
    F: FnMut(usize) -> Result<KvPageAlignedBlockPlan, EngError>,
{
    if page_bytes == 0 || !page_bytes.is_power_of_two() {
        return Err(EngError::BadRequest(format!(
            "kv block repr: storage page size {page_bytes} must be a power of two"
        )));
    }
    if min_block_tokens == 0 || !min_block_tokens.is_power_of_two() {
        return Err(EngError::BadRequest(format!(
            "kv block repr: min_block_tokens {min_block_tokens} must be a power of two"
        )));
    }
    if max_block_tokens == 0 || !max_block_tokens.is_power_of_two() {
        return Err(EngError::BadRequest(format!(
            "kv block repr: max_block_tokens {max_block_tokens} must be a power of two"
        )));
    }
    if min_block_tokens > max_block_tokens {
        return Err(EngError::BadRequest(format!(
            "kv block repr: min_block_tokens {min_block_tokens} exceeds max_block_tokens {max_block_tokens}"
        )));
    }
    let mut best: Option<KvPageAlignedBlockPlan> = None;
    let mut bt = min_block_tokens;
    loop {
        let cand = build_plan(bt)?;
        if cand.is_page_exact() {
            return Ok(cand);
        }
        best = Some(match best {
            None => cand,
            Some(prev) => {
                let cand_num = (cand.padding_bytes as u128) * (prev.disk_extent_bytes as u128);
                let prev_num = (prev.padding_bytes as u128) * (cand.disk_extent_bytes as u128);
                if cand_num < prev_num { cand } else { prev }
            }
        });
        if bt == max_block_tokens {
            break;
        }
        bt = checked_mul(bt, 2)?;
    }
    Ok(best.expect("non-empty power-of-two candidate range"))
}

/// Authoritative physical block descriptor (Contract B) derived from [`KvFormat`] / [`KvPlanePair`]
/// and geometry for Group C physical backing (`GpuKvBlockPool`, `StepProgressiveKvCoordinator`,
/// CUDA VMM, and `Honeycomb`).
///
/// Covers dual-plane K/V (uniform and asymmetric), single-plane MLA latent state (`v_format = None`,
/// `v_plane = None`), and single-plane QSA sparse index keys (`QsaIndex { ratio }`, `v_format = None`,
/// `v_plane = None`) without fabricating dummy value formats or assuming fixed `Int8G32` layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvBlockReprDesc {
    pub(crate) kind: KvBlockKind,
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) transform: KvTransformMeta,
    pub(crate) row: KvRowShape,
    pub(crate) attend_slots: usize,
    pub(crate) block_tokens: usize,
    pub(crate) plane_align: usize,
    pub(crate) axis_order: KvAxisOrder,
    pub(crate) addressing: KvAddressingLayout,
    pub(crate) provenance: KvReprProvenance,
    pub(crate) precision_pinned: bool,
    pub(crate) k_plane: KvPlaneLayout,
    pub(crate) v_plane: Option<KvPlaneLayout>,
    pub(crate) sink_sidecar: Option<KvSinkSidecarLayout>,
}

impl KvBlockReprDesc {
    /// Derives a validated dual-plane K/V physical block layout descriptor from authoritative
    /// [`KvPlanePair`] semantics.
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
        let per_visit_aligned = checked_add(k_plane.aligned_bytes, v_plane.aligned_bytes)?;
        let _ = checked_mul(per_visit_aligned, attend_slots)?;
        let sink_sidecar = KvSinkSidecarLayout::from_policy(
            pair.transform.sink,
            row,
            attend_slots,
            true,
            plane_align,
            KvSidecarPlacement::InlineTail,
        )?;
        Ok(Self {
            kind: KvBlockKind::AttentionKv,
            k_format: pair.k,
            v_format: Some(pair.v),
            transform: pair.transform,
            row,
            attend_slots,
            block_tokens,
            plane_align,
            axis_order: KvAxisOrder::HeadMajorSplit,
            addressing: KvAddressingLayout::BlockMajorSlab { block_tokens },
            provenance: KvReprProvenance::from_pair(pair),
            precision_pinned: false,
            k_plane,
            v_plane: Some(v_plane),
            sink_sidecar,
        })
    }

    /// Derives a validated single-plane MLA compressed latent block descriptor (`v_format = None`,
    /// `v_plane = None`).
    pub(crate) fn derive_mla_latent(
        format: KvFormat,
        transform: KvTransformMeta,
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
        let _ = format.plane_position_bytes(row)?;
        transform.validate_for_formats(format, None, row.head_dim)?;
        let k_plane = KvPlaneLayout::build(format, row, block_tokens, plane_align)?;
        let _ = checked_mul(k_plane.aligned_bytes, attend_slots)?;
        let sink_sidecar = KvSinkSidecarLayout::from_policy(
            transform.sink,
            row,
            attend_slots,
            false,
            plane_align,
            KvSidecarPlacement::InlineTail,
        )?;
        Ok(Self {
            kind: KvBlockKind::MlaLatent,
            k_format: format,
            v_format: None,
            transform,
            row,
            attend_slots,
            block_tokens,
            plane_align,
            axis_order: KvAxisOrder::HeadMajorSplit,
            addressing: KvAddressingLayout::BlockMajorSlab { block_tokens },
            provenance: KvReprProvenance::from_format(format),
            precision_pinned: false,
            k_plane,
            v_plane: None,
            sink_sidecar,
        })
    }

    /// Derives a validated single-plane QSA sparse index key block descriptor (`v_format = None`,
    /// `v_plane = None`) with explicit pooling `ratio >= 1` (`live_tokens.div_ceil(ratio)` rows).
    pub(crate) fn derive_qsa_index(
        format: KvFormat,
        row: KvRowShape,
        attend_slots: usize,
        block_tokens: usize,
        ratio: u32,
        plane_align: usize,
    ) -> Result<Self, EngError> {
        if attend_slots == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: attend_slots must be positive".into(),
            ));
        }
        if ratio == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: QSA index ratio must be positive".into(),
            ));
        }
        let _ = format.plane_position_bytes(row)?;
        KvTransformMeta::NONE.validate_for_formats(format, None, row.head_dim)?;
        let k_plane = KvPlaneLayout::build(format, row, block_tokens, plane_align)?;
        let _ = checked_mul(k_plane.aligned_bytes, attend_slots)?;
        Ok(Self {
            kind: KvBlockKind::QsaIndex { ratio },
            k_format: format,
            v_format: None,
            transform: KvTransformMeta::NONE,
            row,
            attend_slots,
            block_tokens,
            plane_align,
            axis_order: KvAxisOrder::RowMajorInterleaved,
            addressing: KvAddressingLayout::BlockMajorSlab { block_tokens },
            provenance: KvReprProvenance::from_format(format),
            precision_pinned: false,
            k_plane,
            v_plane: None,
            sink_sidecar: None,
        })
    }

    /// Returns the dual-plane [`KvPlanePair`] for attention K/V descriptors (`None` for
    /// single-plane MLA latent or QSA sparse index descriptors).
    pub(crate) const fn plane_pair(&self) -> Option<KvPlanePair> {
        match self.v_format {
            Some(v) => Some(KvPlanePair {
                k: self.k_format,
                v,
                transform: self.transform,
            }),
            None => None,
        }
    }

    /// Marks whether user precision policy prohibits automatic lossy conversion on this block.
    pub(crate) const fn with_precision_pinned(mut self, pinned: bool) -> Self {
        self.precision_pinned = pinned;
        self
    }

    /// Overrides intra-plane tensor axis ordering for backends using non-default plane layouts.
    pub(crate) const fn with_axis_order(mut self, axis_order: KvAxisOrder) -> Self {
        self.axis_order = axis_order;
        self
    }

    /// Overrides the outer addressing layout (`HeadMajorFixedVaStride` vs `BlockMajorSlab`).
    /// For `BlockMajorSlab`, `block_tokens` must match `self.block_tokens`.
    pub(crate) fn with_addressing(
        mut self,
        addressing: KvAddressingLayout,
    ) -> Result<Self, EngError> {
        addressing.validate()?;
        if let KvAddressingLayout::BlockMajorSlab { block_tokens } = addressing
            && block_tokens != self.block_tokens
        {
            return Err(EngError::BadRequest(format!(
                "kv block repr: BlockMajorSlab block_tokens {block_tokens} must match descriptor block_tokens {}",
                self.block_tokens
            )));
        }
        self.addressing = addressing;
        Ok(self)
    }

    /// Overrides sink sidecar placement (`InlineTail` vs `SeparateFixedBuffer`).
    pub(crate) fn with_sidecar_placement(mut self, placement: KvSidecarPlacement) -> Self {
        if let Some(sidecar) = &mut self.sink_sidecar {
            sidecar.placement = placement;
        }
        self
    }

    /// Overrides representation provenance (e.g., marking a derived regenerable cache tier).
    pub(crate) const fn with_provenance(mut self, provenance: KvReprProvenance) -> Self {
        self.provenance = provenance;
        self
    }

    /// True for policies that permit transactional representation conversion (`!precision_pinned`).
    pub(crate) const fn is_convertible(&self) -> bool {
        !self.precision_pinned
    }

    /// True for single-plane state topologies (MLA latent, QSA sparse index keys).
    pub(crate) const fn is_single_plane(&self) -> bool {
        self.v_plane.is_none()
    }

    /// Device sub-plane alignment requirement in bytes.
    pub(crate) fn gpu_align_bytes(&self) -> u32 {
        u32::try_from(self.plane_align).unwrap_or(u32::MAX)
    }

    /// Effective stored rows for `live_tokens` (`0` for `live_tokens == 0` and `div_ceil(ratio)`
    /// for `QsaIndex { ratio }`).
    pub(crate) const fn effective_live_rows(&self, live_tokens: usize) -> usize {
        if live_tokens == 0 {
            return 0;
        }
        match self.kind {
            KvBlockKind::QsaIndex { ratio } => live_tokens.div_ceil(ratio as usize),
            KvBlockKind::AttentionKv | KvBlockKind::MlaLatent => live_tokens,
        }
    }

    /// Flat deterministic list of non-empty sub-planes for one attention visit within a logical
    /// block. The list has 1 sub-plane for MLA F16, 2 for standard F16 or QSA Int8G32, and 4 for
    /// standard Int8G32. The list has up to 6–8 sub-planes for split-plane Int6/Int5/NVFP4
    /// dual-plane K/V.
    pub(crate) fn subplanes_per_visit(&self) -> Vec<KvBlockSubplane> {
        let mut out = Vec::with_capacity(8);
        let align = self.gpu_align_bytes();
        let primary_roles = match self.kind {
            KvBlockKind::AttentionKv => (
                KvPlaneRole::KeyPayload,
                KvPlaneRole::KeySecondaryPayload,
                KvPlaneRole::KeyScaleOrMeta,
                KvPlaneRole::KeyBlockGlobalScale,
            ),
            KvBlockKind::MlaLatent => (
                KvPlaneRole::LatentPayload,
                KvPlaneRole::LatentSecondaryPayload,
                KvPlaneRole::LatentScaleOrMeta,
                KvPlaneRole::AuxDerived,
            ),
            KvBlockKind::QsaIndex { .. } => (
                KvPlaneRole::SparseIndexPayload,
                KvPlaneRole::AuxDerived,
                KvPlaneRole::SparseIndexScale,
                KvPlaneRole::AuxDerived,
            ),
        };
        self.k_plane
            .append_subplanes(0, align, self.axis_order, primary_roles, &mut out);
        if let Some(v_plane) = self.v_plane {
            v_plane.append_subplanes(
                self.k_plane.aligned_bytes,
                align,
                self.axis_order,
                (
                    KvPlaneRole::ValuePayload,
                    KvPlaneRole::ValueSecondaryPayload,
                    KvPlaneRole::ValueScaleOrMeta,
                    KvPlaneRole::ValueBlockGlobalScale,
                ),
                &mut out,
            );
        }
        out
    }

    /// Unpadded code payload bytes per logical block across all `attend_slots`.
    pub(crate) fn payload_bytes_per_block(&self) -> Result<usize, EngError> {
        let v_pay = self.v_plane.map_or(0, |v| v.payload_bytes);
        let per_visit = checked_add(self.k_plane.payload_bytes, v_pay)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Unpadded numerical bytes (`payload + metadata`) per logical block across all `attend_slots`.
    pub(crate) fn numerical_bytes_per_block(&self) -> Result<usize, EngError> {
        let v_num = self.v_plane.map_or(0, |v| v.numerical_bytes);
        let per_visit = checked_add(self.k_plane.numerical_bytes, v_num)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Metadata bytes per logical block across all `attend_slots` (scales + zero-points +
    /// block-amortized global scales, disjoint from block-table entries and sink sidecars).
    pub(crate) fn metadata_bytes_per_block(&self) -> Result<usize, EngError> {
        let v_meta = self.v_plane.map_or(0, |v| v.metadata_bytes);
        let per_visit = checked_add(self.k_plane.metadata_bytes, v_meta)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Intra-block alignment padding bytes per logical block across all `attend_slots`.
    pub(crate) fn padding_bytes_per_block(&self) -> Result<usize, EngError> {
        let v_pad = self.v_plane.map_or(0, |v| v.padding_bytes);
        let per_visit = checked_add(self.k_plane.padding_bytes, v_pad)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Allocated bytes per logical block across all `attend_slots` (aligned sub-planes).
    pub(crate) fn allocated_bytes_per_block(&self) -> Result<usize, EngError> {
        let v_alloc = self.v_plane.map_or(0, |v| v.aligned_bytes);
        let per_visit = checked_add(self.k_plane.aligned_bytes, v_alloc)?;
        checked_mul(per_visit, self.attend_slots)
    }

    /// Total aligned bytes of the optional per-sequence sink sidecar: `0` for `KvSinkPolicy::None`.
    pub(crate) fn sink_sidecar_bytes(&self) -> usize {
        self.sink_sidecar
            .map_or(0, |sidecar| sidecar.total_aligned_bytes)
    }

    /// Storage pages required to persist one logical block at queried direct-I/O `page_bytes`
    /// alignment (e.g. `4096`).
    pub(crate) fn storage_pages_per_block(&self, page_bytes: usize) -> Result<usize, EngError> {
        if page_bytes == 0 || !page_bytes.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "kv block repr: storage page size {page_bytes} must be a power of two"
            )));
        }
        let alloc = self.allocated_bytes_per_block()?;
        Ok(alloc.div_ceil(page_bytes))
    }

    /// Persisted extent size in bytes for one logical block rounded up to queried direct-I/O
    /// `page_bytes` alignment (e.g., `4096` for Honeycomb / `SessionParkStore` C3).
    pub(crate) fn disk_extent_bytes(&self, page_bytes: usize) -> Result<usize, EngError> {
        let pages = self.storage_pages_per_block(page_bytes)?;
        checked_mul(pages, page_bytes)
    }

    /// Computes trailing alignment padding bytes for one persisted block at `page_bytes`.
    pub(crate) fn storage_padding_bytes(&self, page_bytes: usize) -> Result<usize, EngError> {
        let extent = self.disk_extent_bytes(page_bytes)?;
        let alloc = self.allocated_bytes_per_block()?;
        Ok(extent.saturating_sub(alloc))
    }

    /// Reports whether one logical block fills an exact integer count of `page_bytes` pages.
    pub(crate) fn is_storage_page_aligned(&self, page_bytes: usize) -> Result<bool, EngError> {
        Ok(self.storage_padding_bytes(page_bytes)? == 0)
    }

    /// Builds the storage-page alignment summary for this block descriptor at `page_bytes`.
    pub(crate) fn page_alignment_plan(
        &self,
        page_bytes: usize,
    ) -> Result<KvPageAlignedBlockPlan, EngError> {
        if page_bytes == 0 || !page_bytes.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "kv block repr: storage page size {page_bytes} must be a power of two"
            )));
        }
        let payload_bytes = self.allocated_bytes_per_block()?;
        let storage_pages = payload_bytes.div_ceil(page_bytes);
        let disk_extent_bytes = checked_mul(storage_pages, page_bytes)?;
        Ok(KvPageAlignedBlockPlan {
            block_tokens: self.block_tokens,
            payload_bytes,
            disk_extent_bytes,
            storage_pages,
            padding_bytes: disk_extent_bytes.saturating_sub(payload_bytes),
        })
    }

    /// Selects a power-of-two `block_tokens` value for dual-plane K/V at `page_bytes`.
    ///
    /// Computes each candidate via [`Self::derive`] with `plane_align = 1` to include
    /// block-amortized scales (such as `NvFp4` with `global_scale_bytes = 0`).
    /// Returns the smallest page-exact candidate in `min_block_tokens..=max_block_tokens`.
    /// Falls back to the candidate with the lowest padding ratio, keeping the smaller count on ties.
    pub(crate) fn select_page_aligned_dual_block_tokens(
        pair: KvPlanePair,
        row: KvRowShape,
        attend_slots: usize,
        page_bytes: usize,
        min_block_tokens: usize,
        max_block_tokens: usize,
    ) -> Result<KvPageAlignedBlockPlan, EngError> {
        select_page_aligned_with(page_bytes, min_block_tokens, max_block_tokens, |bt| {
            Self::derive(pair, row, attend_slots, bt, 1)?.page_alignment_plan(page_bytes)
        })
    }

    /// Selects a power-of-two `block_tokens` value for a single-plane cache at `page_bytes`.
    ///
    /// Computes each candidate via [`Self::derive_mla_latent`] with `plane_align = 1` to include
    /// block-amortized scales.
    /// Returns the smallest page-exact candidate in `min_block_tokens..=max_block_tokens`.
    /// Falls back to the candidate with the lowest padding ratio, keeping the smaller count on ties.
    pub(crate) fn select_page_aligned_single_block_tokens(
        format: KvFormat,
        row: KvRowShape,
        attend_slots: usize,
        page_bytes: usize,
        min_block_tokens: usize,
        max_block_tokens: usize,
    ) -> Result<KvPageAlignedBlockPlan, EngError> {
        select_page_aligned_with(page_bytes, min_block_tokens, max_block_tokens, |bt| {
            Self::derive_mla_latent(format, KvTransformMeta::NONE, row, attend_slots, bt, 1)?
                .page_alignment_plan(page_bytes)
        })
    }

    /// Computes a mutually exclusive storage planning estimate assuming a single unified VMM
    /// backing region (`independent_vmm_regions = 1`). See [`Self::footprint_report_with_regions`]
    /// for multi-region (e.g., separate K/V or per-layer) VMM granularity rounding.
    pub(crate) fn footprint_report(
        &self,
        allocated_blocks: usize,
        live_tokens: usize,
        backing_granularity: usize,
        workspace_bytes: usize,
    ) -> Result<KvStorageFootprintReport, EngError> {
        self.footprint_report_with_regions(
            allocated_blocks,
            live_tokens,
            backing_granularity,
            1,
            workspace_bytes,
        )
    }

    /// Computes a mutually exclusive storage planning estimate with explicit per-region VMM
    /// rounding across `independent_vmm_regions >= 1` regions, leaving fixed conventional
    /// allocations (`block_table_bytes` and `SeparateFixedBuffer` `sidecar_bytes`) unrounded.
    pub(crate) fn footprint_report_with_regions(
        &self,
        allocated_blocks: usize,
        live_tokens: usize,
        backing_granularity: usize,
        independent_vmm_regions: usize,
        workspace_bytes: usize,
    ) -> Result<KvStorageFootprintReport, EngError> {
        if backing_granularity == 0 || !backing_granularity.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "kv block repr: backing_granularity {backing_granularity} must be a power of two"
            )));
        }
        if independent_vmm_regions == 0 {
            return Err(EngError::BadRequest(
                "kv block repr: independent_vmm_regions must be positive".into(),
            ));
        }
        let payload_per_block = self.payload_bytes_per_block()?;
        let meta_per_block = self.metadata_bytes_per_block()?;
        let pad_per_block = self.padding_bytes_per_block()?;
        let alloc_per_block = self.allocated_bytes_per_block()?;

        let numerical_payload_bytes = checked_mul(payload_per_block, allocated_blocks)?;
        let metadata_bytes = checked_mul(meta_per_block, allocated_blocks)?;
        let padding_bytes = checked_mul(pad_per_block, allocated_blocks)?;
        let block_alloc_total = checked_mul(alloc_per_block, allocated_blocks)?;
        let sidecar_bytes = self.sink_sidecar_bytes();
        let block_table_bytes = checked_mul(allocated_blocks, BLOCK_TABLE_ENTRY_BYTES)?;

        let allocated_bytes = checked_add(
            block_alloc_total,
            checked_add(sidecar_bytes, block_table_bytes)?,
        )?;

        let sidecar_is_separate = self
            .sink_sidecar
            .is_some_and(|s| s.placement == KvSidecarPlacement::SeparateFixedBuffer);
        let (vmm_region_alloc_total, fixed_conventional_bytes) = if allocated_blocks == 0 {
            // With zero allocated VMM blocks, no VMM region is backed; any sequence sidecar is
            // counted strictly as fixed conventional allocation.
            (0, checked_add(sidecar_bytes, block_table_bytes)?)
        } else if sidecar_is_separate {
            (
                block_alloc_total,
                checked_add(sidecar_bytes, block_table_bytes)?,
            )
        } else {
            (
                checked_add(block_alloc_total, sidecar_bytes)?,
                block_table_bytes,
            )
        };

        let vmm_backed_bytes = if vmm_region_alloc_total == 0 {
            0
        } else {
            // O(1) checked per-region rounding: `rem_regions` carry `base_per_region + 1` bytes
            // and the remaining `independent_vmm_regions - rem_regions` carry `base_per_region`.
            let base_per_region = vmm_region_alloc_total / independent_vmm_regions;
            let rem_regions = vmm_region_alloc_total % independent_vmm_regions;
            let non_rem_regions = independent_vmm_regions - rem_regions;
            let hi_part = if rem_regions > 0 {
                let hi_sz = align_up(checked_add(base_per_region, 1)?, backing_granularity)?;
                checked_mul(rem_regions, hi_sz)?
            } else {
                0
            };
            let lo_part = if non_rem_regions > 0 && base_per_region > 0 {
                let lo_sz = align_up(base_per_region, backing_granularity)?;
                checked_mul(non_rem_regions, lo_sz)?
            } else {
                0
            };
            checked_add(hi_part, lo_part)?
        };
        let estimated_vmm_stranded_bytes = vmm_backed_bytes.saturating_sub(vmm_region_alloc_total);
        let physically_backed_bytes = checked_add(vmm_backed_bytes, fixed_conventional_bytes)?;

        // Zero-live-token invariant: occupied_bytes is strictly 0 when live_tokens == 0.
        let occupied_bytes = if live_tokens == 0 {
            0
        } else {
            let live_rows = self.effective_live_rows(live_tokens);
            let pos_bytes = if let Some(pair) = self.plane_pair() {
                u64_to_usize(pair.layer_position_bytes(self.row)?)?
            } else {
                u64_to_usize(self.k_format.plane_position_bytes(self.row)?)?
            };
            let live_raw = checked_mul(checked_mul(pos_bytes, live_rows)?, self.attend_slots)?;
            let live_sink = match self.sink_sidecar {
                Some(sidecar) => {
                    sidecar.occupied_bytes(self.row, self.attend_slots, live_tokens)?
                }
                None => 0,
            };
            checked_add(live_raw, live_sink)?
        };

        Ok(KvStorageFootprintReport {
            numerical_payload_bytes,
            metadata_bytes,
            padding_bytes,
            sidecar_bytes,
            block_table_bytes,
            allocated_bytes,
            independent_vmm_regions,
            vmm_backed_bytes,
            estimated_vmm_stranded_bytes,
            physically_backed_bytes,
            occupied_bytes,
            workspace_bytes,
        })
    }

    /// Computes a planning estimate using the live runtime granularity queried by Group C's C1
    /// [`VmmDeviceCapabilities`] substrate (`cuMemGetAllocationGranularity`). Fails closed for
    /// unsupported VMM or an invalid granularity.
    pub(crate) fn footprint_report_for_vmm(
        &self,
        allocated_blocks: usize,
        live_tokens: usize,
        vmm_caps: &VmmDeviceCapabilities,
        workspace_bytes: usize,
    ) -> Result<KvStorageFootprintReport, EngError> {
        self.footprint_report_for_vmm_with_regions(
            allocated_blocks,
            live_tokens,
            vmm_caps,
            1,
            workspace_bytes,
        )
    }

    /// Multi-region variant of [`Self::footprint_report_for_vmm`].
    pub(crate) fn footprint_report_for_vmm_with_regions(
        &self,
        allocated_blocks: usize,
        live_tokens: usize,
        vmm_caps: &VmmDeviceCapabilities,
        independent_vmm_regions: usize,
        workspace_bytes: usize,
    ) -> Result<KvStorageFootprintReport, EngError> {
        if !vmm_caps.supported || vmm_caps.recommended_granularity == 0 {
            let reason = vmm_caps.refusal.map_or("vmm_unsupported", |r| r.as_str());
            return Err(EngError::BadRequest(format!(
                "kv block repr: cannot derive VMM physical backing estimate ({reason})"
            )));
        }
        self.footprint_report_with_regions(
            allocated_blocks,
            live_tokens,
            vmm_caps.recommended_granularity,
            independent_vmm_regions,
            workspace_bytes,
        )
    }

    /// Pure numerical-representation SHA-256 identity (`"fifi-kv-num-repr-v2"`).
    ///
    /// Hashes topology (`kind` + QSA `ratio`), authoritative formats (`k_format`, `v_format`),
    /// `transform`, `row` geometry, and `provenance`. Strictly independent of VA addresses,
    /// `State::epoch()`, R2c `State::backing_generation()`, `precision_pinned`, qualification
    /// policy, and slab layout/padding/stride.
    pub(crate) fn numerical_repr_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"fifi-kv-num-repr-v2");
        h.update([self.kind.tag()]);
        h.update(self.kind.qsa_ratio().to_le_bytes());
        h.update(self.k_format.canonical_name().as_bytes());
        h.update([0u8]);
        if let Some(vf) = self.v_format {
            h.update([1u8]);
            h.update(vf.canonical_name().as_bytes());
        } else {
            h.update([0u8]);
        }
        h.update([0u8]);
        h.update(self.transform.encode_bytes());
        h.update(self.row.heads_kv.to_le_bytes());
        h.update(self.row.head_dim.to_le_bytes());
        h.update([self.provenance.tag()]);
        h.finalize().into()
    }

    /// Binary physical-layout SHA-256 identity (`"fifi-kv-bin-layout-v2"`), layered atop
    /// [`Self::numerical_repr_digest`] plus `attend_slots`, `block_tokens`, `plane_align`,
    /// `axis_order`, `addressing`, and sidecar placement.
    ///
    /// Strictly independent of transient VA addresses, `State::epoch()`, R2c
    /// `State::backing_generation()`, `backing_granularity`, `precision_pinned`, and qualification
    /// policy.
    pub(crate) fn binary_layout_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"fifi-kv-bin-layout-v2");
        h.update(self.numerical_repr_digest());
        h.update((self.attend_slots as u64).to_le_bytes());
        h.update((self.block_tokens as u64).to_le_bytes());
        h.update((self.plane_align as u64).to_le_bytes());
        h.update([self.axis_order.tag(), self.addressing.tag()]);
        h.update((self.addressing.address_stride_rows() as u64).to_le_bytes());
        let sidecar_tag = self.sink_sidecar.map_or(0u8, |s| s.placement.tag());
        h.update([sidecar_tag]);
        h.finalize().into()
    }

    /// Canonical v2 binary-layout digest alias (delegates to [`Self::binary_layout_digest`]).
    pub(crate) fn repr_digest(&self) -> [u8; 32] {
        self.binary_layout_digest()
    }

    /// Encodes a 33-byte versioned persisted digest record (`[KvReprDigestVersion::V2, digest..]`).
    pub(crate) fn encode_versioned_digest(&self) -> [u8; 33] {
        let mut out = [0u8; 33];
        out[0] = KvReprDigestVersion::V2 as u8;
        out[1..33].copy_from_slice(&self.binary_layout_digest());
        out
    }

    /// Computes the legacy `"fifi-kv-block-repr-v1"` digest in exactly one case: this descriptor
    /// maps unambiguously to the Slice 1–2 dual-plane `AttentionKv` block-slab layout.
    pub(crate) fn legacy_v1_repr_digest(&self) -> Option<[u8; 32]> {
        let pair = self.plane_pair()?;
        if self.kind != KvBlockKind::AttentionKv
            || self.axis_order != KvAxisOrder::HeadMajorSplit
            || self.addressing
                != (KvAddressingLayout::BlockMajorSlab {
                    block_tokens: self.block_tokens,
                })
            || self.provenance != KvReprProvenance::from_pair(pair)
            || self
                .sink_sidecar
                .is_some_and(|s| s.placement != KvSidecarPlacement::InlineTail)
        {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"fifi-kv-block-repr-v1");
        h.update(pair.k.canonical_name().as_bytes());
        h.update([0u8]);
        h.update(pair.v.canonical_name().as_bytes());
        h.update([0u8]);
        h.update(pair.transform.encode_bytes());
        h.update(self.row.heads_kv.to_le_bytes());
        h.update(self.row.head_dim.to_le_bytes());
        h.update((self.attend_slots as u64).to_le_bytes());
        h.update((self.block_tokens as u64).to_le_bytes());
        h.update((self.plane_align as u64).to_le_bytes());
        Some(h.finalize().into())
    }

    /// Validates a persisted `(version, digest)` record against this descriptor, migrating
    /// unambiguous `V1` records explicitly and failing closed on mismatch or unsupported layout.
    pub(crate) fn verify_persisted_repr_digest(
        &self,
        version: KvReprDigestVersion,
        expected: &[u8; 32],
    ) -> Result<(), EngError> {
        match version {
            KvReprDigestVersion::V2 => {
                if &self.binary_layout_digest() == expected {
                    Ok(())
                } else {
                    Err(EngError::Checkpoint(
                        "kv block repr: v2 binary layout digest mismatch".into(),
                    ))
                }
            }
            KvReprDigestVersion::V1 => match self.legacy_v1_repr_digest() {
                Some(legacy) if &legacy == expected => Ok(()),
                Some(_) => Err(EngError::Checkpoint(
                    "kv block repr: v1 persisted digest mismatch".into(),
                )),
                None => Err(EngError::Checkpoint(
                    "kv block repr: v1 persisted digest cannot migrate to non-legacy topology/layout"
                        .into(),
                )),
            },
        }
    }
}
