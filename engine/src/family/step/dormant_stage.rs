//! Shared KV-format-agnostic dormant block staging, adaptive top-K selection, and CUDA recall.
//!
//! Host builds compile and test [`dormant_recall_armed`], [`BlockPlaneLayout`],
//! and [`AdaptiveTopkPolicy`]. Under `native-cuda`, [`DormantRecallStage`] executes device-to-host
//! block demotion (parking validated bytes in [`ParkStore`] and optionally zeroing evicted device
//! ranges) and stream-ordered pinned host-to-device recall.

#[cfg(feature = "native-cuda")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
#[cfg(any(unix, feature = "native-cuda"))]
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::{File, OpenOptions};
#[cfg(all(unix, test))]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(feature = "native-cuda")]
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
#[cfg(unix)]
use std::time::Instant;

#[cfg(feature = "native-cuda")]
use super::chunk_identity::{encode_kv_format_tag, encode_optional_kv_format_tag};
use super::peer_tier::PeerTierConfig;
#[cfg(feature = "native-cuda")]
use super::peer_tier::{PeerKvTier, PeerTierTelemetry, SpilledPeerBlock};
use crate::EngError;
#[cfg(unix)]
use crate::family::expert_bank::host_tier::{
    AlignedIoBuffer, DirectIoFallbackReason, DirectIoProbeReport, DirectIoRequest,
    SlabPhysicalAccounting, align_up_checked_usize, open_slab_direct_rw, query_file_footprint,
    read_at_least_retry, write_all_at_retry,
};
#[cfg(unix)]
use crate::family::expert_bank::io_uring_reader::{
    DEFAULT_URING_QD, FixedBufferUringReader, IoUringProbeReport, parse_io_uring_opt_in_env,
};
#[cfg(unix)]
use crate::family::kv_disk::{
    DiskReservationErr, DiskWriteReservation, SLAB_SWEEP_LOCK_FILE, SLAB_UNLINK_LEDGER_FILE,
    SharedDiskBudget, SharedDiskResource, SharedDiskTier,
};
use crate::family::kv_format::{
    KvBlockReprDesc, KvFormat, KvPageAlignedBlockPlan, KvPlanePair, KvRowShape, KvTransformMeta,
};
use crate::family::parking::ParkedPayload;
#[cfg(feature = "native-cuda")]
use crate::family::parking::{
    EvictedArcEntry, PARK_FORMAT_VERSION, ParkIdentity, ParkKey, ParkProfile, ParkStore,
    ParkStoreSnapshot, ParkUndoLog,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::PinnedPingPong;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf};

/// Host-RAM-resident cold KV block payload paired with its valid token count.
#[cfg(feature = "native-cuda")]
pub(crate) type RamColdEntry = (usize, Arc<ParkedPayload>);

/// Partition of cold blocks into host-RAM payloads (served in DDR5) and non-RAM block descriptors.
#[cfg(feature = "native-cuda")]
pub(crate) type RamColdPartition = (Vec<RamColdEntry>, Vec<(usize, ChunkId)>);

/// Pre-verified prefetched cold-block payload `(valid_tokens, bytes)`.
#[cfg(any(unix, feature = "native-cuda"))]
pub(crate) type PrefetchedBlockPayload = (usize, crate::family::session_park::VerifiedBlockBytes);

/// Map of pre-verified prefetched cold blocks keyed by `(block_idx, chunk_id)`.
#[cfg(any(unix, feature = "native-cuda"))]
pub(crate) type PrefetchedBlocksMap = HashMap<(usize, ChunkId), PrefetchedBlockPayload>;

/// Prepared cold-wave read separating O(1) RAM hits from optional coalesced NVMe batch I/O.
#[cfg(feature = "native-cuda")]
pub(crate) struct ColdWaveReadPlan {
    blocks: Vec<(usize, ChunkId)>,
    expected_tokens: Vec<usize>,
    ram_hits: Vec<Option<Arc<ParkedPayload>>>,
    prefetched_hits: Vec<Option<PrefetchedBlockPayload>>,
    #[cfg(unix)]
    nvme_indices: Vec<usize>,
    #[cfg(unix)]
    nvme_plan: Option<NvmeBatchReadPlan>,
}

#[cfg(feature = "native-cuda")]
impl ColdWaveReadPlan {
    #[cfg(unix)]
    pub(crate) fn nvme_plan(&self) -> Option<&NvmeBatchReadPlan> {
        self.nvme_plan.as_ref()
    }
}
#[cfg(feature = "native-cuda")]
use crate::sched::dormant_recall::{
    BlockResidency, DormantBlockTracker, RecallPlan, TrackerSnapshot,
};

/// Content identifier of a parked KV block.
pub(crate) type ChunkId = [u8; 32];

pub(crate) const DEFAULT_PARK_MIB: u64 = 256;

/// Session-pool-independent storage tier configuration for dormant KV tiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HoneycombStorageConfig {
    pub(crate) block_tokens: usize,
    pub(crate) park_budget_bytes: u64,
    pub(crate) nvme_dir: Option<PathBuf>,
    pub(crate) nvme_max_bytes: Option<u64>,
    pub(crate) peer: Option<PeerTierConfig>,
}

impl HoneycombStorageConfig {
    /// Reads tier storage configuration from environment variables while preserving defaults.
    pub(crate) fn from_env(block_tokens: usize) -> Result<Self, EngError> {
        let park_budget_bytes = match std::env::var("FIFI_KV_DORMANT_PARK_KIB") {
            Ok(v) => {
                let kib = v.parse::<u64>().map_err(|e| {
                    bad_request(format!("invalid FIFI_KV_DORMANT_PARK_KIB={v:?}: {e}"))
                })?;
                kib.checked_mul(1024)
                    .ok_or_else(|| bad_request("FIFI_KV_DORMANT_PARK_KIB overflows u64"))?
            }
            Err(std::env::VarError::NotPresent) => {
                let mib = match std::env::var("FIFI_KV_DORMANT_PARK_MIB") {
                    Ok(v) => v.parse::<u64>().map_err(|e| {
                        bad_request(format!("invalid FIFI_KV_DORMANT_PARK_MIB={v:?}: {e}"))
                    })?,
                    Err(std::env::VarError::NotPresent) => DEFAULT_PARK_MIB,
                    Err(e) => return Err(bad_request(format!("FIFI_KV_DORMANT_PARK_MIB: {e}"))),
                };
                mib.checked_mul(1024 * 1024)
                    .ok_or_else(|| bad_request("FIFI_KV_DORMANT_PARK_MIB overflows u64"))?
            }
            Err(e) => return Err(bad_request(format!("FIFI_KV_DORMANT_PARK_KIB: {e}"))),
        };
        let nvme_dir = match std::env::var("FIFI_KV_DORMANT_NVME_DIR") {
            Ok(v) if !v.trim().is_empty() => {
                let p = PathBuf::from(v);
                crate::storage_guard::require_local(&p, "dormant NVMe spill directory")?;
                Some(p)
            }
            _ => None,
        };
        let nvme_max_bytes = match std::env::var("FIFI_KV_DORMANT_NVME_MAX_MIB") {
            Ok(v) if !v.trim().is_empty() => {
                let mib = v.trim().parse::<u64>().map_err(|e| {
                    bad_request(format!("invalid FIFI_KV_DORMANT_NVME_MAX_MIB={v:?}: {e}"))
                })?;
                Some(
                    mib.checked_mul(1024 * 1024)
                        .ok_or_else(|| bad_request("FIFI_KV_DORMANT_NVME_MAX_MIB overflows u64"))?,
                )
            }
            _ => match std::env::var("FIFI_KV_DORMANT_NVME_MAX_BYTES") {
                Ok(v) if !v.trim().is_empty() => {
                    let b = v.trim().parse::<u64>().map_err(|e| {
                        bad_request(format!("invalid FIFI_KV_DORMANT_NVME_MAX_BYTES={v:?}: {e}"))
                    })?;
                    Some(b)
                }
                _ => None,
            },
        };
        let peer = PeerTierConfig::from_env()?;
        let cfg = Self {
            block_tokens,
            park_budget_bytes,
            nvme_dir,
            nvme_max_bytes,
            peer,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.block_tokens == 0 || !self.block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({}) must be a positive power of two",
                self.block_tokens
            )));
        }
        if self.park_budget_bytes == 0 {
            return Err(bad_request("park_budget_bytes must be nonzero"));
        }
        if let Some(dir) = &self.nvme_dir {
            crate::storage_guard::require_local(dir, "dormant NVMe spill directory")?;
        }
        if let Some(max_bytes) = self.nvme_max_bytes
            && max_bytes == 0
        {
            return Err(bad_request("nvme_max_bytes must be nonzero"));
        }
        if let Some(peer) = &self.peer {
            let _ = peer.budget_bytes()?;
        }
        Ok(())
    }
}

/// Whether shared dormant KV block residency and recall is armed. Default off. Read once.
///
/// Parses via [`crate::env_switch::parse_bool_env`] to match `DormantExecConfig::from_env()` on
/// `"1"`, `"true"`, `"on"`, `"0"`, `"false"`, `"off"` (trimmed, ASCII case-folded), and unset.
/// Fails safe to `false` on invalid or non-UTF-8 values.
pub(crate) fn dormant_recall_armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        crate::env_switch::parse_bool_env("FIFI_KV_DORMANT_RECALL", false).unwrap_or(false)
    })
}

/// Role of one contiguous device KV plane `[n_kv_head][capacity][cell_bytes]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneRole {
    KCodes,
    KScales,
    VCodes,
    VScales,
}

/// Per-plane byte geometry of one KV plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneSpec {
    pub(crate) role: PlaneRole,
    pub(crate) cell_bytes: usize,
    pub(crate) total_bytes: usize,
}

/// Unpacked `(plane_idx, head_idx, slice)` view inside a contiguous block payload.
pub(crate) type UnpackedSlice<'a> = (usize, usize, &'a [u8]);

/// Byte span of one `(plane, head)` slice for a single KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockSlice {
    pub(crate) plane_idx: usize,
    pub(crate) head_idx: usize,
    pub(crate) byte_offset: usize,
    pub(crate) byte_len: usize,
}

/// KV-format-agnostic byte layout of block-partitioned KV planes `[n_kv_head][capacity][cell_bytes]`.
///
/// Covers single-plane latent caches (`[KCodes]` for float or `[KCodes, KScales]` for quantized),
/// 2 planes (`[KCodes, VCodes]` for float formats), 3 planes (asymmetric float + quantized),
/// or 4 planes (`[KCodes, KScales, VCodes, VScales]` for quantized formats).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockPlaneLayout {
    k_format: KvFormat,
    v_format: Option<KvFormat>,
    shape: KvRowShape,
    capacity: usize,
    block_tokens: usize,
    planes: Vec<PlaneSpec>,
}

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("dormant_stage: {}", detail.into()))
}

fn checked_mul_usize(a: usize, b: usize, what: &str) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| bad_request(format!("{what} overflows usize")))
}

fn plane_cell_bytes(
    format: KvFormat,
    shape: KvRowShape,
    n_kv_head: usize,
) -> Result<(usize, usize), EngError> {
    let payload_row = usize::try_from(format.payload_bytes(shape)?)
        .map_err(|_| bad_request("payload bytes overflow usize"))?;
    let scale_row = usize::try_from(format.scale_bytes(shape)?)
        .map_err(|_| bad_request("scale bytes overflow usize"))?;
    if !payload_row.is_multiple_of(n_kv_head) || !scale_row.is_multiple_of(n_kv_head) {
        return Err(bad_request(
            "plane row bytes do not divide evenly across n_kv_head",
        ));
    }
    Ok((payload_row / n_kv_head, scale_row / n_kv_head))
}

fn push_plane(
    planes: &mut Vec<PlaneSpec>,
    role: PlaneRole,
    cell_bytes: usize,
    n_kv_head: usize,
    capacity: usize,
) -> Result<(), EngError> {
    let head_bytes = checked_mul_usize(capacity, cell_bytes, "plane head bytes")?;
    let total_bytes = checked_mul_usize(n_kv_head, head_bytes, "plane total bytes")?;
    planes.push(PlaneSpec {
        role,
        cell_bytes,
        total_bytes,
    });
    Ok(())
}

impl BlockPlaneLayout {
    /// Builds a validated layout for asymmetric or uniform `(k_format, v_format)`.
    pub(crate) fn new(
        k_format: KvFormat,
        v_format: KvFormat,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        Self::from_formats(k_format, Some(v_format), shape, capacity, block_tokens)
    }

    /// Builds a validated single-plane layout (`value_buffer == None`, e.g. MLA latent cache).
    pub(crate) fn single_plane(
        k_format: KvFormat,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        Self::from_formats(k_format, None, shape, capacity, block_tokens)
    }

    /// Builds a validated layout for `k_format` and optional `v_format`.
    pub(crate) fn from_formats(
        k_format: KvFormat,
        v_format: Option<KvFormat>,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        let n_kv_head =
            usize::try_from(shape.heads_kv).map_err(|_| bad_request("heads_kv overflows usize"))?;
        let head_dim =
            usize::try_from(shape.head_dim).map_err(|_| bad_request("head_dim overflows usize"))?;
        if n_kv_head == 0 || head_dim == 0 || capacity == 0 {
            return Err(bad_request(
                "n_kv_head, head_dim, and capacity must all be nonzero",
            ));
        }
        if block_tokens == 0 || !block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({block_tokens}) must be a positive power of two"
            )));
        }

        let (k_code_cell, k_scale_cell) = plane_cell_bytes(k_format, shape, n_kv_head)?;
        let v_cells = v_format
            .map(|vf| plane_cell_bytes(vf, shape, n_kv_head))
            .transpose()?;

        let mut planes = Vec::with_capacity(if v_cells.is_some() { 4 } else { 2 });
        push_plane(
            &mut planes,
            PlaneRole::KCodes,
            k_code_cell,
            n_kv_head,
            capacity,
        )?;
        if k_scale_cell > 0 {
            push_plane(
                &mut planes,
                PlaneRole::KScales,
                k_scale_cell,
                n_kv_head,
                capacity,
            )?;
        }
        if let Some((v_code_cell, v_scale_cell)) = v_cells {
            push_plane(
                &mut planes,
                PlaneRole::VCodes,
                v_code_cell,
                n_kv_head,
                capacity,
            )?;
            if v_scale_cell > 0 {
                push_plane(
                    &mut planes,
                    PlaneRole::VScales,
                    v_scale_cell,
                    n_kv_head,
                    capacity,
                )?;
            }
        }

        Ok(Self {
            k_format,
            v_format,
            shape,
            capacity,
            block_tokens,
            planes,
        })
    }

    /// Builds a validated layout where K and V share `format`.
    pub(crate) fn symmetric(
        format: KvFormat,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        Self::new(format, format, shape, capacity, block_tokens)
    }

    pub(crate) fn k_format(&self) -> KvFormat {
        self.k_format
    }

    pub(crate) fn v_format(&self) -> Option<KvFormat> {
        self.v_format
    }

    pub(crate) fn shape(&self) -> KvRowShape {
        self.shape
    }

    pub(crate) fn n_kv_head(&self) -> usize {
        self.shape.heads_kv as usize
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Returns a layout with the same formats, shape, and block size for `capacity` cells.
    pub(crate) fn with_capacity(&self, capacity: usize) -> Result<Self, EngError> {
        if capacity == self.capacity {
            return Ok(self.clone());
        }
        Self::from_formats(
            self.k_format,
            self.v_format,
            self.shape,
            capacity,
            self.block_tokens,
        )
    }

    pub(crate) fn num_planes(&self) -> usize {
        self.planes.len()
    }

    pub(crate) fn planes(&self) -> &[PlaneSpec] {
        &self.planes
    }

    /// Total host payload bytes per token across all KV heads and planes.
    pub(crate) fn token_bytes(&self) -> usize {
        let per_head: usize = self.planes.iter().map(|p| p.cell_bytes).sum();
        per_head * self.n_kv_head()
    }

    /// Exact packed payload byte length for a block containing `valid_tokens`.
    pub(crate) fn block_payload_bytes(&self, valid_tokens: usize) -> Result<usize, EngError> {
        if valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) exceeds block_tokens ({})",
                self.block_tokens
            )));
        }
        checked_mul_usize(valid_tokens, self.token_bytes(), "block payload bytes")
    }

    /// Computes storage-page alignment metrics for one packed block at `page_bytes`.
    pub(crate) fn page_alignment_plan(
        &self,
        page_bytes: usize,
    ) -> Result<KvPageAlignedBlockPlan, EngError> {
        let has_block_global_scale = |fmt: KvFormat| {
            matches!(
                fmt,
                KvFormat::NvFp4 {
                    global_scale_bytes: 0,
                    ..
                }
            )
        };
        if has_block_global_scale(self.k_format)
            || self.v_format.is_some_and(has_block_global_scale)
        {
            return Err(bad_request(
                "page_alignment_plan does not model block-amortized NvFp4 global scales in BlockPlaneLayout",
            ));
        }
        let desc = match self.v_format {
            Some(v_format) => KvBlockReprDesc::derive(
                KvPlanePair {
                    k: self.k_format,
                    v: v_format,
                    transform: KvTransformMeta::NONE,
                },
                self.shape,
                1,
                self.block_tokens,
                1,
            )?,
            None => KvBlockReprDesc::derive_mla_latent(
                self.k_format,
                KvTransformMeta::NONE,
                self.shape,
                1,
                self.block_tokens,
                1,
            )?,
        };
        desc.page_alignment_plan(page_bytes)
    }

    /// Computes exact `(plane_idx, head_idx, byte_offset, byte_len)` spans for `block_idx`.
    pub(crate) fn slice_ranges(
        &self,
        block_idx: usize,
        valid_tokens: usize,
    ) -> Result<Vec<BlockSlice>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let start_cell = checked_mul_usize(block_idx, self.block_tokens, "block start cell")?;
        let end_cell = start_cell
            .checked_add(valid_tokens)
            .ok_or_else(|| bad_request("block end cell overflows usize"))?;
        if end_cell > self.capacity {
            return Err(bad_request(format!(
                "block {block_idx} span [{start_cell}..{end_cell}) exceeds capacity {}",
                self.capacity
            )));
        }

        let n_kv_head = self.n_kv_head();
        let mut out = Vec::with_capacity(self.planes.len() * n_kv_head);
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            let byte_len = checked_mul_usize(valid_tokens, plane.cell_bytes, "slice byte_len")?;
            for head_idx in 0..n_kv_head {
                let head_base = checked_mul_usize(head_idx, self.capacity, "head cell base")?;
                let cell_idx = head_base + start_cell;
                let byte_offset =
                    checked_mul_usize(cell_idx, plane.cell_bytes, "slice byte_offset")?;
                out.push(BlockSlice {
                    plane_idx,
                    head_idx,
                    byte_offset,
                    byte_len,
                });
            }
        }
        Ok(out)
    }

    /// Packs per-`(plane, head)` byte slices in layout order into one contiguous payload.
    pub(crate) fn pack_block_slices(
        &self,
        valid_tokens: usize,
        slices: &[&[u8]],
    ) -> Result<Vec<u8>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let n_kv_head = self.n_kv_head();
        let expected_slices = self.planes.len() * n_kv_head;
        if slices.len() != expected_slices {
            return Err(bad_request(format!(
                "expected {expected_slices} plane-head slices, got {}",
                slices.len()
            )));
        }
        let total = self.block_payload_bytes(valid_tokens)?;
        let mut out = Vec::with_capacity(total);
        let mut idx = 0;
        for plane in &self.planes {
            let expected_len = valid_tokens * plane.cell_bytes;
            for _head in 0..n_kv_head {
                let slice = slices[idx];
                if slice.len() != expected_len {
                    return Err(bad_request(format!(
                        "slice {idx} length ({}) does not match expected {expected_len}",
                        slice.len()
                    )));
                }
                out.extend_from_slice(slice);
                idx += 1;
            }
        }
        Ok(out)
    }

    /// Validates and splits a contiguous packed payload back into `(plane_idx, head_idx, slice)`.
    pub(crate) fn unpack_block_slices<'a>(
        &self,
        valid_tokens: usize,
        payload: &'a [u8],
    ) -> Result<Vec<UnpackedSlice<'a>>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let expected_total = self.block_payload_bytes(valid_tokens)?;
        if payload.len() != expected_total {
            return Err(bad_request(format!(
                "packed payload length ({}) does not match expected {expected_total}",
                payload.len()
            )));
        }
        let n_kv_head = self.n_kv_head();
        let mut out = Vec::with_capacity(self.planes.len() * n_kv_head);
        let mut offset = 0;
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            let slice_len = valid_tokens * plane.cell_bytes;
            for head_idx in 0..n_kv_head {
                out.push((plane_idx, head_idx, &payload[offset..offset + slice_len]));
                offset += slice_len;
            }
        }
        Ok(out)
    }
}

/// Power-of-two ladder selector choosing the smallest `top_k` achieving `target_mass`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptiveTopkPolicy {
    pub(crate) min_top_k: usize,
    pub(crate) max_top_k: usize,
    pub(crate) target_mass: f32,
    pub(crate) block_tokens: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

/// Output of [`AdaptiveTopkPolicy::select`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AdaptiveSelection {
    pub(crate) chosen_top_k: usize,
    pub(crate) captured_candidate_mass: f32,
    pub(crate) per_block_mass: Vec<f32>,
    pub(crate) selected_blocks: Vec<usize>,
}

impl AdaptiveTopkPolicy {
    /// Validates policy bounds and fails closed on invalid parameters.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.min_top_k == 0 {
            return Err(bad_request("min_top_k must be nonzero"));
        }
        if self.min_top_k > self.max_top_k {
            return Err(bad_request(format!(
                "min_top_k ({}) exceeds max_top_k ({})",
                self.min_top_k, self.max_top_k
            )));
        }
        if !self.target_mass.is_finite() || self.target_mass <= 0.0 || self.target_mass > 1.0 {
            return Err(bad_request(format!(
                "target_mass ({}) must be finite in (0.0, 1.0]",
                self.target_mass
            )));
        }
        if self.block_tokens == 0 || !self.block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({}) must be a positive power of two",
                self.block_tokens
            )));
        }
        Ok(())
    }

    /// Evaluates per-head candidate relevance over `[sink .. visible_keys - recent)`,
    /// selects the smallest ladder `top_k` reaching `target_mass`, and aggregates block masses.
    pub(crate) fn select(
        &self,
        scores: &[f32],
        n_kv_head: usize,
        stride: usize,
        visible_keys: usize,
    ) -> Result<AdaptiveSelection, EngError> {
        self.validate()?;
        validate_select_inputs(self, scores, n_kv_head, stride, visible_keys)?;

        let cand_lo = self.sink;
        let cand_hi = visible_keys - self.recent;
        let candidate_len = cand_hi - cand_lo;
        let num_blocks = visible_keys.div_ceil(self.block_tokens);
        let mut per_block_f64 = vec![0.0_f64; num_blocks];
        let mut per_head_ranked: Vec<Vec<(usize, f64, f32)>> = Vec::with_capacity(n_kv_head);

        for kvh in 0..n_kv_head {
            let head_scores = &scores[kvh * stride..kvh * stride + visible_keys];
            validate_head_scores(kvh, head_scores, cand_lo, cand_hi)?;
            let probs = normalize_candidate_probs(&head_scores[cand_lo..cand_hi]);
            for (offset, &prob) in probs.iter().enumerate() {
                per_block_f64[(cand_lo + offset) / self.block_tokens] += prob / (n_kv_head as f64);
            }
            let mut ranked: Vec<(usize, f64, f32)> = probs
                .into_iter()
                .enumerate()
                .map(|(offset, prob)| (cand_lo + offset, prob, head_scores[cand_lo + offset]))
                .collect();
            let cmp = |a: &(usize, f64, f32), b: &(usize, f64, f32)| {
                b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0))
            };
            let cap = self.max_top_k.min(candidate_len);
            if cap < ranked.len() {
                ranked.select_nth_unstable_by(cap - 1, cmp);
                ranked.truncate(cap);
            }
            ranked.sort_by(cmp);
            per_head_ranked.push(ranked);
        }

        let (chosen_top_k, captured_candidate_mass) =
            pick_ladder_k(self, &per_head_ranked, candidate_len);

        let mut block_set = BTreeSet::new();
        for ranked in &per_head_ranked {
            for &(pos, _, _) in ranked.iter().take(chosen_top_k) {
                block_set.insert(pos / self.block_tokens);
            }
        }

        Ok(AdaptiveSelection {
            chosen_top_k,
            captured_candidate_mass,
            per_block_mass: per_block_f64.into_iter().map(|m| m as f32).collect(),
            selected_blocks: block_set.into_iter().collect(),
        })
    }
}

fn validate_select_inputs(
    policy: &AdaptiveTopkPolicy,
    scores: &[f32],
    n_kv_head: usize,
    stride: usize,
    visible_keys: usize,
) -> Result<(), EngError> {
    if n_kv_head == 0 {
        return Err(bad_request("n_kv_head must be nonzero"));
    }
    if stride < visible_keys {
        return Err(bad_request(format!(
            "stride ({stride}) is smaller than visible_keys ({visible_keys})"
        )));
    }
    let required = checked_mul_usize(n_kv_head, stride, "scores buffer length")?;
    if scores.len() < required {
        return Err(bad_request(format!(
            "scores slice length ({}) is smaller than required {required}",
            scores.len()
        )));
    }
    let protected = policy
        .sink
        .checked_add(policy.recent)
        .ok_or_else(|| bad_request("sink + recent overflows usize"))?;
    if visible_keys <= protected {
        return Err(bad_request(format!(
            "visible_keys ({visible_keys}) leaves no candidate beyond sink + recent ({protected})"
        )));
    }
    Ok(())
}

fn validate_head_scores(
    kvh: usize,
    head_scores: &[f32],
    cand_lo: usize,
    cand_hi: usize,
) -> Result<(), EngError> {
    for (pos, &val) in head_scores.iter().enumerate() {
        let in_cand = pos >= cand_lo && pos < cand_hi;
        if in_cand {
            if !val.is_finite() {
                return Err(bad_request(format!(
                    "non-finite candidate score at head {kvh} pos {pos}: {val}"
                )));
            }
        } else if val.is_nan() || val == f32::INFINITY {
            return Err(bad_request(format!(
                "invalid masked score at head {kvh} pos {pos}: {val}"
            )));
        }
    }
    Ok(())
}

/// Converts candidate scores to a probability distribution.
///
/// `sparse_score` outputs are already non-negative softmax masses (sum > 0 across lanes),
/// so non-negative vectors normalize directly. Inputs containing negative logits use `softmax`.
fn normalize_candidate_probs(cand: &[f32]) -> Vec<f64> {
    let has_negative = cand.iter().any(|&v| v < 0.0);
    if !has_negative {
        let sum: f64 = cand.iter().map(|&v| f64::from(v)).sum();
        if sum > 0.0 {
            return cand.iter().map(|&v| f64::from(v) / sum).collect();
        }
        let uniform = 1.0 / (cand.len() as f64);
        return vec![uniform; cand.len()];
    }
    let max_val = cand.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = cand
        .iter()
        .map(|&v| (f64::from(v) - f64::from(max_val)).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}

fn pick_ladder_k(
    policy: &AdaptiveTopkPolicy,
    per_head_ranked: &[Vec<(usize, f64, f32)>],
    candidate_len: usize,
) -> (usize, f32) {
    let k_cap = policy.max_top_k.min(candidate_len);
    let n_heads = per_head_ranked.len() as f64;
    let mut k = policy.min_top_k.min(k_cap);

    loop {
        let captured: f64 = per_head_ranked
            .iter()
            .map(|ranked| ranked.iter().take(k).map(|item| item.1).sum::<f64>())
            .sum::<f64>()
            / n_heads;
        let captured_f32 = (captured as f32).min(1.0);
        if captured_f32 >= policy.target_mass || k >= k_cap {
            return (k, captured_f32);
        }
        k = k.saturating_mul(2).min(k_cap);
    }
}

/// Execution counters returned by [`DormantRecallStage::execute_plan`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageStepStats {
    pub(crate) demoted_blocks: usize,
    pub(crate) promoted_blocks: usize,
    pub(crate) peer_demoted_blocks: usize,
    pub(crate) peer_promoted_blocks: usize,
    pub(crate) recalled_bytes: usize,
    pub(crate) stalled: bool,
}

#[cfg(unix)]
#[derive(Clone, Debug)]
struct NvmeSpillSlot {
    slot_idx: usize,
    len: usize,
    valid_tokens: usize,
    digest: [u8; 32],
}

/// Ordered free-slot pool shared by `NvmeSpillFile` and `FreelistSpillStore` (`O(log F)`
/// lowest-first alloc/free to pack live slots toward offset 0, `O(trailing)` high-water shrink
/// instead of `O(F^2)` `Vec::contains` loops).
#[derive(Default)]
pub(crate) struct FreeSlotPool {
    slots: std::collections::BTreeSet<usize>,
}

impl FreeSlotPool {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    pub(crate) fn insert(&mut self, slot: usize) {
        self.slots.insert(slot);
    }

    pub(crate) fn pop_lowest(&mut self) -> Option<usize> {
        self.slots.pop_first()
    }

    pub(crate) fn trailing_high_water(
        &self,
        mut high_water: usize,
        mut can_reclaim: impl FnMut(usize) -> bool,
    ) -> usize {
        for &slot in self.slots.iter().rev() {
            debug_assert!(slot < high_water);
            if high_water == 0 || slot != high_water - 1 || !can_reclaim(slot) {
                break;
            }
            high_water -= 1;
        }
        high_water
    }

    pub(crate) fn truncate_to(&mut self, target_high: usize) {
        while self.slots.last().copied().is_some_and(|s| s >= target_high) {
            self.slots.pop_last();
        }
    }
}

/// Shared cross-layer handle to a registered Linux `io_uring` fixed-buffer reader.
///
/// Reuses one ring and registered buffer pool across layers whose slot stride and alignment fit
/// within the registered geometry, avoiding duplicate `RLIMIT_MEMLOCK` registrations.
#[cfg(unix)]
#[derive(Clone)]
pub(crate) struct SharedUringReader {
    reader: Arc<std::sync::Mutex<FixedBufferUringReader>>,
    report: IoUringProbeReport,
    slot_bytes: usize,
    align_bytes: usize,
}

#[cfg(unix)]
fn resolve_uring_reader(
    aligned_slot_stride_bytes: usize,
    align: usize,
    shared_uring: Option<&SharedUringReader>,
) -> (
    Option<Arc<std::sync::Mutex<FixedBufferUringReader>>>,
    IoUringProbeReport,
    usize,
) {
    if let Some(shared) = shared_uring
        && shared.report.active
        && shared.matches_geometry(aligned_slot_stride_bytes, align)
    {
        return (
            Some(Arc::clone(&shared.reader)),
            shared.report,
            shared.align_bytes,
        );
    }
    let (reader, report) =
        FixedBufferUringReader::probe_and_open(DEFAULT_URING_QD, aligned_slot_stride_bytes, align);
    (
        reader.map(|r| Arc::new(std::sync::Mutex::new(r))),
        report,
        align,
    )
}

#[cfg(unix)]
impl SharedUringReader {
    pub(crate) fn matches_geometry(&self, slot_bytes: usize, align_bytes: usize) -> bool {
        self.slot_bytes >= slot_bytes && self.align_bytes == align_bytes
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.reader, &other.reader)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn report(&self) -> &IoUringProbeReport {
        &self.report
    }
}

/// Local-NVMe spill backing file for KV blocks evicted past `ParkStore` RAM capacity.
///
/// Uses fixed-size slab slots (`slot_stride_bytes` logical payload max, rounded up to
/// `aligned_slot_stride_bytes` for active opt-in direct I/O). Provides a reusable freelist,
/// authoritative [`SharedDiskBudget`] admission/reconciliation/reader-fencing, trailing free-slot
/// truncation, and SHA-256 validation with automatic corrupt-slot purging.
#[cfg(unix)]
pub(crate) struct NvmeSpillFile {
    file: Option<File>,
    direct_file: Option<File>,
    direct_io_report: DirectIoProbeReport,
    uring_reader: Option<Arc<std::sync::Mutex<FixedBufferUringReader>>>,
    uring_report: IoUringProbeReport,
    uring_align_bytes: usize,
    io_buf: AlignedIoBuffer,
    path: PathBuf,
    slot_stride_bytes: usize,
    aligned_slot_stride_bytes: usize,
    max_slots: Option<usize>,
    free_slots: FreeSlotPool,
    deferred_fenced_slots: Vec<(ChunkId, usize)>,
    high_water_slots: usize,
    slots: std::collections::BTreeMap<(usize, ChunkId), NvmeSpillSlot>,
    budget: Option<Arc<SharedDiskBudget>>,
    slab_source_id: u64,
    tracked_committed_bytes: u64,
    in_flight_reservation_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// `(st_dev, st_ino)` of the slab captured from the open file handle.
    identity: (u64, u64),
    write_bytes: u64,
    read_bytes: u64,
    read_requests: u64,
    write_amplification_bytes: u64,
    read_amplification_bytes: u64,
    direct_nvme_read_bytes: u64,
    page_cache_read_bytes: u64,
    io_ns: u64,
    verify_ns: u64,
    read_recycle_pool: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    #[cfg(test)]
    inject_write_failure: bool,
    #[cfg(test)]
    inject_truncate_failure: bool,
    #[cfg(test)]
    inject_unlink_failure: bool,
}

#[cfg(unix)]
fn verify_owner_only_dir(dir: &Path, what: &str) -> Result<(), EngError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let meta = std::fs::symlink_metadata(dir).map_err(|e| {
        EngError::Checkpoint(format!(
            "{what}: failed to stat directory {}: {e}",
            dir.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(EngError::Checkpoint(format!(
            "{what}: refused non-directory or symlink path {}",
            dir.display()
        )));
    }
    let uid = rustix::process::geteuid().as_raw();
    if meta.uid() != uid {
        return Err(EngError::Checkpoint(format!(
            "{what}: refused directory {} owned by another user",
            dir.display()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        return Err(EngError::Checkpoint(format!(
            "{what}: refused directory {} with non-owner permissions {mode:04o} (expected 0700)",
            dir.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn ensure_owner_only_spill_dir(dir: &Path, what: &str) -> Result<(), EngError> {
    use std::os::unix::fs::DirBuilderExt;

    match std::fs::symlink_metadata(dir) {
        Ok(_) => verify_owner_only_dir(dir, what),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Create every missing component with owner-only `0o700` permissions so initializing
            // `<kv_cache.dir>/honeycomb-park` before `KvDisk::open` never leaves `<kv_cache.dir>`
            // group/world-accessible under default Linux `umask 0002` / `0022`. Existing ancestor
            // directories are never mutated. Always re-verify `dir` afterwards to close races.
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700).recursive(true);
            match builder.create(dir) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(EngError::Checkpoint(format!(
                        "{what}: failed to create directory {}: {err}",
                        dir.display()
                    )));
                }
            }
            verify_owner_only_dir(dir, what)
        }
        Err(e) => Err(EngError::Checkpoint(format!(
            "{what}: failed to stat directory {}: {e}",
            dir.display()
        ))),
    }
}

#[cfg(unix)]
static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
pub(crate) fn acquire_dir_sweep_lock(dir: &Path, what: &str) -> Result<File, EngError> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
    let lock_path = dir.join(SLAB_SWEEP_LOCK_FILE);
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
        .open(&lock_path)
        .map_err(|e| {
            EngError::Checkpoint(format!(
                "{what}: failed to open slab sweep lock {}: {e}",
                lock_path.display()
            ))
        })?;
    let meta = lock_file.metadata().map_err(|e| {
        EngError::Checkpoint(format!(
            "{what}: failed to stat slab sweep lock {}: {e}",
            lock_path.display()
        ))
    })?;
    let uid = rustix::process::geteuid().as_raw();
    if !meta.is_file() || meta.uid() != uid || (meta.permissions().mode() & 0o077) != 0 {
        return Err(EngError::Checkpoint(format!(
            "{what}: refused unsafe slab sweep lock {}",
            lock_path.display()
        )));
    }
    loop {
        match rustix::fs::flock(&lock_file, rustix::fs::FlockOperation::LockExclusive) {
            Ok(()) => return Ok(lock_file),
            Err(rustix::io::Errno::INTR) => continue,
            Err(e) => {
                return Err(EngError::Checkpoint(format!(
                    "{what}: failed to lock slab sweep lock {}: {e}",
                    lock_path.display()
                )));
            }
        }
    }
}

/// Sweeps crash-leftover `.slab` orphan files whose filename starts with any prefix in
/// `sweep_prefixes` and whose advisory `flock` succeeds. Then creates and exclusively locks the new
/// live `.slab` file. The per-directory advisory sweep lock covers both steps. Thus concurrent
/// initializers cannot unlink each other's newly created slabs.
///
/// Persistent `kv_disk` / Honeycomb catalog state (`CACHE.json`, `entries/`, `objects/`, `LOCK`)
/// and `.fifi-slab-sweep.lock` never match `<prefix>*.slab` and are left untouched.
#[cfg(unix)]
pub(crate) fn open_locked_slab(
    dir: &Path,
    sweep_prefixes: &[&str],
    next_name: impl FnMut() -> String,
    what: &str,
) -> Result<(File, PathBuf), EngError> {
    let (file, path, _) = open_locked_slab_checked(dir, sweep_prefixes, next_name, what)?;
    Ok((file, path))
}

/// Same as [`open_locked_slab`], also reporting whether any unresolved unlink obligation or
/// failed orphan removal remains in `dir` after the sweep.
#[cfg(unix)]
pub(crate) fn open_locked_slab_checked(
    dir: &Path,
    sweep_prefixes: &[&str],
    mut next_name: impl FnMut() -> String,
    what: &str,
) -> Result<(File, PathBuf, bool), EngError> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    crate::storage_guard::require_local(dir, what)?;
    ensure_owner_only_spill_dir(dir, what)?;
    crate::storage_guard::require_local(dir, what)?;
    let _dir_lock = acquire_dir_sweep_lock(dir, what)?;
    retry_unlink_obligations(dir, sweep_prefixes)?;
    // A surviving ledger entry makes its path an ordinary orphan candidate (#655). The retry
    // above has settled the entry's own obligation, and a live replacement holds its flock. A
    // free path is an orphan at a reused name or an obligation without identity: the sweep
    // removes it on its current identity, and the next retry drops the entry once the path is
    // absent.
    let ledgered: std::collections::HashSet<PathBuf> =
        read_unlink_ledger(&dir.join(SLAB_UNLINK_LEDGER_FILE))?
            .into_iter()
            .map(|entry| entry.path)
            .collect();
    let mut unresolved_orphans = dir.join(SLAB_UNLINK_LEDGER_FILE).exists();
    let uid = rustix::process::geteuid().as_raw();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            if !name.ends_with(".slab") || !sweep_prefixes.iter().any(|p| name.starts_with(p)) {
                continue;
            }
            let candidate = entry.path();
            let ledgered_path = ledgered.contains(&candidate);
            let Ok(cand_file) = OpenOptions::new()
                .read(true)
                .custom_flags(
                    (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
                )
                .open(&candidate)
            else {
                continue;
            };
            let Ok(cand_meta) = cand_file.metadata() else {
                continue;
            };
            if !cand_meta.is_file() || cand_meta.uid() != uid {
                continue;
            }
            // A ledgered path takes the bounded wait, as its retry does. The others take one
            // attempt.
            let locked = if ledgered_path {
                matches!(try_lock_exclusive_with_retry(&cand_file), Ok(true))
            } else {
                rustix::fs::flock(
                    &cand_file,
                    rustix::fs::FlockOperation::NonBlockingLockExclusive,
                )
                .is_ok()
            };
            if locked
                && !remove_file_if_identity_with_handle(
                    &candidate,
                    Some(&cand_file),
                    (cand_meta.dev(), cand_meta.ino()),
                )
                && !matches!(
                    std::fs::symlink_metadata(&candidate),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound
                )
            {
                unresolved_orphans = true;
            }
        }
    }
    for attempt in 0..64 {
        let path = dir.join(next_name());
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 63 => continue,
            Err(e) => {
                return Err(EngError::Checkpoint(format!(
                    "{what}: failed to open slab file {}: {e}",
                    path.display()
                )));
            }
        };
        if let Err(e) =
            rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
        {
            let _ = std::fs::remove_file(&path);
            return Err(EngError::Checkpoint(format!(
                "{what}: failed to acquire flock on {}: {e}",
                path.display()
            )));
        }
        return Ok((file, path, unresolved_orphans));
    }
    Err(EngError::Checkpoint(format!(
        "{what}: exhausted slab name retries in {}",
        dir.display()
    )))
}

#[cfg(unix)]
/// One slab file this process could not unlink, bound to the backing identity it had at the
/// failed unlink. The inode still holds physical blocks, and an attached budget keeps its committed
/// charge until the unlink succeeds. The ledger is a line-oriented `<bytes>\t<dev>\t<ino>\t<path>`
/// file written with rename+fsync. The next open retries it before sweeping orphan slabs. A retry
/// that finds a different inode at the path keeps the obligation as a record. It does not unlink
/// the reused path. The orphan sweep judges that path by its lock. A retry drops the entry of an
/// absent path. A corrupt ledger fails the open closed rather than silently leaking.
struct UnlinkObligation {
    bytes: u64,
    dev: u64,
    ino: u64,
    path: PathBuf,
}

/// Records a slab file this process could not unlink. The directory sweep lock serializes
/// concurrent publications so two dropping stores cannot lose each other's entry.
#[cfg(unix)]
pub(crate) fn record_unlink_obligation(
    dir: &Path,
    path: &Path,
    bytes: u64,
) -> Result<(), EngError> {
    let _lock = acquire_dir_sweep_lock(dir, "the unlink ledger")?;
    record_unlink_obligation_locked(dir, path, bytes, backing_identity(path).unwrap_or((0, 0)))
}

/// Records an obligation for the backing identity captured at slab open. The caller must not derive
/// identity from the path: a replacement may already be there.
pub(crate) fn record_unlink_obligation_with_identity(
    dir: &Path,
    path: &Path,
    bytes: u64,
    identity: (u64, u64),
) -> Result<(), EngError> {
    let _lock = acquire_dir_sweep_lock(dir, "the unlink ledger")?;
    record_unlink_obligation_locked(dir, path, bytes, identity)
}

/// [`record_unlink_obligation`] for a caller that already holds the directory sweep lock.
pub(crate) fn record_unlink_obligation_locked(
    dir: &Path,
    path: &Path,
    bytes: u64,
    identity: (u64, u64),
) -> Result<(), EngError> {
    ensure_no_unresolved_staging(dir)?;
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    let mut entries = read_unlink_ledger(&ledger)?;
    if let Some(entry) = entries.iter_mut().find(|entry| entry.path == path) {
        if identity == (0, 0) || (entry.dev == identity.0 && entry.ino == identity.1) {
            entry.bytes = entry.bytes.max(bytes);
        } else {
            entry.bytes = bytes;
            entry.dev = identity.0;
            entry.ino = identity.1;
        }
    } else {
        entries.push(UnlinkObligation {
            bytes,
            dev: identity.0,
            ino: identity.1,
            path: path.to_path_buf(),
        });
    }
    write_unlink_ledger(&ledger, &entries)
}

/// Removes a ledger entry after a successful unlink or a validated-absent file.
#[cfg(unix)]
pub(crate) fn clear_unlink_obligation(
    dir: &Path,
    path: &Path,
    identity: (u64, u64),
) -> Result<(), EngError> {
    let _lock = acquire_dir_sweep_lock(dir, "the unlink ledger")?;
    clear_unlink_obligation_locked(dir, path, identity)
}

/// [`clear_unlink_obligation`] for a caller that already holds the directory sweep lock.
#[cfg(unix)]
pub(crate) fn clear_unlink_obligation_locked(
    dir: &Path,
    path: &Path,
    identity: (u64, u64),
) -> Result<(), EngError> {
    ensure_no_unresolved_staging(dir)?;
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    if !ledger.exists() {
        return Ok(());
    }
    let mut entries = read_unlink_ledger(&ledger)?;
    let before = entries.len();
    // Only the obligation for the backing that was actually removed may be cleared. A
    // replacement's entry at the same path belongs to another owner.
    entries.retain(|entry| !(entry.path == path && (entry.dev, entry.ino) == identity));
    if entries.len() != before {
        if entries.is_empty() {
            let _ = std::fs::remove_file(&ledger);
        } else {
            write_unlink_ledger(&ledger, &entries)?;
        }
    }
    Ok(())
}

/// Drops ledger entries matching `sweep_prefixes` whose backing path is already absent (`NotFound`),
/// keeping the directory sweep lock held by the caller.
#[cfg(unix)]
pub(crate) fn prune_missing_unlink_obligations_locked(
    dir: &Path,
    sweep_prefixes: &[&str],
) -> Result<(), EngError> {
    ensure_no_unresolved_staging(dir)?;
    validate_unlink_ledger(dir)?;
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    if !ledger.exists() {
        return Ok(());
    }
    let entries = read_unlink_ledger(&ledger)?;
    let before = entries.len();
    let mut kept = Vec::with_capacity(before);
    for entry in entries {
        let name_ok = entry
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| is_owned_slab_name(name, sweep_prefixes));
        let absent = entry.path.parent() == Some(dir)
            && name_ok
            && matches!(
                std::fs::symlink_metadata(&entry.path),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound
            );
        if !absent {
            kept.push(entry);
        }
    }
    if kept.len() != before {
        if kept.is_empty() {
            let _ = std::fs::remove_file(&ledger);
        } else {
            write_unlink_ledger(&ledger, &kept)?;
        }
    }
    Ok(())
}

/// Whether `name` is an owned slab candidate for one of `sweep_prefixes`.
#[cfg(unix)]
fn is_owned_slab_name(name: &str, sweep_prefixes: &[&str]) -> bool {
    name.ends_with(".slab") && sweep_prefixes.iter().any(|prefix| name.starts_with(prefix))
}

/// Why [`retry_unlink_obligations`] left one recorded unlink in place.
#[cfg(unix)]
enum UnlinkKeep {
    /// The directory listing did not name a path that is still present.
    NotListed,
    /// The path is not a regular file of this user.
    NotOwnedRegularFile,
    /// Another holder keeps the slab's exclusive lock.
    LiveOwner,
    /// `flock` failed for a reason other than a live owner.
    LockFailed(std::io::Error),
    /// The ledger recorded no identity, so the path may be in reuse.
    IdentityUnavailable,
    /// A different backing is at the path now.
    PathReused,
    /// The directory entry changed between the open and the unlink.
    PathReplacedDuringRetry,
    /// The syscall of `step` failed.
    Syscall {
        step: &'static str,
        error: std::io::Error,
    },
}

#[cfg(unix)]
impl UnlinkKeep {
    fn syscall(step: &'static str, error: std::io::Error) -> Self {
        Self::Syscall { step, error }
    }

    /// The stable token a trace consumer filters on.
    fn reason(&self) -> &'static str {
        match self {
            Self::NotListed => "not_listed",
            Self::NotOwnedRegularFile => "not_owned_regular_file",
            Self::LiveOwner => "live_owner",
            Self::LockFailed(_) => "lock_failed",
            Self::IdentityUnavailable => "identity_unavailable",
            Self::PathReused => "path_reused",
            Self::PathReplacedDuringRetry => "path_replaced_during_retry",
            Self::Syscall { step, .. } => step,
        }
    }

    fn error(&self) -> Option<&std::io::Error> {
        match self {
            Self::LockFailed(error) | Self::Syscall { error, .. } => Some(error),
            _ => None,
        }
    }

    /// An expected keep needs no operator action. The design produces it: a live owner, a reused
    /// path, a path that changed under the retry. Host load causes the other expected
    /// keeps. Any other keep is an anomaly. An obligation without identity is one: its retry
    /// never unlinks a `(0, 0)` record, and such a record means an `fstat` failure at slab
    /// open. The orphan sweep removes the slab after it is free, and a retry then drops the
    /// entry.
    fn expected(&self) -> bool {
        match self {
            Self::LiveOwner | Self::PathReplacedDuringRetry | Self::PathReused => true,
            Self::Syscall { error, .. } | Self::LockFailed(error) => pressure(error),
            Self::NotListed | Self::NotOwnedRegularFile | Self::IdentityUnavailable => false,
        }
    }
}

/// Whether host load caused `error`: memory pressure, a signal, a retry hint, or a timed-out
/// network filesystem. A later retry outlives such an error.
#[cfg(unix)]
fn pressure(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    const PRESSURE: &[ErrorKind] = &[
        ErrorKind::OutOfMemory,
        ErrorKind::Interrupted,
        ErrorKind::WouldBlock,
        ErrorKind::ResourceBusy,
        ErrorKind::TimedOut,
    ];
    PRESSURE.contains(&error.kind())
}

/// Reports one obligation that stays recorded. `reason` is a stable token. `state` is `expected`
/// at debug level or `anomaly` at warn level.
#[cfg(unix)]
fn note_unlink_obligation_kept(path: &Path, bytes: u64, keep: &UnlinkKeep) {
    let reason = keep.reason();
    match (keep.expected(), keep.error()) {
        (true, Some(error)) => tracing::debug!(
            operation = "slab_unlink_retry",
            path = %path.display(),
            bytes,
            reason,
            state = "expected",
            error_code = %error,
            "slab unlink obligation kept for the next open"
        ),
        (true, None) => tracing::debug!(
            operation = "slab_unlink_retry",
            path = %path.display(),
            bytes,
            reason,
            state = "expected",
            "slab unlink obligation kept for the next open"
        ),
        (false, Some(error)) => tracing::warn!(
            operation = "slab_unlink_retry",
            path = %path.display(),
            bytes,
            reason,
            state = "anomaly",
            error_code = %error,
            "slab unlink obligation kept for the next open"
        ),
        (false, None) => tracing::warn!(
            operation = "slab_unlink_retry",
            path = %path.display(),
            bytes,
            reason,
            state = "anomaly",
            "slab unlink obligation kept for the next open"
        ),
    }
}

/// What the retry of one listed obligation did.
#[cfg(unix)]
enum ObligationRetry {
    Reclaimed(u64),
    Kept(UnlinkKeep),
}

/// Retries one listed obligation. It opens without following links, requires an owned regular file,
/// holds the exclusive lock through the unlink, and unlinks only the recorded identity. Each
/// refusal returns the reason the obligation stays.
#[cfg(unix)]
fn retry_listed_obligation(
    path: &Path,
    obligation: &UnlinkObligation,
    uid: u32,
) -> ObligationRetry {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32)
        .open(path)
    {
        Ok(file) => file,
        Err(error) => return ObligationRetry::Kept(UnlinkKeep::syscall("open_failed", error)),
    };
    let meta = match file.metadata() {
        Ok(meta) => meta,
        Err(error) => return ObligationRetry::Kept(UnlinkKeep::syscall("metadata_failed", error)),
    };
    if !meta.is_file() || meta.uid() != uid {
        return ObligationRetry::Kept(UnlinkKeep::NotOwnedRegularFile);
    }
    // A live owner holds this slab. The obligation stays; the next retry rechecks it.
    let locked = match try_lock_exclusive_with_retry(&file) {
        Ok(locked) => locked,
        Err(error) => return ObligationRetry::Kept(UnlinkKeep::LockFailed(error)),
    };
    if !locked {
        return ObligationRetry::Kept(UnlinkKeep::LiveOwner);
    }
    if obligation.dev == 0 && obligation.ino == 0 {
        // The original identity was unavailable; refuse to unlink a path that may be reused.
        return ObligationRetry::Kept(UnlinkKeep::IdentityUnavailable);
    }
    if (meta.dev(), meta.ino()) != (obligation.dev, obligation.ino) {
        // The path was reused by a different backing. Keep the original identity as a record
        // until the path is absent; the live replacement is not a deletion candidate.
        return ObligationRetry::Kept(UnlinkKeep::PathReused);
    }
    // Recheck the path immediately before unlink: the directory entry may have been replaced
    // after the locked handle was opened.
    let current = match std::fs::symlink_metadata(path) {
        Ok(current) => current,
        Err(error) => return ObligationRetry::Kept(UnlinkKeep::syscall("recheck_failed", error)),
    };
    if (current.dev(), current.ino()) != (obligation.dev, obligation.ino) {
        return ObligationRetry::Kept(UnlinkKeep::PathReplacedDuringRetry);
    }
    match std::fs::remove_file(path) {
        Ok(()) => ObligationRetry::Reclaimed(obligation.bytes),
        Err(error) => ObligationRetry::Kept(UnlinkKeep::syscall("unlink_failed", error)),
    }
}

/// A copy of `error` that keeps its OS code, for each entry a failed listing left out.
#[cfg(unix)]
fn same_os_error(error: &std::io::Error) -> std::io::Error {
    match error.raw_os_error() {
        Some(code) => std::io::Error::from_raw_os_error(code),
        None => std::io::Error::new(error.kind(), error.to_string()),
    }
}

/// The reason for a present path that the listing did not name: the listing's own error, or
/// nothing.
#[cfg(unix)]
fn listing_keep(listing_error: Option<&std::io::Error>) -> UnlinkKeep {
    match listing_error {
        Some(error) => UnlinkKeep::syscall("listing_failed", same_os_error(error)),
        None => UnlinkKeep::NotListed,
    }
}

/// Retries recorded unlinks. Only an owned, no-follow, exclusively locked directory entry
/// whose name matches `sweep_prefixes` can be a deletion candidate. The ledger supplies the
/// expected identity and byte charge, never a deletion path. An entry outside `dir` fails the
/// open closed. An entry without an owned slab name is written back untouched for another
/// store's retry. An entry whose path holds a different inode stays recorded as well, and the
/// retry never unlinks that path. The orphan sweep judges such a path by its lock. An entry
/// whose path is absent is dropped. A path held by another process stays recorded for the next
/// attempt, and each entry this sweep retried and kept reports its reason. A present entry the
/// listing did not name reports that. Returns the bytes reclaimed. The caller must hold the
/// directory sweep lock.
#[cfg(unix)]
pub(crate) fn retry_unlink_obligations(
    dir: &Path,
    sweep_prefixes: &[&str],
) -> Result<u64, EngError> {
    use std::collections::HashMap;

    ensure_no_unresolved_staging(dir)?;
    // A renamed directory keeps ledger records with the old full path. Refuse before any
    // cleanup rather than letting the orphan sweep compare new paths against stale records.
    validate_unlink_ledger(dir)?;
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    match std::fs::metadata(&ledger) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => {
            // The obligations in an unreadable ledger stay as they are.
            note_unlink_obligation_kept(
                &ledger,
                0,
                &UnlinkKeep::syscall("ledger_unreadable", error),
            );
            return Ok(0);
        }
    }
    let entries = read_unlink_ledger(&ledger)?;
    if entries.is_empty() {
        let _ = std::fs::remove_file(&ledger);
        return Ok(0);
    }

    // Records outside this sweep's prefix are retained untouched: another store's retry settles
    // them, and this sweep is not a judge of their paths.
    let mut pending: HashMap<PathBuf, UnlinkObligation> = HashMap::new();
    let mut kept: Vec<UnlinkObligation> = Vec::new();
    for entry in entries {
        let name_ok = entry
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| is_owned_slab_name(name, sweep_prefixes));
        if entry.path.parent() == Some(dir) && name_ok {
            pending.insert(entry.path.clone(), entry);
        } else {
            kept.push(entry);
        }
    }

    let mut reclaimed = 0u64;
    let mut kept_why: HashMap<PathBuf, UnlinkKeep> = HashMap::new();
    let uid = rustix::process::geteuid().as_raw();
    let directory = match std::fs::read_dir(dir) {
        Ok(directory) => directory,
        Err(e) => {
            return Err(EngError::Checkpoint(format!(
                "reading the slab directory {}: {e}",
                dir.display()
            )));
        }
    };
    // One listing error leaves the entries after it unnamed. Each of them reports that error.
    let mut listing_error: Option<std::io::Error> = None;
    for entry in directory {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                listing_error.get_or_insert(error);
                continue;
            }
        };
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name == SLAB_SWEEP_LOCK_FILE || name == SLAB_UNLINK_LEDGER_FILE {
            continue;
        }
        if !is_owned_slab_name(name, sweep_prefixes) {
            continue;
        }
        let path = entry.path();
        let Some(obligation) = pending.remove(&path) else {
            continue;
        };
        match retry_listed_obligation(&path, &obligation, uid) {
            ObligationRetry::Reclaimed(bytes) => reclaimed = reclaimed.saturating_add(bytes),
            ObligationRetry::Kept(keep) => {
                kept_why.insert(path.clone(), keep);
                pending.insert(path, obligation);
            }
        }
    }

    for (path, obligation) in pending {
        match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                reclaimed = reclaimed.saturating_add(obligation.bytes);
            }
            _ => {
                let keep = kept_why
                    .remove(&path)
                    .unwrap_or_else(|| listing_keep(listing_error.as_ref()));
                note_unlink_obligation_kept(&path, obligation.bytes, &keep);
                kept.push(obligation);
            }
        }
    }
    if kept.is_empty() {
        let _ = std::fs::remove_file(&ledger);
    } else {
        write_unlink_ledger(&ledger, &kept)?;
    }
    Ok(reclaimed)
}

/// The optional `(dev, ino)` recorded for `path` in `dir`'s unlink ledger.
#[cfg(unix)]
pub(crate) fn unlink_obligation_identity(
    dir: &Path,
    path: &Path,
) -> Result<Option<(u64, u64)>, EngError> {
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    if !ledger.exists() {
        return Ok(None);
    }
    Ok(read_unlink_ledger(&ledger)?
        .into_iter()
        .find(|entry| entry.path == path)
        .map(|entry| (entry.dev, entry.ino)))
}

/// Validates the unlink ledger without changing it. A corrupt ledger, or one that names a path
/// outside `dir`, fails closed so a purge cannot act on an unowned record.
#[cfg(unix)]
pub(crate) fn validate_unlink_ledger(dir: &Path) -> Result<(), EngError> {
    ensure_no_unresolved_staging(dir)?;
    let ledger = dir.join(SLAB_UNLINK_LEDGER_FILE);
    if !ledger.exists() {
        return Ok(());
    }
    for entry in read_unlink_ledger(&ledger)? {
        if entry.path.parent() != Some(dir) {
            return Err(EngError::Checkpoint(format!(
                "the unlink ledger {} names a path outside {}",
                ledger.display(),
                dir.display()
            )));
        }
    }
    Ok(())
}

/// The device and inode of the backing at `path`, or `None` on an unreadable path.
#[cfg(unix)]
fn backing_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .ok()
        .map(|meta| (meta.dev(), meta.ino()))
}

/// Refuses cleanup while an interrupted ledger publication left its staging file behind. The
/// staging path is never truncated: an unresolved publication must be inspected, not overwritten.
#[cfg(unix)]
pub(crate) fn ensure_no_unresolved_staging(dir: &Path) -> Result<(), EngError> {
    let staging = dir.join(SLAB_UNLINK_LEDGER_FILE).with_extension("tmp");
    match std::fs::symlink_metadata(&staging) {
        Ok(_) => {
            return Err(EngError::Checkpoint(format!(
                "the unlink ledger has an unresolved staging file {}",
                staging.display()
            )));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(EngError::Checkpoint(format!(
                "inspecting the unlink ledger staging file {}: {e}",
                staging.display()
            )));
        }
    }
    Ok(())
}

/// Takes the exclusive flock with a short bounded wait. A store that just closed may still be
/// releasing its descriptor. `Ok(false)` means a live owner made the bounded wait expire. `Err`
/// is a failure of `flock` that no wait can clear.
#[cfg(unix)]
fn try_lock_exclusive_with_retry(file: &File) -> Result<bool, std::io::Error> {
    use rustix::fs::FlockOperation::NonBlockingLockExclusive;

    for _ in 0..8 {
        match rustix::fs::flock(file, NonBlockingLockExclusive) {
            Ok(()) => return Ok(true),
            Err(rustix::io::Errno::WOULDBLOCK) => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(false)
}

/// Removes `path` only for a matching open-time `identity`. For a supplied `held_file`, its
/// descriptor metadata must also match `identity` while its exclusive `flock` remains held through
/// the unlink. All in-protocol slab openers hold `SLAB_SWEEP_LOCK_FILE`, open with
/// `O_CREAT | O_EXCL`, and skip locked slabs, closing in-process replacement races.
#[cfg(unix)]
pub(crate) fn remove_file_if_identity_with_handle(
    path: &Path,
    held_file: Option<&File>,
    identity: (u64, u64),
) -> bool {
    use std::os::unix::fs::MetadataExt;

    if identity == (0, 0) {
        return false;
    }
    if let Some(file) = held_file {
        let Ok(file_meta) = file.metadata() else {
            return false;
        };
        if (file_meta.dev(), file_meta.ino()) != identity {
            return false;
        }
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) if (meta.dev(), meta.ino()) == identity => std::fs::remove_file(path).is_ok(),
        _ => false,
    }
}

#[cfg(unix)]
fn read_unlink_ledger(path: &Path) -> Result<Vec<UnlinkObligation>, EngError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(EngError::Checkpoint(format!(
                "reading the unlink ledger {}: {e}",
                path.display()
            )));
        }
    };
    let mut entries = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.splitn(4, '\t');
        let (Some(bytes), Some(dev), Some(ino), Some(recorded)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(EngError::Checkpoint(format!(
                "the unlink ledger {} is corrupt",
                path.display()
            )));
        };
        let bytes = bytes.parse().map_err(|_| {
            EngError::Checkpoint(format!(
                "the unlink ledger {} holds an invalid byte count",
                path.display()
            ))
        })?;
        let dev = dev.parse().map_err(|_| {
            EngError::Checkpoint(format!(
                "the unlink ledger {} holds an invalid device id",
                path.display()
            ))
        })?;
        let ino = ino.parse().map_err(|_| {
            EngError::Checkpoint(format!(
                "the unlink ledger {} holds an invalid inode",
                path.display()
            ))
        })?;
        entries.push(UnlinkObligation {
            bytes,
            dev,
            ino,
            path: PathBuf::from(recorded),
        });
    }
    Ok(entries)
}

#[cfg(unix)]
fn write_unlink_ledger(path: &Path, entries: &[UnlinkObligation]) -> Result<(), EngError> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let tmp = path.with_extension("tmp");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| {
            EngError::Checkpoint(format!("writing the unlink ledger {}: {e}", tmp.display()))
        })?;
    for entry in entries {
        writeln!(
            file,
            "{}\t{}\t{}\t{}",
            entry.bytes,
            entry.dev,
            entry.ino,
            entry.path.display()
        )
        .map_err(|e| {
            EngError::Checkpoint(format!("writing the unlink ledger {}: {e}", tmp.display()))
        })?;
    }
    file.sync_all().map_err(|e| {
        EngError::Checkpoint(format!("syncing the unlink ledger {}: {e}", tmp.display()))
    })?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(|e| {
        EngError::Checkpoint(format!(
            "publishing the unlink ledger {}: {e}",
            path.display()
        ))
    })?;
    if let Some(parent) = path.parent()
        && let Ok(directory) = std::fs::File::open(parent)
    {
        let _ = directory.sync_all();
    }
    Ok(())
}

fn write_exact_at(file: &File, offset: u64, bytes: &[u8]) -> std::io::Result<()> {
    write_all_at_retry(file, offset, bytes)
}

#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
    read_at_least_retry(file, offset, bytes, bytes.len()).map(|_| ())
}

#[cfg(unix)]
fn write_slot_bytes(
    buffered: &File,
    direct: Option<&File>,
    io_buf: &mut AlignedIoBuffer,
    report: &DirectIoProbeReport,
    offset: u64,
    payload: &[u8],
) -> std::io::Result<u64> {
    if let Some(df) = direct
        && report.active
    {
        // Pad direct writes to `stride_align_bytes` (LCM of read & write alignment) so any
        // subsequent aligned direct read on this slot stays strictly within EOF.
        let salign = report.alignment.stride_align_bytes().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "direct-I/O stride alignment overflow",
            )
        })?;
        let aligned_len = align_up_checked_usize(payload.len(), salign).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "direct-I/O aligned write length overflow",
            )
        })?;
        let window = io_buf.window_mut(aligned_len);
        window[..payload.len()].copy_from_slice(payload);
        // Zero trailing padding bytes so no stale staging memory ever touches disk.
        window[payload.len()..aligned_len].fill(0);
        write_all_at_retry(df, offset, window)?;
        return Ok((aligned_len - payload.len()) as u64);
    }
    write_exact_at(buffered, offset, payload)?;
    Ok(0)
}

#[cfg(unix)]
fn read_slot_bytes(
    buffered: &File,
    direct: Option<&File>,
    io_buf: &mut AlignedIoBuffer,
    report: &DirectIoProbeReport,
    offset: u64,
    out: &mut [u8],
) -> std::io::Result<u64> {
    if let Some(df) = direct
        && report.active
    {
        let ralign = report.alignment.read_offset_align_bytes.max(1);
        let aligned_len = align_up_checked_usize(out.len(), ralign).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "direct-I/O aligned read length overflow",
            )
        })?;
        let window = io_buf.window_mut(aligned_len);
        let got = read_at_least_retry(df, offset, window, out.len())?;
        out.copy_from_slice(&window[..out.len()]);
        return Ok(got.saturating_sub(out.len()) as u64);
    }
    read_exact_at(buffered, offset, out)?;
    Ok(0)
}

/// Immutable batch plan for [`NvmeSpillFile::execute_blocks_batch_readonly`].
#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) struct NvmeBatchReadPlan {
    disk_items: Vec<crate::family::session_park::DiskReadItem>,
    meta_by_req: Vec<(usize, usize, ChunkId, usize, [u8; 32])>,
}

#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
impl NvmeBatchReadPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.disk_items.is_empty()
    }

    pub(crate) fn meta_by_req(&self) -> &[(usize, usize, ChunkId, usize, [u8; 32])] {
        &self.meta_by_req
    }
}

/// Cloneable read-only handle executing coalesced slab reads, optional `io_uring`, and recycling.
#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
#[derive(Clone)]
pub(crate) struct NvmeSpillReadHandle {
    file: Arc<File>,
    direct_file: Option<Arc<File>>,
    direct_io_report: DirectIoProbeReport,
    aligned_slot_stride_bytes: usize,
    uring_reader: Option<Arc<std::sync::Mutex<FixedBufferUringReader>>>,
    uring_registered_slot_bytes: usize,
    read_recycle_pool: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
}

#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
impl NvmeSpillReadHandle {
    /// Returns whether this handle carries an active shared `io_uring` fixed-buffer reader.
    #[cfg(test)]
    pub(crate) fn has_io_uring(&self) -> bool {
        self.uring_reader.is_some()
    }

    /// Executes `plan` under optional shared-disk reader fences and returns verified disk runs.
    pub(crate) fn execute_plan(
        &self,
        plan: &NvmeBatchReadPlan,
        budget: Option<&Arc<SharedDiskBudget>>,
    ) -> Result<crate::family::session_park::CoalescedSlabReadSummary, (Vec<ChunkId>, EngError)>
    {
        execute_nvme_batch_read(
            NvmeBatchIoContext {
                file: self.file.as_ref(),
                direct_file: self.direct_file.as_deref(),
                direct_io_report: &self.direct_io_report,
                aligned_slot_stride_bytes: self.aligned_slot_stride_bytes,
                uring_reader: self.uring_reader.as_deref(),
                uring_registered_slot_bytes: self.uring_registered_slot_bytes,
                read_recycle_pool: &self.read_recycle_pool,
                budget,
            },
            plan,
        )
    }

    /// Converts a verified batch summary into zero-copy recyclable block slices.
    pub(crate) fn summary_to_zero_copy_blocks(
        &self,
        plan: &NvmeBatchReadPlan,
        summary: crate::family::session_park::CoalescedSlabReadSummary,
    ) -> Vec<(
        (usize, ChunkId),
        usize,
        crate::family::session_park::VerifiedBlockBytes,
    )> {
        let mut out = Vec::with_capacity(plan.meta_by_req.len());
        for run in summary.runs {
            let shared_run = Arc::new(crate::family::session_park::SlabRunBuffer::new(
                run.buf,
                Some(Arc::clone(&self.read_recycle_pool)),
            ));
            for (local_idx, off, len) in run.items {
                let (_req_idx, block_idx, cid, valid_tokens, _digest) = plan.meta_by_req[local_idx];
                out.push((
                    (block_idx, cid),
                    valid_tokens,
                    crate::family::session_park::VerifiedBlockBytes::SlabSlice {
                        run: Arc::clone(&shared_run),
                        off,
                        len,
                    },
                ));
            }
        }
        out
    }
}

/// Shared read context for [`NvmeSpillFile`] and [`NvmeSpillReadHandle`] batch execution.
#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
struct NvmeBatchIoContext<'a> {
    file: &'a File,
    direct_file: Option<&'a File>,
    direct_io_report: &'a DirectIoProbeReport,
    aligned_slot_stride_bytes: usize,
    uring_reader: Option<&'a std::sync::Mutex<FixedBufferUringReader>>,
    uring_registered_slot_bytes: usize,
    read_recycle_pool: &'a Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    budget: Option<&'a Arc<SharedDiskBudget>>,
}

/// Executes a prepared NVMe batch read under reader fences.
///
/// Uses the shared `io_uring` reader for eligible direct-I/O requests, with coalesced `pread`
/// fallback for inactive rings or a poisoned ring mutex.
#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
fn execute_nvme_batch_read(
    ctx: NvmeBatchIoContext<'_>,
    plan: &NvmeBatchReadPlan,
) -> Result<crate::family::session_park::CoalescedSlabReadSummary, (Vec<ChunkId>, EngError)> {
    if plan.disk_items.is_empty() {
        return Ok(crate::family::session_park::CoalescedSlabReadSummary::default());
    }
    let reader_fences: Vec<_> = ctx
        .budget
        .map(|b| {
            plan.disk_items
                .iter()
                .map(|it| b.acquire_reader_fence(SharedDiskResource::HoneycombChunk(it.chunk_id)))
                .collect()
        })
        .unwrap_or_default();
    let uring_res = if let (Some(uring_mtx), Some(direct_file)) =
        (ctx.uring_reader, ctx.direct_file)
        && ctx.direct_io_report.active
        && ctx.aligned_slot_stride_bytes <= ctx.uring_registered_slot_bytes
        && !plan.disk_items.iter().any(|it| it.prefer_buffered)
    {
        execute_nvme_batch_io_uring(&ctx, uring_mtx, direct_file, plan)
    } else {
        None
    };
    let res = match uring_res {
        Some(done) => done,
        None => crate::family::session_park::execute_coalesced_slab_reads(
            ctx.file,
            ctx.direct_file,
            ctx.direct_io_report,
            ctx.aligned_slot_stride_bytes,
            &plan.disk_items,
            Some(ctx.read_recycle_pool),
            "dormant_stage",
        ),
    };
    drop(reader_fences);
    res
}

#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
fn execute_nvme_batch_io_uring(
    ctx: &NvmeBatchIoContext<'_>,
    uring_mtx: &std::sync::Mutex<FixedBufferUringReader>,
    direct_file: &File,
    plan: &NvmeBatchReadPlan,
) -> Option<Result<crate::family::session_park::CoalescedSlabReadSummary, (Vec<ChunkId>, EngError)>>
{
    use sha2::{Digest, Sha256};
    let mut guard = match uring_mtx.lock() {
        Ok(guard) => guard,
        Err(_poisoned) => return None,
    };
    let wall_t0 = Instant::now();
    let stride = ctx.aligned_slot_stride_bytes as u64;
    let align = ctx
        .direct_io_report
        .alignment
        .mem_align_bytes
        .max(
            usize::try_from(ctx.direct_io_report.alignment.read_offset_align_bytes)
                .unwrap_or(usize::MAX),
        )
        .max(crate::family::expert_bank::host_tier::SECTOR as usize);
    let requests: Vec<(u64, usize)> = plan
        .disk_items
        .iter()
        .map(|it| ((it.slot_idx as u64) * stride, it.len))
        .collect();
    let total_logical: usize = plan.disk_items.iter().map(|it| it.len).sum();
    let physical_u64: u64 = plan
        .disk_items
        .iter()
        .map(|it| it.len.checked_next_multiple_of(align).unwrap_or(it.len) as u64)
        .sum();
    let mut packed = Vec::with_capacity(total_logical);
    let mut raw_slices: Vec<(usize, usize, usize)> = Vec::with_capacity(plan.disk_items.len());
    let io_res = guard.read_batch_with(direct_file, &requests, |idx, bytes| {
        let off = packed.len();
        packed.extend_from_slice(bytes);
        raw_slices.push((idx, off, bytes.len()));
        Ok(())
    });
    drop(guard);
    let item_errors = match io_res {
        Ok(errs) => errs,
        Err(ring_err) => {
            // Ring-wide failure: preserve healthy on-disk chunks rather than purging all.
            return Some(Err((Vec::new(), ring_err)));
        }
    };
    // Verify SHA-256 off-lock so other layers can submit io_uring I/O concurrently.
    let verify_t0 = Instant::now();
    let mut items = Vec::with_capacity(raw_slices.len());
    let mut bad_cids: Vec<ChunkId> = Vec::new();
    for (idx, off, len) in raw_slices {
        let it = &plan.disk_items[idx];
        let digest: [u8; 32] = Sha256::digest(&packed[off..off + len]).into();
        if digest != it.expected_digest {
            bad_cids.push(it.chunk_id);
            continue;
        }
        items.push((it.out_idx, off, len));
    }
    let verify_ns = verify_t0.elapsed().as_nanos() as u64;
    if !item_errors.is_empty() {
        let mut failed_cids: Vec<ChunkId> = item_errors
            .iter()
            .map(|(req_idx, _)| plan.disk_items[*req_idx].chunk_id)
            .collect();
        failed_cids.extend(bad_cids);
        let first_msg = &item_errors[0].1;
        return Some(Err((
            failed_cids,
            EngError::Checkpoint(format!(
                "dormant_stage: io_uring batch failed: {first_msg:?}"
            )),
        )));
    }
    if !bad_cids.is_empty() {
        return Some(Err((
            bad_cids,
            EngError::Checkpoint(
                "dormant_stage: io_uring block SHA-256 verification mismatch".to_owned(),
            ),
        )));
    }
    let wall_ns = wall_t0.elapsed().as_nanos() as u64;
    let logical_u64 = total_logical as u64;
    Some(Ok(crate::family::session_park::CoalescedSlabReadSummary {
        runs: vec![crate::family::session_park::VerifiedDiskRun { items, buf: packed }],
        coalesced_requests: plan.disk_items.len(),
        logical_read_bytes: logical_u64,
        read_amplification_bytes: physical_u64.saturating_sub(logical_u64),
        direct_nvme_read_bytes: physical_u64,
        page_cache_read_bytes: 0,
        io_ns: wall_ns.saturating_sub(verify_ns),
        verify_ns,
        wall_ns,
    }))
}

#[cfg(unix)]
struct SpillBlockEntry<'a> {
    block_idx: usize,
    chunk_id: ChunkId,
    valid_tokens: usize,
    kv_rows: &'a [u8],
    fixed_digest: [u8; 32],
}

/// Reconciles a layout's [`KvPageAlignedBlockPlan`] against an opened byte-stride [`NvmeSpillFile`].
///
/// Keeps [`NvmeSpillFile`] free of KV-specific types while validating that logical payload size
/// and direct-I/O slot stride agree with the block representation plan.
#[cfg(unix)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn reconcile_nvme_spill_page_plan(
    layout: &BlockPlaneLayout,
    spill: &NvmeSpillFile,
) -> Result<KvPageAlignedBlockPlan, EngError> {
    let report = spill.direct_io_report();
    let page_bytes_u64 = if report.active {
        report.alignment.stride_align_bytes().ok_or_else(|| {
            EngError::MemoryPlan(
                "dormant_stage: active direct-I/O stride alignment overflow".into(),
            )
        })?
    } else {
        report
            .alignment
            .fs_block_size_bytes
            .max(crate::family::expert_bank::host_tier::SECTOR)
    };
    let page_bytes = usize::try_from(page_bytes_u64).map_err(|_| {
        EngError::MemoryPlan(format!(
            "dormant_stage: storage page alignment {page_bytes_u64} exceeds usize"
        ))
    })?;
    let plan = layout.page_alignment_plan(page_bytes)?;
    let expected_payload = layout.block_payload_bytes(layout.block_tokens())?;
    if plan.payload_bytes != expected_payload {
        return Err(EngError::MemoryPlan(format!(
            "dormant_stage: page alignment plan payload ({}) != layout payload ({expected_payload})",
            plan.payload_bytes
        )));
    }
    if plan.payload_bytes != spill.slot_stride_bytes {
        return Err(EngError::MemoryPlan(format!(
            "dormant_stage: page alignment plan payload ({}) != NVMe spill slot_stride_bytes ({})",
            plan.payload_bytes, spill.slot_stride_bytes
        )));
    }
    if report.active && plan.disk_extent_bytes != spill.aligned_slot_stride_bytes() {
        return Err(EngError::MemoryPlan(format!(
            "dormant_stage: page alignment plan disk_extent_bytes ({}) != NVMe spill aligned_slot_stride_bytes ({})",
            plan.disk_extent_bytes,
            spill.aligned_slot_stride_bytes()
        )));
    }
    Ok(plan)
}

#[cfg(unix)]
impl NvmeSpillFile {
    /// Validates `dir` with `storage_guard::require_local`, creates an unbounded `.slab` file
    /// with fixed slot stride `slot_stride_bytes`, and removes the file on `Drop`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open(
        dir: &Path,
        entry_id: u64,
        slot_stride_bytes: usize,
    ) -> Result<Self, EngError> {
        Self::open_with_budget(
            dir,
            entry_id,
            slot_stride_bytes,
            None,
            None,
            DirectIoRequest::DefaultOff,
        )
    }

    /// Opens a slab spill file with an optional `max_bytes` ceiling.
    ///
    /// Fails closed for `slot_stride_bytes == 0`, for `max_bytes == Some(0)`, or for
    /// `max_bytes == Some(b)` with `b < slot_stride_bytes`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn open_with_limit(
        dir: &Path,
        entry_id: u64,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
    ) -> Result<Self, EngError> {
        Self::open_with_budget(
            dir,
            entry_id,
            slot_stride_bytes,
            max_bytes,
            None,
            DirectIoRequest::DefaultOff,
        )
    }

    /// Opens a slab spill file bound to an optional authoritative [`SharedDiskBudget`] and
    /// explicit [`DirectIoRequest`] policy.
    pub(crate) fn open_with_budget(
        dir: &Path,
        entry_id: u64,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
        budget: Option<Arc<SharedDiskBudget>>,
        direct_io_req: DirectIoRequest,
    ) -> Result<Self, EngError> {
        Self::open_with_budget_and_uring(
            dir,
            entry_id,
            slot_stride_bytes,
            max_bytes,
            budget,
            direct_io_req,
            None,
        )
    }

    /// Opens a slab spill file with optional reuse of a compatible [`SharedUringReader`].
    pub(crate) fn open_with_budget_and_uring(
        dir: &Path,
        entry_id: u64,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
        budget: Option<Arc<SharedDiskBudget>>,
        direct_io_req: DirectIoRequest,
        shared_uring: Option<&SharedUringReader>,
    ) -> Result<Self, EngError> {
        if slot_stride_bytes == 0 {
            return Err(bad_request("NVMe spill slot_stride_bytes must be nonzero"));
        }
        // Validate `FIFI_KV_DORMANT_IO_URING` before creating any slab file on disk.
        let io_uring_enabled = parse_io_uring_opt_in_env()?;
        let max_bytes = Some(crate::family::kv_disk::bounded_slab_max_bytes(
            dir, max_bytes,
        )?);
        let pid = std::process::id();
        let (file, path, unresolved_orphans) = open_locked_slab_checked(
            dir,
            &["fifi-dormant-"],
            || {
                let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
                format!("fifi-dormant-{pid}-{entry_id}-{seq}.slab")
            },
            "dormant NVMe spill directory",
        )?;
        let identity = {
            use std::os::unix::fs::MetadataExt;
            file.metadata()
                .map(|meta| (meta.dev(), meta.ino()))
                .unwrap_or((0, 0))
        };
        if let Some(ref budget) = budget {
            budget.attach_local_storage_backing_if_unset(
                dir,
                crate::family::kv_disk::MIN_FREE_RESERVE,
            )?;
            if !unresolved_orphans {
                let _ = budget.reconcile_ledger_orphans();
            }
        }
        let (mut direct_file, mut direct_io_report) =
            open_slab_direct_rw(&path, &file, direct_io_req);
        let aligned_slot_stride_bytes = if direct_file.is_some() && direct_io_report.active {
            match direct_io_report
                .alignment
                .stride_align_bytes()
                .and_then(|salign| align_up_checked_usize(slot_stride_bytes, salign))
            {
                Some(aligned) => aligned,
                None => {
                    direct_file = None;
                    direct_io_report = DirectIoProbeReport::buffered(
                        direct_io_report.alignment.fs_block_size_bytes,
                        direct_io_report.filesystem.clone(),
                        DirectIoFallbackReason::UnalignedGeometry,
                    );
                    slot_stride_bytes
                }
            }
        } else {
            slot_stride_bytes
        };
        let max_slots = match max_bytes {
            None => None,
            Some(0) => {
                drop(direct_file);
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(bad_request("NVMe spill max_bytes must be nonzero"));
            }
            Some(b) => {
                let stride_u64 = aligned_slot_stride_bytes as u64;
                if b < stride_u64 {
                    drop(direct_file);
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                    return Err(EngError::MemoryPlan(format!(
                        "dormant_stage: NVMe spill max_bytes ({b}) is below one slab slot ({aligned_slot_stride_bytes} B)"
                    )));
                }
                Some(usize::try_from(b / stride_u64).unwrap_or(usize::MAX))
            }
        };
        let io_buf = AlignedIoBuffer::with_alignment(direct_io_report.alignment.mem_align_bytes);
        let (uring_reader, uring_report, uring_align_bytes) = if !io_uring_enabled {
            (None, IoUringProbeReport::disabled(), 0)
        } else if !direct_io_report.active || direct_file.is_none() {
            (None, IoUringProbeReport::direct_io_inactive(), 0)
        } else {
            let align = direct_io_report
                .alignment
                .mem_align_bytes
                .max(
                    usize::try_from(direct_io_report.alignment.read_offset_align_bytes)
                        .unwrap_or(usize::MAX),
                )
                .max(crate::family::expert_bank::host_tier::SECTOR as usize);
            resolve_uring_reader(aligned_slot_stride_bytes, align, shared_uring)
        };
        direct_io_report.emit_open_trace(
            "dormant_stage_nvme",
            direct_io_req,
            slot_stride_bytes,
            aligned_slot_stride_bytes,
        );
        Ok(Self {
            file: Some(file),
            direct_file,
            direct_io_report,
            uring_reader,
            uring_report,
            uring_align_bytes,
            io_buf,
            path,
            slot_stride_bytes,
            aligned_slot_stride_bytes,
            max_slots,
            free_slots: FreeSlotPool::new(),
            deferred_fenced_slots: Vec::new(),
            high_water_slots: 0,
            slots: std::collections::BTreeMap::new(),
            budget,
            slab_source_id: SharedDiskBudget::next_honeycomb_slab_source_id(),
            tracked_committed_bytes: 0,
            in_flight_reservation_bytes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            identity,
            write_bytes: 0,
            read_bytes: 0,
            read_requests: 0,
            write_amplification_bytes: 0,
            read_amplification_bytes: 0,
            direct_nvme_read_bytes: 0,
            page_cache_read_bytes: 0,
            io_ns: 0,
            verify_ns: 0,
            read_recycle_pool: Arc::new(std::sync::Mutex::new(Vec::new())),
            #[cfg(test)]
            inject_write_failure: false,
            #[cfg(test)]
            inject_truncate_failure: false,
            #[cfg(test)]
            inject_unlink_failure: false,
        })
    }

    /// Returns the currently attached shared disk budget handle.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn shared_budget_arc(&self) -> Option<Arc<SharedDiskBudget>> {
        self.budget.as_ref().map(Arc::clone)
    }

    /// Clones slab file descriptors into a read-only handle for background prefetch.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn try_clone_read_handle(&self) -> Result<NvmeSpillReadHandle, EngError> {
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| {
                EngError::Checkpoint("dormant_stage: NVMe spill file closed".to_owned())
            })?
            .try_clone()
            .map_err(|e| {
                EngError::Checkpoint(format!(
                    "dormant_stage: clone NVMe spill handle failed: {e}"
                ))
            })?;
        let direct_file = self
            .direct_file
            .as_ref()
            .map(|f| {
                f.try_clone().map(Arc::new).map_err(|e| {
                    EngError::Checkpoint(format!(
                        "dormant_stage: clone direct NVMe spill handle failed: {e}"
                    ))
                })
            })
            .transpose()?;
        let (uring_reader, uring_registered_slot_bytes) = if self.uring_report.active {
            (
                self.uring_reader.as_ref().map(Arc::clone),
                self.uring_report.registered_slot_bytes,
            )
        } else {
            (None, 0)
        };
        Ok(NvmeSpillReadHandle {
            file: Arc::new(file),
            direct_file,
            direct_io_report: self.direct_io_report.clone(),
            aligned_slot_stride_bytes: self.aligned_slot_stride_bytes,
            uring_reader,
            uring_registered_slot_bytes,
            read_recycle_pool: Arc::clone(&self.read_recycle_pool),
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_shared_budget(&self) -> bool {
        self.budget.is_some()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn direct_io_report(&self) -> &DirectIoProbeReport {
        &self.direct_io_report
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn aligned_slot_stride_bytes(&self) -> usize {
        self.aligned_slot_stride_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn write_amplification_bytes(&self) -> u64 {
        self.write_amplification_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn read_amplification_bytes(&self) -> u64 {
        self.read_amplification_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn read_requests(&self) -> u64 {
        self.read_requests
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn direct_nvme_read_bytes(&self) -> u64 {
        self.direct_nvme_read_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn page_cache_read_bytes(&self) -> u64 {
        self.page_cache_read_bytes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn io_ns(&self) -> u64 {
        self.io_ns
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn verify_ns(&self) -> u64 {
        self.verify_ns
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn physical_accounting(&self) -> SlabPhysicalAccounting {
        let stride = self.aligned_slot_stride_bytes as u64;
        let logical_payload_bytes: u64 = self.slots.values().map(|s| s.len as u64).sum();
        let aligned_extent_bytes = (self.slots.len() as u64).saturating_mul(stride);
        let padding_overhead_bytes = aligned_extent_bytes.saturating_sub(logical_payload_bytes);
        let fallback_apparent = self.physical_file_bytes();
        let (apparent_file_bytes, physical_allocated_bytes) = self
            .file
            .as_ref()
            .map_or((fallback_apparent, fallback_apparent), |f| {
                query_file_footprint(f, fallback_apparent)
            });
        let reclaim_high = self
            .free_slots
            .trailing_high_water(self.high_water_slots, |_| true);
        let reclaimable_bytes = self
            .high_water_slots
            .saturating_sub(reclaim_high)
            .saturating_mul(self.aligned_slot_stride_bytes) as u64;
        SlabPhysicalAccounting {
            logical_payload_bytes,
            aligned_extent_bytes,
            padding_overhead_bytes,
            apparent_file_bytes,
            physical_allocated_bytes,
            in_flight_reservation_bytes: self
                .in_flight_reservation_bytes
                .load(std::sync::atomic::Ordering::Acquire),
            reclaimable_bytes,
        }
    }

    fn sync_budget_slab(&self) {
        if let Some(ref budget) = self.budget {
            budget.set_honeycomb_slab_accounting(self.slab_source_id, self.physical_accounting());
        }
    }

    pub(crate) fn attach_shared_budget(&mut self, budget: Arc<SharedDiskBudget>) {
        if self
            .budget
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &budget))
        {
            self.sync_budget_slab();
            return;
        }
        let phys = self.physical_file_bytes();
        let prev = self.tracked_committed_bytes;
        if let Some(old) = self.budget.take() {
            old.remove_honeycomb_slab_accounting(self.slab_source_id);
            if prev > 0 {
                old.release_committed(SharedDiskTier::Honeycomb, prev);
            }
        }
        self.tracked_committed_bytes = phys;
        budget.seed_tier(SharedDiskTier::Honeycomb, phys, 0);
        if let Some(parent) = self.path.parent()
            && parent.exists()
        {
            let _ = budget.attach_local_storage_backing_if_unset(
                parent,
                crate::family::kv_disk::MIN_FREE_RESERVE,
            );
            let _ = budget.reconcile_ledger_orphans();
        }
        self.budget = Some(budget);
        self.sync_budget_slab();
    }

    fn chunk_reader_fenced(&self, chunk_id: ChunkId) -> bool {
        self.budget
            .as_ref()
            .is_some_and(|b| b.is_reader_fenced(&SharedDiskResource::HoneycombChunk(chunk_id)))
    }

    fn retire_or_defer_slot(&mut self, chunk_id: ChunkId, slot_idx: usize) {
        if self.chunk_reader_fenced(chunk_id) {
            self.deferred_fenced_slots.push((chunk_id, slot_idx));
        } else {
            self.free_slots.insert(slot_idx);
        }
    }

    fn reclaim_deferred_fenced_slots(&mut self) -> bool {
        let mut reclaimed = false;
        let mut idx = self.deferred_fenced_slots.len();
        while idx > 0 {
            idx -= 1;
            let (cid, slot_idx) = self.deferred_fenced_slots[idx];
            if !self.chunk_reader_fenced(cid) {
                self.deferred_fenced_slots.swap_remove(idx);
                self.free_slots.insert(slot_idx);
                reclaimed = true;
            }
        }
        reclaimed
    }

    /// Reclaims deferred slots whose active reader fences have drained and shrinks trailing space.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reclaim_deferred(&mut self) {
        if self.reclaim_deferred_fenced_slots() {
            self.reconcile_shrink(0);
        }
    }

    #[cfg(test)]
    pub(crate) fn deferred_fenced_slot_count(&self) -> usize {
        self.deferred_fenced_slots.len()
    }

    fn alloc_slot(&mut self) -> Result<(usize, bool), EngError> {
        if let Some(slot_idx) = self.free_slots.pop_lowest() {
            return Ok((slot_idx, true));
        }
        if let Some(max) = self.max_slots
            && self.high_water_slots >= max
        {
            return Err(EngError::MemoryPlan(format!(
                "dormant_stage: NVMe spill capacity reached ({max} slots, {} B)",
                (max as u64).saturating_mul(self.aligned_slot_stride_bytes as u64)
            )));
        }
        let slot_idx = self.high_water_slots;
        self.high_water_slots += 1;
        Ok((slot_idx, false))
    }

    fn release_slot_alloc(&mut self, slot_idx: usize, from_free_list: bool) {
        if from_free_list {
            self.free_slots.insert(slot_idx);
        } else if self.high_water_slots == slot_idx + 1 {
            self.high_water_slots -= 1;
        } else {
            self.free_slots.insert(slot_idx);
        }
    }

    fn shrink_trailing_free_slots(&mut self) {
        let target_high = self
            .free_slots
            .trailing_high_water(self.high_water_slots, |_| true);
        if target_high < self.high_water_slots {
            let target_bytes =
                (target_high as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
            #[cfg(test)]
            let forced_fail = self.inject_truncate_failure;
            #[cfg(not(test))]
            let forced_fail = false;
            let truncated_ok = !forced_fail
                && self
                    .file
                    .as_ref()
                    .is_some_and(|f| f.set_len(target_bytes).is_ok());
            if truncated_ok {
                self.high_water_slots = target_high;
                self.free_slots.truncate_to(target_high);
            }
        }
    }

    fn compact_if_empty(&mut self) {
        if self.slots.is_empty() && self.deferred_fenced_slots.is_empty() {
            #[cfg(test)]
            let forced_fail = self.inject_truncate_failure;
            #[cfg(not(test))]
            let forced_fail = false;
            let truncated_ok =
                !forced_fail && self.file.as_ref().is_some_and(|f| f.set_len(0).is_ok());
            if truncated_ok {
                self.high_water_slots = 0;
                self.free_slots.clear();
            }
        }
    }

    fn reconcile_shrink(&mut self, eviction_delta: u64) {
        self.reclaim_deferred_fenced_slots();
        self.shrink_trailing_free_slots();
        self.compact_if_empty();
        if let Some(ref budget) = self.budget {
            let expected_committed = self.physical_file_bytes();
            let prev = self.tracked_committed_bytes;
            if expected_committed != prev || eviction_delta > 0 {
                budget.reconcile_tier(
                    SharedDiskTier::Honeycomb,
                    prev,
                    expected_committed,
                    0,
                    eviction_delta,
                );
                self.tracked_committed_bytes = expected_committed;
            }
        }
        self.sync_budget_slab();
    }

    pub(crate) fn write_block(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        kv_rows: &[u8],
        digest: &[u8],
    ) -> Result<(), EngError> {
        self.write_block_inner(block_idx, chunk_id, valid_tokens, kv_rows, digest, true)
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn write_chunk(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        kv_rows: &[u8],
        digest: &[u8],
    ) -> Result<(), EngError> {
        self.write_block_inner(block_idx, chunk_id, valid_tokens, kv_rows, digest, false)
    }

    fn prepare_spill_entry<'a>(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        kv_rows: &'a [u8],
        digest: &[u8],
    ) -> Result<Option<SpillBlockEntry<'a>>, EngError> {
        if digest.len() != 32 {
            return Err(EngError::Checkpoint(
                "dormant_stage: NVMe spill block digest must be 32 bytes".to_owned(),
            ));
        }
        if kv_rows.len() > self.slot_stride_bytes {
            return Err(bad_request(format!(
                "NVMe spill payload ({} B) exceeds slot_stride_bytes ({})",
                kv_rows.len(),
                self.slot_stride_bytes
            )));
        }
        if let Some(existing) = self.slots.get(&(block_idx, chunk_id))
            && existing.len == kv_rows.len()
            && existing.valid_tokens == valid_tokens
            && existing.digest.as_slice() == digest
        {
            return Ok(None);
        }
        let mut fixed_digest = [0u8; 32];
        fixed_digest.copy_from_slice(digest);
        Ok(Some(SpillBlockEntry {
            block_idx,
            chunk_id,
            valid_tokens,
            kv_rows,
            fixed_digest,
        }))
    }

    fn reserve_spill_slot_budget(
        &self,
        has_local_spare_slot: bool,
        need_new_budget: bool,
        has_old_keys: bool,
        slot_budget_bytes: u64,
    ) -> Result<Option<DiskWriteReservation>, EngError> {
        if !(has_local_spare_slot && need_new_budget) {
            return Ok(None);
        }
        let Some(budget) = self.budget.as_ref() else {
            return Ok(None);
        };
        match budget.try_reserve_write(SharedDiskTier::Honeycomb, slot_budget_bytes) {
            Ok(res) => Ok(Some(res)),
            Err(DiskReservationErr::ExceedsQuota {
                requested_bytes,
                quota_bytes,
            }) => Err(EngError::MemoryPlan(format!(
                "dormant_stage: NVMe spill slot ({requested_bytes} B) exceeds shared Honeycomb quota ({quota_bytes} B)"
            ))),
            Err(DiskReservationErr::InsufficientHeadroom {
                requested_bytes,
                available_bytes,
            }) => {
                if !has_old_keys {
                    return Err(EngError::MemoryPlan(format!(
                        "dormant_stage: NVMe spill budget exhausted ({requested_bytes} B needed, {available_bytes} B available)"
                    )));
                }
                Ok(None)
            }
        }
    }

    fn overwrite_existing_slot(
        &mut self,
        entry: SpillBlockEntry<'_>,
        old_keys: Vec<(usize, ChunkId)>,
        write_reservation: Option<DiskWriteReservation>,
    ) -> Result<(), EngError> {
        let Some(unfenced_key) = old_keys
            .iter()
            .copied()
            .find(|k| !self.chunk_reader_fenced(k.1))
        else {
            drop(write_reservation);
            return Err(EngError::MemoryPlan(format!(
                "dormant_stage: NVMe spill slots for block {} are actively reader-fenced and no spare slot or headroom is available",
                entry.block_idx
            )));
        };
        // Slab or shared budget is at full physical capacity and `block_idx` already owns an
        // unfenced slot: back up its payload in memory so write errors preserve the prior copy.
        let reuse_slot = self.slots[&unfenced_key].clone();
        let offset =
            (reuse_slot.slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
        #[cfg(test)]
        if self.inject_write_failure {
            drop(write_reservation);
            return Err(EngError::Checkpoint(format!(
                "dormant_stage: injected write failure for block {}",
                entry.block_idx
            )));
        }
        let file = self.file.as_ref().ok_or_else(|| {
            EngError::Checkpoint("dormant_stage: NVMe spill file closed".to_owned())
        })?;
        let mut backup = crate::alloc_zeroed_bytes("dormant_stage spill backup", reuse_slot.len)?;
        let backup_amp = read_slot_bytes(
            file,
            self.direct_file.as_ref(),
            &mut self.io_buf,
            &self.direct_io_report,
            offset,
            &mut backup,
        )
        .map_err(|e| {
            EngError::Checkpoint(format!(
                "dormant_stage: failed backing up block {} before overwrite: {e}",
                entry.block_idx
            ))
        })?;
        self.read_amplification_bytes = self.read_amplification_bytes.saturating_add(backup_amp);
        match write_slot_bytes(
            file,
            self.direct_file.as_ref(),
            &mut self.io_buf,
            &self.direct_io_report,
            offset,
            entry.kv_rows,
        ) {
            Ok(amp) => {
                self.write_amplification_bytes = self.write_amplification_bytes.saturating_add(amp);
            }
            Err(e) => {
                let _ = write_slot_bytes(
                    file,
                    self.direct_file.as_ref(),
                    &mut self.io_buf,
                    &self.direct_io_report,
                    offset,
                    &backup,
                );
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: failed overwriting block {} in NVMe spill: {e}",
                    entry.block_idx
                )));
            }
        }
        for old_k in old_keys {
            if let Some(old_slot) = self.slots.remove(&old_k)
                && old_slot.slot_idx != reuse_slot.slot_idx
            {
                self.retire_or_defer_slot(old_k.1, old_slot.slot_idx);
            }
        }
        self.write_bytes = self.write_bytes.saturating_add(entry.kv_rows.len() as u64);
        self.slots.insert(
            (entry.block_idx, entry.chunk_id),
            NvmeSpillSlot {
                slot_idx: reuse_slot.slot_idx,
                len: entry.kv_rows.len(),
                valid_tokens: entry.valid_tokens,
                digest: entry.fixed_digest,
            },
        );
        drop(write_reservation);
        self.reconcile_shrink(0);
        Ok(())
    }

    fn rollback_failed_fresh_write(
        &mut self,
        slot_idx: usize,
        from_free: bool,
        slot_budget_bytes: u64,
        extended_past_tracked: bool,
        write_reservation: Option<DiskWriteReservation>,
    ) {
        if let Some(res) = write_reservation {
            if extended_past_tracked {
                self.tracked_committed_bytes = self
                    .tracked_committed_bytes
                    .saturating_add(slot_budget_bytes);
                res.commit(slot_budget_bytes);
                self.free_slots.insert(slot_idx);
                self.reconcile_shrink(0);
            } else {
                self.release_slot_alloc(slot_idx, from_free);
                self.sync_budget_slab();
                drop(res);
            }
        } else {
            self.release_slot_alloc(slot_idx, from_free);
            self.sync_budget_slab();
        }
    }

    fn commit_written_slot(
        &mut self,
        entry: SpillBlockEntry<'_>,
        slot_idx: usize,
        slot_budget_bytes: u64,
        old_keys: Vec<(usize, ChunkId)>,
        write_reservation: Option<DiskWriteReservation>,
    ) {
        for old_k in old_keys {
            if let Some(old_slot) = self.slots.remove(&old_k) {
                self.retire_or_defer_slot(old_k.1, old_slot.slot_idx);
            }
        }
        self.write_bytes = self.write_bytes.saturating_add(entry.kv_rows.len() as u64);
        self.slots.insert(
            (entry.block_idx, entry.chunk_id),
            NvmeSpillSlot {
                slot_idx,
                len: entry.kv_rows.len(),
                valid_tokens: entry.valid_tokens,
                digest: entry.fixed_digest,
            },
        );
        if let Some(res) = write_reservation {
            self.tracked_committed_bytes = self
                .tracked_committed_bytes
                .saturating_add(slot_budget_bytes);
            res.commit_with_honeycomb_slab(
                slot_budget_bytes,
                self.slab_source_id,
                self.physical_accounting(),
            );
        }
        self.reconcile_shrink(0);
    }

    fn write_block_inner(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        kv_rows: &[u8],
        digest: &[u8],
        replace_block: bool,
    ) -> Result<(), EngError> {
        let Some(entry) =
            self.prepare_spill_entry(block_idx, chunk_id, valid_tokens, kv_rows, digest)?
        else {
            return Ok(());
        };

        let old_keys: Vec<(usize, ChunkId)> = if replace_block {
            self.block_keys(block_idx)
        } else if self.slots.contains_key(&(block_idx, chunk_id)) {
            vec![(block_idx, chunk_id)]
        } else {
            Vec::new()
        };
        self.reclaim_deferred_fenced_slots();
        let slot_budget_bytes = self.aligned_slot_stride_bytes as u64;
        let has_local_spare_slot = !self.free_slots.is_empty()
            || self.max_slots.is_none_or(|max| self.high_water_slots < max);
        let need_new_budget = self.free_slots.is_empty();
        let write_reservation = self.reserve_spill_slot_budget(
            has_local_spare_slot,
            need_new_budget,
            !old_keys.is_empty(),
            slot_budget_bytes,
        )?;

        struct InFlightBytesGuard(Arc<std::sync::atomic::AtomicU64>, u64);
        impl Drop for InFlightBytesGuard {
            fn drop(&mut self) {
                if self.1 > 0 {
                    self.0
                        .fetch_sub(self.1, std::sync::atomic::Ordering::AcqRel);
                }
            }
        }
        let reserved_bytes = write_reservation.as_ref().map_or(0, |r| r.reserved_bytes());
        if reserved_bytes > 0 {
            self.in_flight_reservation_bytes
                .fetch_add(reserved_bytes, std::sync::atomic::Ordering::AcqRel);
            self.sync_budget_slab();
        }
        let in_flight_guard = InFlightBytesGuard(
            Arc::clone(&self.in_flight_reservation_bytes),
            reserved_bytes,
        );
        let can_alloc_fresh_slot = has_local_spare_slot
            && (!need_new_budget || self.budget.is_none() || write_reservation.is_some());

        if !can_alloc_fresh_slot && !old_keys.is_empty() {
            drop(in_flight_guard);
            if reserved_bytes > 0 {
                self.sync_budget_slab();
            }
            return self.overwrite_existing_slot(entry, old_keys, write_reservation);
        }

        // Allocate and write into a fresh slot before retiring any prior copy for `block_idx`,
        // so write or ceiling failures leave the previous valid block intact.
        let (slot_idx, from_free) = match self.alloc_slot() {
            Ok(pair) => pair,
            Err(err) => {
                drop(in_flight_guard);
                self.sync_budget_slab();
                drop(write_reservation);
                return Err(err);
            }
        };
        let offset = (slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
        #[cfg(test)]
        if self.inject_write_failure {
            drop(in_flight_guard);
            self.release_slot_alloc(slot_idx, from_free);
            self.sync_budget_slab();
            drop(write_reservation);
            return Err(EngError::Checkpoint(format!(
                "dormant_stage: injected write failure for block {block_idx}"
            )));
        }
        let write_res = match self.file.as_ref() {
            None => Err(std::io::Error::other("NVMe spill file closed")),
            Some(file) => write_slot_bytes(
                file,
                self.direct_file.as_ref(),
                &mut self.io_buf,
                &self.direct_io_report,
                offset,
                kv_rows,
            ),
        };
        let write_amp = match write_res {
            Ok(amp) => amp,
            Err(e) => {
                // If a partial write extended the backing file beyond prior committed bytes,
                // keep the physical charge committed until trailing truncation succeeds.
                let extended_past_tracked = self.file.as_ref().is_some_and(|f| {
                    let (apparent, _) = query_file_footprint(f, self.tracked_committed_bytes);
                    apparent > self.tracked_committed_bytes
                });
                drop(in_flight_guard);
                self.rollback_failed_fresh_write(
                    slot_idx,
                    from_free,
                    slot_budget_bytes,
                    extended_past_tracked,
                    write_reservation,
                );
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: failed writing block {block_idx} to NVMe spill: {e}"
                )));
            }
        };
        drop(in_flight_guard);
        self.write_amplification_bytes = self.write_amplification_bytes.saturating_add(write_amp);
        self.commit_written_slot(
            entry,
            slot_idx,
            slot_budget_bytes,
            old_keys,
            write_reservation,
        );
        Ok(())
    }

    pub(crate) fn read_block(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
    ) -> Result<Option<(usize, ParkedPayload)>, EngError> {
        let Some(slot) = self.slots.get(&(block_idx, chunk_id)).cloned() else {
            return Ok(None);
        };
        let reader_fence = self.budget.as_ref().map(|b| {
            b.acquire_reader_fence_bytes(
                SharedDiskResource::HoneycombChunk(chunk_id),
                self.aligned_slot_stride_bytes as u64,
            )
        });
        let offset = (slot.slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
        let mut buf = crate::alloc_zeroed_bytes("dormant_stage spill read", slot.len)?;
        let io_t0 = Instant::now();
        let read_amp = {
            let file = self.file.as_ref().ok_or_else(|| {
                EngError::Checkpoint("dormant_stage: NVMe spill file closed".to_owned())
            })?;
            read_slot_bytes(
                file,
                self.direct_file.as_ref(),
                &mut self.io_buf,
                &self.direct_io_report,
                offset,
                &mut buf,
            )
            .map_err(|e| {
                EngError::Checkpoint(format!(
                    "dormant_stage: failed reading block {block_idx} from NVMe spill: {e}"
                ))
            })?
        };
        let single_io_ns = u64::try_from(io_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let actual_read_bytes = (slot.len as u64).saturating_add(read_amp);
        if self.direct_file.is_some() && self.direct_io_report.active {
            self.direct_nvme_read_bytes = self
                .direct_nvme_read_bytes
                .saturating_add(actual_read_bytes);
        } else {
            self.page_cache_read_bytes =
                self.page_cache_read_bytes.saturating_add(actual_read_bytes);
        }
        self.io_ns = self.io_ns.saturating_add(single_io_ns);
        self.read_bytes = self.read_bytes.saturating_add(slot.len as u64);
        self.read_requests = self.read_requests.saturating_add(1);
        self.read_amplification_bytes = self.read_amplification_bytes.saturating_add(read_amp);
        let verify_t0 = Instant::now();
        let actual = crate::digest::sha256_bytes(&buf);
        self.verify_ns = self
            .verify_ns
            .saturating_add(u64::try_from(verify_t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        drop(reader_fence);
        if actual.as_slice() != slot.digest.as_slice() {
            // Purge corrupt slot and reclaim trailing physical bytes / shared budget cleanly.
            if let Some(removed) = self.slots.remove(&(block_idx, chunk_id)) {
                self.retire_or_defer_slot(chunk_id, removed.slot_idx);
                self.reconcile_shrink(0);
            }
            return Err(EngError::Checkpoint(format!(
                "dormant_stage: NVMe spill block {block_idx} failed sha256 verification"
            )));
        }
        Ok(Some((
            slot.valid_tokens,
            ParkedPayload {
                state: slot.digest.to_vec(),
                kv_rows: buf,
            },
        )))
    }

    /// Reads and validates a batch of cold 128-token KV blocks via the shared
    /// [`crate::family::session_park::execute_coalesced_slab_reads`] engine. Uses bounded coalesced
    /// contiguous-slot runs up to 4 MiB, aligned `O_DIRECT`/buffered I/O, reusable staging buffers,
    /// and parallel SHA-256 validation.
    ///
    /// Returns `(req_idx, valid_tokens, payload)` entries for every present block in `requests`,
    /// omitting absent blocks so callers can distinguish missing blocks from corruption.
    /// Any digest mismatch or read I/O failure purges affected queried slots, reconciles
    /// [`SharedDiskBudget`], and fails closed with `EngError::Checkpoint`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn prepare_blocks_batch(&self, requests: &[(usize, ChunkId)]) -> NvmeBatchReadPlan {
        let mut disk_items = Vec::with_capacity(requests.len());
        let mut meta_by_req: Vec<(usize, usize, ChunkId, usize, [u8; 32])> =
            Vec::with_capacity(requests.len());
        for (req_idx, &(block_idx, chunk_id)) in requests.iter().enumerate() {
            let Some(slot) = self.slots.get(&(block_idx, chunk_id)) else {
                continue;
            };
            disk_items.push(crate::family::session_park::DiskReadItem {
                out_idx: meta_by_req.len(),
                chunk_id,
                slot_idx: slot.slot_idx,
                len: slot.len,
                expected_digest: slot.digest,
                prefer_buffered: false,
            });
            meta_by_req.push((req_idx, block_idx, chunk_id, slot.valid_tokens, slot.digest));
        }
        NvmeBatchReadPlan {
            disk_items,
            meta_by_req,
        }
    }

    /// Executes a prepared batch read against the immutable spill file handle, acquiring
    /// [`SharedDiskBudget`] reader fences and validating SHA-256 digests in parallel.
    ///
    /// Takes `&self` (`Sync`) so callers can overlap `O_DIRECT` NVMe I/O + digest validation for
    /// Wave `w + 1` on a scoped worker thread. Wave `w` executes on the GPU in parallel.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn execute_blocks_batch_readonly(
        &self,
        plan: &NvmeBatchReadPlan,
    ) -> Result<crate::family::session_park::CoalescedSlabReadSummary, (Vec<ChunkId>, EngError)>
    {
        if plan.disk_items.is_empty() {
            return Ok(crate::family::session_park::CoalescedSlabReadSummary::default());
        }
        let file = self.file.as_ref().ok_or_else(|| {
            (
                Vec::new(),
                EngError::Checkpoint("dormant_stage: NVMe spill file closed".to_owned()),
            )
        })?;
        execute_nvme_batch_read(
            NvmeBatchIoContext {
                file,
                direct_file: self.direct_file.as_ref(),
                direct_io_report: &self.direct_io_report,
                aligned_slot_stride_bytes: self.aligned_slot_stride_bytes,
                uring_reader: self.uring_reader.as_deref(),
                uring_registered_slot_bytes: if self.uring_report.active {
                    self.uring_report.registered_slot_bytes
                } else {
                    0
                },
                read_recycle_pool: &self.read_recycle_pool,
                budget: self.budget.as_ref(),
            },
            plan,
        )
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn io_uring_report(&self) -> &IoUringProbeReport {
        &self.uring_report
    }

    pub(crate) fn shared_uring_reader(&self) -> Option<SharedUringReader> {
        if !self.uring_report.active {
            return None;
        }
        let reader = self.uring_reader.as_ref()?;
        Some(SharedUringReader {
            reader: Arc::clone(reader),
            report: self.uring_report,
            slot_bytes: self.uring_report.registered_slot_bytes,
            align_bytes: self.uring_align_bytes,
        })
    }

    #[cfg(all(unix, test))]
    pub(crate) fn enable_io_uring_for_test(&mut self) -> bool {
        if self.uring_report.active && self.uring_reader.is_some() {
            return true;
        }
        if !self.direct_io_report.active || self.direct_file.is_none() {
            return false;
        }
        let align = self
            .direct_io_report
            .alignment
            .mem_align_bytes
            .max(
                usize::try_from(self.direct_io_report.alignment.read_offset_align_bytes)
                    .unwrap_or(usize::MAX),
            )
            .max(crate::family::expert_bank::host_tier::SECTOR as usize);
        let (reader, report) = FixedBufferUringReader::probe_and_open(
            DEFAULT_URING_QD,
            self.aligned_slot_stride_bytes,
            align,
        );
        if let Some(reader) = reader {
            self.uring_reader = Some(Arc::new(std::sync::Mutex::new(reader)));
            self.uring_report = report;
            self.uring_align_bytes = align;
            true
        } else {
            self.uring_report = report;
            false
        }
    }

    #[cfg(all(unix, test))]
    pub(crate) fn attach_shared_io_uring_for_test(&mut self, shared: &SharedUringReader) -> bool {
        if !self.direct_io_report.active || self.direct_file.is_none() {
            return false;
        }
        let align = self
            .direct_io_report
            .alignment
            .mem_align_bytes
            .max(
                usize::try_from(self.direct_io_report.alignment.read_offset_align_bytes)
                    .unwrap_or(usize::MAX),
            )
            .max(crate::family::expert_bank::host_tier::SECTOR as usize);
        if !shared.matches_geometry(self.aligned_slot_stride_bytes, align) {
            return false;
        }
        self.uring_reader = Some(Arc::clone(&shared.reader));
        self.uring_report = shared.report;
        self.uring_align_bytes = shared.align_bytes;
        true
    }

    #[cfg(all(unix, test))]
    pub(crate) fn poison_io_uring_for_test(&self) {
        if let Some(mtx) = self.uring_reader.as_ref() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = mtx.lock().expect("lock before poison");
                panic!("intentional io_uring mutex poison for fallback test");
            }));
        }
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn recycle_read_buffers(
        &self,
        runs: Vec<crate::family::session_park::VerifiedDiskRun>,
    ) {
        let mut rejected = Vec::new();
        {
            let mut pool = self
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for run in runs {
                if let Some(buf) =
                    crate::family::session_park::push_read_recycle_buf(&mut pool, run.buf)
                {
                    rejected.push(buf);
                }
            }
        }
        drop(rejected);
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn record_read_stats(
        &mut self,
        stats: crate::family::session_park::SlabBatchMetrics,
    ) {
        self.read_bytes = self.read_bytes.saturating_add(stats.logical_read_bytes);
        self.read_requests = self
            .read_requests
            .saturating_add(stats.coalesced_requests as u64);
        self.read_amplification_bytes = self
            .read_amplification_bytes
            .saturating_add(stats.read_amplification_bytes);
        self.direct_nvme_read_bytes = self
            .direct_nvme_read_bytes
            .saturating_add(stats.direct_nvme_read_bytes);
        self.page_cache_read_bytes = self
            .page_cache_read_bytes
            .saturating_add(stats.page_cache_read_bytes);
        self.io_ns = self.io_ns.saturating_add(stats.io_ns);
        self.verify_ns = self.verify_ns.saturating_add(stats.verify_ns);
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn purge_failed_batch(&mut self, plan: &NvmeBatchReadPlan, bad_cids: Vec<ChunkId>) {
        if bad_cids.is_empty() {
            return;
        }
        let bad_set: std::collections::HashSet<ChunkId> = bad_cids.into_iter().collect();
        let mut doomed: Vec<(usize, ChunkId)> = plan
            .meta_by_req
            .iter()
            .filter(|(_, _, cid, _, _)| bad_set.contains(cid))
            .map(|&(_, b, cid, _, _)| (b, cid))
            .collect();
        doomed.sort_unstable();
        doomed.dedup();
        let mut purged = false;
        for key in doomed {
            if let Some(removed) = self.slots.remove(&key) {
                self.retire_or_defer_slot(key.1, removed.slot_idx);
                purged = true;
            }
        }
        if purged {
            self.reconcile_shrink(0);
        }
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    fn read_blocks_batch_plan(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<
        Option<(
            NvmeBatchReadPlan,
            crate::family::session_park::CoalescedSlabReadSummary,
        )>,
        EngError,
    > {
        if requests.is_empty() {
            return Ok(None);
        }
        let plan = self.prepare_blocks_batch(requests);
        if plan.is_empty() {
            return Ok(None);
        }
        let summary = match self.execute_blocks_batch_readonly(&plan) {
            Ok(s) => s,
            Err((bad_cids, err)) => {
                self.purge_failed_batch(&plan, bad_cids);
                return Err(err);
            }
        };
        self.record_read_stats(summary.metrics());
        Ok(Some((plan, summary)))
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn read_blocks_batch_zero_copy(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<
        Vec<(
            usize,
            usize,
            crate::family::session_park::VerifiedBlockBytes,
        )>,
        EngError,
    > {
        let Some((plan, summary)) = self.read_blocks_batch_plan(requests)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(plan.meta_by_req.len());
        for run in summary.runs {
            let shared_run = Arc::new(crate::family::session_park::SlabRunBuffer::new(
                run.buf,
                Some(Arc::clone(&self.read_recycle_pool)),
            ));
            for (local_idx, off, len) in run.items {
                let (req_idx, _block_idx, _cid, valid_tokens, _digest) =
                    plan.meta_by_req[local_idx];
                out.push((
                    req_idx,
                    valid_tokens,
                    crate::family::session_park::VerifiedBlockBytes::SlabSlice {
                        run: Arc::clone(&shared_run),
                        off,
                        len,
                    },
                ));
            }
        }
        out.sort_unstable_by_key(|(req_idx, _, _)| *req_idx);
        Ok(out)
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn read_blocks_batch(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<Vec<(usize, usize, ParkedPayload)>, EngError> {
        let Some((plan, summary)) = self.read_blocks_batch_plan(requests)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(plan.meta_by_req.len());
        let mut recycled_runs = Vec::with_capacity(summary.runs.len());
        for run in summary.runs {
            for &(local_idx, off, len) in &run.items {
                let (req_idx, _block_idx, _cid, valid_tokens, digest) = plan.meta_by_req[local_idx];
                out.push((
                    req_idx,
                    valid_tokens,
                    ParkedPayload {
                        state: digest.to_vec(),
                        kv_rows: run.buf[off..off + len].to_vec(),
                    },
                ));
            }
            recycled_runs.push(run);
        }
        self.recycle_read_buffers(recycled_runs);
        out.sort_unstable_by_key(|(req_idx, _, _)| *req_idx);
        Ok(out)
    }

    pub(crate) fn contains(&self, block_idx: usize, chunk_id: ChunkId) -> bool {
        self.slots.contains_key(&(block_idx, chunk_id))
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remove_chunk(&mut self, block_idx: usize, chunk_id: ChunkId) -> bool {
        let Some(slot) = self.slots.remove(&(block_idx, chunk_id)) else {
            return false;
        };
        self.retire_or_defer_slot(chunk_id, slot.slot_idx);
        self.reconcile_shrink(0);
        true
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn contains_exact(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        digest: &[u8],
    ) -> bool {
        self.slots
            .get(&(block_idx, chunk_id))
            .is_some_and(|s| s.valid_tokens == valid_tokens && s.digest.as_slice() == digest)
    }

    fn block_keys(&self, block_idx: usize) -> Vec<(usize, ChunkId)> {
        self.slots
            .range((block_idx, [0u8; 32])..=(block_idx, [u8::MAX; 32]))
            .map(|(&k, _)| k)
            .collect()
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remove_block(&mut self, block_idx: usize) -> usize {
        let doomed = self.block_keys(block_idx);
        let removed = doomed.len();
        for k in doomed {
            if let Some(slot) = self.slots.remove(&k) {
                self.retire_or_defer_slot(k.1, slot.slot_idx);
            }
        }
        self.reconcile_shrink(0);
        removed
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn invalidate_block(&mut self, block_idx: usize) -> usize {
        self.remove_block(block_idx)
    }

    pub(crate) fn drop_blocks_from(&mut self, min_block_idx: usize) {
        let doomed = self.slots.split_off(&(min_block_idx, [0u8; 32]));
        for ((_, chunk_id), slot) in doomed {
            self.retire_or_defer_slot(chunk_id, slot.slot_idx);
        }
        self.reconcile_shrink(0);
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        if self.file.is_none() {
            return Err(EngError::Checkpoint(
                "dormant_stage: NVMe spill file closed".to_owned(),
            ));
        }
        let old_slots = std::mem::take(&mut self.slots);
        for ((_, chunk_id), slot) in old_slots {
            self.retire_or_defer_slot(chunk_id, slot.slot_idx);
        }
        self.reclaim_deferred_fenced_slots();
        self.write_bytes = 0;
        self.read_bytes = 0;
        self.read_requests = 0;
        self.write_amplification_bytes = 0;
        self.read_amplification_bytes = 0;
        self.direct_nvme_read_bytes = 0;
        self.page_cache_read_bytes = 0;
        self.io_ns = 0;
        self.verify_ns = 0;
        self.read_recycle_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        if !self.deferred_fenced_slots.is_empty() {
            self.reconcile_shrink(0);
            return Ok(());
        }
        let file = self.file.as_ref().ok_or_else(|| {
            EngError::Checkpoint("dormant_stage: NVMe spill file closed".to_owned())
        })?;
        file.set_len(0).map_err(|e| {
            EngError::Checkpoint(format!("dormant_stage: NVMe spill reset failed: {e}"))
        })?;
        self.free_slots.clear();
        self.high_water_slots = 0;
        if let Some(ref budget) = self.budget {
            budget.remove_honeycomb_slab_accounting(self.slab_source_id);
            if self.tracked_committed_bytes > 0 {
                let prev = self.tracked_committed_bytes;
                budget.reconcile_tier(SharedDiskTier::Honeycomb, prev, 0, 0, 0);
                self.tracked_committed_bytes = 0;
            }
        }
        self.sync_budget_slab();
        Ok(())
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn physical_file_bytes(&self) -> u64 {
        (self.high_water_slots as u64).saturating_mul(self.aligned_slot_stride_bytes as u64)
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remaining_free_slots(&self) -> Option<usize> {
        let local_rem = self.max_slots.map(|max| {
            max.saturating_sub(
                self.slots
                    .len()
                    .saturating_add(self.deferred_fenced_slots.len()),
            )
        });
        let shared_rem = self.budget.as_ref().map(|budget| {
            let stride = (self.aligned_slot_stride_bytes as u64).max(1);
            let snap = budget.snapshot();
            let tier_avail = snap
                .honeycomb_quota_bytes
                .saturating_sub(snap.honeycomb_used_bytes)
                .saturating_sub(snap.honeycomb_in_flight_bytes);
            let total_avail = snap
                .total_quota_bytes
                .saturating_sub(snap.kv_disk_used_bytes)
                .saturating_sub(snap.kv_disk_in_flight_bytes)
                .saturating_sub(snap.honeycomb_used_bytes)
                .saturating_sub(snap.honeycomb_in_flight_bytes);
            let avail_bytes = tier_avail.min(total_avail);
            let avail_new = usize::try_from(avail_bytes / stride).unwrap_or(usize::MAX);
            self.free_slots.len().saturating_add(avail_new)
        });
        match (local_rem, shared_rem) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    pub(crate) fn write_bytes(&self) -> u64 {
        self.write_bytes
    }

    pub(crate) fn read_bytes(&self) -> u64 {
        self.read_bytes
    }

    #[cfg(test)]
    pub(crate) fn set_inject_write_failure(&mut self, fail: bool) {
        self.inject_write_failure = fail;
    }

    #[cfg(test)]
    pub(crate) fn set_inject_truncate_failure(&mut self, fail: bool) {
        self.inject_truncate_failure = fail;
    }

    #[cfg(test)]
    pub(crate) fn set_inject_unlink_failure(&mut self, fail: bool) {
        self.inject_unlink_failure = fail;
    }

    #[cfg(test)]
    pub(crate) fn corrupt_slot_for_test(&mut self, block_idx: usize, chunk_id: ChunkId) -> bool {
        let Some(slot) = self.slots.get(&(block_idx, chunk_id)).cloned() else {
            return false;
        };
        let offset = (slot.slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
        if let Some(df) = self.direct_file.as_ref()
            && self.direct_io_report.active
        {
            let Some(salign) = self.direct_io_report.alignment.stride_align_bytes() else {
                return false;
            };
            let Some(aligned_len) = align_up_checked_usize(slot.len.max(1), salign) else {
                return false;
            };
            let window = self.io_buf.window_mut(aligned_len);
            if read_at_least_retry(df, offset, window, slot.len.max(1)).is_err() {
                return false;
            }
            window[0] ^= 0xFF;
            return write_all_at_retry(df, offset, window).is_ok();
        }
        let Some(file) = self.file.as_ref() else {
            return false;
        };
        let mut byte = [0u8; 1];
        if read_exact_at(file, offset, &mut byte).is_err() {
            return false;
        }
        byte[0] ^= 0xFF;
        write_exact_at(file, offset, &byte).is_ok()
    }

    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(unix)]
impl Drop for NvmeSpillFile {
    fn drop(&mut self) {
        let file_bytes = self
            .file
            .as_ref()
            .and_then(|file| file.metadata().ok())
            .map_or(0, |meta| meta.len());
        #[cfg(test)]
        let forced_fail = self.inject_unlink_failure;
        #[cfg(not(test))]
        let forced_fail = false;
        let unlinked = if forced_fail {
            false
        } else {
            remove_file_if_identity_with_handle(&self.path, self.file.as_ref(), self.identity)
        };
        drop(self.direct_file.take());
        drop(self.file.take());
        if let Some(ref budget) = self.budget {
            budget.remove_honeycomb_slab_accounting(self.slab_source_id);
            if self.tracked_committed_bytes > 0 {
                if unlinked {
                    let release = self.tracked_committed_bytes;
                    self.tracked_committed_bytes = 0;
                    budget.release_committed(SharedDiskTier::Honeycomb, release);
                } else {
                    budget.record_failed_deletion(self.tracked_committed_bytes);
                }
            }
        }
        if let Some(dir) = self.path.parent() {
            if unlinked {
                let _ = clear_unlink_obligation(dir, &self.path, self.identity);
            } else {
                if let Some(ref budget) = self.budget
                    && self.tracked_committed_bytes > 0
                {
                    // Keep the charge until an admission or snapshot observes that this exact
                    // backing is gone. The ledger only records the path, never a byte credit.
                    budget.record_failed_unlink(
                        &self.path,
                        self.tracked_committed_bytes,
                        self.identity,
                    );
                }
                let _ = record_unlink_obligation_with_identity(
                    dir,
                    &self.path,
                    file_bytes,
                    self.identity,
                );
            }
        }
    }
}

/// Metadata recorded for each parked cold block in [`DormantRecallStage`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) struct ParkedBlockMeta {
    pub(crate) chunk_id: ChunkId,
    pub(crate) valid_tokens: usize,
    pub(crate) version: u64,
    #[cfg(feature = "native-cuda")]
    pub(crate) park_key: ParkKey,
}

#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
struct ColdAdmissionProbe {
    peer_free_slots: usize,
    has_peer: bool,
    ram_budget_bytes: u64,
    ram_avail_bytes: u64,
    nvme_free_slots: Option<usize>,
    max_park_charge: u64,
}

#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
enum CandidateColdState {
    Absent,
    InPeerOrNvme,
    InRam { clean_shadow: bool, charge: u64 },
}

#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
fn admit_to_ram_or_nvme(probe: &mut ColdAdmissionProbe, charge: u64) -> bool {
    if charge <= probe.ram_budget_bytes && probe.ram_avail_bytes >= charge {
        probe.ram_avail_bytes -= charge;
        return true;
    }
    match probe.nvme_free_slots {
        None => true,
        Some(rem) if rem > 0 => {
            probe.nvme_free_slots = Some(rem - 1);
            true
        }
        Some(_) => false,
    }
}

#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
fn simulate_admissible_demotions(
    mut probe: ColdAdmissionProbe,
    candidates: &[(u64, CandidateColdState)],
) -> usize {
    let mut admitted = 0usize;
    for (park_charge, state) in candidates {
        match *state {
            CandidateColdState::InPeerOrNvme => {
                admitted += 1;
            }
            CandidateColdState::InRam {
                clean_shadow,
                charge,
            } => {
                if clean_shadow {
                    probe.ram_avail_bytes = probe.ram_avail_bytes.saturating_sub(charge);
                }
                admitted += 1;
            }
            CandidateColdState::Absent => {
                if probe.peer_free_slots > 0 {
                    probe.peer_free_slots -= 1;
                    admitted += 1;
                } else {
                    // Full peer slab spills 1 victim (up to full block) to ParkStore/NVMe.
                    let charge = if probe.has_peer {
                        probe.max_park_charge
                    } else {
                        *park_charge
                    };
                    if admit_to_ram_or_nvme(&mut probe, charge) {
                        admitted += 1;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    admitted
}

#[cfg(feature = "native-cuda")]
struct SessionStageState {
    tracker: DormantBlockTracker,
    parked: BTreeMap<usize, ParkedBlockMeta>,
    chunk_to_block: HashMap<ChunkId, usize>,
    pending_peer_promotions: BTreeSet<ChunkId>,
}

/// CUDA-side dormant KV block eviction and stream-ordered recall staging runtime.
#[cfg(feature = "native-cuda")]
pub(crate) struct DormantRecallStage {
    active_session: u64,
    sessions: HashMap<u64, SessionStageState>,
    tracker: DormantBlockTracker,
    store: ParkStore,
    #[cfg(unix)]
    nvme_spill: Option<NvmeSpillFile>,
    peer: Option<(Rc<CudaContext>, PeerKvTier)>,
    layout: BlockPlaneLayout,
    entry_id: u64,
    park_key_cache_config: [u8; 32],
    park_key_profile: ParkProfile,
    park_key_byte_len: u64,
    parked: BTreeMap<usize, ParkedBlockMeta>,
    chunk_to_block: HashMap<ChunkId, usize>,
    pending_peer_promotions: BTreeSet<ChunkId>,
    peak_park_bytes: u64,
    pinned: PinnedBuf,
    copy_stream: DeviceStream,
    sync_event: DeviceEvent,
}

#[cfg(feature = "native-cuda")]
impl DormantRecallStage {
    /// Creates a recall stage owning a dedicated copy stream, sync event, and pinned buffer.
    pub(crate) fn new(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        park_budget_bytes: u64,
        entry_id: u64,
    ) -> Result<Self, EngError> {
        Self::new_with_spill(ctx, tracker, layout, park_budget_bytes, None, entry_id)
    }

    /// Creates a recall stage with optional local-NVMe spill backing directory.
    pub(crate) fn new_with_spill(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        park_budget_bytes: u64,
        nvme_dir: Option<&Path>,
        entry_id: u64,
    ) -> Result<Self, EngError> {
        let storage = HoneycombStorageConfig {
            block_tokens: layout.block_tokens(),
            park_budget_bytes,
            nvme_dir: nvme_dir.map(Path::to_path_buf),
            nvme_max_bytes: None,
            peer: None,
        };
        Self::from_storage_config(ctx, tracker, layout, &storage, entry_id)
    }

    /// Creates a recall stage from a consolidated [`HoneycombStorageConfig`] without opening any
    /// implicit per-stage peer context. Attach shared peer tiers via [`Self::attach_peer_tier`].
    pub(crate) fn from_storage_config(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        storage: &HoneycombStorageConfig,
        entry_id: u64,
    ) -> Result<Self, EngError> {
        #[cfg(unix)]
        let budget = None;
        #[cfg(not(unix))]
        let budget = ();
        Self::from_storage_config_with_budget(ctx, tracker, layout, storage, entry_id, budget)
    }

    /// Creates a recall stage bound to an authoritative [`SharedDiskBudget`]. Thus per-layer
    /// [`NvmeSpillFile`] instances coordinate physical quota, in-flight write reservations,
    /// and reader eviction fences through the shared storage authority.
    pub(crate) fn from_storage_config_with_budget(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        storage: &HoneycombStorageConfig,
        entry_id: u64,
        #[cfg(unix)] shared_budget: Option<Arc<SharedDiskBudget>>,
        #[cfg(not(unix))] shared_budget: (),
    ) -> Result<Self, EngError> {
        Self::from_storage_config_with_budget_logged(
            ctx,
            tracker,
            layout,
            storage,
            entry_id,
            shared_budget,
            true,
        )
    }

    pub(crate) fn from_storage_config_with_budget_logged(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        storage: &HoneycombStorageConfig,
        entry_id: u64,
        #[cfg(unix)] shared_budget: Option<Arc<SharedDiskBudget>>,
        #[cfg(not(unix))] shared_budget: (),
        log_direct_io: bool,
    ) -> Result<Self, EngError> {
        Self::from_storage_config_with_budget_and_uring(
            ctx,
            tracker,
            layout,
            storage,
            entry_id,
            shared_budget,
            log_direct_io,
            #[cfg(unix)]
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_storage_config_with_budget_and_uring(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        storage: &HoneycombStorageConfig,
        entry_id: u64,
        #[cfg(unix)] shared_budget: Option<Arc<SharedDiskBudget>>,
        #[cfg(not(unix))] _shared_budget: (),
        #[cfg_attr(not(unix), allow(unused_variables))] log_direct_io: bool,
        #[cfg(unix)] shared_uring: Option<&SharedUringReader>,
    ) -> Result<Self, EngError> {
        storage.validate()?;
        if tracker.config().block_tokens != layout.block_tokens() {
            return Err(bad_request(format!(
                "tracker block_tokens ({}) does not match layout block_tokens ({})",
                tracker.config().block_tokens,
                layout.block_tokens()
            )));
        }
        if storage.block_tokens != layout.block_tokens() {
            return Err(bad_request(format!(
                "storage block_tokens ({}) does not match layout block_tokens ({})",
                storage.block_tokens,
                layout.block_tokens()
            )));
        }
        let slot_stride_bytes = layout.block_payload_bytes(layout.block_tokens())?;
        #[cfg(unix)]
        let nvme_spill = {
            let (direct_io_req, direct_io_decision) =
                crate::family::session_park::resolve_honeycomb_direct_io_decision(
                    crate::family::session_park::honeycomb_host_budget_bytes(),
                    storage.nvme_dir.is_some(),
                    storage.nvme_max_bytes,
                    crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap_or(true),
                )?;
            if log_direct_io && storage.nvme_dir.is_some() {
                eprintln!(
                    "fifi dormant: {} = {} (source={:?})",
                    direct_io_decision.name, direct_io_decision.chosen, direct_io_decision.source
                );
            }
            storage
                .nvme_dir
                .as_deref()
                .map(|dir| {
                    NvmeSpillFile::open_with_budget_and_uring(
                        dir,
                        entry_id,
                        slot_stride_bytes,
                        storage.nvme_max_bytes,
                        shared_budget.clone(),
                        direct_io_req,
                        shared_uring,
                    )
                })
                .transpose()?
        };
        #[cfg(not(unix))]
        if storage.nvme_dir.is_some() {
            return Err(bad_request("NVMe spill backing requires Unix FileExt"));
        }
        #[cfg(unix)]
        if let Some(spill) = nvme_spill.as_ref() {
            let _ = reconcile_nvme_spill_page_plan(&layout, spill)?;
        }
        let initial_bytes = slot_stride_bytes.max(1);
        let pinned = ctx.pinned_buf(initial_bytes)?;
        let copy_stream = ctx.stream()?;
        let sync_event = ctx.event()?;
        let park_key_cache_config = park_key_cache_config_digest(&layout);
        let park_key_profile = profile_for(layout.k_format(), layout.v_format());
        let park_key_byte_len = block_park_key_with_config(
            entry_id,
            0,
            [0; 32],
            park_key_cache_config,
            park_key_profile,
            layout.block_tokens(),
        )?
        .byte_len();
        Ok(Self {
            active_session: 0,
            sessions: HashMap::new(),
            tracker,
            store: ParkStore::new(storage.park_budget_bytes),
            #[cfg(unix)]
            nvme_spill,
            peer: None,
            layout,
            entry_id,
            park_key_cache_config,
            park_key_profile,
            park_key_byte_len,
            parked: BTreeMap::new(),
            chunk_to_block: HashMap::new(),
            pending_peer_promotions: BTreeSet::new(),
            peak_park_bytes: 0,
            pinned,
            copy_stream,
            sync_event,
        })
    }

    #[cfg(unix)]
    pub(crate) fn shared_uring_reader(&self) -> Option<SharedUringReader> {
        self.nvme_spill
            .as_ref()
            .and_then(NvmeSpillFile::shared_uring_reader)
    }

    /// Attaches an explicit secondary-GPU [`PeerKvTier`] sharing `peer_ctx`.
    pub(crate) fn attach_peer_tier(
        &mut self,
        peer_ctx: Rc<CudaContext>,
        tier: PeerKvTier,
    ) -> Result<(), EngError> {
        peer_ctx.ensure_usable()?;
        if tier.layout() != &self.layout {
            return Err(bad_request(
                "attached PeerKvTier layout does not match DormantRecallStage layout",
            ));
        }
        if peer_ctx.device() != tier.peer_device() {
            return Err(bad_request(format!(
                "attached peer_ctx device ({}) does not match PeerKvTier peer_device ({})",
                peer_ctx.device(),
                tier.peer_device()
            )));
        }
        self.peer = Some((peer_ctx, tier));
        Ok(())
    }

    pub(crate) fn peer_telemetry(&self) -> Option<PeerTierTelemetry> {
        self.peer.as_ref().map(|(_, tier)| tier.telemetry())
    }

    pub(crate) fn tracker(&self) -> &DormantBlockTracker {
        &self.tracker
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_direct_read_bytes(&self) -> u64 {
        self.nvme_spill
            .as_ref()
            .map_or(0, NvmeSpillFile::direct_nvme_read_bytes)
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_page_cache_read_bytes(&self) -> u64 {
        self.nvme_spill
            .as_ref()
            .map_or(0, NvmeSpillFile::page_cache_read_bytes)
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_read_io_ns(&self) -> u64 {
        self.nvme_spill.as_ref().map_or(0, NvmeSpillFile::io_ns)
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_read_verify_ns(&self) -> u64 {
        self.nvme_spill.as_ref().map_or(0, NvmeSpillFile::verify_ns)
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_direct_io_active(&self) -> bool {
        self.nvme_spill
            .as_ref()
            .is_some_and(|s| s.direct_io_report().active)
    }

    pub(crate) fn tracker_mut(&mut self) -> &mut DormantBlockTracker {
        &mut self.tracker
    }

    pub(crate) fn tracker_snapshot(&self) -> TrackerSnapshot {
        self.tracker.snapshot()
    }

    pub(crate) fn restore_tracker_snapshot(&mut self, snap: TrackerSnapshot) {
        self.tracker.restore_snapshot(snap);
    }

    pub(crate) fn park_store_snapshot(&self) -> ParkStoreSnapshot {
        self.store.snapshot()
    }

    pub(crate) fn restore_park_store_snapshot(&mut self, snap: ParkStoreSnapshot) {
        self.store.restore_snapshot(snap);
    }

    pub(crate) fn layout(&self) -> &BlockPlaneLayout {
        &self.layout
    }

    #[cfg(test)]
    pub(crate) fn parked(&self) -> &BTreeMap<usize, ParkedBlockMeta> {
        &self.parked
    }

    pub(crate) fn peak_park_bytes(&self) -> u64 {
        self.peak_park_bytes.max(self.store.used_bytes())
    }

    pub(crate) fn nvme_write_bytes(&self) -> u64 {
        #[cfg(unix)]
        {
            self.nvme_spill
                .as_ref()
                .map_or(0, NvmeSpillFile::write_bytes)
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    pub(crate) fn nvme_read_bytes(&self) -> u64 {
        #[cfg(unix)]
        {
            self.nvme_spill
                .as_ref()
                .map_or(0, NvmeSpillFile::read_bytes)
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn nvme_read_requests(&self) -> u64 {
        #[cfg(unix)]
        {
            self.nvme_spill
                .as_ref()
                .map_or(0, NvmeSpillFile::read_requests)
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    pub(crate) fn total_hot_blocks(&self) -> usize {
        self.tracker.hot_blocks()
            + self
                .sessions
                .values()
                .map(|s| s.tracker.hot_blocks())
                .sum::<usize>()
    }

    pub(crate) fn create_session(&mut self, session_id: u64) -> Result<(), EngError> {
        if session_id == self.active_session || self.sessions.contains_key(&session_id) {
            return Ok(());
        }
        let cfg = *self.tracker.config();
        self.sessions.insert(
            session_id,
            SessionStageState {
                tracker: DormantBlockTracker::new(cfg)?,
                parked: BTreeMap::new(),
                chunk_to_block: HashMap::new(),
                pending_peer_promotions: BTreeSet::new(),
            },
        );
        Ok(())
    }

    pub(crate) fn switch_session(&mut self, session_id: u64) -> Result<(), EngError> {
        if session_id == self.active_session {
            return Ok(());
        }
        self.drain_pinned_if_pending()?;
        let next = self
            .sessions
            .remove(&session_id)
            .ok_or_else(|| bad_request(format!("unknown dormant stage session_id {session_id}")))?;
        let prev = SessionStageState {
            tracker: std::mem::replace(&mut self.tracker, next.tracker),
            parked: std::mem::replace(&mut self.parked, next.parked),
            chunk_to_block: std::mem::replace(&mut self.chunk_to_block, next.chunk_to_block),
            pending_peer_promotions: std::mem::replace(
                &mut self.pending_peer_promotions,
                next.pending_peer_promotions,
            ),
        };
        self.sessions.insert(self.active_session, prev);
        self.active_session = session_id;
        Ok(())
    }

    pub(crate) fn release_session(&mut self, session_id: u64) {
        if session_id == self.active_session {
            let doomed: Vec<(usize, ParkedBlockMeta)> =
                std::mem::take(&mut self.parked).into_iter().collect();
            self.chunk_to_block.clear();
            self.pending_peer_promotions.clear();
            self.tracker.reset();
            for (b, meta) in doomed {
                self.remove_cold_backing_if_unreferenced(b, meta);
            }
            return;
        }
        if let Some(removed) = self.sessions.remove(&session_id) {
            for (b, meta) in removed.parked {
                self.remove_cold_backing_if_unreferenced(b, meta);
            }
        }
    }

    fn is_multi_session(&self) -> bool {
        !self.sessions.is_empty()
    }

    fn any_session_tracks_chunk(&self, chunk_id: ChunkId) -> bool {
        self.chunk_to_block.contains_key(&chunk_id)
            || self
                .sessions
                .values()
                .any(|s| s.chunk_to_block.contains_key(&chunk_id))
    }

    fn any_other_session_needs_chunk(&self, block_idx: usize, chunk_id: ChunkId) -> bool {
        self.sessions.values().any(|s| {
            s.parked
                .get(&block_idx)
                .is_some_and(|m| m.chunk_id == chunk_id)
                && (!matches!(s.tracker.residency(block_idx), Some(BlockResidency::Hot))
                    || s.pending_peer_promotions.contains(&chunk_id))
        })
    }

    fn make_park_key(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
    ) -> Result<ParkKey, EngError> {
        block_park_key_with_config(
            self.entry_id,
            block_idx,
            chunk_id,
            self.park_key_cache_config,
            self.park_key_profile,
            valid_tokens,
        )
    }

    fn any_session_needs_chunk(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
    ) -> Option<ParkedBlockMeta> {
        if let Some(meta) = self.parked.get(&block_idx)
            && meta.chunk_id == chunk_id
            && (!matches!(self.tracker.residency(block_idx), Some(BlockResidency::Hot))
                || self.pending_peer_promotions.contains(&chunk_id))
        {
            return Some(meta.clone());
        }
        for s in self.sessions.values() {
            if let Some(meta) = s.parked.get(&block_idx)
                && meta.chunk_id == chunk_id
                && (!matches!(s.tracker.residency(block_idx), Some(BlockResidency::Hot))
                    || s.pending_peer_promotions.contains(&chunk_id))
            {
                return Some(meta.clone());
            }
        }
        None
    }

    fn find_session_block_for_chunk(&self, chunk_id: ChunkId) -> Option<(usize, ParkedBlockMeta)> {
        if let Some(&b) = self.chunk_to_block.get(&chunk_id)
            && let Some(meta) = self.parked.get(&b)
            && meta.chunk_id == chunk_id
        {
            return Some((b, meta.clone()));
        }
        for s in self.sessions.values() {
            if let Some(&b) = s.chunk_to_block.get(&chunk_id)
                && let Some(meta) = s.parked.get(&b)
                && meta.chunk_id == chunk_id
            {
                return Some((b, meta.clone()));
            }
        }
        None
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        self.drain_pinned_if_pending()?;
        if self.is_multi_session() {
            let doomed: Vec<(usize, ParkedBlockMeta)> =
                std::mem::take(&mut self.parked).into_iter().collect();
            self.chunk_to_block.clear();
            self.pending_peer_promotions.clear();
            self.tracker.reset();
            for (b, meta) in doomed {
                self.remove_cold_backing_if_unreferenced(b, meta);
            }
            return Ok(());
        }
        self.tracker.reset();
        self.store = ParkStore::new(self.store.budget_bytes());
        self.parked.clear();
        self.chunk_to_block.clear();
        self.pending_peer_promotions.clear();
        self.peak_park_bytes = 0;
        if let Some((_, tier)) = &mut self.peer {
            tier.clear();
        }
        #[cfg(unix)]
        if let Some(spill) = &mut self.nvme_spill {
            spill.reset()?;
        }
        Ok(())
    }

    fn remove_cold_backing_if_unreferenced(&mut self, block_idx: usize, meta: ParkedBlockMeta) {
        if self.any_session_tracks_chunk(meta.chunk_id) {
            if self
                .any_session_needs_chunk(block_idx, meta.chunk_id)
                .is_none()
            {
                let _ = self.store.set_clean_shadow(&meta.park_key, true);
            }
            return;
        }
        if let Some((_, tier)) = &mut self.peer {
            tier.remove(&meta.chunk_id);
        }
        let _ = self.store.remove(&meta.park_key);
        #[cfg(unix)]
        if let Some(spill) = &mut self.nvme_spill {
            let _ = spill.remove_chunk(block_idx, meta.chunk_id);
        }
    }

    fn remove_cold_backing(&mut self, block_idx: usize, meta: ParkedBlockMeta) {
        self.chunk_to_block.remove(&meta.chunk_id);
        self.remove_cold_backing_if_unreferenced(block_idx, meta);
    }

    /// Invalidates any parked cold copy for `block_idx` across RAM, peer, and NVMe tiers.
    pub(crate) fn invalidate_block(&mut self, block_idx: usize) {
        if let Some(meta) = self.parked.remove(&block_idx) {
            self.remove_cold_backing(block_idx, meta);
        } else if !self.is_multi_session() {
            #[cfg(unix)]
            if let Some(spill) = &mut self.nvme_spill {
                let _ = spill.invalidate_block(block_idx);
            }
        }
    }

    pub(crate) fn rewind_to(&mut self, committed_tokens: usize, all_hot_before: bool) {
        self.tracker.rewind_to(committed_tokens, all_hot_before);
        let drop_from = committed_tokens / self.layout.block_tokens();
        let doomed: Vec<(usize, ParkedBlockMeta)> = self
            .parked
            .range(drop_from..)
            .map(|(&b, m)| (b, m.clone()))
            .collect();
        for (b, meta) in doomed {
            self.parked.remove(&b);
            self.remove_cold_backing(b, meta);
        }
        // `remove_cold_backing` removes every `b >= drop_from` entry from `chunk_to_block`.
        debug_assert!(
            self.chunk_to_block.values().all(|&b| b < drop_from),
            "chunk_to_block must stay synchronized with parked on rewind"
        );
        if !self.is_multi_session() {
            #[cfg(unix)]
            if let Some(spill) = &mut self.nvme_spill {
                spill.drop_blocks_from(drop_from);
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn clear_capping_for_running_reset(&mut self) {
        if self.is_multi_session() {
            let doomed: Vec<(usize, ParkedBlockMeta)> =
                std::mem::take(&mut self.parked).into_iter().collect();
            self.chunk_to_block.clear();
            self.pending_peer_promotions.clear();
            self.tracker.reset();
            for (b, meta) in doomed {
                self.remove_cold_backing_if_unreferenced(b, meta);
            }
            return;
        }
        self.tracker.reset();
        self.store = ParkStore::new(self.store.budget_bytes());
        self.parked.clear();
        self.chunk_to_block.clear();
        self.pending_peer_promotions.clear();
        if let Some((_, tier)) = &mut self.peer {
            tier.clear();
        }
        #[cfg(unix)]
        if let Some(spill) = &mut self.nvme_spill {
            spill.drop_blocks_from(0);
        }
    }

    pub(crate) fn drain_pending(&mut self) -> Result<(), EngError> {
        self.drain_pinned_if_pending()
    }

    /// Computes how many candidate hot blocks `(block_idx, chunk_id, version, valid_tokens)`
    /// can be safely demoted without losing any sole-copy cold block or exceeding bounded NVMe.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn admissible_demotion_limit(
        &self,
        candidates: &[(usize, ChunkId, u64, usize)],
    ) -> usize {
        self.admissible_demotion_limit_with_promotions(&[], candidates)
    }

    /// Like [`Self::admissible_demotion_limit`], excluding same-step `promotions` that stay
    /// pinned against `ParkStore` eviction until H2D restore commits.
    pub(crate) fn admissible_demotion_limit_with_promotions(
        &self,
        promotions: &[(usize, ChunkId)],
        candidates: &[(usize, ChunkId, u64, usize)],
    ) -> usize {
        let mut ram_avail_bytes = self.store.evictable_clean_plus_free_bytes();
        for &(promo_block, promo_cid) in promotions {
            if let Some(meta) = self.parked.get(&promo_block)
                && meta.chunk_id == promo_cid
                && self.store.is_clean_shadow(&meta.park_key) == Some(true)
                && let Ok(payload_bytes) = self.layout.block_payload_bytes(meta.valid_tokens)
            {
                ram_avail_bytes = ram_avail_bytes
                    .saturating_sub(meta.park_key.byte_len() + 32 + payload_bytes as u64);
            }
        }

        let (has_peer, peer_free_slots) = match &self.peer {
            Some((_, tier)) => (true, tier.capacity_slots().saturating_sub(tier.len())),
            None => (false, 0),
        };
        #[cfg(unix)]
        let nvme_free_slots = match &self.nvme_spill {
            Some(spill) => spill.remaining_free_slots(),
            None => Some(0),
        };
        #[cfg(not(unix))]
        let nvme_free_slots = Some(0);

        let full_tokens = self.layout.block_tokens();
        let max_payload = self
            .layout
            .block_payload_bytes(full_tokens)
            .unwrap_or(usize::MAX);
        let max_park_charge = if max_payload == usize::MAX {
            u64::MAX
        } else {
            self.park_key_byte_len
                .saturating_add(32)
                .saturating_add(max_payload as u64)
        };

        let mut classified = Vec::with_capacity(candidates.len());
        for &(block_idx, chunk_id, version, valid_tokens) in candidates {
            let Ok(payload_bytes) = self.layout.block_payload_bytes(valid_tokens) else {
                break;
            };
            if u32::try_from(block_idx).is_err() {
                break;
            }
            let charge = self.park_key_byte_len + 32 + payload_bytes as u64;
            let matched_meta = self.parked.get(&block_idx).filter(|meta| {
                meta.chunk_id == chunk_id
                    && meta.version == version
                    && meta.valid_tokens == valid_tokens
            });
            let state = if let Some(meta) = matched_meta {
                let in_peer = self
                    .peer
                    .as_ref()
                    .is_some_and(|(_, tier)| tier.contains(&chunk_id));
                #[cfg(unix)]
                let in_nvme = self
                    .nvme_spill
                    .as_ref()
                    .is_some_and(|s| s.contains(block_idx, chunk_id));
                #[cfg(not(unix))]
                let in_nvme = false;
                if in_peer || in_nvme {
                    CandidateColdState::InPeerOrNvme
                } else if let Some(clean_shadow) = self.store.is_clean_shadow(&meta.park_key) {
                    CandidateColdState::InRam {
                        clean_shadow,
                        charge,
                    }
                } else {
                    CandidateColdState::Absent
                }
            } else {
                CandidateColdState::Absent
            };
            classified.push((charge, state));
        }

        simulate_admissible_demotions(
            ColdAdmissionProbe {
                peer_free_slots,
                has_peer,
                ram_budget_bytes: self.store.budget_bytes(),
                ram_avail_bytes,
                nvme_free_slots,
                max_park_charge,
            },
            &classified,
        )
    }

    /// Reads all `(plane, head)` ranges of `block_idx` (`valid_tokens`) into host staging,
    /// validates the chunk plan, parks the block in [`ParkStore`], and optionally zeros those exact
    /// device byte ranges on `compute_stream`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn demote_block(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        zero_device_ranges: bool,
    ) -> Result<(), EngError> {
        let based: Vec<(&DeviceBuffer, usize)> = planes.iter().map(|&b| (b, 0)).collect();
        self.demote_block_at(
            ctx,
            compute_stream,
            &based,
            self.layout.capacity(),
            block_idx,
            block_idx,
            valid_tokens,
            chunk_id,
            zero_device_ranges,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn demote_block_at(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        logical_block_idx: usize,
        phys_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        zero_device_ranges: bool,
    ) -> Result<(), EngError> {
        self.demote_block_at_versioned(
            ctx,
            compute_stream,
            planes,
            device_capacity,
            logical_block_idx,
            phys_block_idx,
            valid_tokens,
            chunk_id,
            1,
            zero_device_ranges,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn demote_block_at_versioned(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        logical_block_idx: usize,
        phys_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        version: u64,
        zero_device_ranges: bool,
    ) -> Result<(), EngError> {
        let _ = self.demote_block_at_inner(
            ctx,
            compute_stream,
            planes,
            device_capacity,
            logical_block_idx,
            phys_block_idx,
            valid_tokens,
            chunk_id,
            version,
            zero_device_ranges,
        )?;
        Ok(())
    }

    fn cleanup_replaced_chunk(&mut self, block_idx: usize, prev: ParkedBlockMeta) {
        self.remove_cold_backing(block_idx, prev);
    }

    #[allow(clippy::too_many_arguments)]
    fn demote_block_at_inner(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        logical_block_idx: usize,
        phys_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        version: u64,
        zero_device_ranges: bool,
    ) -> Result<bool, EngError> {
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        Self::validate_planes_at(&dev_layout, planes)?;
        self.drain_pinned_if_pending()?;

        let slices = dev_layout.slice_ranges(phys_block_idx, valid_tokens)?;
        let total_bytes = self.layout.block_payload_bytes(valid_tokens)?;
        let old_meta = self.parked.get(&logical_block_idx).cloned();
        let park_key = self.make_park_key(logical_block_idx, chunk_id, valid_tokens)?;

        if self.peer.is_some() {
            let pre_spilled = {
                let (peer_ctx, tier) = self.peer.as_mut().expect("checked peer");
                if tier.is_full() && !tier.contains(&chunk_id) {
                    tier.peek_and_capture_lru_spill(peer_ctx)?
                } else {
                    None
                }
            };
            if let Some(spilled) = pre_spilled {
                self.cascade_spilled_peer_block(spilled)?;
            }
            let (peer_ctx, tier) = self.peer.as_mut().expect("checked peer");
            let _outcome = tier.evict_from_primary_at(
                ctx,
                peer_ctx,
                compute_stream,
                planes,
                device_capacity,
                phys_block_idx,
                valid_tokens,
                chunk_id,
                false,
            )?;
            if let Some(prev) = old_meta
                && prev.chunk_id != chunk_id
            {
                self.cleanup_replaced_chunk(logical_block_idx, prev);
            }
            self.chunk_to_block.insert(chunk_id, logical_block_idx);
            self.parked.insert(
                logical_block_idx,
                ParkedBlockMeta {
                    chunk_id,
                    valid_tokens,
                    version,
                    park_key,
                },
            );
            if let Some((_, tier)) = &self.peer {
                tier.sync_compute_to_peer_done(compute_stream)?;
            }
            if zero_device_ranges {
                zero_block_slices_at(compute_stream, planes, &slices)?;
            }
            return Ok(true);
        }

        if self.pinned.len() < total_bytes {
            self.pinned = ctx.pinned_buf(total_bytes)?;
        }

        compute_stream.record(&self.sync_event)?;
        self.copy_stream.wait(&self.sync_event)?;

        let mut pinned_off = 0;
        for slice in &slices {
            let (buf, base) = planes[slice.plane_idx];
            let src = buf.range(base + slice.byte_offset, slice.byte_len)?;
            ctx.copy_to_pinned(&self.copy_stream, src, &mut self.pinned, pinned_off)?;
            pinned_off += slice.byte_len;
        }
        self.copy_stream.record(&self.sync_event)?;
        self.pinned.wait(&self.sync_event)?;

        let mut raw_bytes =
            crate::family::kv_disk::alloc_zeroed_bytes("dormant park", total_bytes)?;
        self.pinned.read(0, &mut raw_bytes)?;
        let payload = build_verified_payload(raw_bytes);
        self.park_host_payload(
            logical_block_idx,
            chunk_id,
            valid_tokens,
            park_key.clone(),
            payload,
            total_bytes,
        )?;
        if let Some(prev) = old_meta
            && prev.chunk_id != chunk_id
        {
            self.cleanup_replaced_chunk(logical_block_idx, prev);
        }
        self.chunk_to_block.insert(chunk_id, logical_block_idx);
        self.parked.insert(
            logical_block_idx,
            ParkedBlockMeta {
                chunk_id,
                valid_tokens,
                version,
                park_key,
            },
        );

        if zero_device_ranges {
            zero_block_slices_at(compute_stream, planes, &slices)?;
        }
        Ok(false)
    }

    fn park_host_payload(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        key: ParkKey,
        payload: ParkedPayload,
        total_bytes: usize,
    ) -> Result<(), EngError> {
        #[cfg(unix)]
        let already_in_nvme = self
            .nvme_spill
            .as_ref()
            .is_some_and(|s| s.contains_exact(block_idx, chunk_id, valid_tokens, &payload.state));
        #[cfg(not(unix))]
        let already_in_nvme = false;

        let mut undo = ParkUndoLog::default();
        match self.store.park_with_evictions_shadow_arc_logged(
            key,
            payload,
            already_in_nvme,
            Some(&mut undo),
        ) {
            Ok(evicted) => {
                let before_peak = self.peak_park_bytes;
                self.peak_park_bytes = self.peak_park_bytes.max(self.store.used_bytes());
                if let Err(err) = self.evict_from_park_store(&evicted) {
                    // Delta undo restores any displaced entry and exact LRU order in O(delta).
                    self.store.rollback_undo(undo);
                    self.peak_park_bytes = before_peak;
                    return Err(err);
                }
                Ok(())
            }
            Err(boxed) => {
                self.store.rollback_undo(undo);
                let (_key, payload) = *boxed;
                self.spill_to_nvme_or_err(block_idx, chunk_id, valid_tokens, &payload, total_bytes)
            }
        }
    }

    fn cascade_spilled_peer_block(&mut self, spilled: SpilledPeerBlock) -> Result<(), EngError> {
        let Some((victim_block, meta)) = self.find_session_block_for_chunk(spilled.chunk_id) else {
            return Ok(());
        };
        if meta.chunk_id != spilled.chunk_id || meta.valid_tokens != spilled.valid_tokens {
            return Ok(());
        }
        if self
            .any_session_needs_chunk(victim_block, spilled.chunk_id)
            .is_none()
        {
            return Ok(());
        }
        let total_bytes = spilled.payload.len();
        let payload = build_verified_payload(spilled.payload);
        self.park_host_payload(
            victim_block,
            spilled.chunk_id,
            spilled.valid_tokens,
            meta.park_key,
            payload,
            total_bytes,
        )
    }

    fn evict_from_park_store(&mut self, evicted: &[EvictedArcEntry]) -> Result<(), EngError> {
        let mut spilled_chunks = Vec::new();
        let mut stale_hot_blocks = Vec::new();
        for (ev_key, ev_payload, _) in evicted {
            let ev_block = ev_key.tokens.first().copied().unwrap_or(0) as usize;
            let ev_chunk = ev_key.identity.model;
            if let Some(meta) = self.any_session_needs_chunk(ev_block, ev_chunk) {
                if self
                    .peer
                    .as_ref()
                    .is_some_and(|(_, tier)| tier.contains(&ev_chunk))
                {
                    continue;
                }
                #[cfg(unix)]
                if self.nvme_spill.as_ref().is_some_and(|s| {
                    s.contains_exact(ev_block, ev_chunk, meta.valid_tokens, &ev_payload.state)
                }) {
                    continue;
                }
                if let Err(err) = self.spill_to_nvme_or_err(
                    ev_block,
                    ev_chunk,
                    meta.valid_tokens,
                    ev_payload,
                    ev_payload.kv_rows.len(),
                ) {
                    #[cfg(unix)]
                    if let Some(spill) = &mut self.nvme_spill {
                        for (b, cid) in spilled_chunks {
                            let _ = spill.remove_chunk(b, cid);
                        }
                    }
                    return Err(err);
                }
                spilled_chunks.push((ev_block, ev_chunk));
            } else {
                let in_peer = self
                    .peer
                    .as_ref()
                    .is_some_and(|(_, tier)| tier.contains(&ev_chunk));
                #[cfg(unix)]
                let in_nvme = self
                    .nvme_spill
                    .as_ref()
                    .is_some_and(|s| s.contains(ev_block, ev_chunk));
                #[cfg(not(unix))]
                let in_nvme = false;
                if !in_peer && !in_nvme {
                    stale_hot_blocks.push((ev_block, ev_chunk));
                }
            }
        }
        for (ev_block, ev_chunk) in stale_hot_blocks {
            if self
                .parked
                .get(&ev_block)
                .is_some_and(|m| m.chunk_id == ev_chunk)
            {
                self.parked.remove(&ev_block);
                self.chunk_to_block.remove(&ev_chunk);
            }
            for s in self.sessions.values_mut() {
                if s.parked
                    .get(&ev_block)
                    .is_some_and(|m| m.chunk_id == ev_chunk)
                {
                    s.parked.remove(&ev_block);
                    s.chunk_to_block.remove(&ev_chunk);
                }
            }
        }
        Ok(())
    }

    fn spill_to_nvme_or_err(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        payload: &ParkedPayload,
        total_bytes: usize,
    ) -> Result<(), EngError> {
        #[cfg(unix)]
        {
            let multi = self.is_multi_session();
            if let Some(spill) = &mut self.nvme_spill {
                return if multi {
                    spill.write_chunk(
                        block_idx,
                        chunk_id,
                        valid_tokens,
                        &payload.kv_rows,
                        &payload.state,
                    )
                } else {
                    spill.write_block(
                        block_idx,
                        chunk_id,
                        valid_tokens,
                        &payload.kv_rows,
                        &payload.state,
                    )
                };
            }
        }
        Err(EngError::MemoryPlan(format!(
            "dormant_stage: ParkStore refused or evicted capped block {block_idx} ({total_bytes} B) without NVMe spill backing"
        )))
    }

    /// Executes `plan.demotions` and `plan.promotions` against device KV `planes`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_plan(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        committed_tokens: usize,
        plan: &RecallPlan,
        zero_device_ranges: bool,
        force_wait: bool,
    ) -> Result<StageStepStats, EngError> {
        let based: Vec<(&DeviceBuffer, usize)> = planes.iter().map(|&b| (b, 0)).collect();
        self.execute_plan_at(
            ctx,
            compute_stream,
            &based,
            self.layout.capacity(),
            committed_tokens,
            plan,
            |b| b,
            |b| b,
            zero_device_ranges,
            force_wait,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_plan_at(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        committed_tokens: usize,
        plan: &RecallPlan,
        demote_phys_of: impl Fn(usize) -> usize,
        promote_phys_of: impl Fn(usize) -> usize,
        zero_device_ranges: bool,
        force_wait: bool,
    ) -> Result<StageStepStats, EngError> {
        self.execute_plan_at_versioned(
            ctx,
            compute_stream,
            planes,
            device_capacity,
            committed_tokens,
            plan,
            demote_phys_of,
            promote_phys_of,
            |_| 1,
            zero_device_ranges,
            force_wait,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_plan_at_versioned(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        committed_tokens: usize,
        plan: &RecallPlan,
        demote_phys_of: impl Fn(usize) -> usize,
        promote_phys_of: impl Fn(usize) -> usize,
        version_of: impl Fn(usize) -> u64,
        zero_device_ranges: bool,
        force_wait: bool,
    ) -> Result<StageStepStats, EngError> {
        self.pending_peer_promotions.clear();
        let res = self.execute_plan_at_inner(
            ctx,
            compute_stream,
            planes,
            device_capacity,
            committed_tokens,
            plan,
            demote_phys_of,
            promote_phys_of,
            version_of,
            zero_device_ranges,
            force_wait,
        );
        self.pending_peer_promotions.clear();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_plan_at_inner(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        committed_tokens: usize,
        plan: &RecallPlan,
        demote_phys_of: impl Fn(usize) -> usize,
        promote_phys_of: impl Fn(usize) -> usize,
        version_of: impl Fn(usize) -> u64,
        zero_device_ranges: bool,
        force_wait: bool,
    ) -> Result<StageStepStats, EngError> {
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        Self::validate_planes_at(&dev_layout, planes)?;
        self.drain_pinned_if_pending()?;

        // Partition promotions into PeerKvTier vs ParkStore/NVMe BEFORE demotions run:
        // - Touch peer-resident promotions to MRU head so demotions prefer cold victims.
        // - Fetch host/NVMe promotions before demotions so ParkStore evictions cannot drop them.
        let mut peer_promotions = Vec::new();
        let mut host_promotions = Vec::new();
        for &(block_idx, chunk_id) in &plan.promotions {
            let _ = self.verify_parked_entry(block_idx, chunk_id)?;
            let in_peer = if let Some((_, tier)) = &mut self.peer {
                tier.touch(&chunk_id)
            } else {
                false
            };
            if in_peer {
                self.pending_peer_promotions.insert(chunk_id);
                peer_promotions.push((block_idx, chunk_id));
            } else {
                host_promotions.push((block_idx, chunk_id));
            }
        }
        let initial_batch = if host_promotions.is_empty() {
            FetchedPromotions::default()
        } else {
            self.fetch_promoted_payloads(&host_promotions)?
        };
        let mut fetched_promotions = initial_batch.entries;
        let mut promoted_ram_keys = initial_batch.ram_keys;
        for &(block_idx, chunk_id) in &peer_promotions {
            if let Some(meta) = self.parked.get(&block_idx)
                && meta.chunk_id == chunk_id
                && self.store.is_clean_shadow(&meta.park_key).is_some()
            {
                promoted_ram_keys.push(meta.park_key.clone());
            }
        }
        // Protect promoted ParkStore copies from same-step eviction and keep `clean_shadow = false`
        // until all demotions AND GPU H2D restores succeed.
        for key in &promoted_ram_keys {
            let _ = self.store.set_pinned(key, true);
        }

        let step_res: Result<StageStepStats, EngError> = (|| {
            let mut stats = StageStepStats::default();
            for &(block_idx, chunk_id) in &plan.demotions {
                let valid_tokens =
                    valid_tokens_for(block_idx, committed_tokens, self.layout.block_tokens())?;
                let phys_idx = demote_phys_of(block_idx);
                let version = version_of(block_idx);
                if self.try_reuse_parked_at(
                    compute_stream,
                    planes,
                    &dev_layout,
                    block_idx,
                    phys_idx,
                    valid_tokens,
                    chunk_id,
                    version,
                    zero_device_ranges,
                )? {
                    stats.demoted_blocks += 1;
                    continue;
                }
                if self.demote_block_at_inner(
                    ctx,
                    compute_stream,
                    planes,
                    device_capacity,
                    block_idx,
                    phys_idx,
                    valid_tokens,
                    chunk_id,
                    version,
                    zero_device_ranges,
                )? {
                    stats.peer_demoted_blocks += 1;
                }
                stats.demoted_blocks += 1;
            }

            // Demotions have finished freeing/zeroing any aliased physical slots, so now recall
            // peer-resident promotions via P2P (or batch-coalesced ParkStore/NVMe if spilled).
            let mut peer_fallback_promotions: Vec<(usize, ChunkId)> = Vec::new();
            for (block_idx, chunk_id) in peer_promotions {
                let still_in_peer = self
                    .peer
                    .as_ref()
                    .is_some_and(|(_, tier)| tier.contains(&chunk_id));
                if still_in_peer {
                    let (peer_ctx, tier) = self.peer.as_mut().expect("checked peer");
                    let phys_idx = promote_phys_of(block_idx);
                    let valid_tokens = tier.recall_to_primary_at(
                        ctx,
                        peer_ctx,
                        compute_stream,
                        planes,
                        device_capacity,
                        phys_idx,
                        chunk_id,
                    )?;
                    let recalled_bytes = self.layout.block_payload_bytes(valid_tokens)?;
                    stats.promoted_blocks += 1;
                    stats.peer_promoted_blocks += 1;
                    stats.recalled_bytes += recalled_bytes;
                } else {
                    peer_fallback_promotions.push((block_idx, chunk_id));
                }
            }
            if !peer_fallback_promotions.is_empty() {
                let mut spilled_batch = self.fetch_promoted_payloads(&peer_fallback_promotions)?;
                for key in &spilled_batch.ram_keys {
                    let _ = self.store.set_pinned(key, true);
                }
                promoted_ram_keys.extend(spilled_batch.ram_keys);
                fetched_promotions.append(&mut spilled_batch.entries);
            }

            if fetched_promotions.is_empty() {
                stats.stalled = stats.promoted_blocks > 0 && (plan.stall_for_recall || force_wait);
                return Ok(stats);
            }

            let restored =
                self.build_restored_blocks_at(&dev_layout, fetched_promotions, &promote_phys_of)?;
            let total_recall_bytes: usize = restored.iter().map(|r| r.payload.len()).sum();
            if self.pinned.len() < total_recall_bytes {
                self.pinned = ctx.pinned_buf(total_recall_bytes)?;
            }

            let mut pinned_off = 0;
            let mut h2d_entries: Vec<(Vec<BlockSlice>, usize)> = Vec::with_capacity(restored.len());
            // Consume each entry so its borrowed SlabRunBuffer / Ram ref returns cleanly before async H2D DMA.
            for entry in restored {
                let payload_len = entry.payload.len();
                self.pinned.write(pinned_off, &entry.payload)?;
                pinned_off += payload_len;
                h2d_entries.push((entry.slices, payload_len));
            }
            let restored_count = h2d_entries.len();
            // Order copy_stream H2D writes strictly after prior compute_stream reads/zeros.
            compute_stream.record(&self.sync_event)?;
            self.copy_stream.wait(&self.sync_event)?;
            let mut pinned_off = 0;
            for (slices, payload_len) in &h2d_entries {
                let mut slice_off = pinned_off;
                for slice in slices {
                    let (buf, base) = planes[slice.plane_idx];
                    let dst = buf.range(base + slice.byte_offset, slice.byte_len)?;
                    ctx.copy_from_pinned(&self.copy_stream, &mut self.pinned, slice_off, dst)?;
                    slice_off += slice.byte_len;
                }
                pinned_off += payload_len;
            }
            self.copy_stream.record(&self.sync_event)?;

            let stalled = plan.stall_for_recall || force_wait;
            if stalled {
                compute_stream.wait(&self.sync_event)?;
                self.pinned.wait(&self.sync_event)?;
            }

            stats.promoted_blocks += restored_count;
            stats.recalled_bytes += total_recall_bytes;
            stats.stalled = stalled;
            Ok(stats)
        })();

        match step_res {
            Ok(stats) => {
                for key in &promoted_ram_keys {
                    let _ = self.store.set_pinned(key, false);
                    let ev_block = key.tokens.first().copied().unwrap_or(0) as usize;
                    let ev_chunk = key.identity.model;
                    #[cfg(unix)]
                    let in_nvme = self
                        .nvme_spill
                        .as_ref()
                        .is_some_and(|s| s.contains(ev_block, ev_chunk));
                    #[cfg(not(unix))]
                    let in_nvme = false;
                    if in_nvme || !self.any_other_session_needs_chunk(ev_block, ev_chunk) {
                        let _ = self.store.set_clean_shadow(key, true);
                    }
                }
                Ok(stats)
            }
            Err(err) => {
                for key in &promoted_ram_keys {
                    let _ = self.store.set_pinned(key, false);
                }
                Err(err)
            }
        }
    }

    fn validate_planes_at(
        layout: &BlockPlaneLayout,
        planes: &[(&DeviceBuffer, usize)],
    ) -> Result<(), EngError> {
        if planes.len() != layout.num_planes() {
            return Err(bad_request(format!(
                "expected {} device planes, got {}",
                layout.num_planes(),
                planes.len()
            )));
        }
        for (idx, (&(buf, base), spec)) in planes.iter().zip(layout.planes()).enumerate() {
            let need = base
                .checked_add(spec.total_bytes)
                .ok_or_else(|| bad_request("plane base + total_bytes overflows usize"))?;
            if buf.bytes() < need {
                return Err(bad_request(format!(
                    "device plane {idx} has {} B, below required {} B (base {base})",
                    buf.bytes(),
                    need
                )));
            }
        }
        Ok(())
    }

    fn drain_pinned_if_pending(&mut self) -> Result<(), EngError> {
        if self.pinned.pending_stream().is_some() {
            self.pinned.wait(&self.sync_event)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reuse_parked_at(
        &mut self,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        dev_layout: &BlockPlaneLayout,
        logical_block_idx: usize,
        phys_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        version: u64,
        zero_device_ranges: bool,
    ) -> Result<bool, EngError> {
        let Some(prev) = self.parked.get(&logical_block_idx).cloned() else {
            return Ok(false);
        };
        let full_tokens = self.layout.block_tokens();
        if prev.chunk_id != chunk_id
            || prev.version != version
            || prev.valid_tokens != full_tokens
            || valid_tokens != full_tokens
        {
            return Ok(false);
        }
        let in_peer = if let Some((_, tier)) = &mut self.peer {
            tier.touch(&prev.chunk_id)
        } else {
            false
        };
        let (in_ram, in_nvme) = if in_peer {
            (false, false)
        } else {
            let key = &prev.park_key;
            let ram = self.store.restore(&key.tokens, &key.identity).is_some();
            #[cfg(unix)]
            let nvme = self
                .nvme_spill
                .as_ref()
                .is_some_and(|s| s.contains(logical_block_idx, prev.chunk_id));
            #[cfg(not(unix))]
            let nvme = false;
            if ram && !nvme {
                // GPU live copy is being evicted; ParkStore is again the sole cold copy.
                let _ = self.store.set_clean_shadow(key, false);
            }
            (ram, nvme)
        };
        if !in_peer && !in_ram && !in_nvme {
            return Ok(false);
        }
        if zero_device_ranges {
            if in_peer && let Some((_, tier)) = &self.peer {
                tier.sync_compute_to_peer_done(compute_stream)?;
            }
            let slices = dev_layout.slice_ranges(phys_block_idx, valid_tokens)?;
            zero_block_slices_at(compute_stream, planes, &slices)?;
        }
        Ok(true)
    }

    fn verify_parked_entry(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
    ) -> Result<&ParkedBlockMeta, EngError> {
        let meta = self.parked.get(&block_idx).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "dormant_stage: promoted block {block_idx} is missing from parked table"
            ))
        })?;
        if meta.chunk_id != chunk_id {
            return Err(EngError::Checkpoint(format!(
                "dormant_stage: chunk id mismatch on promoted block {block_idx}"
            )));
        }
        Ok(meta)
    }

    /// Packs a contiguous run of `dst_phys_block` entries (`run[i]` at `start_phys + i`, where all
    /// preceding entries are full `block_tokens` blocks) into `pinned` in slab-major
    /// `(plane_idx, head_idx)` order. Thus every `(plane, head)` across the entire run is one
    /// single contiguous H2D copy. Returns the exact `total_bytes` written from `dst` start.
    fn pack_slab_major_run_slices(
        dev_layout: &BlockPlaneLayout,
        run: &[(usize, &[u8])],
        dst: &mut [u8],
    ) -> Result<usize, EngError> {
        let n_kv_head = dev_layout.n_kv_head();
        let planes_spec = dev_layout.planes();
        let total_tokens: usize = run.iter().map(|(vt, _)| *vt).sum();
        let total_bytes = total_tokens
            .checked_mul(dev_layout.token_bytes())
            .ok_or_else(|| bad_request("slab-major pack byte length overflow"))?;
        if dst.len() < total_bytes {
            return Err(bad_request(format!(
                "slab-major pack buffer {} B < required {total_bytes} B",
                dst.len()
            )));
        }
        // Precompute per-plane prefix cell_bytes so we index straight into each block's packed
        // `(plane_idx, head_idx)` payload without per-block Vec allocations.
        let mut plane_prefix_cells = Vec::with_capacity(planes_spec.len());
        let mut acc_cells = 0usize;
        for plane in planes_spec {
            plane_prefix_cells.push(acc_cells);
            acc_cells = acc_cells
                .checked_add(plane.cell_bytes)
                .ok_or_else(|| bad_request("plane cell_bytes overflow"))?;
        }
        let mut out_off = 0usize;
        for (plane_idx, plane) in planes_spec.iter().enumerate() {
            let prefix_cells = plane_prefix_cells[plane_idx];
            for head_idx in 0..n_kv_head {
                for &(valid_tokens, kv_rows) in run {
                    let slice_len = valid_tokens * plane.cell_bytes;
                    let src_off =
                        (prefix_cells * n_kv_head + head_idx * plane.cell_bytes) * valid_tokens;
                    let src = kv_rows.get(src_off..src_off + slice_len).ok_or_else(|| {
                        EngError::Checkpoint(format!(
                            "dormant_stage: slab pack out-of-bounds src [{src_off}..{}) on {} B payload",
                            src_off + slice_len,
                            kv_rows.len()
                        ))
                    })?;
                    dst[out_off..out_off + slice_len].copy_from_slice(src);
                    out_off += slice_len;
                }
            }
        }
        debug_assert_eq!(out_off, total_bytes);
        Ok(total_bytes)
    }

    /// Issues `planes.len() * n_kv_head` bulk `copy_from_pinned` H2D transfers for a slab-major
    /// packed contiguous run placed at `dst_start_phys_block` (`total_tokens` contiguous rows).
    #[allow(clippy::too_many_arguments)]
    fn copy_slab_major_run_from_pinned(
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        pinned: &mut PinnedBuf,
        pinned_offset: usize,
        dev_layout: &BlockPlaneLayout,
        planes: &[(&DeviceBuffer, usize)],
        dst_start_phys_block: usize,
        total_tokens: usize,
    ) -> Result<usize, EngError> {
        let n_kv_head = dev_layout.n_kv_head();
        let device_capacity = dev_layout.capacity();
        let start_cell = dst_start_phys_block
            .checked_mul(dev_layout.block_tokens())
            .ok_or_else(|| bad_request("slab-major dst start_cell overflow"))?;
        if total_tokens == 0
            || start_cell
                .checked_add(total_tokens)
                .is_none_or(|end| end > device_capacity)
        {
            return Err(bad_request(format!(
                "slab-major copy span [{start_cell}..+{total_tokens}) exceeds device_capacity {device_capacity}"
            )));
        }
        let mut cur_pinned = pinned_offset;
        for (plane_idx, plane) in dev_layout.planes().iter().enumerate() {
            let slab_bytes = total_tokens
                .checked_mul(plane.cell_bytes)
                .ok_or_else(|| bad_request("slab-major slab_bytes overflow"))?;
            let (buf, base) = planes[plane_idx];
            for head_idx in 0..n_kv_head {
                let cell_idx = head_idx
                    .checked_mul(device_capacity)
                    .and_then(|v| v.checked_add(start_cell))
                    .ok_or_else(|| bad_request("slab-major cell_idx overflow"))?;
                let byte_offset = cell_idx
                    .checked_mul(plane.cell_bytes)
                    .ok_or_else(|| bad_request("slab-major byte_offset overflow"))?;
                let dst = buf.range(base + byte_offset, slab_bytes)?;
                ctx.copy_from_pinned(copy_stream, pinned, cur_pinned, dst)?;
                cur_pinned += slab_bytes;
            }
        }
        Ok(cur_pinned - pinned_offset)
    }

    /// Returns `true` iff `block_idx` is already parked under `(chunk_id, valid_tokens)` with
    /// live backing in host RAM or local NVMe.
    pub(crate) fn has_parked_chunk(
        &self,
        block_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
    ) -> bool {
        let Some(meta) = self.parked.get(&block_idx) else {
            return false;
        };
        if meta.chunk_id != chunk_id || meta.valid_tokens != valid_tokens {
            return false;
        }
        if self.store.peek_exact(&meta.park_key).is_some() {
            return true;
        }
        #[cfg(unix)]
        if self
            .nvme_spill
            .as_ref()
            .is_some_and(|s| s.contains(block_idx, chunk_id))
        {
            return true;
        }
        false
    }

    /// Parks an already-packed canonical [`BlockPlaneLayout`] host payload for
    /// `logical_block_idx` into RAM `ParkStore`. Spills oldest RAM blocks to local
    /// `NvmeSpillFile` as needed. Reuses the exact SHA-256 validation and `SharedDiskBudget`
    /// accounting of [`Self::demote_block_at_inner`].
    pub(crate) fn park_packed_block_bytes(
        &mut self,
        logical_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        version: u64,
        raw_bytes: Vec<u8>,
    ) -> Result<(), EngError> {
        if self.peer.is_some() {
            return Err(bad_request(
                "park_packed_block_bytes is not supported with PeerKvTier",
            ));
        }
        let expected_bytes = self.layout.block_payload_bytes(valid_tokens)?;
        if raw_bytes.len() != expected_bytes {
            return Err(bad_request(format!(
                "packed block {logical_block_idx} payload {} B != expected {expected_bytes} B",
                raw_bytes.len()
            )));
        }
        let old_meta = self.parked.get(&logical_block_idx).cloned();
        let park_key = self.make_park_key(logical_block_idx, chunk_id, valid_tokens)?;
        let payload = build_verified_payload(raw_bytes);
        self.park_host_payload(
            logical_block_idx,
            chunk_id,
            valid_tokens,
            park_key.clone(),
            payload,
            expected_bytes,
        )?;
        if let Some(prev) = old_meta
            && prev.chunk_id != chunk_id
        {
            self.cleanup_replaced_chunk(logical_block_idx, prev);
        }
        self.chunk_to_block.insert(chunk_id, logical_block_idx);
        self.parked.insert(
            logical_block_idx,
            ParkedBlockMeta {
                chunk_id,
                valid_tokens,
                version,
                park_key,
            },
        );
        Ok(())
    }

    /// Returns the SHA-256-validated packed [`BlockPlaneLayout`] bytes of a parked cold block
    /// without mutating residency. Honeycomb `save_loop_step_cow_anchor` and snapshot export use
    /// this for blocks residing in RAM or NVMe.
    pub(crate) fn read_parked_block_bytes_readonly(
        &mut self,
        block_idx: usize,
        chunk_id: ChunkId,
    ) -> Result<Vec<u8>, EngError> {
        let entries = self.read_parked_payloads_readonly_batch(&[(block_idx, chunk_id)])?;
        let (_valid_tokens, payload) = entries.into_iter().next().ok_or_else(|| {
            bad_request(format!(
                "missing parked payload for block {block_idx} during readonly export"
            ))
        })?;
        Ok(payload.as_slice().to_vec())
    }

    /// Stages a batch of cold parked blocks `(logical_block_idx, chunk_id, dst_phys_block)` into
    /// `planes` (a wave-staging device buffer of capacity `device_capacity`) using `self.pinned`
    /// and `self.copy_stream`. Coalesces contiguous `dst_phys_block` runs into slab-major bulk H2D
    /// transfers without evicting entries from RAM/NVMe or mutating residency state.
    #[allow(clippy::type_complexity)]
    fn group_contiguous_runs<T>(
        bt: usize,
        items: impl IntoIterator<Item = (usize, usize, T)>,
        byte_len: impl Fn(&T) -> usize,
    ) -> Vec<(usize, usize, usize, Vec<(usize, T)>)> {
        // `(start_phys, total_tokens, total_bytes, entries)`
        let mut runs: Vec<(usize, usize, usize, Vec<(usize, T)>)> = Vec::new();
        for (dst_phys_block, valid_tokens, payload) in items {
            let entry_bytes = byte_len(&payload);
            let can_extend = runs.last().is_some_and(|(sp, toks, _, _)| {
                toks.is_multiple_of(bt) && sp + (toks / bt) == dst_phys_block
            });
            if can_extend {
                let (_, toks, bytes, entries) = runs.last_mut().expect("checked non-empty");
                *toks += valid_tokens;
                *bytes += entry_bytes;
                entries.push((valid_tokens, payload));
            } else {
                runs.push((
                    dst_phys_block,
                    valid_tokens,
                    entry_bytes,
                    vec![(valid_tokens, payload)],
                ));
            }
        }
        runs
    }

    pub(crate) fn stage_parked_blocks_readonly(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        blocks: &[(usize, ChunkId, usize)],
    ) -> Result<(usize, usize), EngError> {
        if blocks.is_empty() {
            return Ok((0, 0));
        }
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        Self::validate_planes_at(&dev_layout, planes)?;
        self.drain_pinned_if_pending()?;

        let bt = self.layout.block_tokens();
        let reqs: Vec<(usize, ChunkId)> = blocks.iter().map(|&(b, cid, _)| (b, cid)).collect();
        let resolved = self.read_parked_payloads_readonly_batch(&reqs)?;
        let mut validated = Vec::with_capacity(blocks.len());
        let mut total_blocks = 0usize;
        let mut total_bytes = 0usize;
        for (&(block_idx, _, dst_phys_block), (valid_tokens, payload)) in
            blocks.iter().zip(resolved)
        {
            let expected_len = self.layout.block_payload_bytes(valid_tokens)?;
            if payload.len() != expected_len {
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: cold wave block {block_idx} byte length {} != expected {expected_len}",
                    payload.len()
                )));
            }
            validated.push((dst_phys_block, valid_tokens, payload));
            total_blocks += 1;
            total_bytes += expected_len;
        }
        let mut runs = Self::group_contiguous_runs(bt, validated, |p| p.len());
        if self.pinned.len() < total_bytes {
            self.pinned = ctx.pinned_buf(total_bytes)?;
        }
        self.pinned.fill(total_bytes, |dst| {
            let mut off = 0usize;
            for (_, _, run_bytes, entries) in &runs {
                let slices: Vec<(usize, &[u8])> = entries
                    .iter()
                    .map(|(vt, bytes)| (*vt, bytes.as_slice()))
                    .collect();
                let written = Self::pack_slab_major_run_slices(
                    &dev_layout,
                    &slices,
                    &mut dst[off..off + *run_bytes],
                )?;
                off += written;
            }
            Ok(())
        })?;
        for (_, _, _, entries) in &mut runs {
            entries.clear();
        }
        compute_stream.record(&self.sync_event)?;
        self.copy_stream.wait(&self.sync_event)?;
        let mut pinned_off = 0usize;
        for &(start_phys, total_tokens, _, _) in &runs {
            let copied = Self::copy_slab_major_run_from_pinned(
                ctx,
                &self.copy_stream,
                &mut self.pinned,
                pinned_off,
                &dev_layout,
                planes,
                start_phys,
                total_tokens,
            )?;
            pinned_off += copied;
        }
        self.copy_stream.record(&self.sync_event)?;
        compute_stream.wait(&self.sync_event)?;
        self.pinned.wait(&self.sync_event)?;
        Ok((total_blocks, total_bytes))
    }

    /// Reports whether a parked block currently resides in host RAM.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn is_ram_resident(&self, block_idx: usize, chunk_id: ChunkId) -> bool {
        self.parked.get(&block_idx).is_some_and(|meta| {
            meta.chunk_id == chunk_id && self.store.peek_exact(&meta.park_key).is_some()
        })
    }

    /// Immutable cold-wave read plan separating O(1) RAM hits from optional NVMe batch I/O.
    /// Thus the caller can run NVMe `O_DIRECT` + parallel SHA-256 reads on a scoped worker thread
    /// overlapping GPU attention before packing zero-copy into pinned staging.
    pub(crate) fn prepare_cold_wave_read(
        &self,
        blocks: &[(usize, ChunkId)],
    ) -> Result<ColdWaveReadPlan, EngError> {
        let mut empty = HashMap::new();
        self.prepare_cold_wave_read_with_prefetched(blocks, &mut empty)
    }

    /// Prepares a cold wave while reusing pre-verified prefetched blocks.
    pub(crate) fn prepare_cold_wave_read_with_prefetched(
        &self,
        blocks: &[(usize, ChunkId)],
        prefetched: &mut PrefetchedBlocksMap,
    ) -> Result<ColdWaveReadPlan, EngError> {
        let mut expected_tokens = Vec::with_capacity(blocks.len());
        let mut ram_hits: Vec<Option<Arc<ParkedPayload>>> = Vec::with_capacity(blocks.len());
        let mut prefetched_hits: Vec<Option<PrefetchedBlockPayload>> =
            Vec::with_capacity(blocks.len());
        #[cfg(unix)]
        let mut nvme_indices = Vec::new();
        #[cfg(unix)]
        let mut nvme_reqs = Vec::new();
        for (i, &(block_idx, chunk_id)) in blocks.iter().enumerate() {
            let meta = self.verify_parked_entry(block_idx, chunk_id)?;
            expected_tokens.push(meta.valid_tokens);
            if let Some(ram_hit) = self.store.peek_exact(&meta.park_key) {
                ram_hits.push(Some(ram_hit));
                prefetched_hits.push(None);
            } else if let Some((vt, bytes)) = prefetched.remove(&(block_idx, chunk_id))
                && vt == meta.valid_tokens
            {
                ram_hits.push(None);
                prefetched_hits.push(Some((vt, bytes)));
            } else {
                ram_hits.push(None);
                prefetched_hits.push(None);
                #[cfg(unix)]
                {
                    nvme_indices.push(i);
                    nvme_reqs.push((block_idx, chunk_id));
                }
                #[cfg(not(unix))]
                let _ = i;
            }
        }
        #[cfg(unix)]
        let nvme_plan = if nvme_reqs.is_empty() {
            None
        } else {
            self.nvme_spill
                .as_ref()
                .map(|spill| spill.prepare_blocks_batch(&nvme_reqs))
                .filter(|plan| !plan.is_empty())
        };
        Ok(ColdWaveReadPlan {
            blocks: blocks.to_vec(),
            expected_tokens,
            ram_hits,
            prefetched_hits,
            #[cfg(unix)]
            nvme_indices,
            #[cfg(unix)]
            nvme_plan,
        })
    }

    #[cfg(unix)]
    pub(crate) fn nvme_spill(&self) -> Option<&NvmeSpillFile> {
        self.nvme_spill.as_ref()
    }

    #[cfg(all(unix, test))]
    pub(crate) fn nvme_spill_mut(&mut self) -> Option<&mut NvmeSpillFile> {
        self.nvme_spill.as_mut()
    }

    #[cfg(unix)]
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn attach_shared_disk_budget(&mut self, budget: Arc<SharedDiskBudget>) {
        if let Some(spill) = self.nvme_spill.as_mut() {
            spill.attach_shared_budget(budget);
        }
    }

    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn nvme_physical_accounting(
        &self,
    ) -> Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting> {
        #[cfg(unix)]
        {
            self.nvme_spill
                .as_ref()
                .map(NvmeSpillFile::physical_accounting)
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    #[cfg(unix)]
    pub(crate) fn commit_cold_wave_stats(
        &mut self,
        stats: &[crate::family::session_park::SlabBatchMetrics],
    ) {
        if let Some(spill) = self.nvme_spill.as_mut() {
            for &s in stats {
                spill.record_read_stats(s);
            }
        }
    }

    /// Purges failed NVMe slots recorded by an asynchronous prefetch plan.
    #[cfg(unix)]
    pub(crate) fn purge_failed_nvme_plan(
        &mut self,
        nvme_plan: &NvmeBatchReadPlan,
        bad_cids: Vec<ChunkId>,
    ) {
        if let Some(spill) = self.nvme_spill.as_mut() {
            spill.purge_failed_batch(nvme_plan, bad_cids);
        }
    }

    #[cfg(unix)]
    pub(crate) fn purge_failed_cold_wave(
        &mut self,
        plan: &ColdWaveReadPlan,
        bad_cids: Vec<ChunkId>,
    ) {
        if let (Some(spill), Some(nvme_plan)) = (self.nvme_spill.as_mut(), plan.nvme_plan.as_ref())
        {
            spill.purge_failed_batch(nvme_plan, bad_cids);
        }
    }

    /// Packs a prepared cold wave (combining O(1) RAM hits and optional zero-copy NVMe coalesced
    /// run slices) into `ping_pong[slot_idx]`. Recycles the NVMe run buffers immediately. Enqueues
    /// bulk slab-major H2D copies onto `copy_stream` at contiguous physical block 0 with zero CPU
    /// sync on `compute_stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_prepared_cold_wave_async(
        &self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        ping_pong: &mut PinnedPingPong,
        slot_idx: usize,
        prev_compute_done: Option<&DeviceEvent>,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        plan: &ColdWaveReadPlan,
        #[cfg(unix)] nvme_summary: Option<crate::family::session_park::CoalescedSlabReadSummary>,
    ) -> Result<(usize, usize, usize), EngError> {
        self.stage_prepared_cold_wave_async_inner(
            ctx,
            copy_stream,
            ping_pong,
            slot_idx,
            prev_compute_done,
            planes,
            device_capacity,
            plan,
            None,
            #[cfg(unix)]
            nvme_summary,
        )
    }

    /// Async scatter-gather variant of [`Self::stage_prepared_cold_wave_async`] placing `plan`'s
    /// blocks at explicit destination block offsets `dst_phys_blocks` (coalesced into contiguous
    /// slab-major runs) with zero CPU sync on `compute_stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_prepared_cold_wave_at_async(
        &self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        ping_pong: &mut PinnedPingPong,
        slot_idx: usize,
        prev_compute_done: Option<&DeviceEvent>,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        plan: &ColdWaveReadPlan,
        dst_phys_blocks: &[usize],
        #[cfg(unix)] nvme_summary: Option<crate::family::session_park::CoalescedSlabReadSummary>,
    ) -> Result<(usize, usize, usize), EngError> {
        self.stage_prepared_cold_wave_async_inner(
            ctx,
            copy_stream,
            ping_pong,
            slot_idx,
            prev_compute_done,
            planes,
            device_capacity,
            plan,
            Some(dst_phys_blocks),
            #[cfg(unix)]
            nvme_summary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_prepared_cold_wave_async_inner(
        &self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        ping_pong: &mut PinnedPingPong,
        slot_idx: usize,
        prev_compute_done: Option<&DeviceEvent>,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        plan: &ColdWaveReadPlan,
        dst_phys_blocks: Option<&[usize]>,
        #[cfg(unix)] nvme_summary: Option<crate::family::session_park::CoalescedSlabReadSummary>,
    ) -> Result<(usize, usize, usize), EngError> {
        if let Some(dsts) = dst_phys_blocks
            && dsts.len() != plan.blocks.len()
        {
            return Err(bad_request(format!(
                "dormant_stage: dst_phys_blocks len {} != cold wave blocks {}",
                dsts.len(),
                plan.blocks.len()
            )));
        }
        if plan.blocks.is_empty() {
            return Ok((0, 0, 0));
        }
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        Self::validate_planes_at(&dev_layout, planes)?;
        let bt = self.layout.block_tokens();

        #[cfg(unix)]
        let mut nvme_slices: Vec<Option<(usize, &[u8])>> = vec![None; plan.blocks.len()];
        #[cfg(unix)]
        if let (Some(summary), Some(nvme_plan)) = (nvme_summary.as_ref(), plan.nvme_plan.as_ref()) {
            let meta = nvme_plan.meta_by_req();
            for run in &summary.runs {
                for &(local_idx, off, len) in &run.items {
                    let (req_idx, _block_idx, _cid, nvme_tokens, _digest) = meta[local_idx];
                    let orig_i = plan.nvme_indices[req_idx];
                    nvme_slices[orig_i] = Some((nvme_tokens, &run.buf[off..off + len]));
                }
            }
        }

        let mut slice_entries: Vec<(usize, usize, &[u8])> = Vec::with_capacity(plan.blocks.len());
        let mut total_tokens = 0usize;
        let mut total_bytes = 0usize;
        for (i, &(block_idx, _)) in plan.blocks.iter().enumerate() {
            let valid_tokens = plan.expected_tokens[i];
            let slice: &[u8] = if let Some(ram) = plan.ram_hits[i].as_ref() {
                ram.kv_rows.as_slice()
            } else if let Some((prefetched_tokens, bytes)) = plan.prefetched_hits[i].as_ref() {
                if *prefetched_tokens != valid_tokens {
                    return Err(EngError::Checkpoint(format!(
                        "dormant_stage: prefetched valid_tokens mismatch on cold wave block {block_idx}"
                    )));
                }
                bytes.as_slice()
            } else {
                #[cfg(unix)]
                {
                    let Some((nvme_tokens, bytes)) = nvme_slices[i] else {
                        return Err(EngError::Checkpoint(format!(
                            "dormant_stage: parked payload missing for cold wave block {block_idx}"
                        )));
                    };
                    if nvme_tokens != valid_tokens {
                        return Err(EngError::Checkpoint(format!(
                            "dormant_stage: NVMe spill valid_tokens mismatch on cold wave block {block_idx}"
                        )));
                    }
                    bytes
                }
                #[cfg(not(unix))]
                {
                    return Err(EngError::Checkpoint(format!(
                        "dormant_stage: parked payload missing for cold wave block {block_idx}"
                    )));
                }
            };
            if i + 1 < plan.blocks.len() && valid_tokens != bt {
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: non-final cold wave block {block_idx} has partial valid_tokens={valid_tokens} != {bt}"
                )));
            }
            let expected_len = self.layout.block_payload_bytes(valid_tokens)?;
            if slice.len() != expected_len {
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: cold wave block {block_idx} byte length {} != expected {expected_len}",
                    slice.len()
                )));
            }
            total_tokens += valid_tokens;
            total_bytes += expected_len;
            let dst_phys = dst_phys_blocks.map_or(i, |d| d[i]);
            slice_entries.push((dst_phys, valid_tokens, slice));
        }

        let runs = Self::group_contiguous_runs(bt, slice_entries, |s| s.len());
        ping_pong.wait_if_pending(slot_idx)?;
        let (pinned, copy_done_ev) = ping_pong.slot_pair_mut(slot_idx);
        let pack_res = pinned.fill(total_bytes, |dst| {
            let mut off = 0usize;
            for (_, _, run_bytes, entries) in &runs {
                let written = Self::pack_slab_major_run_slices(
                    &dev_layout,
                    entries,
                    &mut dst[off..off + *run_bytes],
                )?;
                off += written;
            }
            Ok(())
        });
        let run_spans: Vec<(usize, usize)> = runs
            .iter()
            .map(|&(start_phys, run_tokens, _, _)| (start_phys, run_tokens))
            .collect();
        // Recycle aligned NVMe run buffers immediately after packing into pinned memory.
        drop(runs);
        #[cfg(unix)]
        {
            drop(nvme_slices);
            if let (Some(summary), Some(spill)) = (nvme_summary, self.nvme_spill.as_ref()) {
                spill.recycle_read_buffers(summary.runs);
            }
        }
        pack_res?;

        if let Some(ev) = prev_compute_done {
            copy_stream.wait(ev)?;
        }
        let mut pinned_off = 0usize;
        for (start_phys, run_tokens) in run_spans {
            match Self::copy_slab_major_run_from_pinned(
                ctx,
                copy_stream,
                pinned,
                pinned_off,
                &dev_layout,
                planes,
                start_phys,
                run_tokens,
            ) {
                Ok(copied) => pinned_off += copied,
                Err(err) => {
                    if pinned.pending_stream().is_some() {
                        let _ = copy_stream.record(copy_done_ev);
                    }
                    return Err(err);
                }
            }
        }
        copy_stream.record(copy_done_ev)?;
        Ok((plan.blocks.len(), total_bytes, total_tokens))
    }

    /// Partitions cold blocks into host-RAM-resident zero-copy payloads (`ram_entries`) and non-RAM
    /// blocks (`nvme_blocks`). The RAM entries serve directly in host DDR5 without PCIe KV
    /// transfer. The non-RAM blocks still stream via NVMe + PCIe staging. Validates `chunk_id`
    /// and byte lengths fail-closed.
    pub(crate) fn partition_ram_cold_payloads_readonly(
        &self,
        blocks: &[(usize, ChunkId)],
    ) -> Result<RamColdPartition, EngError> {
        let mut ram_entries = Vec::with_capacity(blocks.len());
        let mut nvme_blocks = Vec::new();
        for &(block_idx, chunk_id) in blocks {
            let meta = self.verify_parked_entry(block_idx, chunk_id)?;
            let valid_tokens = meta.valid_tokens;
            if let Some(payload) = self.store.peek_exact(&meta.park_key) {
                let expected_len = self.layout.block_payload_bytes(valid_tokens)?;
                if payload.kv_rows.len() != expected_len {
                    return Err(EngError::Checkpoint(format!(
                        "dormant_stage: RAM cold block {block_idx} byte length {} != expected {expected_len}",
                        payload.kv_rows.len()
                    )));
                }
                ram_entries.push((valid_tokens, payload));
            } else {
                nvme_blocks.push((block_idx, chunk_id));
            }
        }
        Ok((ram_entries, nvme_blocks))
    }

    /// Resolves a batch of parked block payloads from RAM `ParkStore` (`Arc<ParkedPayload>`) and
    /// coalesced `NvmeSpillFile` slices (`VerifiedBlockBytes::SlabSlice`) with zero `.to_vec()`.
    fn read_ram_or_nvme_batch(
        &mut self,
        blocks: &[(usize, ChunkId)],
        touch_and_verify_ram: bool,
    ) -> Result<FetchedPromotions, EngError> {
        let mut results: Vec<
            Option<(
                usize,
                usize,
                crate::family::session_park::VerifiedBlockBytes,
            )>,
        > = vec![None; blocks.len()];
        let mut ram_keys = Vec::new();
        let mut nvme_pending: Vec<(usize, usize, ChunkId, usize)> = Vec::new();

        for (i, &(block_idx, chunk_id)) in blocks.iter().enumerate() {
            let (valid_tokens, key) = {
                let meta = self.verify_parked_entry(block_idx, chunk_id)?;
                (meta.valid_tokens, meta.park_key.clone())
            };
            let ram_hit = if touch_and_verify_ram {
                self.store.restore_exact(&key)
            } else {
                self.store.peek_exact(&key)
            };
            if let Some(payload) = ram_hit {
                if touch_and_verify_ram {
                    #[cfg(any(test, debug_assertions))]
                    verify_payload_digest(&payload)?;
                    ram_keys.push(key);
                }
                results[i] = Some((
                    block_idx,
                    valid_tokens,
                    crate::family::session_park::VerifiedBlockBytes::Ram(payload),
                ));
            } else {
                nvme_pending.push((i, block_idx, chunk_id, valid_tokens));
            }
        }

        if !nvme_pending.is_empty() {
            #[cfg(unix)]
            {
                let spill = self.nvme_spill.as_mut().ok_or_else(|| {
                    let (_, block_idx, _, _) = nvme_pending[0];
                    EngError::Checkpoint(format!(
                        "dormant_stage: parked payload missing for block {block_idx}"
                    ))
                })?;
                let reqs: Vec<(usize, ChunkId)> = nvme_pending
                    .iter()
                    .map(|&(_, block_idx, chunk_id, _)| (block_idx, chunk_id))
                    .collect();
                let batch_hits = spill.read_blocks_batch_zero_copy(&reqs)?;
                let mut by_req: Vec<
                    Option<(usize, crate::family::session_park::VerifiedBlockBytes)>,
                > = (0..nvme_pending.len()).map(|_| None).collect();
                for (req_idx, nvme_tokens, payload) in batch_hits {
                    by_req[req_idx] = Some((nvme_tokens, payload));
                }
                for (req_idx, &(orig_i, block_idx, _chunk_id, valid_tokens)) in
                    nvme_pending.iter().enumerate()
                {
                    let Some((nvme_tokens, payload)) = by_req[req_idx].take() else {
                        return Err(EngError::Checkpoint(format!(
                            "dormant_stage: parked payload missing for block {block_idx}"
                        )));
                    };
                    if nvme_tokens != valid_tokens {
                        return Err(EngError::Checkpoint(format!(
                            "dormant_stage: NVMe spill valid_tokens mismatch on block {block_idx}"
                        )));
                    }
                    results[orig_i] = Some((block_idx, valid_tokens, payload));
                }
            }
            #[cfg(not(unix))]
            {
                let (_, block_idx, _, _) = nvme_pending[0];
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: parked payload missing for block {block_idx}"
                )));
            }
        }

        let mut out = Vec::with_capacity(blocks.len());
        for (i, slot) in results.into_iter().enumerate() {
            let Some(entry) = slot else {
                let block_idx = blocks[i].0;
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: parked payload missing for block {block_idx}"
                )));
            };
            out.push(entry);
        }
        Ok(FetchedPromotions {
            entries: out,
            ram_keys,
        })
    }

    fn read_parked_payloads_readonly_batch(
        &mut self,
        blocks: &[(usize, ChunkId)],
    ) -> Result<Vec<(usize, crate::family::session_park::VerifiedBlockBytes)>, EngError> {
        let batch = self.read_ram_or_nvme_batch(blocks, false)?;
        Ok(batch
            .entries
            .into_iter()
            .map(|(_, valid_tokens, payload)| (valid_tokens, payload))
            .collect())
    }

    fn fetch_promoted_payloads(
        &mut self,
        promotions: &[(usize, ChunkId)],
    ) -> Result<FetchedPromotions, EngError> {
        self.read_ram_or_nvme_batch(promotions, true)
    }

    fn build_restored_blocks_at(
        &self,
        dev_layout: &BlockPlaneLayout,
        fetched: Vec<(
            usize,
            usize,
            crate::family::session_park::VerifiedBlockBytes,
        )>,
        promote_phys_of: impl Fn(usize) -> usize,
    ) -> Result<Vec<RestoredBlock>, EngError> {
        let mut out = Vec::with_capacity(fetched.len());
        for (block_idx, valid_tokens, payload) in fetched {
            let _ = self
                .layout
                .unpack_block_slices(valid_tokens, payload.as_slice())?;
            let phys_idx = promote_phys_of(block_idx);
            let slices = dev_layout.slice_ranges(phys_idx, valid_tokens)?;
            out.push(RestoredBlock { slices, payload });
        }
        Ok(out)
    }
}

#[cfg(feature = "native-cuda")]
#[derive(Default)]
struct FetchedPromotions {
    entries: Vec<(
        usize,
        usize,
        crate::family::session_park::VerifiedBlockBytes,
    )>,
    ram_keys: Vec<ParkKey>,
}

#[cfg(feature = "native-cuda")]
struct RestoredBlock {
    slices: Vec<BlockSlice>,
    payload: crate::family::session_park::VerifiedBlockBytes,
}

#[cfg(feature = "native-cuda")]
fn valid_tokens_for(
    block_idx: usize,
    committed_tokens: usize,
    block_tokens: usize,
) -> Result<usize, EngError> {
    let start = checked_mul_usize(block_idx, block_tokens, "block start token")?;
    if start >= committed_tokens {
        return Err(bad_request(format!(
            "block {block_idx} start ({start}) exceeds committed_tokens ({committed_tokens})"
        )));
    }
    Ok((committed_tokens - start).min(block_tokens))
}

#[cfg(feature = "native-cuda")]
fn zero_block_slices_at(
    compute_stream: &DeviceStream,
    planes: &[(&DeviceBuffer, usize)],
    slices: &[BlockSlice],
) -> Result<(), EngError> {
    for slice in slices {
        let (buf, base) = planes[slice.plane_idx];
        buf.zero_at(compute_stream, base + slice.byte_offset, slice.byte_len)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn build_verified_payload(kv_rows: Vec<u8>) -> ParkedPayload {
    let digest = crate::digest::sha256_bytes(&kv_rows);
    ParkedPayload {
        state: digest.to_vec(),
        kv_rows,
    }
}

#[cfg(all(feature = "native-cuda", any(test, debug_assertions)))]
fn verify_payload_digest(payload: &ParkedPayload) -> Result<(), EngError> {
    let expected = crate::digest::sha256_bytes(&payload.kv_rows);
    if payload.state.as_slice() != expected.as_slice() {
        return Err(EngError::Checkpoint(
            "dormant_stage: restored block payload failed sha256 verification".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn profile_for(k_format: KvFormat, v_format: Option<KvFormat>) -> ParkProfile {
    match (k_format, v_format) {
        (KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32, None)
        | (
            KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32,
            Some(KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32),
        ) => ParkProfile::F16,
        (
            KvFormat::Int8 { .. }
            | KvFormat::Int6 { .. }
            | KvFormat::Int5 { .. }
            | KvFormat::Int4 { .. }
            | KvFormat::Int4Asym { .. }
            | KvFormat::Affine8 { .. }
            | KvFormat::Fp8E4m3 { .. }
            | KvFormat::MxFp8 { .. }
            | KvFormat::MxFp4 { .. }
            | KvFormat::NvFp4 { .. }
            | KvFormat::Int3Qjl { .. },
            None,
        )
        | (
            KvFormat::Int8 { .. }
            | KvFormat::Int6 { .. }
            | KvFormat::Int5 { .. }
            | KvFormat::Int4 { .. }
            | KvFormat::Int4Asym { .. }
            | KvFormat::Affine8 { .. }
            | KvFormat::Fp8E4m3 { .. }
            | KvFormat::MxFp8 { .. }
            | KvFormat::MxFp4 { .. }
            | KvFormat::NvFp4 { .. }
            | KvFormat::Int3Qjl { .. },
            Some(
                KvFormat::Int8 { .. }
                | KvFormat::Int6 { .. }
                | KvFormat::Int5 { .. }
                | KvFormat::Int4 { .. }
                | KvFormat::Int4Asym { .. }
                | KvFormat::Affine8 { .. }
                | KvFormat::Fp8E4m3 { .. }
                | KvFormat::MxFp8 { .. }
                | KvFormat::MxFp4 { .. }
                | KvFormat::NvFp4 { .. }
                | KvFormat::Int3Qjl { .. },
            ),
        ) => ParkProfile::Q8,
        _ => ParkProfile::AsymmetricQ8KF16,
    }
}

#[cfg(feature = "native-cuda")]
fn park_key_cache_config_digest(layout: &BlockPlaneLayout) -> [u8; 32] {
    let mut cfg_hasher = crate::digest::FastSha256::new();
    cfg_hasher.update(&encode_kv_format_tag(layout.k_format()));
    cfg_hasher.update(&encode_optional_kv_format_tag(layout.v_format()));
    cfg_hasher.update(&layout.shape().heads_kv.to_le_bytes());
    cfg_hasher.update(&layout.shape().head_dim.to_le_bytes());
    cfg_hasher.update(&(layout.capacity() as u64).to_le_bytes());
    cfg_hasher.update(&(layout.block_tokens() as u64).to_le_bytes());
    cfg_hasher.finalize()
}

#[cfg(feature = "native-cuda")]
fn block_park_key_with_config(
    entry_id: u64,
    block_idx: usize,
    chunk_id: ChunkId,
    cache_config: [u8; 32],
    profile: ParkProfile,
    valid_tokens: usize,
) -> Result<ParkKey, EngError> {
    let block_u32 = u32::try_from(block_idx).map_err(|_| bad_request("block_idx overflows u32"))?;
    let mut tmpl_hasher = crate::digest::FastSha256::new();
    tmpl_hasher.update(b"fifi-dormant-block-v1");
    tmpl_hasher.update(&entry_id.to_le_bytes());
    tmpl_hasher.update(&(block_idx as u64).to_le_bytes());
    tmpl_hasher.update(&(valid_tokens as u64).to_le_bytes());
    let template = tmpl_hasher.finalize();

    Ok(ParkKey {
        identity: ParkIdentity {
            model: chunk_id,
            template,
            cache_config,
            format: PARK_FORMAT_VERSION,
            profile,
            images: Vec::new(),
        },
        tokens: vec![block_u32],
    })
}

#[cfg(all(test, feature = "native-cuda"))]
fn block_park_key(
    entry_id: u64,
    block_idx: usize,
    chunk_id: ChunkId,
    layout: &BlockPlaneLayout,
    valid_tokens: usize,
) -> Result<ParkKey, EngError> {
    block_park_key_with_config(
        entry_id,
        block_idx,
        chunk_id,
        park_key_cache_config_digest(layout),
        profile_for(layout.k_format(), layout.v_format()),
        valid_tokens,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn shape() -> KvRowShape {
        KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        }
    }

    #[test]
    fn default_off_without_env() {
        assert_eq!(
            std::env::var("FIFI_KV_DORMANT_RECALL"),
            Err(std::env::VarError::NotPresent)
        );
        assert_eq!(
            std::env::var("FIFI_KV_DORMANT_PEER_DEVICE"),
            Err(std::env::VarError::NotPresent)
        );
        assert!(!dormant_recall_armed());
        assert_eq!(
            super::super::peer_tier::PeerTierConfig::from_env().unwrap(),
            None
        );
    }

    #[test]
    fn dormant_recall_armed_parses_env_switch_tokens_and_fails_safe() {
        const NAME: &str = "FIFI_KV_DORMANT_RECALL";
        const CHILD_FLAG: &str = "DORMANT_RECALL_ARMED_CHILD";
        const CHILD: &str = "family::step::dormant_stage::tests::dormant_recall_armed_parses_env_switch_tokens_and_fails_safe";
        if std::env::var_os(CHILD_FLAG).is_none() {
            let run_child = |val: Option<&std::ffi::OsStr>, expected: bool| {
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env(CHILD_FLAG, "1")
                    .env_remove(NAME);
                if let Some(v) = val {
                    command.env(NAME, v);
                }
                let output = command.output().expect("spawn dormant_recall_armed child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success()
                        && stdout.contains(&format!("dormant_recall_armed={expected}")),
                    "value={val:?} status={} stdout:\n{stdout}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
            };
            for &(value, expected) in &[
                ("1", true),
                ("true", true),
                ("on", true),
                (" TRUE ", true),
                ("0", false),
                ("false", false),
                ("off", false),
                ("", false),
                ("yes", false),
                ("maybe", false),
            ] {
                run_child(Some(std::ffi::OsStr::new(value)), expected);
            }
            run_child(None, false);
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                run_child(Some(std::ffi::OsStr::from_bytes(b"\xff")), false);
            }
            return;
        }
        println!("dormant_recall_armed={}", dormant_recall_armed());
    }

    #[test]
    fn block_plane_layout_exact_bytes_and_slice_offsets_across_formats() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let int4_g32 = KvFormat::Int4 {
            group: 32,
            scale_bytes: 2,
        };

        let f16 = BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 4096, 128).unwrap();
        assert_eq!(f16.num_planes(), 2);
        assert_eq!(f16.token_bytes(), 2_048);
        assert_eq!(f16.block_payload_bytes(128).unwrap(), 262_144);

        let bf16 = BlockPlaneLayout::symmetric(KvFormat::Bf16, shape(), 4096, 128).unwrap();
        assert_eq!(bf16.num_planes(), 2);
        assert_eq!(bf16.token_bytes(), 2_048);
        assert_eq!(bf16.block_payload_bytes(128).unwrap(), 262_144);

        let asym_f16_q8 =
            BlockPlaneLayout::new(KvFormat::F16, int8_g32, shape(), 4096, 128).unwrap();
        assert_eq!(asym_f16_q8.num_planes(), 3);
        assert_eq!(asym_f16_q8.token_bytes(), 1_568);
        assert_eq!(asym_f16_q8.block_payload_bytes(128).unwrap(), 200_704);

        let q8 = BlockPlaneLayout::symmetric(int8_g32, shape(), 4096, 128).unwrap();
        assert_eq!(q8.num_planes(), 4);
        assert_eq!(q8.token_bytes(), 1_088);
        assert_eq!(q8.block_payload_bytes(128).unwrap(), 139_264);

        let q4 = BlockPlaneLayout::symmetric(int4_g32, shape(), 4096, 128).unwrap();
        assert_eq!(q4.num_planes(), 4);
        assert_eq!(q4.token_bytes(), 576);
        assert_eq!(q4.block_payload_bytes(128).unwrap(), 73_728);

        let asym_q8_q4 = BlockPlaneLayout::new(int8_g32, int4_g32, shape(), 4096, 128).unwrap();
        assert_eq!(asym_q8_q4.num_planes(), 4);
        assert_eq!(asym_q8_q4.token_bytes(), 832);
        assert_eq!(asym_q8_q4.block_payload_bytes(128).unwrap(), 106_496);

        let raon_mla_shape = KvRowShape {
            heads_kv: 1,
            head_dim: 576,
        };
        let mla_f16 =
            BlockPlaneLayout::single_plane(KvFormat::F16, raon_mla_shape, 4096, 128).unwrap();
        assert_eq!(mla_f16.v_format(), None);
        assert_eq!(mla_f16.num_planes(), 1);
        assert_eq!(mla_f16.token_bytes(), 1_152);
        assert_eq!(mla_f16.block_payload_bytes(128).unwrap(), 147_456);
        assert_eq!(mla_f16.with_capacity(8192).unwrap().v_format(), None);

        let mla_q8 = BlockPlaneLayout::single_plane(int8_g32, raon_mla_shape, 4096, 128).unwrap();
        assert_eq!(mla_q8.v_format(), None);
        assert_eq!(mla_q8.num_planes(), 2);
        assert_eq!(mla_q8.token_bytes(), 612);
        assert_eq!(mla_q8.block_payload_bytes(128).unwrap(), 78_336);
        let mla_q8_slices = mla_q8.slice_ranges(2, 128).unwrap();
        assert_eq!(mla_q8_slices.len(), 2);
        assert_eq!(
            mla_q8_slices[0],
            BlockSlice {
                plane_idx: 0,
                head_idx: 0,
                byte_offset: 256 * 576,
                byte_len: 128 * 576,
            }
        );
        assert_eq!(
            mla_q8_slices[1],
            BlockSlice {
                plane_idx: 1,
                head_idx: 0,
                byte_offset: 256 * 36,
                byte_len: 128 * 36,
            }
        );
        let codes: Vec<u8> = (0..(128 * 576)).map(|i| (i & 0xFF) as u8).collect();
        let scales: Vec<u8> = (0..(128 * 36))
            .map(|i| ((i * 3 + 1) & 0xFF) as u8)
            .collect();
        let packed = mla_q8.pack_block_slices(128, &[&codes, &scales]).unwrap();
        assert_eq!(packed.len(), 78_336);
        let unpacked = mla_q8.unpack_block_slices(128, &packed).unwrap();
        assert_eq!(unpacked.len(), 2);
        assert_eq!(unpacked[0], (0, 0, codes.as_slice()));
        assert_eq!(unpacked[1], (1, 0, scales.as_slice()));

        let slices = q8.slice_ranges(8, 128).unwrap();
        assert_eq!(slices.len(), 8);
        assert_eq!(
            slices[0],
            BlockSlice {
                plane_idx: 0,
                head_idx: 0,
                byte_offset: 1024 * 256,
                byte_len: 128 * 256,
            }
        );
        assert_eq!(
            slices[1],
            BlockSlice {
                plane_idx: 0,
                head_idx: 1,
                byte_offset: (4096 + 1024) * 256,
                byte_len: 128 * 256,
            }
        );
        assert_eq!(
            slices[2],
            BlockSlice {
                plane_idx: 1,
                head_idx: 0,
                byte_offset: 1024 * 16,
                byte_len: 128 * 16,
            }
        );

        // Pack/unpack deterministic round-trip and length refusal.
        let mut owned_slices = Vec::with_capacity(slices.len());
        for (idx, s) in slices.iter().enumerate() {
            owned_slices.push(vec![(idx + 1) as u8; s.byte_len]);
        }
        let slice_refs: Vec<&[u8]> = owned_slices.iter().map(Vec::as_slice).collect();
        let packed = q8.pack_block_slices(128, &slice_refs).unwrap();
        assert_eq!(packed.len(), 139_264);
        let unpacked = q8.unpack_block_slices(128, &packed).unwrap();
        assert_eq!(unpacked.len(), 8);
        for (idx, (p, h, bytes)) in unpacked.iter().enumerate() {
            assert_eq!(*p, slices[idx].plane_idx);
            assert_eq!(*h, slices[idx].head_idx);
            assert_eq!(*bytes, slice_refs[idx]);
        }
        assert!(
            q8.unpack_block_slices(128, &packed[..packed.len() - 1])
                .is_err()
        );
    }

    #[test]
    fn block_plane_layout_refuses_invalid_inputs_fail_closed() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 0,
                    head_dim: 256
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 0
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 0, 128),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 1024, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 1024, 96),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                int8_g32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 250
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn adaptive_topk_policy_needle_diffuse_sentinels_and_refusals() {
        let policy = AdaptiveTopkPolicy {
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.95,
            block_tokens: 128,
            sink: 4,
            recent: 64,
        };
        let n_kv_head = 2;
        let stride = 4096;
        let visible_keys = 4096;

        // Sharp needle in block 8 (tokens 1024..1152), -inf in sink and recent slots.
        let mut needle_scores = vec![1e-6_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut needle_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[..policy.sink] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[visible_keys - policy.recent..] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[1024..1152] {
                *slot = 1.0;
            }
        }
        let needle_sel = policy
            .select(&needle_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(needle_sel.chosen_top_k, 128);
        assert!(
            needle_sel.captured_candidate_mass > 0.99,
            "got {}",
            needle_sel.captured_candidate_mass
        );
        assert_eq!(needle_sel.selected_blocks, vec![8]);
        assert_eq!(needle_sel.per_block_mass.len(), 32);
        assert!(needle_sel.per_block_mass[8] > 0.99);

        // Diffuse candidate distribution over 768 tokens requires top_k=512 or 1024 to hit 0.95.
        let mut diffuse_scores = vec![0.0_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut diffuse_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[..policy.sink] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[visible_keys - policy.recent..] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[512..1280] {
                *slot = 1.0;
            }
        }
        let diffuse_sel = policy
            .select(&diffuse_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(diffuse_sel.chosen_top_k, 1024);
        assert!(diffuse_sel.captured_candidate_mass >= 0.95);

        // 530-token high band out of uniform background hits 0.95 at 512.
        let mut mid_scores = vec![0.0_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut mid_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[512..1042] {
                *slot = 1.0;
            }
        }
        let mid_sel = policy
            .select(&mid_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(mid_sel.chosen_top_k, 512);
        assert!(mid_sel.captured_candidate_mass >= 0.95);

        // Refuses NaN, +inf, -inf in candidate band, and invalid bounds fail-closed.
        let mut nan_scores = needle_scores.clone();
        nan_scores[100] = f32::NAN;
        assert!(matches!(
            policy.select(&nan_scores, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        let mut pos_inf = needle_scores.clone();
        pos_inf[0] = f32::INFINITY;
        assert!(matches!(
            policy.select(&pos_inf, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        let mut neg_inf_cand = needle_scores.clone();
        neg_inf_cand[200] = f32::NEG_INFINITY;
        assert!(matches!(
            policy.select(&neg_inf_cand, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            policy.select(&needle_scores[..100], n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            policy.select(&needle_scores, n_kv_head, stride, 68),
            Err(EngError::BadRequest(_))
        ));

        let bad_policies = [
            AdaptiveTopkPolicy {
                min_top_k: 0,
                ..policy
            },
            AdaptiveTopkPolicy {
                min_top_k: 2048,
                max_top_k: 1024,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: 0.0,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: 1.05,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: f32::NAN,
                ..policy
            },
            AdaptiveTopkPolicy {
                block_tokens: 96,
                ..policy
            },
        ];
        for bad in bad_policies {
            assert!(matches!(bad.validate(), Err(EngError::BadRequest(_))));
        }
    }

    #[test]
    fn adaptive_topk_partial_selection_matches_full_sort_bit_exact() {
        let policy = AdaptiveTopkPolicy {
            min_top_k: 64,
            max_top_k: 256,
            target_mass: 0.92,
            block_tokens: 128,
            sink: 4,
            recent: 64,
        };
        let n_kv_head = 2;
        let visible_keys = 8_192;
        let stride = visible_keys;
        let mut scores = vec![0.0_f32; n_kv_head * stride];
        let mut state = 0x1234_5678_9abc_def0_u64;
        for h in 0..n_kv_head {
            let row = &mut scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[policy.sink..(visible_keys - policy.recent)] {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Include deliberate ties and negative logits to exercise tie-breaking and softmax.
                let bucket = ((state >> 32) % 37) as f32;
                *slot = -4.0 + bucket * 0.25;
            }
        }
        let fast = policy
            .select(&scores, n_kv_head, stride, visible_keys)
            .unwrap();

        // Naive full-sort reference.
        let cand_lo = policy.sink;
        let cand_hi = visible_keys - policy.recent;
        let candidate_len = cand_hi - cand_lo;
        let num_blocks = visible_keys.div_ceil(policy.block_tokens);
        let mut per_block_f64 = vec![0.0_f64; num_blocks];
        let mut per_head_ranked = Vec::with_capacity(n_kv_head);
        for kvh in 0..n_kv_head {
            let head_scores = &scores[kvh * stride..kvh * stride + visible_keys];
            let probs = normalize_candidate_probs(&head_scores[cand_lo..cand_hi]);
            for (offset, &prob) in probs.iter().enumerate() {
                per_block_f64[(cand_lo + offset) / policy.block_tokens] +=
                    prob / (n_kv_head as f64);
            }
            let mut ranked: Vec<(usize, f64, f32)> = probs
                .into_iter()
                .enumerate()
                .map(|(offset, prob)| (cand_lo + offset, prob, head_scores[cand_lo + offset]))
                .collect();
            ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            per_head_ranked.push(ranked);
        }
        let (chosen_top_k, captured_candidate_mass) =
            pick_ladder_k(&policy, &per_head_ranked, candidate_len);
        let mut block_set = BTreeSet::new();
        for ranked in &per_head_ranked {
            for &(pos, _, _) in ranked.iter().take(chosen_top_k) {
                block_set.insert(pos / policy.block_tokens);
            }
        }
        let reference = AdaptiveSelection {
            chosen_top_k,
            captured_candidate_mass,
            per_block_mass: per_block_f64.into_iter().map(|m| m as f32).collect(),
            selected_blocks: block_set.into_iter().collect(),
        };
        assert_eq!(fast.chosen_top_k, reference.chosen_top_k);
        assert_eq!(
            fast.captured_candidate_mass.to_bits(),
            reference.captured_candidate_mass.to_bits()
        );
        assert_eq!(fast.selected_blocks, reference.selected_blocks);
        assert_eq!(fast.per_block_mass.len(), reference.per_block_mass.len());
        for (a, b) in fast.per_block_mass.iter().zip(&reference.per_block_mass) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_round_trip_corruption_detection_and_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill");
        let spill_path;
        {
            let mut spill = NvmeSpillFile::open(&spill_root, 7, 4_096).unwrap();
            spill_path = spill.path().to_path_buf();
            assert!(spill_path.exists());

            let payload_a = vec![0xA5_u8; 4_096];
            let digest_a: [u8; 32] = Sha256::digest(&payload_a).into();
            let payload_b = vec![0x3C_u8; 2_048];
            let digest_b: [u8; 32] = Sha256::digest(&payload_b).into();

            spill
                .write_block(2, [1; 32], 128, &payload_a, &digest_a)
                .unwrap();
            spill
                .write_block(5, [2; 32], 64, &payload_b, &digest_b)
                .unwrap();
            assert_eq!(spill.write_bytes(), 6_144);
            assert!(spill.contains(2, [1; 32]));

            let (toks_a, got_a) = spill.read_block(2, [1; 32]).unwrap().unwrap();
            assert_eq!(toks_a, 128);
            assert_eq!(got_a.kv_rows, payload_a);
            assert_eq!(spill.read_bytes(), 4_096);

            // Corrupt the slab file at offset 0 and verify SHA-256 readback fails closed and
            // purges the corrupt slot (converged with `FreelistSpillStore` recovery semantics).
            spill
                .file
                .as_ref()
                .expect("open slab")
                .write_at(&[0xFF], 0)
                .unwrap();
            assert!(matches!(
                spill.read_block(2, [1; 32]),
                Err(EngError::Checkpoint(_))
            ));
            assert!(!spill.contains(2, [1; 32]));
            // Uncorrupted block B still passes.
            let (toks_b, got_b) = spill.read_block(5, [2; 32]).unwrap().unwrap();
            assert_eq!(toks_b, 64);
            assert_eq!(got_b.kv_rows, payload_b);
        }
        assert!(
            !spill_path.exists(),
            "NvmeSpillFile must unlink its slab file on Drop"
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_io_uring_batch_matches_pread_and_purges_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill-uring");
        let stride = 16_384usize;
        let mut spill = NvmeSpillFile::open_with_budget(
            &spill_root,
            9,
            stride,
            None,
            None,
            DirectIoRequest::OptIn,
        )
        .unwrap();
        assert!(!spill.io_uring_report().active);
        assert_eq!(
            spill.io_uring_report().fallback,
            Some(crate::family::expert_bank::io_uring_reader::IoUringFallbackReason::DisabledByConfig)
        );
        if !spill.direct_io_report().active {
            eprintln!("skipping io_uring NvmeSpillFile test: direct I/O inactive");
            return;
        }
        let align = spill
            .direct_io_report()
            .alignment
            .mem_align_bytes
            .max(
                usize::try_from(spill.direct_io_report().alignment.read_offset_align_bytes)
                    .unwrap_or(usize::MAX),
            )
            .max(crate::family::expert_bank::host_tier::SECTOR as usize);
        let (reader, report) =
            FixedBufferUringReader::probe_and_open(8, spill.aligned_slot_stride_bytes(), align);
        let Some(reader) = reader else {
            eprintln!(
                "skipping io_uring NvmeSpillFile test: {:?}",
                report.fallback
            );
            return;
        };
        spill.uring_reader = Some(Arc::new(std::sync::Mutex::new(reader)));
        spill.uring_report = report;
        spill.uring_align_bytes = align;

        let p0 = vec![0x11_u8; stride];
        let d0: [u8; 32] = Sha256::digest(&p0).into();
        let p1 = vec![0x22_u8; stride / 2];
        let d1: [u8; 32] = Sha256::digest(&p1).into();
        spill.write_block(0, [10; 32], 16, &p0, &d0).unwrap();
        spill.write_block(1, [11; 32], 8, &p1, &d1).unwrap();

        let got = spill
            .read_blocks_batch(&[(1, [11; 32]), (0, [10; 32])])
            .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 0);
        assert_eq!(got[0].1, 8);
        assert_eq!(got[0].2.kv_rows, p1);
        assert_eq!(got[1].0, 1);
        assert_eq!(got[1].1, 16);
        assert_eq!(got[1].2.kv_rows, p0);

        // Corrupt block 0 on disk and verify batch read purges only block 0.
        spill
            .file
            .as_ref()
            .expect("open slab")
            .write_at(&[0xEE], 0)
            .unwrap();
        assert!(matches!(
            spill.read_blocks_batch(&[(0, [10; 32]), (1, [11; 32])]),
            Err(EngError::Checkpoint(_))
        ));
        assert!(!spill.contains(0, [10; 32]));
        assert!(spill.contains(1, [11; 32]));
    }

    #[cfg(unix)]
    #[test]
    fn shared_uring_reader_geometry_matching_and_disabled_open() {
        let dir = tempfile::tempdir().unwrap();
        let spill = NvmeSpillFile::open_with_budget_and_uring(
            &dir.path().join("disabled"),
            1,
            4_096,
            None,
            None,
            DirectIoRequest::DefaultOff,
            None,
        )
        .unwrap();
        assert!(spill.shared_uring_reader().is_none());
        let (reader, report) = FixedBufferUringReader::probe_and_open(4, 16_384, 4_096);
        let Some(reader) = reader else {
            eprintln!(
                "skipping SharedUringReader geometry check: {:?}",
                report.fallback
            );
            return;
        };
        let shared = SharedUringReader {
            reader: Arc::new(std::sync::Mutex::new(reader)),
            report,
            slot_bytes: report.registered_slot_bytes,
            align_bytes: 4_096,
        };
        assert!(shared.matches_geometry(4_096, 4_096));
        assert!(shared.matches_geometry(report.registered_slot_bytes, 4_096));
        assert!(!shared.matches_geometry(report.registered_slot_bytes + 4_096, 4_096));
        assert!(!shared.matches_geometry(4_096, 8_192));
        assert!(!shared.matches_geometry(4_096, 2_048));
        let (reused, reused_report, reused_align) =
            resolve_uring_reader(4_096, 4_096, Some(&shared));
        assert!(reused_report.active);
        assert_eq!(reused_align, 4_096);
        assert!(Arc::ptr_eq(&reused.expect("reused reader"), &shared.reader));
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_shared_uring_pool_and_offlock_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill-shared-uring");
        let stride = 16_384usize;
        let mut s0 = NvmeSpillFile::open_with_budget_and_uring(
            &spill_root,
            20,
            stride,
            None,
            None,
            DirectIoRequest::OptIn,
            None,
        )
        .unwrap();
        if !s0.direct_io_report().active {
            eprintln!("skipping shared io_uring test: direct I/O inactive");
            return;
        }
        let align = s0
            .direct_io_report()
            .alignment
            .mem_align_bytes
            .max(
                usize::try_from(s0.direct_io_report().alignment.read_offset_align_bytes)
                    .unwrap_or(usize::MAX),
            )
            .max(crate::family::expert_bank::host_tier::SECTOR as usize);
        let (reader, report) =
            FixedBufferUringReader::probe_and_open(8, s0.aligned_slot_stride_bytes(), align);
        let Some(reader) = reader else {
            eprintln!("skipping shared io_uring test: {:?}", report.fallback);
            return;
        };
        let shared = SharedUringReader {
            reader: Arc::new(std::sync::Mutex::new(reader)),
            report,
            slot_bytes: report.registered_slot_bytes,
            align_bytes: align,
        };
        s0.uring_reader = Some(Arc::clone(&shared.reader));
        s0.uring_report = report;
        s0.uring_align_bytes = align;
        let mut s1 = NvmeSpillFile::open_with_budget_and_uring(
            &spill_root,
            21,
            stride,
            None,
            None,
            DirectIoRequest::OptIn,
            Some(&shared),
        )
        .unwrap();
        s1.uring_reader = Some(Arc::clone(&shared.reader));
        s1.uring_report = report;
        s1.uring_align_bytes = align;

        let h0 = s0.shared_uring_reader().expect("s0 shared handle");
        let h1 = s1.shared_uring_reader().expect("s1 shared handle");
        assert!(
            h0.ptr_eq(&h1),
            "layers must share one registered io_uring reader"
        );

        let p0 = vec![0x33_u8; stride];
        let d0: [u8; 32] = Sha256::digest(&p0).into();
        let p1a = vec![0x44_u8; stride];
        let d1a: [u8; 32] = Sha256::digest(&p1a).into();
        let p1b = vec![0x55_u8; stride / 2];
        let d1b: [u8; 32] = Sha256::digest(&p1b).into();
        s0.write_block(0, [20; 32], 16, &p0, &d0).unwrap();
        s1.write_block(0, [21; 32], 16, &p1a, &d1a).unwrap();
        s1.write_block(1, [22; 32], 8, &p1b, &d1b).unwrap();

        let got0 = s0.read_blocks_batch(&[(0, [20; 32])]).unwrap();
        assert_eq!(got0[0].2.kv_rows, p0);
        let got1 = s1
            .read_blocks_batch(&[(0, [21; 32]), (1, [22; 32])])
            .unwrap();
        assert_eq!(got1[0].2.kv_rows, p1a);
        assert_eq!(got1[1].2.kv_rows, p1b);

        // Corrupt block 0 on slab 1; off-lock SHA-256 must purge only that block.
        s1.file.as_ref().unwrap().write_at(&[0xFF], 0).unwrap();
        assert!(matches!(
            s1.read_blocks_batch(&[(0, [21; 32]), (1, [22; 32])]),
            Err(EngError::Checkpoint(_))
        ));
        assert!(!s1.contains(0, [21; 32]));
        assert!(s1.contains(1, [22; 32]));
        assert!(s0.contains(0, [20; 32]));
    }

    #[cfg(unix)]
    #[test]
    #[ignore]
    fn nvme_spill_file_io_uring_qd_sweep_bench() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill-qd-sweep");
        let stride = 16_384usize;
        let n_blocks = 64usize;
        let mut spill = NvmeSpillFile::open_with_budget(
            &spill_root,
            30,
            stride,
            None,
            None,
            DirectIoRequest::OptIn,
        )
        .unwrap();
        if !spill.direct_io_report().active {
            eprintln!("skipping QD sweep bench: direct I/O inactive");
            return;
        }
        let align = spill
            .direct_io_report()
            .alignment
            .mem_align_bytes
            .max(
                usize::try_from(spill.direct_io_report().alignment.read_offset_align_bytes)
                    .unwrap_or(usize::MAX),
            )
            .max(crate::family::expert_bank::host_tier::SECTOR as usize);
        let mut keys = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let payload = vec![(b as u8).wrapping_mul(17).wrapping_add(3); stride];
            let digest: [u8; 32] = Sha256::digest(&payload).into();
            let mut cid = [0u8; 32];
            cid[..8].copy_from_slice(&(b as u64).to_le_bytes());
            spill.write_block(b, cid, 16, &payload, &digest).unwrap();
            keys.push((b, cid));
        }
        let t0 = Instant::now();
        for _ in 0..8 {
            let got = spill.read_blocks_batch(&keys).unwrap();
            assert_eq!(got.len(), n_blocks);
        }
        let pread_ms = t0.elapsed().as_secs_f64() * 1_000.0 / 8.0;
        eprintln!("nvme_qd_sweep pread: {pread_ms:.3} ms ({n_blocks} x {stride}B)");
        for qd in [1u32, 4, 16, 32, 64] {
            let (reader, report) = FixedBufferUringReader::probe_and_open(
                qd,
                spill.aligned_slot_stride_bytes(),
                align,
            );
            let Some(reader) = reader else {
                eprintln!("nvme_qd_sweep qd={qd}: unavailable ({:?})", report.fallback);
                continue;
            };
            spill.uring_reader = Some(Arc::new(std::sync::Mutex::new(reader)));
            spill.uring_report = report;
            spill.uring_align_bytes = align;
            let t1 = Instant::now();
            for _ in 0..8 {
                let got = spill.read_blocks_batch(&keys).unwrap();
                assert_eq!(got.len(), n_blocks);
            }
            let ms = t1.elapsed().as_secs_f64() * 1_000.0 / 8.0;
            eprintln!(
                "nvme_qd_sweep req_qd={qd} active_qd={}: {ms:.3} ms ratio={:.3}x",
                report.queue_depth,
                pread_ms / ms.max(1e-9)
            );
        }
    }

    #[test]
    fn block_plane_layout_page_alignment_plan_matches_nvme_spill_stride() {
        let single_row = KvRowShape {
            heads_kv: 1,
            head_dim: 128,
        };
        let single_16 = BlockPlaneLayout::single_plane(KvFormat::F16, single_row, 256, 16).unwrap();
        let p_single = single_16.page_alignment_plan(4_096).unwrap();
        assert_eq!(
            p_single.payload_bytes,
            single_16.block_payload_bytes(16).unwrap()
        );
        assert_eq!(p_single.payload_bytes, 4_096);
        assert_eq!(p_single.disk_extent_bytes, 4_096);
        assert_eq!(p_single.storage_pages, 1);
        assert_eq!(p_single.padding_bytes, 0);
        assert!(p_single.is_page_exact());

        let dual_row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let nvfp4_blk =
            BlockPlaneLayout::symmetric(KvFormat::NVFP4_G16_BLOCK, dual_row, 256, 16).unwrap();
        assert!(matches!(
            nvfp4_blk.page_alignment_plan(4_096),
            Err(EngError::BadRequest(_))
        ));
        for (bt, want_payload, want_extent, want_pages, want_pad) in [
            (16usize, 17_408usize, 20_480usize, 5usize, 3_072usize),
            (64usize, 69_632usize, 69_632usize, 17usize, 0usize),
            (128usize, 139_264usize, 139_264usize, 34usize, 0usize),
        ] {
            let layout =
                BlockPlaneLayout::symmetric(KvFormat::INT8_G32, dual_row, 512, bt).unwrap();
            let plan = layout.page_alignment_plan(4_096).unwrap();
            assert_eq!(plan.block_tokens, bt);
            assert_eq!(plan.payload_bytes, layout.block_payload_bytes(bt).unwrap());
            assert_eq!(plan.payload_bytes, want_payload);
            assert_eq!(plan.disk_extent_bytes, want_extent);
            assert_eq!(plan.storage_pages, want_pages);
            assert_eq!(plan.padding_bytes, want_pad);
            assert_eq!(plan.is_page_exact(), want_pad == 0);
        }

        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().unwrap();
            let spill_root = dir.path().join("spill-aligned");
            for (layer, bt) in [(0u64, 16usize), (1u64, 64usize)] {
                let layout =
                    BlockPlaneLayout::symmetric(KvFormat::INT8_G32, dual_row, 256, bt).unwrap();
                let plan = layout.page_alignment_plan(4_096).unwrap();
                let mut spill =
                    NvmeSpillFile::open(&spill_root, layer, plan.disk_extent_bytes).unwrap();
                assert_eq!(spill.aligned_slot_stride_bytes(), plan.disk_extent_bytes);
                let payload = vec![0x5A_u8; plan.payload_bytes];
                let digest: [u8; 32] = Sha256::digest(&payload).into();
                spill
                    .write_block(0, [bt as u8; 32], bt, &payload, &digest)
                    .unwrap();
                let (got_tokens, got_payload) =
                    spill.read_block(0, [bt as u8; 32]).unwrap().unwrap();
                assert_eq!(got_tokens, bt);
                assert_eq!(got_payload.kv_rows, payload);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_page_alignment_reconciles_plan_and_shared_disk_budget() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill-reconcile");
        let dual_row = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let single_row = KvRowShape {
            heads_kv: 1,
            head_dim: 128,
        };

        // Case 1: bt=64 combined Int8G32 (69,632 B = exact 17 x 4 KiB pages).
        let layout_64 = BlockPlaneLayout::symmetric(KvFormat::INT8_G32, dual_row, 512, 64).unwrap();
        let payload_64 = layout_64.block_payload_bytes(64).unwrap();
        assert_eq!(payload_64, 69_632);
        let budget_64 = SharedDiskBudget::partition(1024 * 1024, None, false);
        let mut spill_64 = NvmeSpillFile::open_with_budget(
            &spill_root,
            21,
            payload_64,
            None,
            Some(Arc::clone(&budget_64)),
            DirectIoRequest::OptIn,
        )
        .unwrap();
        let plan_64 = reconcile_nvme_spill_page_plan(&layout_64, &spill_64).unwrap();
        assert_eq!(plan_64.payload_bytes, 69_632);
        if spill_64.direct_io_report().alignment.fs_block_size_bytes == 4_096
            && (!spill_64.direct_io_report().active
                || spill_64.direct_io_report().alignment.stride_align_bytes() == Some(4_096))
        {
            assert_eq!(plan_64.disk_extent_bytes, 69_632);
            assert_eq!(plan_64.padding_bytes, 0);
            assert!(plan_64.is_page_exact());
            assert_eq!(plan_64.storage_pages, 17);
        }
        let buf_64 = vec![0x64_u8; payload_64];
        let dig_64: [u8; 32] = Sha256::digest(&buf_64).into();
        spill_64
            .write_block(0, [0x64; 32], 64, &buf_64, &dig_64)
            .unwrap();
        assert_eq!(
            budget_64.snapshot().honeycomb_used_bytes,
            spill_64.aligned_slot_stride_bytes() as u64
        );

        // Case 2: bt=16 single-plane F16 (4,096 B = exact 1 x 4 KiB page).
        let layout_s16 =
            BlockPlaneLayout::single_plane(KvFormat::F16, single_row, 256, 16).unwrap();
        let payload_s16 = layout_s16.block_payload_bytes(16).unwrap();
        assert_eq!(payload_s16, 4_096);
        let budget_s16 = SharedDiskBudget::partition(1024 * 1024, None, false);
        let mut spill_s16 = NvmeSpillFile::open_with_budget(
            &spill_root,
            22,
            payload_s16,
            None,
            Some(Arc::clone(&budget_s16)),
            DirectIoRequest::OptIn,
        )
        .unwrap();
        let plan_s16 = reconcile_nvme_spill_page_plan(&layout_s16, &spill_s16).unwrap();
        assert_eq!(plan_s16.payload_bytes, 4_096);
        if spill_s16.direct_io_report().alignment.fs_block_size_bytes == 4_096
            && (!spill_s16.direct_io_report().active
                || spill_s16.direct_io_report().alignment.stride_align_bytes() == Some(4_096))
        {
            assert_eq!(plan_s16.disk_extent_bytes, 4_096);
            assert_eq!(plan_s16.padding_bytes, 0);
            assert!(plan_s16.is_page_exact());
            assert_eq!(plan_s16.storage_pages, 1);
        }
        let buf_s16 = vec![0x16_u8; payload_s16];
        let dig_s16: [u8; 32] = Sha256::digest(&buf_s16).into();
        spill_s16
            .write_block(0, [0x16; 32], 16, &buf_s16, &dig_s16)
            .unwrap();
        assert_eq!(
            budget_s16.snapshot().honeycomb_used_bytes,
            spill_s16.aligned_slot_stride_bytes() as u64
        );

        // Case 3: bt=16 combined Int8G32 (17,408 B -> 20,480 B / 5 pages, 3,072 B pad at 4 KiB)
        // plus mismatched layout refusal.
        let layout_16 = BlockPlaneLayout::symmetric(KvFormat::INT8_G32, dual_row, 512, 16).unwrap();
        let payload_16 = layout_16.block_payload_bytes(16).unwrap();
        assert_eq!(payload_16, 17_408);
        let spill_16 = NvmeSpillFile::open_with_budget(
            &spill_root,
            23,
            payload_16,
            None,
            None,
            DirectIoRequest::OptIn,
        )
        .unwrap();
        let plan_16 = reconcile_nvme_spill_page_plan(&layout_16, &spill_16).unwrap();
        assert_eq!(plan_16.payload_bytes, 17_408);
        if spill_16.direct_io_report().alignment.fs_block_size_bytes == 4_096
            && (!spill_16.direct_io_report().active
                || spill_16.direct_io_report().alignment.stride_align_bytes() == Some(4_096))
        {
            assert_eq!(plan_16.disk_extent_bytes, 20_480);
            assert_eq!(plan_16.padding_bytes, 3_072);
            assert!(!plan_16.is_page_exact());
            assert_eq!(plan_16.storage_pages, 5);
        }
        let layout_32 = BlockPlaneLayout::symmetric(KvFormat::INT8_G32, dual_row, 512, 32).unwrap();
        assert!(matches!(
            reconcile_nvme_spill_page_plan(&layout_32, &spill_16),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_50_cycle_freelist_bounded_and_max_bytes_transactional() {
        let dir = tempfile::tempdir().unwrap();
        let spill_root = dir.path().join("spill");
        let stride = 4_096usize;
        assert!(matches!(
            NvmeSpillFile::open_with_limit(&spill_root, 1, stride, Some(0)),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            NvmeSpillFile::open_with_limit(&spill_root, 1, stride, Some((stride - 1) as u64)),
            Err(EngError::MemoryPlan(_))
        ));

        let mut spill =
            NvmeSpillFile::open_with_limit(&spill_root, 2, stride, Some((4 * stride) as u64))
                .unwrap();
        assert_eq!(spill.remaining_free_slots(), Some(4));
        assert_eq!(spill.physical_file_bytes(), 0);

        for cycle in 0..55u8 {
            for b in 0..4usize {
                let mut cid = [0u8; 32];
                cid[0] = b as u8;
                cid[1] = cycle;
                let payload = vec![cycle.wrapping_add(b as u8); stride];
                let digest: [u8; 32] = Sha256::digest(&payload).into();
                spill.write_block(b, cid, 128, &payload, &digest).unwrap();
            }
            assert_eq!(spill.remaining_free_slots(), Some(0));
            assert_eq!(spill.physical_file_bytes(), (4 * stride) as u64);

            // Exceeding max_bytes fails closed with MemoryPlan.
            let extra = vec![0xEE; stride];
            let extra_digest: [u8; 32] = Sha256::digest(&extra).into();
            assert!(matches!(
                spill.write_block(4, [99; 32], 128, &extra, &extra_digest),
                Err(EngError::MemoryPlan(_))
            ));

            if cycle % 3 == 0 {
                spill.drop_blocks_from(2);
                assert_eq!(spill.remaining_free_slots(), Some(2));
                assert_eq!(spill.remove_block(1), 1);
                assert_eq!(spill.invalidate_block(0), 1);
                assert_eq!(spill.physical_file_bytes(), 0);
                assert_eq!(
                    spill
                        .file
                        .as_ref()
                        .expect("open slab")
                        .metadata()
                        .unwrap()
                        .len(),
                    0
                );
            } else {
                spill.drop_blocks_from(1);
                assert_eq!(spill.remaining_free_slots(), Some(3));
            }
        }

        // Write 2 blocks and verify transactional rollback when write fails on replacement.
        spill.reset().unwrap();
        let p0 = vec![0x11; stride];
        let d0: [u8; 32] = Sha256::digest(&p0).into();
        spill.write_block(0, [10; 32], 128, &p0, &d0).unwrap();

        let p0_new = vec![0x22; stride];
        let d0_new: [u8; 32] = Sha256::digest(&p0_new).into();
        spill.set_inject_write_failure(true);
        assert!(matches!(
            spill.write_block(0, [11; 32], 128, &p0_new, &d0_new),
            Err(EngError::Checkpoint(_))
        ));
        spill.set_inject_write_failure(false);
        let (toks, got) = spill.read_block(0, [10; 32]).unwrap().unwrap();
        assert_eq!(toks, 128);
        assert_eq!(got.kv_rows, p0);

        // Full-slab overwrite: fill all 4 slots (0..=3), inject failure on overwriting block 1,
        // verify prior block 1 copy stays intact, then overwrite block 1 cleanly with zero free slots.
        for b in 1..4usize {
            let mut cid = [0u8; 32];
            cid[0] = b as u8;
            cid[2] = 0xAA;
            let payload = vec![0x30 + b as u8; stride];
            let digest: [u8; 32] = Sha256::digest(&payload).into();
            spill.write_block(b, cid, 128, &payload, &digest).unwrap();
        }
        assert_eq!(spill.remaining_free_slots(), Some(0));

        let mut old_cid1 = [0u8; 32];
        old_cid1[0] = 1;
        old_cid1[2] = 0xAA;
        let new_cid1 = [0x77; 32];
        let p1_new = vec![0x99; stride];
        let d1_new: [u8; 32] = Sha256::digest(&p1_new).into();

        spill.set_inject_write_failure(true);
        assert!(matches!(
            spill.write_block(1, new_cid1, 128, &p1_new, &d1_new),
            Err(EngError::Checkpoint(_))
        ));
        spill.set_inject_write_failure(false);
        assert_eq!(
            spill.read_block(1, old_cid1).unwrap().unwrap().1.kv_rows,
            vec![0x31; stride]
        );

        spill
            .write_block(1, new_cid1, 128, &p1_new, &d1_new)
            .unwrap();
        assert_eq!(spill.physical_file_bytes(), (4 * stride) as u64);
        assert_eq!(spill.remaining_free_slots(), Some(0));
        assert!(spill.read_block(1, old_cid1).unwrap().is_none());
        assert_eq!(
            spill.read_block(1, new_cid1).unwrap().unwrap().1.kv_rows,
            p1_new
        );
    }

    #[test]
    fn ram_overflow_without_nvme_caught_pre_step_preserving_tracker() {
        let mut tracker = crate::sched::dormant_recall::DormantBlockTracker::new(
            crate::sched::dormant_recall::DormantBlockConfig {
                block_tokens: 128,
                sink_blocks: 1,
                recent_blocks: 1,
                low_watermark_blocks: 3,
                high_watermark_blocks: 4,
                ema_decay: 0.5,
                dormant_mass_stall_threshold: 0.2,
            },
        )
        .unwrap();

        // Simulate 2-block ParkStore capacity with no NVMe backing and 6 hot blocks (4 middle).
        let charge = 100_000u64;
        let probe = ColdAdmissionProbe {
            peer_free_slots: 0,
            has_peer: false,
            ram_budget_bytes: 2 * charge,
            ram_avail_bytes: 2 * charge,
            nvme_free_slots: Some(0),
            max_park_charge: charge,
        };
        let masses = [0.0, 0.05, 0.1, 0.15, 0.2, 0.0];
        let plan = tracker
            .observe_and_plan_bounded(
                6 * 128,
                &masses,
                &[],
                |b| [b as u8; 32],
                true,
                |_, cands| {
                    let states: Vec<(u64, CandidateColdState)> = cands
                        .iter()
                        .map(|_| (charge, CandidateColdState::Absent))
                        .collect();
                    simulate_admissible_demotions(probe, &states)
                },
            )
            .unwrap();
        // Low watermark asked for 3 demotions, but cold RAM holds only 2 without NVMe.
        assert_eq!(plan.demotions.len(), 2);
        assert_eq!(plan.hot_blocks, 4);
        assert_eq!(plan.capped_blocks, 2);
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_sweeps_unlocked_orphans_and_preserves_locked_live_and_kv_files() {
        use std::os::unix::fs::DirBuilderExt;
        let base = tempfile::tempdir().unwrap();
        let spill_root = base.path().join("spill");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&spill_root)
            .unwrap();
        let orphan = spill_root.join("fifi-dormant-999999-1-0.slab");
        let locked_other = spill_root.join("fifi-dormant-888888-2-0.slab");
        let kv_meta = spill_root.join("CACHE.json");
        std::fs::write(&orphan, b"orphan-dormant").unwrap();
        std::fs::write(&kv_meta, b"{}").unwrap();

        let held_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&locked_other)
            .unwrap();
        rustix::fs::flock(
            &held_file,
            rustix::fs::FlockOperation::NonBlockingLockExclusive,
        )
        .expect("lock simulated live sibling dormant slab");

        let spill_1 = NvmeSpillFile::open(&spill_root, 1, 4_096).unwrap();
        assert!(
            !orphan.exists(),
            "unlocked dormant orphan .slab must be swept"
        );
        assert!(
            locked_other.exists(),
            "flock-held dormant sibling .slab must survive"
        );
        assert!(kv_meta.exists(), "persistent CACHE.json must survive");
        assert!(spill_1.path().exists());

        let spill_2 = NvmeSpillFile::open(&spill_root, 2, 4_096).unwrap();
        assert!(
            spill_1.path().exists(),
            "first live dormant slab must remain"
        );
        assert!(
            spill_2.path().exists(),
            "second live dormant slab must remain"
        );
        let path_1 = spill_1.path().to_path_buf();
        let path_2 = spill_2.path().to_path_buf();
        drop(spill_2);
        drop(spill_1);
        drop(held_file);
        assert!(!path_1.exists());
        assert!(!path_2.exists());
    }

    #[cfg(unix)]
    #[test]
    fn c3_open_locked_slab_owner_only_0700_allows_subsequent_kv_disk_open() {
        use crate::family::kv_disk::{FamilyContract, KvDisk, LoadIdentity};
        use std::os::unix::fs::PermissionsExt;

        // Regression for the umask-0002 defect: Honeycomb `session_park` creates
        // `<kv_cache_root>/honeycomb-park` before `KvDisk::open(<kv_cache_root>)` runs.
        // Both `<kv_cache_root>` and `honeycomb-park` must be owner-only (`0o700`) and `.slab`
        // files must be `0o600` so `KvDisk::open` never disables the disk tier.
        let base = tempfile::tempdir().expect("tempdir");
        let kv_root = base.path().join("fresh_kv_root");
        let park_dir = kv_root.join("honeycomb-park");
        assert!(!kv_root.exists());

        let (slab_file, slab_path) = open_locked_slab(
            &park_dir,
            &["fifi-session-park-"],
            || "fifi-session-park-perm-test.slab".to_owned(),
            "session park perm test",
        )
        .expect("open_locked_slab creates fresh kv_root/honeycomb-park");

        let root_mode = std::fs::symlink_metadata(&kv_root)
            .expect("stat kv_root")
            .permissions()
            .mode();
        let park_mode = std::fs::symlink_metadata(&park_dir)
            .expect("stat park_dir")
            .permissions()
            .mode();
        let slab_mode = std::fs::symlink_metadata(&slab_path)
            .expect("stat slab")
            .permissions()
            .mode();
        assert_eq!(
            root_mode & 0o077,
            0,
            "fresh kv_root created by open_locked_slab must be owner-only 0700, got {:o}",
            root_mode & 0o777
        );
        assert_eq!(
            park_mode & 0o077,
            0,
            "fresh honeycomb-park must be owner-only 0700, got {:o}",
            park_mode & 0o777
        );
        assert_eq!(
            slab_mode & 0o077,
            0,
            "slab file must be owner-only 0600, got {:o}",
            slab_mode & 0o777
        );

        let load = LoadIdentity::unscoped(
            "w-c3-perm-test",
            "tok",
            "tpl",
            "steps-q8",
            "attn-c3-perm",
            FamilyContract {
                adapter: "test.adapter",
                backend: "test.backend",
                snapshot_schema: "test.state.v1",
                payload_abi: "test.payload.v1",
                position_policy: "absolute",
                render_mode: "chat",
            },
        );
        let opened = KvDisk::open(&kv_root, 64 << 20, &load);
        assert!(
            opened.is_ok(),
            "KvDisk::open must succeed after open_locked_slab created kv_root/honeycomb-park: {:?}",
            opened.err()
        );
        drop(opened);
        drop(slab_file);
        let _ = std::fs::remove_file(&slab_path);

        // Negative security controls (fail-closed, zero permission mutation):
        // 1. Existing group/world-accessible directory (0o775) is refused AND its mode is NOT mutated.
        let loose_dir = base.path().join("loose-0775");
        std::fs::create_dir(&loose_dir).expect("create loose dir");
        std::fs::set_permissions(&loose_dir, std::fs::Permissions::from_mode(0o775))
            .expect("chmod 0775");
        assert!(
            open_locked_slab(&loose_dir, &["fifi-test-"], || "a.slab".to_owned(), "test").is_err(),
            "existing group-writable spill dir must fail closed"
        );
        let loose_mode_after = std::fs::symlink_metadata(&loose_dir)
            .expect("stat loose")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            loose_mode_after, 0o775,
            "refused directory permissions must never be silently mutated"
        );

        // 2. Symlink pointing to a valid 0o700 directory must still fail closed.
        let symlink_path = base.path().join("symlink-park");
        std::os::unix::fs::symlink(&park_dir, &symlink_path).expect("symlink");
        assert!(
            open_locked_slab(
                &symlink_path,
                &["fifi-test-"],
                || "b.slab".to_owned(),
                "test"
            )
            .is_err(),
            "symlink spill dir must fail closed"
        );

        // 3. Creating a nested missing spill dir preserves existing 0o755 ancestor permissions.
        let ancestor_0755 = base.path().join("ancestor-0755");
        std::fs::create_dir(&ancestor_0755).expect("create ancestor");
        std::fs::set_permissions(&ancestor_0755, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 0755");
        let nested_park = ancestor_0755.join("nested-kv").join("honeycomb-park");
        let (nested_file, nested_slab) = open_locked_slab(
            &nested_park,
            &["fifi-test-"],
            || "c.slab".to_owned(),
            "test",
        )
        .expect("nested create under 0755 ancestor");
        assert_eq!(
            std::fs::symlink_metadata(&ancestor_0755)
                .expect("stat ancestor")
                .permissions()
                .mode()
                & 0o777,
            0o755,
            "existing ancestor permissions must remain untouched"
        );
        assert_eq!(
            std::fs::symlink_metadata(&nested_park)
                .expect("stat nested")
                .permissions()
                .mode()
                & 0o077,
            0
        );
        drop(nested_file);
        let _ = std::fs::remove_file(&nested_slab);
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_failed_unlink_is_ledgered_and_retried_on_next_open() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        let slab_path = {
            let mut spill = NvmeSpillFile::open(&root, 7, 4096).expect("open");
            spill.set_inject_unlink_failure(true);
            spill.path().to_path_buf()
        };
        assert!(slab_path.exists());
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);
        assert!(ledger.is_file(), "a failed Drop unlink is recorded");
        let _spill2 = NvmeSpillFile::open(&root, 7, 4096).expect("reopen");
        assert!(
            !slab_path.exists(),
            "the next open retries the unlink obligation"
        );
        assert!(
            !ledger.exists(),
            "the ledger clears when the obligation is gone"
        );
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_unlink_ledger_publication_keeps_every_entry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let handles: Vec<_> = (0..8)
            .map(|index| {
                let root = root.to_path_buf();
                std::thread::spawn(move || {
                    let path = root.join(format!("s{index}.slab"));
                    std::fs::write(&path, vec![0u8; 16]).expect("slab");
                    record_unlink_obligation(&root, &path, 16).expect("record");
                })
            })
            .collect();
        for handle in handles {
            if handle.join().is_err() {
                panic!("ledger publication thread panicked");
            }
        }
        let entries =
            read_unlink_ledger(&root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE))
                .expect("ledger");
        assert_eq!(
            entries.len(),
            8,
            "every concurrent publication must survive"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unlink_retry_does_not_remove_a_reused_slab_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let path = root.join("s.slab");
        let moved = root.join("old.slab");
        std::fs::write(&path, vec![1u8; 32]).expect("slab");
        record_unlink_obligation(root, &path, 32).expect("record");
        // The original backing keeps its inode under a new name, so the reused path is guaranteed
        // to carry a different inode.
        std::fs::rename(&path, &moved).expect("rename");
        std::fs::write(&path, vec![2u8; 64]).expect("reused slab");
        let _lock = acquire_dir_sweep_lock(root, "test").expect("lock");
        assert_eq!(retry_unlink_obligations(root, &["s"]).expect("retry"), 0);
        assert!(path.exists(), "a reused slab path must survive");
        assert!(
            moved.exists(),
            "the original backing is not unlinked by a stale obligation"
        );
        assert!(
            root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
                .exists(),
            "the stale obligation stays as a record until the path is absent"
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_coalesced_batch_read_bounds_requests_recycles_buffers_and_rejects_corruption() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spill_root = dir.path().join("spill-coalesced");
        // Exact Qwen3.6 128-token Q8 KV block payload size (34 * 4 KiB = 139,264 B).
        let stride = 139_264usize;
        for req in [DirectIoRequest::DefaultOff, DirectIoRequest::OptIn] {
            let budget = SharedDiskBudget::partition(32 << 20, None, false);
            let mut spill = NvmeSpillFile::open_with_budget(
                &spill_root,
                77,
                stride,
                None,
                Some(Arc::clone(&budget)),
                req,
            )
            .expect("open spill");
            assert_eq!(spill.aligned_slot_stride_bytes(), stride);

            // Write 36 contiguous blocks (4.78 MiB > 4 MiB single-run cap -> 30 + 6 = 2 runs).
            let mut expected = Vec::with_capacity(36);
            let mut requests = Vec::with_capacity(36);
            for b in 0..36usize {
                let mut cid = [0u8; 32];
                cid[0] = b as u8;
                cid[1] = 0xA5;
                let mut payload = vec![0u8; stride];
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte = ((b * 37 + i * 13) & 0xff) as u8;
                }
                let digest: [u8; 32] = Sha256::digest(&payload).into();
                spill
                    .write_block(b, cid, 128, &payload, &digest)
                    .expect("write block");
                expected.push((b, cid, payload, digest));
                requests.push((b, cid));
            }
            let got = spill
                .read_blocks_batch(&requests)
                .expect("coalesced batch read");
            assert_eq!(got.len(), 36);
            assert_eq!(
                spill.read_requests(),
                2,
                "36 contiguous 136 KiB blocks must coalesce into 2 bounded <=4 MiB requests (30 + 6)"
            );
            assert_eq!(spill.read_bytes(), (36 * stride) as u64);
            assert_eq!(spill.read_amplification_bytes(), 0);
            for (req_idx, valid_tokens, payload) in &got {
                assert_eq!(*valid_tokens, 128);
                assert_eq!(payload.kv_rows, expected[*req_idx].2);
                assert_eq!(payload.state.as_slice(), expected[*req_idx].3.as_slice());
            }
            // Second batch reuses recycled pre-faulted run buffers and stays bounded.
            let got2 = spill
                .read_blocks_batch(&requests)
                .expect("second coalesced batch read");
            assert_eq!(got2.len(), 36);
            assert_eq!(spill.read_requests(), 4);
            assert!(
                spill
                    .read_recycle_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len()
                    <= 8
            );

            // Fragmented + duplicate + missing request handling preserves request-index mapping.
            let mut missing_cid = [0xeeu8; 32];
            missing_cid[0] = 99;
            let frag_reqs = vec![
                (10, expected[10].1),
                (99, missing_cid),
                (2, expected[2].1),
                (10, expected[10].1),
                (3, expected[3].1),
            ];
            let reqs_before = spill.read_requests();
            let frag = spill
                .read_blocks_batch(&frag_reqs)
                .expect("fragmented batch read");
            assert_eq!(frag.len(), 4);
            assert_eq!(frag[0].0, 0);
            assert_eq!(frag[1].0, 2);
            assert_eq!(frag[2].0, 3);
            assert_eq!(frag[3].0, 4);
            assert_eq!(frag[0].2.kv_rows, expected[10].2);
            assert_eq!(frag[1].2.kv_rows, expected[2].2);
            assert_eq!(frag[2].2.kv_rows, expected[10].2);
            assert_eq!(frag[3].2.kv_rows, expected[3].2);
            // Slots {2, 3} coalesce into 1 run, slot {10, 10} into 1 run -> 2 requests total.
            assert_eq!(spill.read_requests() - reqs_before, 2);

            // Single-run batch of >= 4 contiguous blocks exercises parallel intra-run SHA-256.
            let single_run_reqs: Vec<(usize, ChunkId)> =
                (30..36).map(|b| (b, expected[b].1)).collect();
            let reqs_before_single = spill.read_requests();
            let single_run = spill
                .read_blocks_batch(&single_run_reqs)
                .expect("single-run parallel intra-run digest verification");
            assert_eq!(single_run.len(), 6);
            assert_eq!(spill.read_requests() - reqs_before_single, 1);
            for (req_idx, _, payload) in &single_run {
                assert_eq!(payload.kv_rows, expected[30 + *req_idx].2);
            }

            // 1-byte corruption of trailing slot 35 via direct-safe helper inside a single-run
            // >= 4-block parallel batch must fail closed, purge slot 35, release reader fences,
            // and immediately shrink live SharedDiskBudget usage.
            let used_before_corrupt = budget.snapshot().honeycomb_used_bytes;
            assert!(spill.corrupt_slot_for_test(35, expected[35].1));
            let err = spill
                .read_blocks_batch(&single_run_reqs)
                .expect_err("corrupt trailing block in single-run parallel batch must be rejected");
            assert!(matches!(err, EngError::Checkpoint(_)), "got {err:?}");
            assert!(
                !spill.contains(35, expected[35].1),
                "corrupt block 35 must be purged after sha256 failure"
            );
            assert!(
                spill.contains(30, expected[30].1) && spill.contains(34, expected[34].1),
                "clean sibling blocks in same coalesced run must remain intact"
            );
            assert!(
                budget.snapshot().honeycomb_used_bytes < used_before_corrupt,
                "purging trailing corrupt slot 35 must immediately reclaim SharedDiskBudget bytes"
            );
            assert_eq!(
                budget.active_readers_for_resource(&SharedDiskResource::HoneycombChunk(
                    expected[35].1
                )),
                0,
                "reader fence must be released after batch failure"
            );

            // reset() must zero read_requests alongside read_bytes and clear recycled staging buffers.
            spill.reset().expect("reset spill");
            assert_eq!(spill.read_requests(), 0);
            assert_eq!(spill.read_bytes(), 0);
            assert!(
                spill
                    .read_recycle_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty()
            );

            drop(spill);
            assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_file_scoped_readonly_prefetch_parity_recycle_and_corrupt_purge() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stride = 8192usize;
        for (idx, req) in [DirectIoRequest::DefaultOff, DirectIoRequest::OptIn]
            .into_iter()
            .enumerate()
        {
            let spill_root = dir.path().join(format!("spill-scoped-{idx}"));
            let budget = SharedDiskBudget::partition(16 << 20, None, false);
            let mut spill = NvmeSpillFile::open_with_budget(
                &spill_root,
                99 + idx as u64,
                stride,
                Some(8 * 1024 * 1024),
                Some(Arc::clone(&budget)),
                req,
            )
            .expect("open spill");

            let mut expected: Vec<(usize, ChunkId, Vec<u8>)> = Vec::new();
            for b in 0..16usize {
                let cid = [b as u8; 32];
                let payload: Vec<u8> = (0..stride)
                    .map(|j| ((b * 41 + j * 13) & 0xff) as u8)
                    .collect();
                let digest: [u8; 32] = Sha256::digest(&payload).into();
                spill
                    .write_block(b, cid, 128, &payload, &digest)
                    .expect("write block");
                expected.push((b, cid, payload));
            }

            let wave0: Vec<(usize, ChunkId)> = (0..8).map(|b| (b, expected[b].1)).collect();
            let wave1: Vec<(usize, ChunkId)> = (8..16).map(|b| (b, expected[b].1)).collect();

            // Execute two waves concurrently via immutable `&NvmeSpillFile` inside
            // `std::thread::scope`, matching `run_bounded_tiered_decode_attention`.
            let mut stats = Vec::new();
            let (plan0, plan1) = (
                spill.prepare_blocks_batch(&wave0),
                spill.prepare_blocks_batch(&wave1),
            );
            std::thread::scope(|scope| {
                let spill_ref: &NvmeSpillFile = &spill;
                let h0 = scope.spawn(|| spill_ref.execute_blocks_batch_readonly(&plan0));
                let h1 = scope.spawn(|| spill_ref.execute_blocks_batch_readonly(&plan1));
                for (wave_off, plan, handle) in [(0usize, &plan0, h0), (8usize, &plan1, h1)] {
                    let summary = handle
                        .join()
                        .expect("scoped reader joined")
                        .expect("readonly wave succeeded");
                    stats.push(summary.metrics());
                    let meta = plan.meta_by_req();
                    let mut seen = 0usize;
                    for run in &summary.runs {
                        for &(local_idx, off, len) in &run.items {
                            let (req_idx, _, _, vt, _) = meta[local_idx];
                            assert_eq!(vt, 128);
                            assert_eq!(
                                &run.buf[off..off + len],
                                expected[wave_off + req_idx].2.as_slice()
                            );
                            seen += 1;
                        }
                    }
                    assert_eq!(seen, 8);
                    spill_ref.recycle_read_buffers(summary.runs);
                }
            });
            for s in stats {
                spill.record_read_stats(s);
            }
            assert_eq!(spill.read_bytes(), (16 * stride) as u64);
            assert_eq!(spill.read_requests(), 2);
            assert!(
                !spill
                    .read_recycle_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty(),
                "recycled buffers must be returned to read_recycle_pool"
            );

            // Corrupt trailing block 15 and verify scoped readonly prefetch fails closed and purges
            // cleanly when `purge_failed_batch` runs after the immutable borrow drops.
            let used_before = budget.snapshot().honeycomb_used_bytes;
            assert!(spill.corrupt_slot_for_test(15, expected[15].1));
            let bad_plan = spill.prepare_blocks_batch(&wave1);
            let err_pair = std::thread::scope(|scope| {
                let spill_ref: &NvmeSpillFile = &spill;
                match scope
                    .spawn(|| spill_ref.execute_blocks_batch_readonly(&bad_plan))
                    .join()
                    .expect("scoped reader joined")
                {
                    Ok(_) => panic!("corrupt wave must fail closed"),
                    Err(pair) => pair,
                }
            });
            assert!(matches!(err_pair.1, EngError::Checkpoint(_)));
            spill.purge_failed_batch(&bad_plan, err_pair.0);
            assert!(!spill.contains(15, expected[15].1));
            assert!(spill.contains(8, expected[8].1) && spill.contains(14, expected[14].1));
            assert!(budget.snapshot().honeycomb_used_bytes < used_before);
            assert_eq!(
                budget.active_readers_for_resource(&SharedDiskResource::HoneycombChunk(
                    expected[15].1
                )),
                0
            );
            drop(spill);
            assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn c3_nvme_spill_file_shared_disk_budget_trailing_shrink_corrupt_purge_and_direct_io() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spill_root = dir.path().join("spill");
        // Non-4KiB stride exercises alignment rounding, padding accounting, and extent amplification
        // when direct I/O activates on a direct-capable local filesystem.
        let logical_stride = 5_000usize;
        for req in [DirectIoRequest::DefaultOff, DirectIoRequest::OptIn] {
            let probe_budget = SharedDiskBudget::partition(64 << 20, None, false);
            let probe = NvmeSpillFile::open_with_budget(
                &spill_root,
                100,
                logical_stride,
                None,
                Some(Arc::clone(&probe_budget)),
                req,
            )
            .expect("open probe");
            let aligned_stride = probe.aligned_slot_stride_bytes();
            assert!(aligned_stride >= logical_stride);
            if probe.direct_io_report().active {
                let salign = probe
                    .direct_io_report()
                    .alignment
                    .stride_align_bytes()
                    .expect("active direct I/O stride alignment")
                    as usize;
                assert_eq!(aligned_stride % salign, 0);
            } else {
                assert_eq!(aligned_stride, logical_stride);
            }
            drop(probe);
            assert_eq!(probe_budget.snapshot().honeycomb_used_bytes, 0);

            // Bind two layers to ONE SharedDiskBudget capped at exactly 3 aligned slots.
            let shared_cap = (aligned_stride as u64) * 3;
            let budget = SharedDiskBudget::partition(shared_cap, None, false);
            let mut layer0 = NvmeSpillFile::open_with_budget(
                &spill_root,
                1,
                logical_stride,
                None,
                Some(Arc::clone(&budget)),
                req,
            )
            .expect("open layer0");
            let mut layer1 = NvmeSpillFile::open_with_budget(
                &spill_root,
                2,
                logical_stride,
                None,
                Some(Arc::clone(&budget)),
                req,
            )
            .expect("open layer1");
            assert!(layer0.has_shared_budget());
            assert!(layer1.has_shared_budget());

            let p0 = vec![0x11u8; logical_stride];
            let p1 = vec![0x22u8; logical_stride];
            let p2 = vec![0x33u8; logical_stride - 17];
            let p3 = vec![0x44u8; logical_stride];
            let d0: [u8; 32] = Sha256::digest(&p0).into();
            let d1: [u8; 32] = Sha256::digest(&p1).into();
            let d2: [u8; 32] = Sha256::digest(&p2).into();
            let d3: [u8; 32] = Sha256::digest(&p3).into();
            let c0 = [0xA0u8; 32];
            let c1 = [0xA1u8; 32];
            let c2 = [0xA2u8; 32];
            let c3 = [0xA3u8; 32];

            layer0.write_block(0, c0, 128, &p0, &d0).expect("write b0");
            layer0.write_block(1, c1, 128, &p1, &d1).expect("write b1");
            layer1.write_block(0, c2, 111, &p2, &d2).expect("write b2");
            assert_eq!(budget.snapshot().honeycomb_used_bytes, shared_cap);
            assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, 0);

            // 4th slot across shared budget must fail closed with MemoryPlan without leaking credits.
            assert!(
                matches!(
                    layer1.write_block(1, c3, 128, &p3, &d3),
                    Err(EngError::MemoryPlan(_))
                ),
                "shared budget must block 4th slot across layers"
            );
            assert_eq!(budget.snapshot().honeycomb_used_bytes, shared_cap);
            assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, 0);

            // Physical accounting separates logical payload, aligned extent, and padding.
            let acct1 = layer1.physical_accounting();
            assert_eq!(acct1.logical_payload_bytes, p2.len() as u64);
            assert_eq!(acct1.aligned_extent_bytes, aligned_stride as u64);
            assert_eq!(
                acct1.padding_overhead_bytes,
                (aligned_stride - p2.len()) as u64
            );
            assert_eq!(acct1.reclaimable_bytes, 0);

            // Verified readback matches exact unpadded payload.
            let (vt2, payload2) = layer1.read_block(0, c2).expect("read b2").expect("present");
            assert_eq!(vt2, 111);
            assert_eq!(payload2.kv_rows, p2);

            // Corrupting block 1 on layer0 must fail verification AND purge the corrupt slot,
            // shrinking trailing physical space and returning 1 slot to SharedDiskBudget.
            assert!(layer0.corrupt_slot_for_test(1, c1));
            assert!(layer0.read_block(1, c1).is_err());
            assert!(
                !layer0.contains(1, c1),
                "corrupt slot must be purged on SHA-256 mismatch"
            );
            assert_eq!(
                layer0.physical_file_bytes(),
                aligned_stride as u64,
                "trailing purged slot must shrink slab"
            );
            assert_eq!(
                budget.snapshot().honeycomb_used_bytes,
                (aligned_stride as u64) * 2
            );

            // Now layer1 can admit the 3rd slot without double reservation.
            layer1.write_block(1, c3, 128, &p3, &d3).expect("write b3");
            assert_eq!(budget.snapshot().honeycomb_used_bytes, shared_cap);

            // Failed truncation retains conservative physical accounting until truncate succeeds.
            layer1.set_inject_truncate_failure(true);
            assert!(layer1.remove_chunk(1, c3));
            assert_eq!(
                budget.snapshot().honeycomb_used_bytes,
                shared_cap,
                "failed shrink must retain conservative SharedDiskBudget charge"
            );
            assert_eq!(
                layer1.physical_accounting().reclaimable_bytes,
                aligned_stride as u64
            );
            layer1.set_inject_truncate_failure(false);
            layer1.reconcile_shrink(0);
            assert_eq!(
                budget.snapshot().honeycomb_used_bytes,
                (aligned_stride as u64) * 2
            );

            // Dropping layer0 releases its committed bytes cleanly; failed unlink on layer1
            // conservatively keeps layer1's charge until manual cleanup.
            drop(layer0);
            assert_eq!(
                budget.snapshot().honeycomb_used_bytes,
                aligned_stride as u64
            );
            let leaked_path = layer1.path().to_path_buf();
            layer1.set_inject_unlink_failure(true);
            drop(layer1);
            assert_eq!(
                budget.snapshot().honeycomb_used_bytes,
                aligned_stride as u64,
                "failed unlink must not falsely release SharedDiskBudget bytes"
            );
            let _ = std::fs::remove_file(&leaked_path);
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_rebind_and_shared_budget_slab_aggregation_conservation() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("rebind_spill");
        std::fs::create_dir_all(&root).expect("create root");
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700");
        verify_owner_only_dir(&root, "rebind test").expect("owner dir");

        let solo_budget = SharedDiskBudget::partition(16 << 20, None, false);
        let shared_budget = SharedDiskBudget::partition(32 << 20, Some(16 << 20), true);
        let logical_stride = 4_096usize;

        let mut layer0 = NvmeSpillFile::open_with_budget(
            &root,
            0,
            logical_stride,
            None,
            Some(Arc::clone(&solo_budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("layer0");
        let mut layer1 = NvmeSpillFile::open_with_budget(
            &root,
            1,
            logical_stride,
            None,
            Some(Arc::clone(&shared_budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("layer1");

        let p0 = vec![0x11u8; 3000];
        let p1 = vec![0x22u8; 2500];
        let d0: [u8; 32] = Sha256::digest(&p0).into();
        let d1: [u8; 32] = Sha256::digest(&p1).into();
        layer0.write_block(0, [1u8; 32], 128, &p0, &d0).unwrap();
        layer1.write_block(0, [2u8; 32], 128, &p1, &d1).unwrap();
        assert_eq!(solo_budget.snapshot().honeycomb_used_bytes, 4096);
        assert_eq!(shared_budget.snapshot().honeycomb_used_bytes, 4096);

        // Rebind layer0 onto shared_budget: solo_budget releases its charge and shared_budget
        // aggregates both layers cleanly via `aggregated_honeycomb_slab_accounting`.
        layer0.attach_shared_budget(Arc::clone(&shared_budget));
        assert_eq!(solo_budget.snapshot().honeycomb_used_bytes, 0);
        assert_eq!(solo_budget.aggregated_honeycomb_slab_accounting(), None);
        assert_eq!(shared_budget.snapshot().honeycomb_used_bytes, 8192);

        let agg = shared_budget
            .aggregated_honeycomb_slab_accounting()
            .expect("aggregated across layer0 and layer1");
        assert_eq!(agg.logical_payload_bytes, 5500);
        assert_eq!(agg.aligned_extent_bytes, 8192);
        assert_eq!(agg.padding_overhead_bytes, 8192 - 5500);
        assert_eq!(agg.in_flight_reservation_bytes, 0);

        drop(layer0);
        drop(layer1);
        assert_eq!(shared_budget.snapshot().honeycomb_used_bytes, 0);
        assert_eq!(shared_budget.aggregated_honeycomb_slab_accounting(), None);
    }
    #[cfg(unix)]
    #[test]
    fn unlink_retry_never_removes_a_path_outside_the_spill_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        let outside = dir.path().join("outside.slab");
        std::fs::write(&outside, vec![7u8; 64]).expect("outside slab");
        record_unlink_obligation(&root, &outside, 64).expect("record");
        let _lock = acquire_dir_sweep_lock(&root, "test").expect("lock");
        assert!(
            retry_unlink_obligations(&root, &["fifi-dormant-"]).is_err(),
            "an out-of-directory record must fail closed before cleanup"
        );
        assert!(
            outside.exists(),
            "a ledger record must never select a path outside the spill directory"
        );
        assert!(
            root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
                .exists(),
            "an out-of-scope record is retained, never used for deletion"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unlink_retry_does_not_remove_a_live_locked_slab() {
        use std::os::unix::fs::OpenOptionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let path = root.join("fifi-dormant-live.slab");
        std::fs::write(&path, vec![0u8; 32]).expect("slab");
        record_unlink_obligation(root, &path, 32).expect("record");
        let holder = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .expect("holder");
        rustix::fs::flock(&holder, rustix::fs::FlockOperation::LockExclusive).expect("holder lock");
        let _lock = acquire_dir_sweep_lock(root, "test").expect("lock");
        let (reclaimed, events) = crate::trace::capture_thread_events(|| {
            retry_unlink_obligations(root, &["fifi-dormant-"]).expect("retry")
        });
        assert_eq!(reclaimed, 0);
        assert!(path.exists(), "a slab held by a live owner must survive");
        assert!(
            root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
                .exists(),
            "the obligation stays recorded for the next attempt"
        );
        let reported: Vec<_> = events
            .iter()
            .filter(|event| event.field("operation") == Some("slab_unlink_retry"))
            .collect();
        assert_eq!(reported.len(), 1, "a kept obligation reports itself once");
        assert_eq!(reported[0].field("reason"), Some("live_owner"));
        assert_eq!(reported[0].field("state"), Some("expected"));
        assert_eq!(
            reported[0].field("path"),
            path.to_str(),
            "the report names the slab"
        );
        drop(holder);
        let (reclaimed, events) = crate::trace::capture_thread_events(|| {
            retry_unlink_obligations(root, &["fifi-dormant-"]).expect("retry")
        });
        assert_eq!(reclaimed, 32);
        assert!(!path.exists(), "the unlocked slab is reclaimed");
        assert!(
            events
                .iter()
                .all(|event| event.field("operation") != Some("slab_unlink_retry")),
            "a reclaimed obligation reports nothing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unlink_retry_keeps_an_obligation_without_identity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let path = root.join("fifi-dormant-no-identity.slab");
        std::fs::write(&path, vec![0u8; 32]).expect("slab");
        // An open that could not read its identity records (0, 0); the retry then refuses a path
        // that may have been reused.
        record_unlink_obligation_with_identity(root, &path, 32, (0, 0)).expect("record");
        let _lock = acquire_dir_sweep_lock(root, "test").expect("lock");
        let (reclaimed, events) = crate::trace::capture_thread_events(|| {
            retry_unlink_obligations(root, &["fifi-dormant-"]).expect("retry")
        });
        assert_eq!(reclaimed, 0);
        assert!(
            path.exists(),
            "an obligation without identity never unlinks"
        );
        let reported: Vec<_> = events
            .iter()
            .filter(|event| event.field("operation") == Some("slab_unlink_retry"))
            .collect();
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].field("reason"), Some("identity_unavailable"));
        assert_eq!(reported[0].field("state"), Some("anomaly"));
        assert_eq!(reported[0].field("bytes"), Some("32"));
    }

    #[cfg(unix)]
    #[test]
    fn unlink_retry_reports_a_symlink_at_a_slab_path_as_an_anomaly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let target = root.join("target");
        std::fs::write(&target, vec![0u8; 32]).expect("target");
        let path = root.join("fifi-dormant-link.slab");
        std::os::unix::fs::symlink(&target, &path).expect("symlink");
        record_unlink_obligation_with_identity(root, &path, 32, (0, 0)).expect("record");
        let _lock = acquire_dir_sweep_lock(root, "test").expect("lock");
        let (reclaimed, events) = crate::trace::capture_thread_events(|| {
            retry_unlink_obligations(root, &["fifi-dormant-"]).expect("retry")
        });
        // The no-follow open refuses the link and the obligation stays with the OS error.
        assert_eq!(reclaimed, 0);
        assert!(target.exists(), "the link target is never touched");
        let reported: Vec<_> = events
            .iter()
            .filter(|event| event.field("operation") == Some("slab_unlink_retry"))
            .collect();
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].field("reason"), Some("open_failed"));
        assert_eq!(reported[0].field("state"), Some("anomaly"));
        assert!(
            reported[0]
                .field("error_code")
                .is_some_and(|code| code.contains("os error")),
            "the report carries the OS error: {:?}",
            reported[0].field("error_code")
        );
    }

    #[cfg(unix)]
    #[test]
    fn failed_unlink_charge_is_released_after_the_backing_disappears() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        let budget = SharedDiskBudget::partition(1 << 20, Some(1 << 20), false);
        let path = {
            let mut spill = NvmeSpillFile::open_with_budget(
                &root,
                9,
                4096,
                None,
                Some(budget.clone()),
                DirectIoRequest::DefaultOff,
            )
            .expect("spill");
            spill
                .write_block(0, [1u8; 32], 1, &[0u8; 64], &[2u8; 32])
                .expect("write");
            let path = spill.path().to_path_buf();
            spill.set_inject_unlink_failure(true);
            path
        };
        assert!(path.exists(), "the failed unlink leaves the slab in place");
        let charged = budget.snapshot().honeycomb_used_bytes;
        assert!(charged > 0, "the failed unlink retains its budget charge");
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            charged,
            "the charge stays while the backing is present"
        );
        std::fs::remove_file(&path).expect("external cleanup");
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            0,
            "a later snapshot releases the charge once the backing is gone"
        );
    }
    #[cfg(unix)]
    #[test]
    fn orphan_sweep_sweeps_an_unlocked_replacement_at_a_ledgered_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = root.join("fifi-dormant-reused.slab");
        std::fs::write(&path, vec![1u8; 32]).expect("original");
        record_unlink_obligation(&root, &path, 32).expect("record");
        let moved = root.join("original-backing");
        std::fs::rename(&path, &moved).expect("rename");
        std::fs::write(&path, vec![2u8; 64]).expect("replacement");
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);

        let _first = NvmeSpillFile::open(&root, 1, 4096).expect("first open");
        assert!(
            !path.exists(),
            "an unlocked replacement at a ledgered slab name is an orphan: the sweep removes it"
        );
        assert!(
            moved.exists(),
            "the original backing is not a slab candidate of the sweep"
        );
        assert!(
            ledger.exists(),
            "the entry stays until a retry finds its path absent"
        );
        let _second = NvmeSpillFile::open(&root, 2, 4096).expect("second open");
        assert!(
            !ledger.exists(),
            "the retry drops the entry of an absent path"
        );
    }

    #[cfg(unix)]
    #[test]
    fn orphan_sweep_spares_a_locked_replacement_at_a_ledgered_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = root.join("fifi-dormant-reused.slab");
        std::fs::write(&path, vec![1u8; 32]).expect("original");
        record_unlink_obligation(&root, &path, 32).expect("record");
        let moved = root.join("original-backing");
        std::fs::rename(&path, &moved).expect("rename");
        std::fs::write(&path, vec![2u8; 64]).expect("replacement");
        let live = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open the replacement");
        rustix::fs::flock(&live, rustix::fs::FlockOperation::NonBlockingLockExclusive)
            .expect("the live owner holds the replacement");
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);

        let _first = NvmeSpillFile::open(&root, 1, 4096).expect("first open");
        let _second = NvmeSpillFile::open(&root, 2, 4096).expect("second open");
        assert!(
            path.exists(),
            "a live replacement holds its flock and survives both sweeps"
        );
        assert!(
            moved.exists(),
            "the original backing is not unlinked by the orphan sweep"
        );
        assert!(
            ledger.exists(),
            "the entry stays on the ledger while the replacement lives"
        );
    }

    #[cfg(unix)]
    #[test]
    fn orphan_sweep_sweeps_an_obligation_without_identity_once_orphaned() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = root.join("fifi-dormant-no-identity.slab");
        std::fs::write(&path, vec![0u8; 32]).expect("slab");
        record_unlink_obligation_with_identity(&root, &path, 32, (0, 0)).expect("record");
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);

        let _first = NvmeSpillFile::open(&root, 1, 4096).expect("first open");
        assert!(
            ledger.exists(),
            "the retry refuses the entry, and the sweep removes the slab"
        );
        assert!(
            !path.exists(),
            "the sweep removes the free slab of an identity-less obligation as an orphan"
        );
        let _second = NvmeSpillFile::open(&root, 2, 4096).expect("second open");
        assert!(!ledger.exists(), "the entry drops when its path is absent");
    }

    #[cfg(unix)]
    #[test]
    fn drop_does_not_unlink_a_replacement_at_the_original_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = {
            let spill = NvmeSpillFile::open(&root, 3, 4096).expect("spill");
            let path = spill.path().to_path_buf();
            let original = root.join("original-backing");
            std::fs::rename(&path, &original).expect("move original");
            std::fs::write(&path, vec![2u8; 64]).expect("replacement");
            path
        };
        assert!(
            path.exists(),
            "drop must not unlink a replacement at the original slab name"
        );
        assert!(
            root.join("original-backing").exists(),
            "the original backing is left in place"
        );
        assert!(
            root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
                .exists(),
            "the obligation is recorded with the open-time identity"
        );
    }

    #[cfg(unix)]
    #[test]
    fn interleaved_store_sweep_judges_only_its_own_prefixes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = root.join("fifi-dormant-shared.slab");
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);
        std::fs::write(&path, vec![1u8; 16]).expect("original");
        record_unlink_obligation(&root, &path, 16).expect("record");
        std::fs::rename(&path, root.join("original-backing")).expect("move original");
        std::fs::write(&path, vec![2u8; 32]).expect("replacement");

        {
            let _park =
                crate::family::session_park::FreelistSpillStore::open(&root, 1024, Some(1024))
                    .expect("freelist store");
        }
        assert!(
            path.exists(),
            "another prefix's store is no judge of a dormant slab path"
        );
        assert!(
            ledger.exists(),
            "another prefix's sweep leaves the dormant entry untouched"
        );
        let _dormant = NvmeSpillFile::open(&root, 4, 4096).expect("dormant store");
        assert!(
            !path.exists(),
            "the owning prefix's sweep removes the free replacement as an orphan"
        );
        assert!(
            ledger.exists(),
            "the entry drops at the next retry of the owning prefix"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unresolved_ledger_staging_fails_closed_before_cleanup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let staging = root
            .join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
            .with_extension("tmp");
        std::fs::write(&staging, b"interrupted publication").expect("staging");
        let slab = root.join("fifi-dormant-live.slab");
        std::fs::write(&slab, vec![3u8; 16]).expect("slab");

        let err = match NvmeSpillFile::open(&root, 5, 4096) {
            Ok(_) => panic!("an unresolved ledger publication must fail closed"),
            Err(err) => err,
        };
        assert!(
            err.describe().contains("unresolved staging"),
            "unexpected error: {}",
            err.describe()
        );
        assert_eq!(
            std::fs::read(&staging).expect("staging still readable"),
            b"interrupted publication",
            "staging is never truncated"
        );
        assert!(slab.exists(), "cleanup did not run before the refusal");
    }
    #[cfg(unix)]
    #[test]
    fn renamed_spill_directory_with_stale_ledger_fails_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        std::fs::create_dir_all(&root).expect("spill dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("owner-only spill dir");
        }
        let path = root.join("fifi-dormant-rename.slab");
        std::fs::write(&path, vec![1u8; 16]).expect("original");
        record_unlink_obligation(&root, &path, 16).expect("record");
        std::fs::rename(&path, root.join("original-backing")).expect("move original");
        std::fs::write(&path, vec![2u8; 32]).expect("replacement");
        let moved = dir.path().join("moved");
        std::fs::rename(&root, &moved).expect("move directory");

        let err = match NvmeSpillFile::open(&moved, 6, 4096) {
            Ok(_) => panic!("a stale ledger must fail closed after a directory rename"),
            Err(err) => err,
        };
        assert!(
            err.describe().contains("outside"),
            "unexpected error: {}",
            err.describe()
        );
        assert!(
            moved.join("fifi-dormant-rename.slab").exists(),
            "the replacement is not swept under a stale ledger"
        );
        assert!(
            moved
                .join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE)
                .exists(),
            "the stale ledger is retained for inspection"
        );
    }

    #[cfg(unix)]
    #[test]
    fn clear_unlink_obligation_removes_empty_ledger_and_refuses_staging() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let slab = root.join("fifi-dormant-clear.slab");
        std::fs::write(&slab, vec![1u8; 16]).expect("slab");
        let meta = std::fs::symlink_metadata(&slab).expect("meta");
        let id = (meta.dev(), meta.ino());
        record_unlink_obligation_with_identity(root, &slab, 16, id).expect("record");
        let ledger = root.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);
        assert!(ledger.exists(), "ledger created");

        clear_unlink_obligation(root, &slab, id).expect("clear");
        assert!(!ledger.exists(), "empty ledger file is removed after clear");

        let staging = ledger.with_extension("tmp");
        std::fs::write(&staging, b"pending").expect("staging");
        assert!(
            clear_unlink_obligation(root, &slab, id).is_err(),
            "clear must refuse while unresolved staging exists"
        );
        assert_eq!(std::fs::read(&staging).expect("read staging"), b"pending");
    }

    #[test]
    fn remove_file_if_identity_with_handle_checks_open_handle_and_leaves_replacement() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let slab = root.join("fifi-dormant-handle.slab");
        let file_a = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&slab)
            .expect("open slab");
        let meta_a = file_a.metadata().expect("meta a");
        let id_a = (meta_a.dev(), meta_a.ino());

        let wrong_id = (id_a.0, id_a.1.wrapping_add(1));
        assert!(
            !remove_file_if_identity_with_handle(&slab, Some(&file_a), wrong_id),
            "mismatched held handle identity must refuse removal"
        );
        assert!(slab.exists(), "original stays intact on identity mismatch");

        let aside = root.join("moved-aside.slab");
        std::fs::rename(&slab, &aside).expect("rename aside");
        std::fs::write(&slab, b"replacement").expect("write replacement");
        assert!(
            !remove_file_if_identity_with_handle(&slab, Some(&file_a), id_a),
            "replacement path must not be removed when handle points elsewhere"
        );
        assert_eq!(
            std::fs::read(&slab).expect("replacement intact"),
            b"replacement"
        );

        assert!(
            remove_file_if_identity_with_handle(&aside, Some(&file_a), id_a),
            "matching held handle removes its own path cleanly"
        );
        assert!(!aside.exists(), "matching path is unlinked");
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_reader_fenced_slots_defer_overwrite_remove_truncate_and_reset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        let ledger = Arc::new(
            crate::family::mem::resource_ledger::ResourceLedger::discrete(8 << 30, 16 << 30),
        );
        let budget = SharedDiskBudget::shared_for_test(64 << 20);
        budget.attach_resource_ledger(&ledger);
        let stride = 8192usize;
        let max_bytes = (stride * 2) as u64;
        let mut spill = NvmeSpillFile::open_with_budget(
            &root,
            7,
            stride,
            Some(max_bytes),
            Some(Arc::clone(&budget)),
            DirectIoRequest::ForceBuffered,
        )
        .expect("open spill");
        let aligned_stride = spill.aligned_slot_stride_bytes();
        let make_block = |tag: u8| -> (ChunkId, Vec<u8>, [u8; 32]) {
            let mut cid = [0u8; 32];
            cid[0] = tag;
            cid[31] = tag.wrapping_mul(3);
            let buf = vec![tag; stride];
            let digest: [u8; 32] = Sha256::digest(&buf).into();
            (cid, buf, digest)
        };
        let (cid0, buf0, dig0) = make_block(11);
        let (cid1, buf1, dig1) = make_block(22);
        let (cid2, buf2, dig2) = make_block(33);

        spill
            .write_chunk(0, cid0, 128, &buf0, &dig0)
            .expect("write cid0");
        spill
            .write_chunk(1, cid1, 128, &buf1, &dig1)
            .expect("write cid1");
        assert_eq!(spill.physical_file_bytes(), (aligned_stride * 2) as u64);

        // Hold an active reader fence on `cid1` while `remove_chunk`, `remove_block`, and `reset`
        // attempt to retire/truncate slot 1: the slot must stay deferred and backed on disk.
        let fence1 = budget.acquire_reader_fence(SharedDiskResource::HoneycombChunk(cid1));
        assert!(spill.remove_chunk(1, cid1));
        assert_eq!(spill.deferred_fenced_slot_count(), 1);
        assert_eq!(spill.physical_file_bytes(), (aligned_stride * 2) as u64);
        assert_eq!(spill.physical_accounting().reclaimable_bytes, 0);
        assert_eq!(spill.remaining_free_slots(), Some(0));

        // Full capacity + fenced slot: overwriting `cid0` works unfenced? `cid0` still lives at
        // slot 0 while fenced slot 1 blocks fresh-slot writes until its reader fence drops.
        let err = spill
            .write_chunk(2, cid2, 128, &buf2, &dig2)
            .expect_err("fenced slot must not be overwritten before fence release");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // Overwrite `block 0` while `cid0` ALSO holds a reader fence when spare capacity is gone
        // fails closed rather than clobbering `cid0` in place.
        let fence0 = budget.acquire_reader_fence(SharedDiskResource::HoneycombChunk(cid0));
        let err = spill
            .write_block(0, cid2, 128, &buf2, &dig2)
            .expect_err("in-place overwrite must refuse fenced chunk");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // `reset()` while fences are held removes keys cleanly but refuses to truncate live slots.
        spill.reset().expect("reset while reader fences active");
        assert_eq!(spill.deferred_fenced_slot_count(), 2);
        assert_eq!(spill.physical_file_bytes(), (aligned_stride * 2) as u64);
        assert!(
            std::fs::metadata(spill.path()).expect("meta").len() >= (aligned_stride * 2) as u64
        );

        drop(fence0);
        spill.reclaim_deferred();
        // Slot 0 freed inside free_slots, while trailing slot 1 stays fenced -> still 2 slots.
        assert_eq!(spill.deferred_fenced_slot_count(), 1);
        assert_eq!(spill.physical_file_bytes(), (aligned_stride * 2) as u64);

        drop(fence1);
        spill.reclaim_deferred();
        assert_eq!(spill.deferred_fenced_slot_count(), 0);
        assert_eq!(spill.physical_file_bytes(), 0);
        assert_eq!(std::fs::metadata(spill.path()).expect("meta").len(), 0);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    crate::family::mem::resource_ledger::PhysicalMemoryDomain::LocalNvme,
                    crate::family::mem::resource_ledger::ResourceCategory::SessionState,
                )
                .backed_bytes,
            0
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_zero_copy_batch_shares_run_buffer_and_auto_recycles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("spill");
        let budget = SharedDiskBudget::shared_for_test(64 << 20);
        let stride = 8192usize;
        let mut spill = NvmeSpillFile::open_with_budget(
            &root,
            7,
            stride,
            None,
            Some(budget),
            DirectIoRequest::ForceBuffered,
        )
        .expect("open spill");
        let p0 = vec![0x41u8; stride];
        let p1 = vec![0x42u8; stride];
        let d0: [u8; 32] = Sha256::digest(&p0).into();
        let d1: [u8; 32] = Sha256::digest(&p1).into();
        let c0 = [0x11u8; 32];
        let c1 = [0x22u8; 32];
        spill.write_block(0, c0, 128, &p0, &d0).expect("write 0");
        spill.write_block(1, c1, 128, &p1, &d1).expect("write 1");

        let batch = spill
            .read_blocks_batch_zero_copy(&[(0, c0), (1, c1)])
            .expect("zero copy batch");
        assert_eq!(batch.len(), 2);
        match (&batch[0].2, &batch[1].2) {
            (
                crate::family::session_park::VerifiedBlockBytes::SlabSlice { run: r0, .. },
                crate::family::session_park::VerifiedBlockBytes::SlabSlice { run: r1, .. },
            ) => {
                assert!(
                    Arc::ptr_eq(r0, r1),
                    "blocks in same coalesced run must share one SlabRunBuffer"
                );
            }
            other => panic!("expected SlabSlice variants, got {other:?}"),
        }
        assert_eq!(batch[0].2.as_slice(), p0.as_slice());
        assert_eq!(batch[1].2.as_slice(), p1.as_slice());
        assert_eq!(
            spill
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            0
        );
        drop(batch);
        let ptr0 = {
            let pool = spill
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            assert_eq!(pool.len(), 1);
            pool[0].as_ptr() as usize
        };
        let batch2 = spill
            .read_blocks_batch_zero_copy(&[(0, c0), (1, c1)])
            .expect("second zero copy batch");
        assert_eq!(batch2[0].2.as_slice(), p0.as_slice());
        drop(batch2);
        let pool = spill
            .read_recycle_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].as_ptr() as usize, ptr0);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests {
    use super::*;
    use crate::kernels::cuda::device_present;
    use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
    use crate::kernels::cuda::resident::sparse_decode::{
        SparseDecodeData, SparseDecodeShape, status_refused,
    };
    use crate::kernels::cuda::resident::sparse_score::{SparseScoreData, SparseScoreShape};
    use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
    use crate::kernels::cuda::resident::sparse_topk::{SparseTopkData, SparseTopkShape};
    use crate::kernels::cuda::resident::step_params::{OFFSET_POS, OFFSET_STATUS, StepParams};
    use crate::sched::dormant_recall::{BlockResidency, DormantBlockConfig};

    struct SplitRng(u64);

    impl SplitRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn signed(&mut self) -> f32 {
            let unit = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn le_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn from_le_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn normalize(v: &mut [f32]) {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = (1.0 / norm) as f32;
            for x in v.iter_mut() {
                *x *= inv;
            }
        }
    }

    fn orthonormal_basis(heads_kv: usize, rank: usize, head_dim: usize) -> Vec<f32> {
        let mut rng = SplitRng::new(0x5eed_ba51_5002);
        let mut basis = vec![0.0_f32; heads_kv * rank * head_dim];
        for h in 0..heads_kv {
            let head_off = h * rank * head_dim;
            for r in 0..rank {
                let mut row: Vec<f64> = (0..head_dim).map(|_| f64::from(rng.signed())).collect();
                for prev in 0..r {
                    let prev_slice =
                        &basis[head_off + prev * head_dim..head_off + (prev + 1) * head_dim];
                    let dot: f64 = row
                        .iter()
                        .zip(prev_slice)
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum();
                    for (a, &b) in row.iter_mut().zip(prev_slice) {
                        *a -= dot * f64::from(b);
                    }
                }
                let norm = row.iter().map(|&a| a * a).sum::<f64>().sqrt();
                let dst = &mut basis[head_off + r * head_dim..head_off + (r + 1) * head_dim];
                for (d, &a) in dst.iter_mut().zip(&row) {
                    *d = (a / norm) as f32;
                }
            }
        }
        basis
    }

    fn topic_vector(
        basis: &[f32],
        kvh: usize,
        rank: usize,
        head_dim: usize,
        r0: usize,
        r1: usize,
    ) -> Vec<f32> {
        let head_off = kvh * rank * head_dim;
        let mut out = vec![0.0_f32; head_dim];
        for d in 0..head_dim {
            out[d] = 0.8 * basis[head_off + r0 * head_dim + d]
                + 0.6 * basis[head_off + r1 * head_dim + d];
        }
        normalize(&mut out);
        out
    }

    fn make_query(
        dirs: &[Vec<f32>],
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        q_norm: f32,
        seed: u64,
    ) -> Vec<f32> {
        let mut qrng = SplitRng::new(seed);
        let group = heads_q / heads_kv;
        let mut q = vec![0.0_f32; heads_q * head_dim];
        for h in 0..heads_q {
            let kvh = h / group;
            let dst = &mut q[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] = dirs[kvh][d] + 0.04 * qrng.signed();
            }
            normalize(dst);
            for slot in dst.iter_mut() {
                *slot *= q_norm;
            }
        }
        q
    }

    fn chunk_id_of(block: usize) -> ChunkId {
        let mut id = [0u8; 32];
        id[..8].copy_from_slice(&(block as u64).to_le_bytes());
        id[8] = 0x5D;
        id
    }

    #[test]
    fn dormant_stage_evicts_zeros_and_recalls_bit_exact_sparse_decode() {
        if !device_present(
            "dormant_stage::dormant_stage_evicts_zeros_and_recalls_bit_exact_sparse_decode",
        ) {
            return;
        }
        const N: usize = 4_096;
        const HEADS_Q: usize = 16;
        const HEADS_KV: usize = 2;
        const HEAD_DIM: usize = 256;
        const RANK: usize = 16;
        const SINK: usize = 4;
        const RECENT: usize = 64;
        const BLOCK_TOKENS: usize = 128;
        const NEEDLE_BLOCK: usize = 8;
        const CHUNK_ROWS: usize = 1_024;
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        let basis = orthonormal_basis(HEADS_KV, RANK, HEAD_DIM);
        let mut rng = SplitRng::new(0x2468_1357_abcd_0008);
        let mut k_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut v_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut needle_dirs = Vec::with_capacity(HEADS_KV);
        let mut recent_topic_dirs = Vec::with_capacity(HEADS_KV);
        for kvh in 0..HEADS_KV {
            needle_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 12, 13));
            recent_topic_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 10, 11));
        }

        for pos in 0..N {
            let block = pos / BLOCK_TOKENS;
            for kvh in 0..HEADS_KV {
                let (signal, sig_weight, v_tag) = if block == NEEDLE_BLOCK {
                    (&needle_dirs[kvh], 0.94_f32, 1.5_f32)
                } else if block >= 28 {
                    let w = if block >= 30 { 0.94_f32 } else { 0.78_f32 };
                    (&recent_topic_dirs[kvh], w, -1.2_f32)
                } else {
                    let topic = block % 5;
                    let r0 = (topic * 2) % 10;
                    let r1 = (r0 + 1) % 10;
                    let tmp = topic_vector(&basis, kvh, RANK, HEAD_DIM, r0, r1);
                    let noise_weight = (1.0 - 0.84_f32 * 0.84_f32).sqrt();
                    let mut noise = vec![0.0_f32; HEAD_DIM];
                    for n in &mut noise {
                        *n = rng.signed();
                    }
                    normalize(&mut noise);
                    let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        row[d] = 0.84 * tmp[d] + noise_weight * noise[d];
                    }
                    normalize(row);
                    let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for (d, slot) in vrow.iter_mut().enumerate() {
                        let phase = ((topic + 1) as f32) * 0.15 + (d as f32) * 0.03;
                        *slot = 0.3 * phase.sin() + 0.05 * rng.signed();
                    }
                    continue;
                };

                let noise_weight = (1.0 - sig_weight * sig_weight).sqrt();
                let mut noise = vec![0.0_f32; HEAD_DIM];
                for n in &mut noise {
                    *n = rng.signed();
                }
                normalize(&mut noise);
                let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for d in 0..HEAD_DIM {
                    row[d] = sig_weight * signal[d] + noise_weight * noise[d];
                }
                normalize(row);
                let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for (d, slot) in vrow.iter_mut().enumerate() {
                    let sign = if d % 2 == 0 { 1.0 } else { -1.0 };
                    *slot = v_tag * sign * (0.25 + ((d % 16) as f32) * 0.02) + 0.04 * rng.signed();
                }
            }
        }

        let needle_q = make_query(
            &needle_dirs,
            HEADS_Q,
            HEADS_KV,
            HEAD_DIM,
            192.0,
            0xaaaa_0008,
        );
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");

        let code_bytes = HEADS_KV * N * HEAD_DIM;
        let scale_bytes = HEADS_KV * N * (HEAD_DIM / 32) * 2;
        let sketch_bytes = HEADS_KV * N * RANK * 2;
        let score_bytes = HEADS_KV * N * 4;
        let chunk_f32_bytes = CHUNK_ROWS * HEADS_KV * HEAD_DIM * 4;
        let q_bytes = HEADS_Q * HEAD_DIM * 4;

        let k_codes = ctx.allocate(code_bytes).unwrap();
        let k_scales = ctx.allocate(scale_bytes).unwrap();
        let v_codes = ctx.allocate(code_bytes).unwrap();
        let v_scales = ctx.allocate(scale_bytes).unwrap();
        let sketch = ctx.allocate(sketch_bytes).unwrap();
        let scores = ctx.allocate(score_bytes).unwrap();
        let k_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let v_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let basis_buf = ctx.upload(&le_f32(&basis)).unwrap();
        let q_buf = ctx.allocate(q_bytes).unwrap();
        let out_sparse_buf = ctx.allocate(q_bytes).unwrap();
        let indices_buf = ctx.allocate(HEADS_KV * (1024 + SINK + RECENT) * 4).unwrap();
        let counts_buf = ctx.allocate(HEADS_KV * 4).unwrap();
        let params_buf = ctx
            .allocate(crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES)
            .unwrap();
        let step_params = StepParams::new(0, (N - 1) as i32).unwrap();

        for pos0 in (0..N).step_by(CHUNK_ROWS) {
            let elem_off = pos0 * HEADS_KV * HEAD_DIM;
            let elem_len = CHUNK_ROWS * HEADS_KV * HEAD_DIM;
            k_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&k_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            v_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&v_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            ctx.kv8_chunk(
                &compute_stream,
                Kv8Shape::linear(CHUNK_ROWS, HEADS_KV, HEAD_DIM, N, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    v: v_stage.range(0, chunk_f32_bytes).unwrap(),
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
            ctx.sparse_sketch_chunk(
                &compute_stream,
                SparseSketchShape {
                    rows: CHUNK_ROWS,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                },
                SparseSketchData {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
        }
        compute_stream.synchronize().unwrap();

        let policy = AdaptiveTopkPolicy {
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.95,
            block_tokens: BLOCK_TOKENS,
            sink: SINK,
            recent: RECENT,
        };
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: HEADS_KV as u64,
                head_dim: HEAD_DIM as u64,
            },
            N,
            BLOCK_TOKENS,
        )
        .unwrap();
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: BLOCK_TOKENS,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 8,
            high_watermark_blocks: 12,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::new(&ctx, tracker, layout, 32 * 1024 * 1024, 1).unwrap();
        let planes = [&k_codes, &k_scales, &v_codes, &v_scales];

        let run_score = |query: &[f32]| -> Vec<f32> {
            q_buf.write_at(&compute_stream, 0, &le_f32(query)).unwrap();
            params_buf
                .write_at(&compute_stream, 0, &step_params.to_bytes())
                .unwrap();
            scores.zero_at(&compute_stream, 0, score_bytes).unwrap();
            ctx.sparse_score(
                &compute_stream,
                SparseScoreShape {
                    n_q_head: HEADS_Q,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                    sink: SINK,
                    recent: RECENT,
                    scale,
                },
                SparseScoreData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                    scores: scores.range(0, score_bytes).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            compute_stream.synchronize().unwrap();
            let mut host_bytes = vec![0u8; score_bytes];
            scores.read_at(&compute_stream, 0, &mut host_bytes).unwrap();
            from_le_f32(&host_bytes)
        };

        let run_topk_and_decode = |top_k: usize| -> Vec<f32> {
            let row = top_k + SINK + RECENT;
            let topk_shape = SparseTopkShape {
                n_kv_head: HEADS_KV,
                cells: N,
                top_k,
                sink: SINK,
                recent: RECENT,
            };
            ctx.sparse_topk(
                &compute_stream,
                topk_shape,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            ctx.sparse_decode(
                &compute_stream,
                SparseDecodeShape {
                    n_kv_head: HEADS_KV,
                    n_head: HEADS_Q,
                    head_dim: HEAD_DIM,
                    cells: N,
                    row,
                    scale,
                },
                SparseDecodeData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                    out: out_sparse_buf.range(0, q_bytes).unwrap(),
                    proj: None,
                    status: params_buf.range(OFFSET_STATUS, 4).unwrap(),
                },
            )
            .unwrap();
            compute_stream.synchronize().unwrap();
            let mut status_bytes = [0u8; 4];
            params_buf
                .read_at(&compute_stream, OFFSET_STATUS, &mut status_bytes)
                .unwrap();
            assert!(!status_refused(u32::from_le_bytes(status_bytes)));
            let mut out_bytes = vec![0u8; q_bytes];
            out_sparse_buf
                .read_at(&compute_stream, 0, &mut out_bytes)
                .unwrap();
            from_le_f32(&out_bytes)
        };

        // 1. Capture baseline sparse decode on needle query before eviction.
        let baseline_scores = run_score(&needle_q);
        let baseline_sel = policy.select(&baseline_scores, HEADS_KV, N, N).unwrap();
        assert_eq!(baseline_sel.chosen_top_k, 128);
        assert!(baseline_sel.captured_candidate_mass > 0.99);
        assert_eq!(baseline_sel.selected_blocks, vec![NEEDLE_BLOCK]);
        let baseline_out = run_topk_and_decode(baseline_sel.chosen_top_k);

        // 2. Drive tracker + stage through a recent-only lull so block 8 demotes and is zeroed.
        for step in 0..8usize {
            let topic_q = make_query(
                &recent_topic_dirs,
                HEADS_Q,
                HEADS_KV,
                HEAD_DIM,
                192.0,
                0xcafe_0000 + step as u64,
            );
            let step_scores = run_score(&topic_q);
            let sel = policy.select(&step_scores, HEADS_KV, N, N).unwrap();
            let plan = stage
                .tracker_mut()
                .observe_and_plan(N, &sel.per_block_mass, &sel.selected_blocks, chunk_id_of)
                .unwrap();
            stage
                .execute_plan(&ctx, &compute_stream, &planes, N, &plan, true, false)
                .unwrap();
        }
        assert_eq!(
            stage.tracker().residency(NEEDLE_BLOCK),
            Some(BlockResidency::CappedStub {
                chunk_id: chunk_id_of(NEEDLE_BLOCK),
            })
        );

        // 3. Running sparse_decode on needle query BEFORE recall must observe zeroed VRAM.
        let needle_scores = run_score(&needle_q);
        let needle_sel = policy.select(&needle_scores, HEADS_KV, N, N).unwrap();
        assert_eq!(needle_sel.chosen_top_k, 128);
        assert_eq!(needle_sel.selected_blocks, vec![NEEDLE_BLOCK]);
        let zeroed_out = run_topk_and_decode(needle_sel.chosen_top_k);
        let zeroed_diff = zeroed_out
            .iter()
            .zip(&baseline_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            zeroed_diff > 0.05,
            "expected zeroed device block to corrupt decode output before recall, got max_abs_diff={zeroed_diff}"
        );

        // 4. Observe, recall via DormantRecallStage, and verify bit-exact equality with baseline.
        let recall_plan = stage
            .tracker_mut()
            .observe_and_plan(
                N,
                &needle_sel.per_block_mass,
                &needle_sel.selected_blocks,
                chunk_id_of,
            )
            .unwrap();
        let promoted_blocks: Vec<usize> = recall_plan.promotions.iter().map(|&(b, _)| b).collect();
        assert_eq!(promoted_blocks, vec![NEEDLE_BLOCK]);
        assert!(recall_plan.stall_for_recall);

        let stats = stage
            .execute_plan(&ctx, &compute_stream, &planes, N, &recall_plan, true, false)
            .unwrap();
        assert_eq!(stats.promoted_blocks, 1);
        assert_eq!(
            stats.recalled_bytes,
            stage.layout().block_payload_bytes(BLOCK_TOKENS).unwrap()
        );
        assert!(stats.stalled);

        let restored_out = run_topk_and_decode(needle_sel.chosen_top_k);
        let restored_diff = restored_out
            .iter()
            .zip(&baseline_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(restored_diff, 0.0, "recalled decode must match baseline");
        assert_eq!(restored_out, baseline_out);
    }

    #[test]
    fn dormant_stage_four_tier_peer_park_nvme_roundtrip_bit_exact() {
        if !device_present(
            "dormant_stage::dormant_stage_four_tier_peer_park_nvme_roundtrip_bit_exact",
        ) {
            return;
        }
        const N: usize = 4_096;
        const HEADS_Q: usize = 16;
        const HEADS_KV: usize = 2;
        const HEAD_DIM: usize = 256;
        const RANK: usize = 16;
        const SINK: usize = 4;
        const RECENT: usize = 64;
        const BLOCK_TOKENS: usize = 128;
        const CHUNK_ROWS: usize = 1_024;
        const NEEDLE_BLOCKS: [usize; 3] = [4, 6, 8];
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        let basis = orthonormal_basis(HEADS_KV, RANK, HEAD_DIM);
        let mut rng = SplitRng::new(0x1357_2468_abcd_0042);
        let mut k_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut v_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut needle_dirs = Vec::with_capacity(HEADS_KV);
        for kvh in 0..HEADS_KV {
            needle_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 12, 13));
        }

        for pos in 0..N {
            let block = pos / BLOCK_TOKENS;
            for kvh in 0..HEADS_KV {
                let is_needle = NEEDLE_BLOCKS.contains(&block);
                let topic = block % 5;
                let r0 = (topic * 2) % 10;
                let r1 = (r0 + 1) % 10;
                let bg_dir = topic_vector(&basis, kvh, RANK, HEAD_DIM, r0, r1);
                let (signal, sig_weight) = if is_needle {
                    (&needle_dirs[kvh], 0.94_f32)
                } else {
                    (&bg_dir, 0.84_f32)
                };
                let noise_weight = (1.0 - sig_weight * sig_weight).sqrt();
                let mut noise = vec![0.0_f32; HEAD_DIM];
                for n in &mut noise {
                    *n = rng.signed();
                }
                normalize(&mut noise);
                let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for d in 0..HEAD_DIM {
                    row[d] = sig_weight * signal[d] + noise_weight * noise[d];
                }
                normalize(row);
                let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                let v_tag = if is_needle { 1.4_f32 } else { 0.3_f32 };
                for (d, slot) in vrow.iter_mut().enumerate() {
                    let sign = if d % 2 == 0 { 1.0 } else { -1.0 };
                    *slot = v_tag * sign * (0.2 + ((d % 16) as f32) * 0.02) + 0.04 * rng.signed();
                }
            }
        }

        let needle_q = make_query(
            &needle_dirs,
            HEADS_Q,
            HEADS_KV,
            HEAD_DIM,
            192.0,
            0xbbbb_0042,
        );
        let ctx = CudaContext::new().expect("cuda context");
        let peer_ctx = Rc::new(CudaContext::peer_storage_on(0).expect("loopback peer ctx"));
        let compute_stream = ctx.stream().expect("compute stream");

        let code_bytes = HEADS_KV * N * HEAD_DIM;
        let scale_bytes = HEADS_KV * N * (HEAD_DIM / 32) * 2;
        let scales_offset = code_bytes;
        let sketch_bytes = HEADS_KV * N * RANK * 2;
        let score_bytes = HEADS_KV * N * 4;
        let chunk_f32_bytes = CHUNK_ROWS * HEADS_KV * HEAD_DIM * 4;
        let q_bytes = HEADS_Q * HEAD_DIM * 4;
        const TOP_K: usize = 384;

        // Shared K/V buffers matching LoopStep layout: codes at 0.., fp16 scales at scales_offset..
        let k_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let v_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let sketch = ctx.allocate(sketch_bytes).unwrap();
        let scores = ctx.allocate(score_bytes).unwrap();
        let k_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let v_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let basis_buf = ctx.upload(&le_f32(&basis)).unwrap();
        let q_buf = ctx.allocate(q_bytes).unwrap();
        let out_sparse_buf = ctx.allocate(q_bytes).unwrap();
        let indices_buf = ctx
            .allocate(HEADS_KV * (TOP_K + SINK + RECENT) * 4)
            .unwrap();
        let counts_buf = ctx.allocate(HEADS_KV * 4).unwrap();
        let params_buf = ctx
            .allocate(crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES)
            .unwrap();
        let step_params = StepParams::new(0, (N - 1) as i32).unwrap();

        for pos0 in (0..N).step_by(CHUNK_ROWS) {
            let elem_off = pos0 * HEADS_KV * HEAD_DIM;
            let elem_len = CHUNK_ROWS * HEADS_KV * HEAD_DIM;
            k_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&k_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            v_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&v_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            ctx.kv8_chunk(
                &compute_stream,
                Kv8Shape::linear(CHUNK_ROWS, HEADS_KV, HEAD_DIM, N, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    v: v_stage.range(0, chunk_f32_bytes).unwrap(),
                    k_codes: k_buf.range(0, code_bytes).unwrap(),
                    k_scales: k_buf.range(scales_offset, scale_bytes).unwrap(),
                    v_codes: v_buf.range(0, code_bytes).unwrap(),
                    v_scales: v_buf.range(scales_offset, scale_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
            ctx.sparse_sketch_chunk(
                &compute_stream,
                SparseSketchShape {
                    rows: CHUNK_ROWS,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                },
                SparseSketchData {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
        }
        compute_stream.synchronize().unwrap();

        let run_decode = || -> Vec<f32> {
            q_buf
                .write_at(&compute_stream, 0, &le_f32(&needle_q))
                .unwrap();
            params_buf
                .write_at(&compute_stream, 0, &step_params.to_bytes())
                .unwrap();
            scores.zero_at(&compute_stream, 0, score_bytes).unwrap();
            ctx.sparse_score(
                &compute_stream,
                SparseScoreShape {
                    n_q_head: HEADS_Q,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                    sink: SINK,
                    recent: RECENT,
                    scale,
                },
                SparseScoreData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                    scores: scores.range(0, score_bytes).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            let topk_shape = SparseTopkShape {
                n_kv_head: HEADS_KV,
                cells: N,
                top_k: TOP_K,
                sink: SINK,
                recent: RECENT,
            };
            ctx.sparse_topk(
                &compute_stream,
                topk_shape,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            ctx.sparse_decode(
                &compute_stream,
                SparseDecodeShape {
                    n_kv_head: HEADS_KV,
                    n_head: HEADS_Q,
                    head_dim: HEAD_DIM,
                    cells: N,
                    row: TOP_K + SINK + RECENT,
                    scale,
                },
                SparseDecodeData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    k_codes: k_buf.range(0, code_bytes).unwrap(),
                    k_scales: k_buf.range(scales_offset, scale_bytes).unwrap(),
                    v_codes: v_buf.range(0, code_bytes).unwrap(),
                    v_scales: v_buf.range(scales_offset, scale_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                    out: out_sparse_buf.range(0, q_bytes).unwrap(),
                    proj: None,
                    status: params_buf.range(OFFSET_STATUS, 4).unwrap(),
                },
            )
            .unwrap();
            compute_stream.synchronize().unwrap();
            let mut status_bytes = [0u8; 4];
            params_buf
                .read_at(&compute_stream, OFFSET_STATUS, &mut status_bytes)
                .unwrap();
            assert!(!status_refused(u32::from_le_bytes(status_bytes)));
            let mut out_bytes = vec![0u8; q_bytes];
            out_sparse_buf
                .read_at(&compute_stream, 0, &mut out_bytes)
                .unwrap();
            from_le_f32(&out_bytes)
        };

        let baseline_out = run_decode();

        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: HEADS_KV as u64,
                head_dim: HEAD_DIM as u64,
            },
            N,
            BLOCK_TOKENS,
        )
        .unwrap();
        let block_bytes = layout.block_payload_bytes(BLOCK_TOKENS).unwrap();
        let sample_key = block_park_key(11, 0, chunk_id_of(0), &layout, BLOCK_TOKENS).unwrap();
        let entry_charge = sample_key.byte_len() + 32 + (block_bytes as u64);
        // Exact 2-block ParkStore budget: holds 2 blocks, spills 3rd to NvmeSpillFile.
        let park_budget = entry_charge * 2 + 64;

        let nvme_dir = tempfile::tempdir().unwrap();
        let nvme_spill = nvme_dir.path().join("spill");
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: BLOCK_TOKENS,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 8,
            high_watermark_blocks: 12,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage = DormantRecallStage::new_with_spill(
            &ctx,
            tracker,
            layout.clone(),
            park_budget,
            Some(&nvme_spill),
            11,
        )
        .unwrap();
        let peer_tier = PeerKvTier::with_slots_loopback(&ctx, &peer_ctx, layout, 2).unwrap();
        stage
            .attach_peer_tier(Rc::clone(&peer_ctx), peer_tier)
            .unwrap();

        let planes = [
            (&k_buf, 0usize),
            (&k_buf, scales_offset),
            (&v_buf, 0usize),
            (&v_buf, scales_offset),
        ];

        // Demote 6 blocks [4, 5, 6, 7, 8, 9] with zero_device_ranges = true:
        // - {8, 9} stay in PeerKvTier (2 slots)
        // - {6, 7} spill from PeerKvTier into ParkStore (2 blocks)
        // - {4, 5} spill from ParkStore into NvmeSpillFile (2 blocks)
        let demote_plan = RecallPlan {
            promotions: Vec::new(),
            demotions: (4..=9).map(|b| (b, chunk_id_of(b))).collect(),
            stall_for_recall: false,
            dormant_mass_share: 0.0,
            hot_blocks: 26,
            capped_blocks: 6,
        };
        let demote_stats = stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                N,
                N,
                &demote_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        assert_eq!(demote_stats.demoted_blocks, 6);
        assert_eq!(demote_stats.peer_demoted_blocks, 6);
        assert_eq!(demote_stats.promoted_blocks, 0);

        let ptel_after_demote = stage.peer_telemetry().unwrap();
        assert_eq!(ptel_after_demote.blocks_parked_peer, 6);
        assert_eq!(ptel_after_demote.blocks_spilled_from_peer, 4);
        assert_eq!(ptel_after_demote.blocks_recalled_peer, 0);
        assert_eq!(stage.nvme_write_bytes(), (2 * block_bytes) as u64);
        assert_eq!(stage.nvme_read_bytes(), 0);

        // With blocks 4, 6, and 8 zeroed in primary GPU VRAM, sparse_decode output diverges.
        let zeroed_out = run_decode();
        let zeroed_diff = zeroed_out
            .iter()
            .zip(&baseline_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            zeroed_diff > 0.05,
            "expected zeroed blocks across all tiers to corrupt decode output, got {zeroed_diff}"
        );

        // Promote block 4 (NvmeSpillFile), block 6 (ParkStore), and block 8 (PeerKvTier) in one plan.
        let recall_plan = RecallPlan {
            promotions: vec![
                (4, chunk_id_of(4)),
                (6, chunk_id_of(6)),
                (8, chunk_id_of(8)),
            ],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 0.9,
            hot_blocks: 29,
            capped_blocks: 3,
        };
        let recall_stats = stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                N,
                N,
                &recall_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        assert_eq!(recall_stats.promoted_blocks, 3);
        assert_eq!(recall_stats.peer_promoted_blocks, 1);
        assert_eq!(recall_stats.recalled_bytes, 3 * block_bytes);
        assert!(recall_stats.stalled);

        let ptel_after_recall = stage.peer_telemetry().unwrap();
        assert_eq!(ptel_after_recall.blocks_parked_peer, 6);
        assert_eq!(ptel_after_recall.blocks_spilled_from_peer, 4);
        assert_eq!(ptel_after_recall.blocks_recalled_peer, 1);
        assert!(stage.nvme_read_bytes() > 0);
        assert_eq!(stage.nvme_read_bytes(), block_bytes as u64);

        let restored_out = run_decode();
        assert_eq!(
            restored_out, baseline_out,
            "4-tier recall (PeerKvTier + ParkStore + NvmeSpillFile) must be bit-exact"
        );

        // Re-demoting block 8 hits try_reuse_parked_at in PeerKvTier without re-copying.
        let reuse_plan = RecallPlan {
            promotions: Vec::new(),
            demotions: vec![(8, chunk_id_of(8))],
            stall_for_recall: false,
            dormant_mass_share: 0.0,
            hot_blocks: 28,
            capped_blocks: 4,
        };
        let reuse_stats = stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                N,
                N,
                &reuse_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        assert_eq!(reuse_stats.demoted_blocks, 1);
        assert_eq!(reuse_stats.peer_demoted_blocks, 0);
        assert_eq!(stage.peer_telemetry().unwrap().blocks_parked_peer, 6);

        // Session reset synchronizes peer_stream and clears slot index, telemetry, and NVMe spill.
        stage.reset().unwrap();
        assert_eq!(
            stage.peer_telemetry().unwrap(),
            super::super::peer_tier::PeerTierTelemetry::default()
        );
        assert_eq!(stage.nvme_read_bytes(), 0);
        assert_eq!(stage.nvme_write_bytes(), 0);
    }

    #[test]
    fn dormant_stage_same_step_peer_spill_promotion_lossless() {
        if !device_present("dormant_stage::dormant_stage_same_step_peer_spill_promotion_lossless") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let peer_ctx = Rc::new(CudaContext::peer_storage_on(0).expect("loopback peer ctx"));
        let compute_stream = ctx.stream().expect("compute stream");

        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            512,
            128,
        )
        .unwrap();
        let code_bytes = layout.planes()[0].total_bytes;
        let scale_bytes = layout.planes()[1].total_bytes;
        let k_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let v_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let planes = [
            (&k_buf, 0usize),
            (&k_buf, code_bytes),
            (&v_buf, 0usize),
            (&v_buf, code_bytes),
        ];

        // Fill block 0 and block 1 with distinct deterministic patterns.
        let fill_block = |block: usize, seed: u8| -> Vec<Vec<u8>> {
            let slices = layout.slice_ranges(block, 128).unwrap();
            let mut expected = Vec::with_capacity(slices.len());
            for (idx, s) in slices.iter().enumerate() {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|i| seed.wrapping_add((idx as u8) * 7).wrapping_add(i as u8))
                    .collect();
                let (buf, base) = planes[s.plane_idx];
                buf.write_at(&compute_stream, base + s.byte_offset, &data)
                    .unwrap();
                expected.push(data);
            }
            expected
        };
        let expected0 = fill_block(0, 0x31);
        let _expected1 = fill_block(1, 0x77);

        let block_bytes = layout.block_payload_bytes(128).unwrap();
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 1,
            high_watermark_blocks: 2,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::new(&ctx, tracker, layout.clone(), (block_bytes * 4) as u64, 99)
                .unwrap();
        // 1-slot PeerKvTier: any same-step demotion will spill a resident peer promotion into ParkStore!
        let peer_tier =
            PeerKvTier::with_slots_loopback(&ctx, &peer_ctx, layout.clone(), 1).unwrap();
        stage
            .attach_peer_tier(Rc::clone(&peer_ctx), peer_tier)
            .unwrap();

        // Demote block 0 into the 1-slot PeerKvTier and zero primary block 0.
        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                0,
                0,
                128,
                chunk_id_of(0),
                true,
            )
            .unwrap();

        // Mark block 0 as Hot (simulating DormantBlockTracker::observe_and_plan before execute_plan_at)
        // while concurrently promoting block 0 and demoting block 1 in the SAME RecallPlan, with
        // aliased physical slot 0!
        stage.tracker_mut().mark_hot(0);
        let plan = RecallPlan {
            promotions: vec![(0, chunk_id_of(0))],
            demotions: vec![(1, chunk_id_of(1))],
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 1,
        };
        let stats = stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &plan,
                |_| 0, // demote block 1 from phys 0 (actually reads phys 1 in real compacted, here tests spill+promote)
                |b| b,
                true,
                false,
            )
            .unwrap();
        assert_eq!(stats.demoted_blocks, 1);
        assert_eq!(stats.promoted_blocks, 1);
        // Block 0 spilled out of 1-slot PeerKvTier into ParkStore during demotion, then recalled via H2D!
        assert_eq!(stats.peer_promoted_blocks, 0);
        assert_eq!(stats.recalled_bytes, block_bytes);

        let slices0 = layout.slice_ranges(0, 128).unwrap();
        for (idx, s) in slices0.iter().enumerate() {
            let (buf, base) = planes[s.plane_idx];
            let mut got = vec![0u8; s.byte_len];
            buf.read_at(&compute_stream, base + s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, expected0[idx]);
        }
    }

    #[test]
    fn dormant_stage_clean_shadow_recall_and_transactional_nvme_failures() {
        if !device_present(
            "dormant_stage::dormant_stage_clean_shadow_recall_and_transactional_nvme_failures",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            512,
            128,
        )
        .unwrap();
        let code_bytes = layout.planes()[0].total_bytes;
        let scale_bytes = layout.planes()[1].total_bytes;
        let k_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let v_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let planes = [
            (&k_buf, 0usize),
            (&k_buf, code_bytes),
            (&v_buf, 0usize),
            (&v_buf, code_bytes),
        ];

        let fill_block = |block: usize, seed: u8| -> Vec<Vec<u8>> {
            let slices = layout.slice_ranges(block, 128).unwrap();
            let mut expected = Vec::with_capacity(slices.len());
            for (idx, s) in slices.iter().enumerate() {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|i| seed.wrapping_add((idx as u8) * 11).wrapping_add(i as u8))
                    .collect();
                let (buf, base) = planes[s.plane_idx];
                buf.write_at(&compute_stream, base + s.byte_offset, &data)
                    .unwrap();
                expected.push(data);
            }
            expected
        };
        let expected0 = fill_block(0, 0x21);
        let expected1 = fill_block(1, 0x42);
        let _expected2 = fill_block(2, 0x63);

        let block_bytes = layout.block_payload_bytes(128).unwrap();
        let sample_key = block_park_key(7, 0, chunk_id_of(0), &layout, 128).unwrap();
        let entry_charge = sample_key.byte_len() + 32 + (block_bytes as u64);

        // 1. Clean-shadow eviction & admissible_demotion_limit without NVMe:
        //    Exact 2-block ParkStore budget, no NVMe.
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 1,
            high_watermark_blocks: 2,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::new(&ctx, tracker, layout.clone(), entry_charge * 2, 7).unwrap();
        let cands = [
            (0, chunk_id_of(0), 1, 128),
            (1, chunk_id_of(1), 1, 128),
            (2, chunk_id_of(2), 1, 128),
        ];
        assert_eq!(stage.admissible_demotion_limit(&cands), 2);

        // Demote block 0 and block 1 (sole-copy cold blocks).
        let _ = stage
            .tracker_mut()
            .observe_and_plan(512, &[0.1, 0.1, 0.8, 0.9], &[], chunk_id_of)
            .unwrap();
        let d_plan = RecallPlan {
            promotions: Vec::new(),
            demotions: vec![(0, chunk_id_of(0)), (1, chunk_id_of(1))],
            stall_for_recall: false,
            dormant_mass_share: 0.0,
            hot_blocks: 2,
            capped_blocks: 2,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &d_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        assert_eq!(
            stage.admissible_demotion_limit(&[(2, chunk_id_of(2), 1, 128)]),
            0
        );

        // Recall block 0 to Hot -> marks block 0's ParkStore copy as clean_shadow = true!
        stage.tracker_mut().mark_hot(0);
        let p_plan = RecallPlan {
            promotions: vec![(0, chunk_id_of(0))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 0.5,
            hot_blocks: 3,
            capped_blocks: 1,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &p_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        // Now block 2 is admissible because block 0 is a clean shadow!
        assert_eq!(
            stage.admissible_demotion_limit(&[(2, chunk_id_of(2), 1, 128)]),
            1
        );
        stage.tracker_mut().mark_capped(2, chunk_id_of(2));
        let d2_plan = RecallPlan {
            promotions: Vec::new(),
            demotions: vec![(2, chunk_id_of(2))],
            stall_for_recall: false,
            dormant_mass_share: 0.0,
            hot_blocks: 2,
            capped_blocks: 2,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &d2_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        // Sole-copy cold block 1 must still be in ParkStore (evicted clean shadow 0 instead)!
        assert!(stage.parked().contains_key(&1));
        assert!(!stage.parked().contains_key(&0));
        stage.tracker_mut().mark_hot(1);
        let p1_plan = RecallPlan {
            promotions: vec![(1, chunk_id_of(1))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 0.5,
            hot_blocks: 3,
            capped_blocks: 1,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &p1_plan,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(1, 128).unwrap().iter().enumerate() {
            let (buf, base) = planes[s.plane_idx];
            let mut got = vec![0u8; s.byte_len];
            buf.read_at(&compute_stream, base + s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, expected1[idx]);
        }

        // 2. Bounded NVMe disk-full & corruption transactional rollback:
        //    1-block ParkStore + 1-slot NVMe cap.
        let nvme_dir = tempfile::tempdir().unwrap();
        let storage = HoneycombStorageConfig {
            block_tokens: 128,
            park_budget_bytes: entry_charge,
            nvme_dir: Some(nvme_dir.path().join("spill")),
            nvme_max_bytes: Some(block_bytes as u64),
            peer: None,
        };
        let tracker2 = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 1,
            high_watermark_blocks: 2,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage2 =
            DormantRecallStage::from_storage_config(&ctx, tracker2, layout.clone(), &storage, 8)
                .unwrap();
        let _ = fill_block(0, 0x21);
        let _ = fill_block(1, 0x42);
        let _ = fill_block(2, 0x63);

        // Demote 0 (to ParkStore), then 1 (spills 0 to NVMe).
        stage2
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                0,
                0,
                128,
                chunk_id_of(0),
                true,
            )
            .unwrap();
        stage2
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                1,
                1,
                128,
                chunk_id_of(1),
                true,
            )
            .unwrap();
        // Demoting 2 would spill 1 to full NVMe -> fails MemoryPlan, and ParkStore keeps block 1!
        let err = stage2.demote_block_at(
            &ctx,
            &compute_stream,
            &planes,
            512,
            2,
            2,
            128,
            chunk_id_of(2),
            true,
        );
        assert!(matches!(err, Err(EngError::MemoryPlan(_))));
        assert!(stage2.parked().contains_key(&1));
        assert!(!stage2.parked().contains_key(&2));

        // Block 1 must still be recallable bit-exact from ParkStore after the rolled-back spill!
        let r1 = RecallPlan {
            promotions: vec![(1, chunk_id_of(1))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 1,
        };
        stage2
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &r1,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(1, 128).unwrap().iter().enumerate() {
            let (buf, base) = planes[s.plane_idx];
            let mut got = vec![0u8; s.byte_len];
            buf.read_at(&compute_stream, base + s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, expected1[idx]);
        }

        // Corrupt NVMe slab for block 0 and verify promotion fails with Checkpoint without losing
        // parked metadata for block 0.
        #[cfg(unix)]
        {
            use std::io::Write;
            let spill_path = stage2.nvme_spill.as_ref().unwrap().path().to_path_buf();
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .open(spill_path)
                .unwrap();
            f.write_all(&[0xFF]).unwrap();
        }
        let r0 = RecallPlan {
            promotions: vec![(0, chunk_id_of(0))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 1,
        };
        assert!(matches!(
            stage2.execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &r0,
                |b| b,
                |b| b,
                true,
                false
            ),
            Err(EngError::Checkpoint(_))
        ));
        assert!(stage2.parked().contains_key(&0));
        let _ = expected0;
    }

    #[test]
    fn dormant_stage_same_step_promote_demote_failure_keeps_promoted_entry_pinned_and_intact() {
        if !device_present(
            "dormant_stage_same_step_promote_demote_failure_keeps_promoted_entry_pinned_and_intact",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");
        let format = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 64,
        };
        let layout = BlockPlaneLayout::symmetric(format, shape, 384, 128).unwrap();
        let block_bytes = layout.block_payload_bytes(128).unwrap();
        let entry_charge = block_park_key(12, 0, [0; 32], &layout, 128)
            .unwrap()
            .byte_len()
            + 32
            + block_bytes as u64;
        // 1-block ParkStore + no NVMe spill: demoting block 1 alongside promoting block 0
        // MUST fail because promoted block 0 is pinned until commit, leaving block 0 intact.
        let k_code = ctx.allocate(layout.planes()[0].total_bytes).unwrap();
        let k_scale = ctx.allocate(layout.planes()[1].total_bytes).unwrap();
        let v_code = ctx.allocate(layout.planes()[2].total_bytes).unwrap();
        let v_scale = ctx.allocate(layout.planes()[3].total_bytes).unwrap();
        let planes = [
            (&k_code, 0usize),
            (&k_scale, 0usize),
            (&v_code, 0usize),
            (&v_scale, 0usize),
        ];

        let fill_block = |block_idx: usize, seed: u8| -> Vec<Vec<u8>> {
            let slices = layout.slice_ranges(block_idx, 128).unwrap();
            let mut out = Vec::with_capacity(slices.len());
            for (idx, s) in slices.iter().enumerate() {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|j| seed.wrapping_add(((idx * 19 + j) % 251) as u8))
                    .collect();
                planes[s.plane_idx]
                    .0
                    .write_at(&compute_stream, s.byte_offset, &data)
                    .unwrap();
                out.push(data);
            }
            out
        };
        let chunk_id_of = |b: usize| -> ChunkId {
            let mut id = [0u8; 32];
            id[0] = (b + 1) as u8;
            id
        };

        let storage = HoneycombStorageConfig {
            block_tokens: 128,
            park_budget_bytes: entry_charge,
            nvme_dir: None,
            nvme_max_bytes: None,
            peer: None,
        };
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 1,
            high_watermark_blocks: 2,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::from_storage_config(&ctx, tracker, layout.clone(), &storage, 12)
                .unwrap();
        let expected0 = fill_block(0, 0x33);
        let _ = fill_block(1, 0x77);

        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes,
                384,
                0,
                0,
                128,
                chunk_id_of(0),
                true,
            )
            .unwrap();
        let same_step = RecallPlan {
            promotions: vec![(0, chunk_id_of(0))],
            demotions: vec![(1, chunk_id_of(1))],
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 1,
        };
        let err = stage.execute_plan_at(
            &ctx,
            &compute_stream,
            &planes,
            384,
            384,
            &same_step,
            |b| b,
            |b| b,
            true,
            false,
        );
        assert!(matches!(err, Err(EngError::MemoryPlan(_))));
        // Promoted block 0 was NOT evicted and stays clean_shadow == false because commit failed.
        let key0 = block_park_key(12, 0, chunk_id_of(0), &layout, 128).unwrap();
        assert_eq!(stage.store.is_clean_shadow(&key0), Some(false));

        let promote_only = RecallPlan {
            promotions: vec![(0, chunk_id_of(0))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 2,
            capped_blocks: 0,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                384,
                384,
                &promote_only,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(0, 128).unwrap().iter().enumerate() {
            let mut got = vec![0u8; s.byte_len];
            planes[s.plane_idx]
                .0
                .read_at(&compute_stream, s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, expected0[idx]);
        }
    }

    #[test]
    fn dormant_stage_peer_cascade_spill_full_nvme_preserves_all_blocks() {
        if !device_present("dormant_stage_peer_cascade_spill_full_nvme_preserves_all_blocks") {
            return;
        }
        let ctx = CudaContext::new().expect("primary cuda context");
        let peer_ctx = std::rc::Rc::new(
            CudaContext::peer_storage_on(ctx.device()).expect("loopback peer cuda context"),
        );
        let compute_stream = ctx.stream().expect("compute stream");
        let format = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 64,
        };
        let layout = BlockPlaneLayout::symmetric(format, shape, 512, 128).unwrap();
        let block_bytes = layout.block_payload_bytes(128).unwrap();
        let entry_charge = block_park_key(15, 0, [0; 32], &layout, 128)
            .unwrap()
            .byte_len()
            + 32
            + block_bytes as u64;

        let k_code = ctx.allocate(layout.planes()[0].total_bytes).unwrap();
        let k_scale = ctx.allocate(layout.planes()[1].total_bytes).unwrap();
        let v_code = ctx.allocate(layout.planes()[2].total_bytes).unwrap();
        let v_scale = ctx.allocate(layout.planes()[3].total_bytes).unwrap();
        let planes = [
            (&k_code, 0usize),
            (&k_scale, 0usize),
            (&v_code, 0usize),
            (&v_scale, 0usize),
        ];

        let fill_block = |block_idx: usize, seed: u8| -> Vec<Vec<u8>> {
            let slices = layout.slice_ranges(block_idx, 128).unwrap();
            let mut out = Vec::with_capacity(slices.len());
            for (idx, s) in slices.iter().enumerate() {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|j| seed.wrapping_add(((idx * 23 + j) % 251) as u8))
                    .collect();
                planes[s.plane_idx]
                    .0
                    .write_at(&compute_stream, s.byte_offset, &data)
                    .unwrap();
                out.push(data);
            }
            out
        };
        let chunk_id_of = |b: usize| -> ChunkId {
            let mut id = [0u8; 32];
            id[0] = (b + 1) as u8;
            id
        };

        let nvme_dir = tempfile::tempdir().unwrap();
        let storage = HoneycombStorageConfig {
            block_tokens: 128,
            park_budget_bytes: entry_charge,
            nvme_dir: Some(nvme_dir.path().join("spill")),
            nvme_max_bytes: Some(block_bytes as u64),
            peer: None,
        };
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 1,
            high_watermark_blocks: 2,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::from_storage_config(&ctx, tracker, layout.clone(), &storage, 15)
                .unwrap();
        let peer_tier = super::super::peer_tier::PeerKvTier::with_slots_loopback(
            &ctx,
            &peer_ctx,
            layout.clone(),
            1,
        )
        .unwrap();
        stage
            .attach_peer_tier(std::rc::Rc::clone(&peer_ctx), peer_tier)
            .unwrap();

        let _expected0 = fill_block(0, 0x11);
        let _expected1 = fill_block(1, 0x22);
        let expected2 = fill_block(2, 0x33);
        let _ = fill_block(3, 0x44);

        // Fill NVMe (0), ParkStore (1), and 1-slot PeerKvTier (2).
        for b in 0..3 {
            stage
                .demote_block_at(
                    &ctx,
                    &compute_stream,
                    &planes,
                    512,
                    b,
                    b,
                    128,
                    chunk_id_of(b),
                    true,
                )
                .unwrap();
        }
        // Demoting block 3 forces peer victim block 2 -> ParkStore (spilling 1 -> full NVMe!) -> MemoryPlan error.
        let err = stage.demote_block_at(
            &ctx,
            &compute_stream,
            &planes,
            512,
            3,
            3,
            128,
            chunk_id_of(3),
            true,
        );
        assert!(matches!(err, Err(EngError::MemoryPlan(_))));
        // Peer tier STILL holds block 2 intact and recalls it bit-exact!
        let r2 = RecallPlan {
            promotions: vec![(2, chunk_id_of(2))],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 2,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes,
                512,
                512,
                &r2,
                |b| b,
                |b| b,
                true,
                false,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(2, 128).unwrap().iter().enumerate() {
            let mut got = vec![0u8; s.byte_len];
            planes[s.plane_idx]
                .0
                .read_at(&compute_stream, s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, expected2[idx]);
        }
    }

    #[cfg(all(feature = "native-cuda", unix))]
    #[test]
    fn multi_session_stage_isolation_nvme_cascade_and_shared_prefix_refcount() {
        const TEST: &str =
            "dormant_stage::multi_session_stage_isolation_nvme_cascade_and_shared_prefix_refcount";
        if !device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().unwrap();
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            512,
            128,
        )
        .unwrap();
        let block_bytes = layout.block_payload_bytes(128).unwrap();
        let key_overhead = block_park_key(1, 0, [0; 32], &layout, 128)
            .unwrap()
            .byte_len();
        // Fit exactly one block in RAM ParkStore so the 2nd & 3rd blocks force cross-session NVMe cascade.
        let one_block_budget = key_overhead + 32 + block_bytes as u64 + 64;
        let spill_dir = tempfile::tempdir().unwrap();
        let spill_root = spill_dir.path().join("spill");
        let tracker_cfg = DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 2,
            high_watermark_blocks: 3,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.1,
        };
        let mut stage = DormantRecallStage::new_with_spill(
            &ctx,
            DormantBlockTracker::new(tracker_cfg).unwrap(),
            layout.clone(),
            one_block_budget,
            Some(&spill_root),
            1,
        )
        .unwrap();
        stage.create_session(1).unwrap();

        let alloc_planes = || -> Vec<DeviceBuffer> {
            layout
                .planes()
                .iter()
                .map(|spec| ctx.allocate(spec.total_bytes).unwrap())
                .collect()
        };
        let fill_block = |bufs: &[DeviceBuffer], block_idx: usize, seed: u8| -> Vec<Vec<u8>> {
            let mut expected = Vec::new();
            for (idx, s) in layout
                .slice_ranges(block_idx, 128)
                .unwrap()
                .iter()
                .enumerate()
            {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|i| seed.wrapping_add(((i + idx * 17) % 251) as u8))
                    .collect();
                bufs[s.plane_idx]
                    .write_at_enqueue(&compute_stream, s.byte_offset, &data)
                    .unwrap();
                expected.push(data);
            }
            compute_stream.synchronize().unwrap();
            expected
        };

        let bufs_s0 = alloc_planes();
        let bufs_s1 = alloc_planes();
        let planes_s0: Vec<(&DeviceBuffer, usize)> = bufs_s0.iter().map(|b| (b, 0)).collect();
        let planes_s1: Vec<(&DeviceBuffer, usize)> = bufs_s1.iter().map(|b| (b, 0)).collect();

        let shared_cid: ChunkId = [0xAA; 32];
        let s0_cid: ChunkId = [0x10; 32];
        let s1_cid: ChunkId = [0x20; 32];

        // Session 0 fills & demotes shared block 0 + private block 1 (zeroed on device).
        let exp_shared = fill_block(&bufs_s0, 0, 0x31);
        let exp_s0 = fill_block(&bufs_s0, 1, 0x57);
        stage.tracker_mut().seed_hot(256);
        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes_s0,
                512,
                0,
                0,
                128,
                shared_cid,
                true,
            )
            .unwrap();
        stage.tracker_mut().mark_capped(0, shared_cid);
        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes_s0,
                512,
                1,
                1,
                128,
                s0_cid,
                true,
            )
            .unwrap();
        stage.tracker_mut().mark_capped(1, s0_cid);

        // Session 1 fills & demotes the SAME shared block 0 + its OWN private block 1,
        // cascading Session 0's inactive block 1 out of RAM to NVMe without clobbering it.
        stage.switch_session(1).unwrap();
        let _ = fill_block(&bufs_s1, 0, 0x31);
        let exp_s1 = fill_block(&bufs_s1, 1, 0x99);
        stage.tracker_mut().seed_hot(256);
        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes_s1,
                512,
                0,
                0,
                128,
                shared_cid,
                true,
            )
            .unwrap();
        stage.tracker_mut().mark_capped(0, shared_cid);
        stage
            .demote_block_at(
                &ctx,
                &compute_stream,
                &planes_s1,
                512,
                1,
                1,
                128,
                s1_cid,
                true,
            )
            .unwrap();
        stage.tracker_mut().mark_capped(1, s1_cid);
        assert!(
            stage.nvme_write_bytes() > 0,
            "cross-session RAM eviction must spill to NVMe"
        );

        // Recall Session 1's private block 1 and verify bitwise parity.
        let plan_s1 = RecallPlan {
            promotions: vec![(1, s1_cid)],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 1,
            capped_blocks: 1,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes_s1,
                512,
                256,
                &plan_s1,
                |b| b,
                |b| b,
                true,
                true,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(1, 128).unwrap().iter().enumerate() {
            let mut got = vec![0u8; s.byte_len];
            planes_s1[s.plane_idx]
                .0
                .read_at(&compute_stream, s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(got, exp_s1[idx], "session 1 block 1 mismatch");
        }

        // Switch back to Session 0 and release Session 1 (cancellation): shared_cid MUST survive
        // for Session 0, and Session 0's private s0_cid on NVMe MUST NOT have been clobbered!
        stage.switch_session(0).unwrap();
        stage.release_session(1);

        let plan_s0 = RecallPlan {
            promotions: vec![(0, shared_cid), (1, s0_cid)],
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: 2,
            capped_blocks: 0,
        };
        stage
            .execute_plan_at(
                &ctx,
                &compute_stream,
                &planes_s0,
                512,
                256,
                &plan_s0,
                |b| b,
                |b| b,
                true,
                true,
            )
            .unwrap();
        for (idx, s) in layout.slice_ranges(0, 128).unwrap().iter().enumerate() {
            let mut got = vec![0u8; s.byte_len];
            planes_s0[s.plane_idx]
                .0
                .read_at(&compute_stream, s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(
                got, exp_shared[idx],
                "session 0 shared prefix block 0 corrupted after session 1 drop"
            );
        }
        for (idx, s) in layout.slice_ranges(1, 128).unwrap().iter().enumerate() {
            let mut got = vec![0u8; s.byte_len];
            planes_s0[s.plane_idx]
                .0
                .read_at(&compute_stream, s.byte_offset, &mut got)
                .unwrap();
            assert_eq!(
                got, exp_s0[idx],
                "session 0 private block 1 clobbered by session 1 NVMe spill"
            );
        }
        assert!(
            stage.nvme_read_bytes() > 0,
            "session 0 recall must read cascaded blocks from NVMe"
        );
        crate::kernels::cuda::record_device_test_passed(
            "dormant_stage::multi_session_stage_isolation_nvme_cascade_and_shared_prefix_refcount",
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_failed_unlink_reconciliation_syncs_disk_ledger_across_siblings() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spill_root = dir.path().join("spill");
        let budget = SharedDiskBudget::shared_for_test(64 << 20);
        let stride = 4096usize;
        let mut layer0 = NvmeSpillFile::open_with_budget(
            &spill_root,
            0,
            stride,
            None,
            Some(Arc::clone(&budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("open layer0");
        let mut layer1 = NvmeSpillFile::open_with_budget(
            &spill_root,
            1,
            stride,
            None,
            Some(Arc::clone(&budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("open layer1");
        let payload = vec![0x5Au8; stride];
        let digest: [u8; 32] = {
            use sha2::{Digest, Sha256};
            Sha256::digest(&payload).into()
        };
        layer0
            .write_block(0, [1u8; 32], 128, &payload, &digest)
            .expect("write layer0");
        layer1
            .write_block(1, [2u8; 32], 128, &payload, &digest)
            .expect("write layer1");
        // Write a second slot on layer1 then remove with truncate failure off->on so on-disk len
        // exceeds tracked? Instead test trailing hole where tracked == 2*stride or exact sibling:
        // write block 2 then remove while truncate fails (charge remains 2*stride == file_bytes),
        // AND test file_bytes > tracked_committed_bytes via raw handle tail extension without
        // leaving un-cleared failed_deletion_bytes blocking layer0 release.
        layer1
            .write_block(2, [3u8; 32], 128, &payload, &digest)
            .expect("write layer1 block 2");
        let l0_bytes = layer0.physical_file_bytes();
        let l1_bytes = layer1.physical_file_bytes();
        assert_eq!(budget.snapshot().honeycomb_used_bytes, l0_bytes + l1_bytes);
        if let Some(ref f) = layer1.file {
            f.set_len(l1_bytes + 4096)
                .expect("extend file beyond tracked");
        }
        let leaked_path = layer1.path().to_path_buf();
        layer1.set_inject_unlink_failure(true);
        drop(layer1);

        let while_leaked = budget.disk_ledger_snapshot().unwrap();
        assert_eq!(while_leaked.scoped_committed_bytes, l0_bytes + l1_bytes);
        assert_eq!(while_leaked.scoped_failed_deletion_bytes, l1_bytes);

        std::fs::remove_file(&leaked_path).expect("remove leaked layer1 slab");
        assert_eq!(budget.snapshot().honeycomb_used_bytes, l0_bytes);
        let after_reconcile = budget.disk_ledger_snapshot().unwrap();
        assert_eq!(after_reconcile.scoped_committed_bytes, l0_bytes);
        assert_eq!(after_reconcile.scoped_failed_deletion_bytes, 0);

        drop(layer0);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        let clean = budget.disk_ledger_snapshot().unwrap();
        assert_eq!(
            (
                clean.scoped_committed_bytes,
                clean.scoped_failed_deletion_bytes
            ),
            (0, 0)
        );
        drop(budget);

        let verifier = SharedDiskBudget::shared_for_test(64 << 20);
        verifier
            .attach_local_storage_backing_if_unset(&spill_root, 0)
            .expect("reattach verifier");
        let reopened = verifier.disk_ledger_snapshot().unwrap();
        assert_eq!(
            (
                reopened.scoped_committed_bytes,
                reopened.scoped_failed_deletion_bytes,
                reopened.scoped_orphaned_bytes
            ),
            (0, 0, 0)
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_closed_file_releases_slot_and_in_flight_reservation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spill_root = dir.path().join("spill");
        let ledger = Arc::new(
            crate::family::mem::resource_ledger::ResourceLedger::discrete(8 << 30, 16 << 30),
        );
        let budget = SharedDiskBudget::shared_for_test(64 << 20);
        budget.attach_resource_ledger(&ledger);
        let mut spill = NvmeSpillFile::open_with_budget(
            &spill_root,
            9,
            4096,
            None,
            Some(Arc::clone(&budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("open spill");
        spill.file = None;
        let payload = vec![0xA5u8; 4096];
        let err = spill
            .write_block(0, [1u8; 32], 128, &payload, &[2u8; 32])
            .expect_err("closed file must return error without leaking reservation");
        assert!(format!("{err:?}").contains("closed"), "{err:?}");
        assert_eq!(spill.high_water_slots, 0);
        assert!(spill.free_slots.is_empty());
        assert_eq!(
            spill
                .in_flight_reservation_bytes
                .load(std::sync::atomic::Ordering::Acquire),
            0
        );
        let snap = budget.snapshot();
        assert_eq!(snap.honeycomb_in_flight_bytes, 0);
        assert_eq!(snap.honeycomb_used_bytes, 0);
        let hc = ledger.snapshot().category(
            crate::family::mem::resource_ledger::PhysicalMemoryDomain::LocalNvme,
            crate::family::mem::resource_ledger::ResourceCategory::SessionState,
        );
        assert_eq!(hc.outstanding_credits, 0);
        assert_eq!(hc.backed_bytes, 0);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cached_park_key_matches_block_park_key_and_has_constant_byte_len() {
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            524_288,
            128,
        )
        .expect("layout");
        let cfg_digest = park_key_cache_config_digest(&layout);
        // Existing parked blocks must retain the pre-FastSha256 key.
        use sha2::{Digest, Sha256};
        let mut original = Sha256::new();
        original.update(encode_kv_format_tag(layout.k_format()));
        original.update(encode_optional_kv_format_tag(layout.v_format()));
        original.update(layout.shape().heads_kv.to_le_bytes());
        original.update(layout.shape().head_dim.to_le_bytes());
        original.update((layout.capacity() as u64).to_le_bytes());
        original.update((layout.block_tokens() as u64).to_le_bytes());
        assert_eq!(cfg_digest, <[u8; 32]>::from(original.finalize()));
        let profile = profile_for(layout.k_format(), layout.v_format());
        let expected_len = block_park_key(1, 0, [0; 32], &layout, 128)
            .expect("base key")
            .byte_len();
        for &(entry_id, block_idx, valid_tokens) in &[
            (1u64, 0usize, 128usize),
            (1, 4095, 128),
            (7, 13, 42),
            (10, 3583, 1),
        ] {
            let cid = chunk_id_of(block_idx + entry_id as usize);
            let direct =
                block_park_key(entry_id, block_idx, cid, &layout, valid_tokens).expect("direct");
            let cached = block_park_key_with_config(
                entry_id,
                block_idx,
                cid,
                cfg_digest,
                profile,
                valid_tokens,
            )
            .expect("cached");
            assert_eq!(cached, direct);
            assert_eq!(cached.byte_len(), expected_len);
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn stage_prepared_cold_wave_at_async_scatter_gathers_non_contiguous_blocks_losslessly() {
        if !device_present(
            "dormant_stage::stage_prepared_cold_wave_at_async_scatter_gathers_non_contiguous_blocks_losslessly",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");
        let copy_stream = ctx.stream().expect("copy stream");

        let dev_cap = 512usize; // 8 physical blocks * 64 tokens
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: 2,
                head_dim: 128,
            },
            dev_cap,
            64,
        )
        .unwrap();
        let code_bytes = layout.planes()[0].total_bytes;
        let scale_bytes = layout.planes()[1].total_bytes;
        let k_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        let v_buf = ctx.allocate(code_bytes + scale_bytes).unwrap();
        k_buf
            .zero_at(&compute_stream, 0, code_bytes + scale_bytes)
            .unwrap();
        v_buf
            .zero_at(&compute_stream, 0, code_bytes + scale_bytes)
            .unwrap();
        let planes = [
            (&k_buf, 0usize),
            (&k_buf, code_bytes),
            (&v_buf, 0usize),
            (&v_buf, code_bytes),
        ];

        let mut expected = Vec::new();
        for &(block_idx, valid_tokens, seed) in &[
            (0usize, 64usize, 0x11u8),
            (2, 64, 0x33),
            (4, 64, 0x55),
            (5, 37, 0x77),
        ] {
            let slices = layout.slice_ranges(block_idx, valid_tokens).unwrap();
            let mut per_plane = Vec::with_capacity(slices.len());
            for (p_i, s) in slices.iter().enumerate() {
                let data: Vec<u8> = (0..s.byte_len)
                    .map(|i| seed.wrapping_add((p_i as u8) * 13).wrapping_add(i as u8))
                    .collect();
                let (buf, base) = planes[s.plane_idx];
                buf.write_at(&compute_stream, base + s.byte_offset, &data)
                    .unwrap();
                per_plane.push(data);
            }
            expected.push((valid_tokens, per_plane));
        }

        let block_bytes = layout.block_payload_bytes(64).unwrap();
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: 64,
            sink_blocks: 0,
            recent_blocks: 0,
            low_watermark_blocks: 2,
            high_watermark_blocks: 4,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::new(&ctx, tracker, layout.clone(), (block_bytes * 8) as u64, 17)
                .unwrap();
        for &(block_idx, valid_tokens, _) in
            &[(0usize, 64usize, 0u8), (2, 64, 0), (4, 64, 0), (5, 37, 0)]
        {
            stage
                .demote_block_at(
                    &ctx,
                    &compute_stream,
                    &planes,
                    dev_cap,
                    block_idx,
                    block_idx,
                    valid_tokens,
                    chunk_id_of(block_idx),
                    false,
                )
                .unwrap();
        }
        k_buf
            .zero_at(&compute_stream, 0, code_bytes + scale_bytes)
            .unwrap();
        v_buf
            .zero_at(&compute_stream, 0, code_bytes + scale_bytes)
            .unwrap();
        compute_stream.synchronize().unwrap();

        let wave_blocks = [
            (0usize, chunk_id_of(0)),
            (2, chunk_id_of(2)),
            (4, chunk_id_of(4)),
            (5, chunk_id_of(5)),
        ];
        let plan = stage.prepare_cold_wave_read(&wave_blocks).unwrap();
        let mut ping_pong = PinnedPingPong::new(&ctx, 6 * 64 * layout.token_bytes()).unwrap();

        assert!(matches!(
            stage.stage_prepared_cold_wave_at_async(
                &ctx,
                &copy_stream,
                &mut ping_pong,
                0,
                None,
                &planes,
                dev_cap,
                &plan,
                &[0, 1],
                #[cfg(unix)]
                None,
            ),
            Err(EngError::BadRequest(_))
        ));

        // Scatter [0, 2, 4, 5] into non-contiguous [6, 1] + contiguous run [3, 4] (4 ending partial).
        let dst_phys = [6usize, 1, 3, 4];
        let (staged, bytes, tokens) = stage
            .stage_prepared_cold_wave_at_async(
                &ctx,
                &copy_stream,
                &mut ping_pong,
                0,
                None,
                &planes,
                dev_cap,
                &plan,
                &dst_phys,
                #[cfg(unix)]
                None,
            )
            .unwrap();
        assert_eq!(staged, 4);
        assert_eq!(tokens, 3 * 64 + 37);
        assert_eq!(
            bytes,
            3 * block_bytes + layout.block_payload_bytes(37).unwrap()
        );
        ping_pong.wait_if_pending(0).unwrap();

        for (&phys_blk, (valid_tokens, want_slices)) in dst_phys.iter().zip(expected.iter()) {
            let slices = layout.slice_ranges(phys_blk, *valid_tokens).unwrap();
            for (s, want) in slices.iter().zip(want_slices.iter()) {
                let (buf, base) = planes[s.plane_idx];
                let mut got = vec![0u8; s.byte_len];
                buf.read_at(&compute_stream, base + s.byte_offset, &mut got)
                    .unwrap();
                assert_eq!(&got, want, "phys={phys_blk} plane={}", s.plane_idx);
            }
        }
        for &untouched in &[0usize, 2, 5, 7] {
            for s in layout.slice_ranges(untouched, 64).unwrap() {
                let (buf, base) = planes[s.plane_idx];
                let mut got = vec![0u8; s.byte_len];
                buf.read_at(&compute_stream, base + s.byte_offset, &mut got)
                    .unwrap();
                assert!(
                    got.iter().all(|&b| b == 0),
                    "untouched phys block {untouched} plane {} was modified",
                    s.plane_idx
                );
            }
        }
    }
}
