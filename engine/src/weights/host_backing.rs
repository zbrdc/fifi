//! Shared immutable host-weight backing over read-only mapped local checkpoint files.
//!
//! Coordinates stable logical weight-region identity, transactional host admission, concurrent
//! lock-free reads into upload staging rings, independent region prefetching, and pressure-aware
//! reclamation through existing engine authorities ([`MappedFile`], [`HostFacts`], and
//! [`LocalGuard`]) without introducing a separate cache manager, allocator, or daemon.
//!
//! Physical backing classes stay explicitly distinct:
//! - [`HostBackingClass::ReclaimableFileBacked`]: clean read-only `MAP_SHARED` file pages owned
//!   by the OS page cache (never pinned or writable, zero writeback, immediately unmappable and
//!   evictable under pressure).
//! - [`HostBackingClass::PinnedTransferRing`]: bounded transient DMA staging buffers accounted
//!   separately by device upload rings.
//! - [`HostBackingClass::ColdStorageFallback`]: direct positioned file reads (`pread`) used when
//!   backing is disabled, declined by admission, or running on unified/integrated memory.

use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard};
use std::time::SystemTime;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::EngError;
use crate::family::mapped_file::{MapError, MappedFile};
use crate::family::mem::{HOST_MARGIN_BYTES, HostFacts, Provenance};

/// Minimum range size before [`SharedHostWeightBacking::copy_range`] fans out across scoped
/// worker threads for parallel userspace `memcpy`.
const PARALLEL_COPY_MIN_BYTES: usize = 4 << 20;

/// Page-aligned stripe boundary for parallel copies from mapped immutable shards.
const PARALLEL_COPY_ALIGN: usize = 4096;

/// Upper bound on concurrent userspace copy threads per range.
const MAX_COPY_THREADS: usize = 8;

/// Chunk size read per loop iteration when touching a staged weight region into page cache.
const REGION_TOUCH_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Bytes warmed between mid-flight headroom checks during region staging.
const REGION_PRESSURE_RECHECK_BYTES: u64 = 64 * 1024 * 1024;

/// Physical residency class distinguishing OS-reclaimable file mappings from pinned transfer
/// buffers and cold storage reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HostBackingClass {
    /// Clean read-only `MAP_SHARED` file pages in the OS page cache; never `mlock`ed or dirtied.
    ReclaimableFileBacked,
    /// Bounded non-reclaimable page-locked DMA staging memory (e.g. device upload ring slots).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "explicit non-reclaimable class distinguishing pinned transfer rings from reclaimable file backing"
        )
    )]
    PinnedTransferRing,
    /// Direct positioned storage reads without a persistent host weight mapping.
    ColdStorageFallback,
}

impl HostBackingClass {
    /// True when the OS can reclaim these pages cleanly under memory pressure without writeback.
    #[cfg(test)]
    pub(crate) const fn is_os_reclaimable(self) -> bool {
        matches!(
            self,
            Self::ReclaimableFileBacked | Self::ColdStorageFallback
        )
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ReclaimableFileBacked => "reclaimable_file_backed",
            Self::PinnedTransferRing => "pinned_transfer_ring",
            Self::ColdStorageFallback => "cold_storage_fallback",
        }
    }
}

/// Logical granularity tag for an independently addressable immutable weight region.
///
/// Designed to cover whole checkpoints, tensor slices, layer ranges, and MoE expert blocks
/// through one identity schema independent of physical page, transfer chunk, or compute tile size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared logical region taxonomy for tensor, layer, and expert-block staging"
    )
)]
pub(crate) enum LogicalRegionKind {
    WholeCheckpoint,
    TensorRange,
    LayerGroup { first_layer: u32, last_layer: u32 },
    ExpertBlock { layer: u32, expert: u32 },
    AuxiliarySlice,
}

/// Stable logical identity for an immutable checkpoint or weight region, independent of worker
/// PID, process lifetime, and current physical backing tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LogicalBackingId {
    /// Content- and geometry-derived checkpoint digest (SHA-256).
    pub(crate) checkpoint_digest: [u8; 32],
    /// Shard index inside a single-file (`0`) or split checkpoint set.
    pub(crate) shard_index: u32,
    /// Logical unit addressed inside the checkpoint.
    pub(crate) region_kind: LogicalRegionKind,
}

impl LogicalBackingId {
    /// Computes a deterministic, path-independent checkpoint digest from shard order, byte
    /// lengths, modification timestamps, and sampled edge bytes without reading gigabytes eagerly.
    #[cfg(test)]
    pub(crate) fn from_local_shards(
        shards: &[PathBuf],
        region_kind: LogicalRegionKind,
    ) -> Result<Self, EngError> {
        if shards.is_empty() {
            return Err(EngError::Checkpoint(
                "host weight backing: refusing empty shard list".into(),
            ));
        }
        let mut hasher = Sha256::new();
        hasher.update(b"fifi-host-weight-backing-v1\0");
        for (idx, path) in shards.iter().enumerate() {
            let meta = std::fs::metadata(path).map_err(|e| {
                EngError::Checkpoint(format!(
                    "host weight backing: stat shard {}: {e}",
                    path.display()
                ))
            })?;
            if !meta.is_file() {
                return Err(EngError::Checkpoint(format!(
                    "host weight backing: shard {} is not a regular file",
                    path.display()
                )));
            }
            let len = meta.len();
            hasher.update((idx as u32).to_le_bytes());
            hasher.update(len.to_le_bytes());
            if let Ok(mtime) = meta.modified()
                && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
            {
                hasher.update(dur.as_secs().to_le_bytes());
                hasher.update(dur.subsec_nanos().to_le_bytes());
            }
            crate::weights::hash_sampled_edges(&mut hasher, path, 0, len).map_err(|e| {
                EngError::Checkpoint(format!(
                    "host weight backing: sample shard {}: {e}",
                    path.display()
                ))
            })?;
        }
        Ok(Self {
            checkpoint_digest: hasher.finalize().into(),
            shard_index: 0,
            region_kind,
        })
    }

    /// Computes the exact same deterministic checkpoint digest directly from already-opened and
    /// validated [`MappedFile`] handles, eliminating path-reopen TOCTOU races.
    pub(crate) fn from_mapped_shards(
        shards: &[MappedFile],
        region_kind: LogicalRegionKind,
    ) -> Result<Self, EngError> {
        const EDGE: usize = 64 * 1024;
        if shards.is_empty() {
            return Err(EngError::Checkpoint(
                "host weight backing: refusing empty shard list".into(),
            ));
        }
        let mut hasher = Sha256::new();
        hasher.update(b"fifi-host-weight-backing-v1\0");
        for (idx, shard) in shards.iter().enumerate() {
            shard.check_unchanged().map_err(|e| {
                EngError::Checkpoint(format!(
                    "host weight backing: shard {idx} changed before digest: {e}"
                ))
            })?;
            let bytes: &[u8] = shard.as_ref();
            let len = shard.len();
            hasher.update((idx as u32).to_le_bytes());
            hasher.update(len.to_le_bytes());
            if let Ok(dur) = shard.mtime().duration_since(std::time::UNIX_EPOCH) {
                hasher.update(dur.as_secs().to_le_bytes());
                hasher.update(dur.subsec_nanos().to_le_bytes());
            }
            // Match `crate::weights::hash_sampled_edges(..., data_start=0, len)`.
            hasher.update(len.to_le_bytes());
            let head = bytes.len().min(EDGE);
            hasher.update(&bytes[..head]);
            let tail = bytes.len().saturating_sub(head).min(EDGE);
            if tail > 0 {
                hasher.update(&bytes[bytes.len() - tail..]);
            }
        }
        Ok(Self {
            checkpoint_digest: hasher.finalize().into(),
            shard_index: 0,
            region_kind,
        })
    }

    /// Derives a child region identity on the same immutable checkpoint (e.g. one expert block or
    /// layer group) while keeping the parent checkpoint digest intact.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by region-level staging and expert-block callers"
        )
    )]
    pub(crate) const fn sub_region(self, shard_index: u32, region_kind: LogicalRegionKind) -> Self {
        Self {
            checkpoint_digest: self.checkpoint_digest,
            shard_index,
            region_kind,
        }
    }

    /// Short hex identifier suitable for structured switch and loader receipts.
    pub(crate) fn short_hex(self) -> String {
        let mut out = String::with_capacity(16);
        for byte in &self.checkpoint_digest[..8] {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

/// Byte extent inside one shard that can be staged or reclaimed independently of the whole model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WeightRegionExtent {
    pub(crate) shard_index: usize,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) kind: LogicalRegionKind,
}

impl WeightRegionExtent {
    pub(crate) const fn new(
        shard_index: usize,
        offset: u64,
        len: u64,
        kind: LogicalRegionKind,
    ) -> Self {
        Self {
            shard_index,
            offset,
            len,
            kind,
        }
    }
}

/// Parses an explicit switch token into `Some(true)` or `Some(false)`.
pub(crate) fn parse_backing_switch_word(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Evaluates an optional raw environment value for `FIFI_HOST_WEIGHT_BACKING` against
/// `qualified_default`, failing closed on malformed or non-UTF-8 rollback values.
pub(crate) fn resolve_host_weight_backing_os(
    env_value: Option<&std::ffi::OsStr>,
    qualified_default: bool,
) -> bool {
    let Some(raw) = env_value else {
        return qualified_default;
    };
    if let Some(text) = raw.to_str()
        && let Some(parsed) = parse_backing_switch_word(text)
    {
        return parsed;
    }
    let (enabled, warning) =
        crate::env_switch::eval_rollback_default_on("FIFI_HOST_WEIGHT_BACKING", Some(raw));
    if let Some(msg) = warning {
        eprintln!("weights: {msg}");
    }
    enabled
}

/// Operator override from `FIFI_HOST_WEIGHT_BACKING`, or `None` when unset.
pub(crate) fn host_weight_backing_env_override() -> Option<bool> {
    let raw = std::env::var_os("FIFI_HOST_WEIGHT_BACKING")?;
    Some(resolve_host_weight_backing_os(Some(&raw), false))
}

/// Qualified default for shared immutable host-weight backing: opt-in until RTX 3090 warm-baseline
/// qualification completes.
pub(crate) const fn host_weight_backing_qualified_default() -> bool {
    false
}

/// Tri-state resolution (`env_override.unwrap_or(qualified_default)`).
pub(crate) fn host_weight_backing_enabled() -> bool {
    host_weight_backing_env_override().unwrap_or_else(host_weight_backing_qualified_default)
}

/// Pure admission decision for attaching read-only shared host-weight backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostBackingAdmission {
    Admit {
        class: HostBackingClass,
        host_spare_bytes: u64,
        cgroup_room_bytes: Option<u64>,
    },
    FallbackCold(&'static str),
}

/// Evaluates whether a checkpoint of `total_bytes` may attach read-only `ReclaimableFileBacked`
/// host backing on the given device topology and measured [`HostFacts`].
///
/// Refuses unified/integrated GPUs (`integrated_device == true`) where file mappings share the
/// exact same physical DRAM pool as device weight allocations, refuses unverified cgroup
/// provenance (`Provenance::Bare`), and refuses when cgroup room or host spare cannot cover
/// `total_bytes` plus [`HOST_MARGIN_BYTES`].
pub(crate) fn evaluate_host_backing_admission(
    host: &HostFacts,
    total_bytes: u64,
    integrated_device: bool,
) -> HostBackingAdmission {
    if integrated_device || matches!(host.provenance(), Provenance::Unified) {
        return HostBackingAdmission::FallbackCold("integrated_unified_memory_uses_cold_stream");
    }
    if total_bytes == 0 {
        return HostBackingAdmission::FallbackCold("empty_checkpoint");
    }
    if matches!(host.provenance(), Provenance::Bare(_)) {
        return HostBackingAdmission::FallbackCold("unverified_cgroup_provenance");
    }
    let cgroup_room = host
        .cgroup_payload_room()
        .map(|room| room.saturating_sub(host.others_promised()));
    let host_spare = host.payload_spare();
    if let Some(room) = cgroup_room {
        if room < total_bytes || host_spare < total_bytes {
            return HostBackingAdmission::FallbackCold("cgroup_room_insufficient");
        }
    } else if host_spare <= HOST_MARGIN_BYTES {
        return HostBackingAdmission::FallbackCold("host_spare_below_margin");
    } else if host_spare.saturating_sub(HOST_MARGIN_BYTES) < total_bytes {
        return HostBackingAdmission::FallbackCold("host_spare_insufficient_for_backing");
    }
    HostBackingAdmission::Admit {
        class: HostBackingClass::ReclaimableFileBacked,
        host_spare_bytes: host_spare,
        cgroup_room_bytes: cgroup_room,
    }
}

/// Outcome of staging one independent [`WeightRegionExtent`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RegionStageOutcome {
    pub(crate) shard_index: usize,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) bytes_touched: u64,
    pub(crate) aborted_pressure: bool,
    pub(crate) canceled: bool,
}

/// Receipt describing how shared host-weight backing participated in a load or model switch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct HostWeightBackingReceipt {
    pub(crate) enabled: bool,
    pub(crate) backing_class: HostBackingClass,
    pub(crate) reclaimable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logical_id_short: Option<String>,
    pub(crate) mapped_bytes: u64,
    pub(crate) retained_models: usize,
    pub(crate) retained_bytes: u64,
    pub(crate) reclaimed_bytes: u64,
    pub(crate) regions_staged: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) fallback_reason: Option<&'static str>,
}

/// Shared read-lock fence over an active [`SharedHostWeightBacking`].
///
/// Multiple concurrent readers hold shared read locks in parallel, while
/// [`SharedHostWeightBacking::reclaim_under_pressure`] acquires the exclusive write lock so
/// `MADV_DONTNEED` and `POSIX_FADV_DONTNEED` never race against in-flight copies or staging.
pub(crate) struct BackingReaderGuard<'a> {
    backing: &'a SharedHostWeightBacking,
    _read_guard: RwLockReadGuard<'a, bool>,
}

impl<'a> BackingReaderGuard<'a> {
    /// Returns the read-only byte slice of shard `shard_index`, or `None` if out of range.
    pub(crate) fn shard_bytes(&self, shard_index: usize) -> Option<&[u8]> {
        self.backing.shards.get(shard_index).map(AsRef::as_ref)
    }

    /// Re-verifies shard `shard_index` inode length and modification time before touching pages.
    pub(crate) fn check_shard_unchanged(&self, shard_index: usize) -> Result<(), MapError> {
        self.backing
            .shards
            .get(shard_index)
            .ok_or(MapError::Changed { what: "shard" })?
            .check_unchanged()
    }

    /// Re-verifies every shard's open inode length and modification time.
    #[cfg(test)]
    pub(crate) fn verify_unchanged(&self) -> Result<(), MapError> {
        self.backing.verify_unchanged()
    }
}

/// Shared read-only immutable host-weight backing for one checkpoint (single file or split set).
///
/// Multiple workers or loader threads can share the underlying read-only `MAP_SHARED` inode pages
/// concurrently with zero extra copies and zero writeback. When reclaimed under pressure,
/// [`Self::reclaim_under_pressure`] signals fast exit to any staging loop, drains all active
/// readers via `reclaim_lock`, marks the handle reclaimed, and releases mapped PTEs + clean
/// OS page cache via [`MappedFile::unmap`] and [`MappedFile::drop_cache`].
#[derive(Debug)]
pub(crate) struct SharedHostWeightBacking {
    logical_id: LogicalBackingId,
    class: HostBackingClass,
    shards: Vec<MappedFile>,
    total_bytes: u64,
    reclaim_lock: RwLock<bool>,
    reclaimed_fast: AtomicBool,
    fully_promoted: AtomicBool,
    regions_staged: AtomicUsize,
    bytes_served: AtomicU64,
}

impl SharedHostWeightBacking {
    /// Opens read-only shared immutable host-weight backing for local checkpoint `shards` after
    /// verifying `storage_guard::LocalGuard` and transactional [`HostFacts`] admission.
    ///
    /// Returns `Ok(Ok(Arc<Self>))` when admitted, `Ok(Err(reason))` for a clean policy/headroom
    /// fallback to cold loading, and `Err` only when mapping an admitted file fails unexpectedly.
    pub(crate) fn open_admitted(
        shards: &[PathBuf],
        expected_lens: &[u64],
        integrated_device: bool,
    ) -> Result<Result<Arc<Self>, &'static str>, EngError> {
        if shards.is_empty() || shards.len() != expected_lens.len() {
            return Ok(Err("invalid_shard_metadata"));
        }
        let Ok(guard) = crate::storage_guard::LocalGuard::new() else {
            return Ok(Err("storage_guard_unavailable"));
        };
        let mut total_bytes = 0u64;
        for (path, &expected_len) in shards.iter().zip(expected_lens.iter()) {
            if guard.check(path, "host weight backing").is_err() {
                return Ok(Err("non_local_storage"));
            }
            total_bytes = total_bytes.saturating_add(expected_len);
        }
        let Ok(host) = HostFacts::read("host weight backing", "weights") else {
            return Ok(Err("host_facts_unavailable"));
        };
        match evaluate_host_backing_admission(&host, total_bytes, integrated_device) {
            HostBackingAdmission::FallbackCold(reason) => Ok(Err(reason)),
            HostBackingAdmission::Admit { class, .. } => {
                let mut mapped = Vec::with_capacity(shards.len());
                for (path, &expected_len) in shards.iter().zip(expected_lens.iter()) {
                    let mf = MappedFile::open(path, expected_len).map_err(|e| {
                        EngError::Checkpoint(format!(
                            "host weight backing map {}: {e}",
                            path.display()
                        ))
                    })?;
                    mapped.push(mf);
                }
                let logical_id = LogicalBackingId::from_mapped_shards(
                    &mapped,
                    LogicalRegionKind::WholeCheckpoint,
                )?;
                Ok(Ok(Arc::new(Self {
                    logical_id,
                    class,
                    shards: mapped,
                    total_bytes,
                    reclaim_lock: RwLock::new(false),
                    reclaimed_fast: AtomicBool::new(false),
                    fully_promoted: AtomicBool::new(false),
                    regions_staged: AtomicUsize::new(0),
                    bytes_served: AtomicU64::new(0),
                })))
            }
        }
    }

    /// Opens backing from already-open read-only file handles (`File::try_clone`) after verifying
    /// local storage, open-time modification timestamps, and transactional admission. Used by
    /// [`crate::weights::GgufWeights`].
    pub(crate) fn from_open_shards(
        files: &[File],
        paths: &[PathBuf],
        expected_lens: &[u64],
        expected_mtimes: &[SystemTime],
        integrated_device: bool,
    ) -> Result<Result<Arc<Self>, &'static str>, EngError> {
        if files.is_empty()
            || files.len() != paths.len()
            || files.len() != expected_lens.len()
            || files.len() != expected_mtimes.len()
        {
            return Ok(Err("invalid_shard_metadata"));
        }
        let Ok(guard) = crate::storage_guard::LocalGuard::new() else {
            return Ok(Err("storage_guard_unavailable"));
        };
        let mut total_bytes = 0u64;
        for (path, &expected_len) in paths.iter().zip(expected_lens.iter()) {
            if guard.check(path, "host weight backing").is_err() {
                return Ok(Err("non_local_storage"));
            }
            total_bytes = total_bytes.saturating_add(expected_len);
        }
        let Ok(host) = HostFacts::read("host weight backing", "weights") else {
            return Ok(Err("host_facts_unavailable"));
        };
        match evaluate_host_backing_admission(&host, total_bytes, integrated_device) {
            HostBackingAdmission::FallbackCold(reason) => Ok(Err(reason)),
            HostBackingAdmission::Admit { class, .. } => {
                let mut mapped = Vec::with_capacity(files.len());
                for (((file, path), &expected_len), &expected_mtime) in files
                    .iter()
                    .zip(paths.iter())
                    .zip(expected_lens.iter())
                    .zip(expected_mtimes.iter())
                {
                    let cloned = file.try_clone().map_err(|e| {
                        EngError::Checkpoint(format!(
                            "host weight backing clone {}: {e}",
                            path.display()
                        ))
                    })?;
                    let mf = MappedFile::from_file(cloned, expected_len, expected_mtime).map_err(
                        |e| {
                            EngError::Checkpoint(format!(
                                "host weight backing map {}: {e}",
                                path.display()
                            ))
                        },
                    )?;
                    mapped.push(mf);
                }
                let logical_id = LogicalBackingId::from_mapped_shards(
                    &mapped,
                    LogicalRegionKind::WholeCheckpoint,
                )?;
                Ok(Ok(Arc::new(Self {
                    logical_id,
                    class,
                    shards: mapped,
                    total_bytes,
                    reclaim_lock: RwLock::new(false),
                    reclaimed_fast: AtomicBool::new(false),
                    fully_promoted: AtomicBool::new(false),
                    regions_staged: AtomicUsize::new(0),
                    bytes_served: AtomicU64::new(0),
                })))
            }
        }
    }

    pub(crate) const fn logical_id(&self) -> LogicalBackingId {
        self.logical_id
    }

    pub(crate) const fn class(&self) -> HostBackingClass {
        self.class
    }

    pub(crate) const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub(crate) fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub(crate) fn shard_len(&self, shard_index: usize) -> Option<u64> {
        self.shards.get(shard_index).map(MappedFile::len)
    }

    pub(crate) fn is_reclaimed(&self) -> bool {
        self.reclaimed_fast.load(Ordering::Acquire)
    }

    pub(crate) fn is_fully_promoted(&self) -> bool {
        self.fully_promoted.load(Ordering::Acquire)
    }

    pub(crate) fn mark_fully_promoted(&self) {
        self.fully_promoted.store(true, Ordering::Release);
    }

    pub(crate) fn regions_staged(&self) -> usize {
        self.regions_staged.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn bytes_served(&self) -> u64 {
        self.bytes_served.load(Ordering::Relaxed)
    }

    /// Projects this backing's reclaimable vs non-reclaimable footprint onto the shared
    /// [`crate::family::mem::resource_cost::MemoryHeadroomInput`] bridge (aligned with
    /// `HostFacts`, `HostLedger`, `TierPlan`, and `ResourceLedger` without introducing a second
    /// resource authority).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "shared headroom accounting bridge for ResourceLedger and TierPlan callers"
        )
    )]
    pub(crate) fn headroom_input(
        &self,
        host: &HostFacts,
        transient_pinned_bytes: u64,
        active_sessions: usize,
    ) -> crate::family::mem::resource_cost::MemoryHeadroomInput {
        let usable_host_cap = host
            .total()
            .saturating_sub(host.os_floor())
            .saturating_sub(host.others_promised());
        let spare_bytes = host.payload_spare().min(usable_host_cap);
        let backing_active =
            if !self.is_reclaimed() && self.class == HostBackingClass::ReclaimableFileBacked {
                self.total_bytes
            } else {
                0
            };
        let capacity_bytes = if host.cgroup_payload_room().is_some() {
            usable_host_cap
                .min(spare_bytes.saturating_add(backing_active))
                .max(spare_bytes)
        } else {
            usable_host_cap
        };
        let committed_physical_bytes = capacity_bytes.saturating_sub(spare_bytes);
        let reclaimable_bytes = backing_active.min(committed_physical_bytes);
        crate::family::mem::resource_cost::MemoryHeadroomInput {
            capacity_bytes,
            committed_physical_bytes,
            reclaimable_bytes,
            transient_peak_bytes: transient_pinned_bytes,
            active_sessions,
        }
    }

    /// Re-verifies every mapped shard's inode length and modification time.
    pub(crate) fn verify_unchanged(&self) -> Result<(), MapError> {
        for shard in &self.shards {
            shard.check_unchanged()?;
        }
        Ok(())
    }

    /// Acquires a concurrent shared reader guard unless this backing has been reclaimed.
    pub(crate) fn acquire_reader(&self) -> Option<BackingReaderGuard<'_>> {
        if self.reclaimed_fast.load(Ordering::Acquire) {
            return None;
        }
        let guard = self.reclaim_lock.read().unwrap_or_else(|e| e.into_inner());
        if *guard {
            return None;
        }
        Some(BackingReaderGuard {
            backing: self,
            _read_guard: guard,
        })
    }

    /// Copies `dst.len()` immutable weight bytes from `(shard_index, offset)` into `dst` without
    /// issuing `pread` syscalls, fanning out across up to `threads` scoped workers for large
    /// chunks (`>= 4 MiB`).
    ///
    /// Returns `Ok(true)` when served from shared backing, `Ok(false)` when this backing has been
    /// reclaimed (caller falls back cleanly to positioned file I/O), and `Err` on bounds error,
    /// external file mutation, or worker thread panic.
    pub(crate) fn copy_range(
        &self,
        shard_index: usize,
        offset: u64,
        dst: &mut [u8],
        threads: usize,
    ) -> Result<bool, EngError> {
        let Some(guard) = self.acquire_reader() else {
            return Ok(false);
        };
        let Some(slice) = guard.shard_bytes(shard_index) else {
            return Err(EngError::BadRequest(format!(
                "host weight backing: shard {shard_index} out of range"
            )));
        };
        let start = usize::try_from(offset).map_err(|_| {
            EngError::BadRequest("host weight backing: offset overflows usize".into())
        })?;
        let end = start.checked_add(dst.len()).ok_or_else(|| {
            EngError::BadRequest("host weight backing: range overflows usize".into())
        })?;
        if end > slice.len() {
            return Err(EngError::BadRequest(format!(
                "host weight backing: range {start}..{end} exceeds shard length {}",
                slice.len()
            )));
        }
        guard.check_shard_unchanged(shard_index).map_err(|e| {
            EngError::Checkpoint(format!(
                "host weight backing: shard {shard_index} changed before copy: {e}"
            ))
        })?;
        let src = &slice[start..end];
        let workers = threads.clamp(1, MAX_COPY_THREADS);
        if workers <= 1 || dst.len() < PARALLEL_COPY_MIN_BYTES {
            dst.copy_from_slice(src);
        } else {
            let raw_chunk = dst.len().div_ceil(workers);
            let chunk_size = raw_chunk
                .div_ceil(PARALLEL_COPY_ALIGN)
                .saturating_mul(PARALLEL_COPY_ALIGN)
                .max(PARALLEL_COPY_ALIGN);
            if chunk_size >= dst.len() {
                dst.copy_from_slice(src);
            } else {
                let panicked = std::thread::scope(|scope| {
                    let mut dst_chunks = dst.chunks_mut(chunk_size);
                    let mut src_chunks = src.chunks(chunk_size);
                    let first_dst = dst_chunks.next().expect("non-empty dst");
                    let first_src = src_chunks.next().expect("non-empty src");
                    let mut handles = Vec::with_capacity(workers - 1);
                    for (d, s) in dst_chunks.zip(src_chunks) {
                        handles.push(scope.spawn(move || d.copy_from_slice(s)));
                    }
                    first_dst.copy_from_slice(first_src);
                    let mut any_panic = false;
                    for handle in handles {
                        if handle.join().is_err() {
                            any_panic = true;
                        }
                    }
                    any_panic
                });
                if panicked {
                    return Err(EngError::Checkpoint(
                        "host weight backing: parallel copy worker panicked".into(),
                    ));
                }
            }
        }
        self.bytes_served
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(true)
    }

    /// Independently stages one [`WeightRegionExtent`] into the OS page cache through
    /// `MADV_WILLNEED` + bounded non-pinning touch with mid-flight pressure rechecks and
    /// cancellation. Never locks or pins host RAM, and declines promotion inside bounded cgroups
    /// where promoting `inactive_file` -> `active_file` would shrink `cgroup_payload_room`.
    pub(crate) fn stage_region(
        &self,
        extent: WeightRegionExtent,
        cancel: &AtomicBool,
    ) -> Result<RegionStageOutcome, EngError> {
        let total_region_bytes = extent.len.max(1);
        let check_admitted = || -> bool {
            let Ok(host) = HostFacts::read("host weight region stage", "weights") else {
                return false;
            };
            if host.cgroup_payload_room().is_some() {
                return false;
            }
            matches!(
                evaluate_host_backing_admission(&host, total_region_bytes, false),
                HostBackingAdmission::Admit { .. }
            )
        };
        if !check_admitted() {
            return Ok(RegionStageOutcome {
                shard_index: extent.shard_index,
                offset: extent.offset,
                len: extent.len,
                bytes_touched: 0,
                aborted_pressure: true,
                canceled: false,
            });
        }
        self.stage_region_with_pressure_check(
            extent,
            cancel,
            REGION_TOUCH_CHUNK_BYTES,
            REGION_PRESSURE_RECHECK_BYTES,
            |_remaining| check_admitted(),
        )
    }

    pub(crate) fn stage_region_with_pressure_check(
        &self,
        extent: WeightRegionExtent,
        cancel: &AtomicBool,
        touch_chunk_bytes: usize,
        recheck_bytes: u64,
        mut pressure_ok: impl FnMut(u64) -> bool,
    ) -> Result<RegionStageOutcome, EngError> {
        let Some(guard) = self.acquire_reader() else {
            return Ok(RegionStageOutcome {
                shard_index: extent.shard_index,
                offset: extent.offset,
                len: extent.len,
                bytes_touched: 0,
                aborted_pressure: true,
                canceled: false,
            });
        };
        let Some(shard) = self.shards.get(extent.shard_index) else {
            return Err(EngError::BadRequest(format!(
                "host weight backing: region shard {} out of range",
                extent.shard_index
            )));
        };
        let start = usize::try_from(extent.offset)
            .map_err(|_| EngError::BadRequest("region offset overflows usize".into()))?;
        let len_usize = usize::try_from(extent.len)
            .map_err(|_| EngError::BadRequest("region len overflows usize".into()))?;
        let end = start
            .checked_add(len_usize)
            .ok_or_else(|| EngError::BadRequest("region end overflows usize".into()))?;
        let slice = guard.shard_bytes(extent.shard_index).expect("checked");
        if end > slice.len() {
            return Err(EngError::BadRequest(format!(
                "host weight backing: region {start}..{end} exceeds shard length {}",
                slice.len()
            )));
        }
        guard
            .check_shard_unchanged(extent.shard_index)
            .map_err(|e| {
                EngError::Checkpoint(format!(
                    "host weight backing: shard {} changed before stage: {e}",
                    extent.shard_index
                ))
            })?;
        #[cfg(target_os = "linux")]
        if len_usize > 0 {
            let _ = shard.prefetch(start..end);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = shard;

        let step = touch_chunk_bytes.max(4096);
        let recheck = recheck_bytes.max(4096);
        let mut cursor = start;
        let mut touched = 0u64;
        let mut since_check = 0u64;
        let mut aborted_pressure = false;
        let mut canceled = false;
        let mut checksum = 0u8;
        while cursor < end {
            if cancel.load(Ordering::Acquire) || self.reclaimed_fast.load(Ordering::Acquire) {
                canceled = cancel.load(Ordering::Acquire);
                aborted_pressure = !canceled;
                break;
            }
            let next = cursor.saturating_add(step).min(end);
            // Fault one byte per 4 KiB OS page inside this chunk (including any unaligned tail
            // page) without allocating a copy buffer or dirtying pages.
            let mut page = cursor;
            while page < next {
                checksum ^= slice[page];
                page = page.saturating_add(4096);
            }
            if next > cursor {
                checksum ^= slice[next - 1];
            }
            let delta = (next - cursor) as u64;
            touched = touched.saturating_add(delta);
            since_check = since_check.saturating_add(delta);
            cursor = next;
            if since_check >= recheck && cursor < end {
                since_check = 0;
                let remaining = (end - cursor) as u64;
                if !pressure_ok(remaining) {
                    aborted_pressure = true;
                    break;
                }
            }
        }
        std::hint::black_box(checksum);
        if touched > 0 && !aborted_pressure && !canceled {
            self.regions_staged.fetch_add(1, Ordering::Relaxed);
        }
        Ok(RegionStageOutcome {
            shard_index: extent.shard_index,
            offset: extent.offset,
            len: extent.len,
            bytes_touched: touched,
            aborted_pressure,
            canceled,
        })
    }

    /// Reclaims mapped PTEs and clean OS file page cache under memory pressure.
    ///
    /// Signals active staging loops to exit, drains every concurrent reader via the exclusive
    /// write lock so no concurrent read can re-fault pages past `MADV_DONTNEED`, marks this handle
    /// reclaimed, and releases mapped PTEs (`MADV_DONTNEED`) + clean page cache
    /// (`POSIX_FADV_DONTNEED`) on Linux 64-bit.
    pub(crate) fn reclaim_under_pressure(&self) -> u64 {
        self.reclaimed_fast.store(true, Ordering::Release);
        let mut reclaimed = self.reclaim_lock.write().unwrap_or_else(|e| e.into_inner());
        if *reclaimed {
            return 0;
        }
        *reclaimed = true;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        for shard in &self.shards {
            if let Ok(len) = usize::try_from(shard.len()) {
                let _ = shard.unmap(0..len);
                let _ = shard.drop_cache(0..len);
            }
        }
        self.total_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn sample_facts(total_gib: u64, avail_gib: u64, cgroup_room_gib: Option<u64>) -> HostFacts {
        let total_kb = total_gib * 1024 * 1024;
        let avail_kb = avail_gib * 1024 * 1024;
        let meminfo = format!("MemTotal: {total_kb} kB\nMemAvailable: {avail_kb} kB\n");
        let mut facts = HostFacts::from_meminfo(
            "test host backing",
            &meminfo,
            cgroup_room_gib.map(|g| g * GIB),
        )
        .expect("facts");
        if let Some(room) = cgroup_room_gib {
            facts = facts.with_reclaimable_cache(0);
            let _ = room;
        }
        facts
    }

    #[test]
    fn host_weight_backing_switch_is_default_off_with_fail_closed_rollback() {
        assert!(!host_weight_backing_qualified_default());
        assert!(!resolve_host_weight_backing_os(None, false));
        assert!(resolve_host_weight_backing_os(None, true));
        assert!(resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("1")),
            false
        ));
        assert!(resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("true")),
            false
        ));
        assert!(!resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("0")),
            true
        ));
        assert!(!resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("false")),
            true
        ));
        assert!(!resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("off")),
            true
        ));
        assert!(!resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("no")),
            true
        ));
        assert!(!resolve_host_weight_backing_os(
            Some(std::ffi::OsStr::new("garbled")),
            true
        ));
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(!resolve_host_weight_backing_os(
                Some(std::ffi::OsStr::from_bytes(b"\xff")),
                true
            ));
        }
        assert!(HostBackingClass::ReclaimableFileBacked.is_os_reclaimable());
        assert!(HostBackingClass::ColdStorageFallback.is_os_reclaimable());
        assert!(!HostBackingClass::PinnedTransferRing.is_os_reclaimable());
    }

    #[test]
    fn admission_distinguishes_discrete_uma_bare_and_cgroup_pressure() {
        let roomy = sample_facts(64, 48, None);
        assert!(matches!(
            evaluate_host_backing_admission(&roomy, 20 * GIB, false),
            HostBackingAdmission::Admit {
                class: HostBackingClass::ReclaimableFileBacked,
                ..
            }
        ));
        assert_eq!(
            evaluate_host_backing_admission(&roomy, 20 * GIB, true),
            HostBackingAdmission::FallbackCold("integrated_unified_memory_uses_cold_stream")
        );
        let tight_cg = sample_facts(64, 48, Some(16));
        assert_eq!(
            evaluate_host_backing_admission(&tight_cg, 20 * GIB, false),
            HostBackingAdmission::FallbackCold("cgroup_room_insufficient")
        );
        let roomy_cg = sample_facts(64, 48, Some(28));
        assert!(matches!(
            evaluate_host_backing_admission(&roomy_cg, 20 * GIB, false),
            HostBackingAdmission::Admit {
                class: HostBackingClass::ReclaimableFileBacked,
                ..
            }
        ));
        let low_host = sample_facts(64, 9, None);
        assert_eq!(
            evaluate_host_backing_admission(&low_host, 4 * GIB, false),
            HostBackingAdmission::FallbackCold("host_spare_below_margin")
        );
        // Uncapped host spare must cover `total_bytes + HOST_MARGIN_BYTES` (not merely `total_bytes`).
        let tight_host = sample_facts(64, 24, None);
        assert_eq!(
            evaluate_host_backing_admission(&tight_host, 15 * GIB, false),
            HostBackingAdmission::FallbackCold("host_spare_insufficient_for_backing")
        );
        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n";
        let refusal = EngError::MemoryPlan("simulated bare cgroup".into());
        let bare = HostFacts::bare("test", "weights", &refusal, meminfo).expect("bare");
        assert_eq!(
            evaluate_host_backing_admission(&bare, 4 * GIB, false),
            HostBackingAdmission::FallbackCold("unverified_cgroup_provenance")
        );
        // Provenance::Unified must always be refused even if `integrated_device` is false.
        let unified = HostFacts::from_unified(64 * GIB);
        assert_eq!(
            evaluate_host_backing_admission(&unified, 4 * GIB, false),
            HostBackingAdmission::FallbackCold("integrated_unified_memory_uses_cold_stream")
        );
    }

    #[test]
    fn stable_logical_id_concurrent_readers_region_staging_and_reclaim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shard_a = dir.path().join("model-00001-of-00002.gguf");
        let shard_b = dir.path().join("model-00002-of-00002.gguf");
        let payload_a: Vec<u8> = (0..(128 * 1024usize)).map(|i| (i % 251) as u8).collect();
        let payload_b: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i * 7 + 3) % 251) as u8)
            .collect();
        std::fs::write(&shard_a, &payload_a).expect("write a");
        std::fs::write(&shard_b, &payload_b).expect("write b");

        let paths = vec![shard_a.clone(), shard_b.clone()];
        let lens = vec![payload_a.len() as u64, payload_b.len() as u64];
        let id1 = LogicalBackingId::from_local_shards(&paths, LogicalRegionKind::WholeCheckpoint)
            .expect("id1");
        let id2 = LogicalBackingId::from_local_shards(&paths, LogicalRegionKind::WholeCheckpoint)
            .expect("id2");
        assert_eq!(id1, id2);
        assert_eq!(id1.short_hex().len(), 16);
        let expert_id = id1.sub_region(
            1,
            LogicalRegionKind::ExpertBlock {
                layer: 3,
                expert: 17,
            },
        );
        assert_eq!(expert_id.checkpoint_digest, id1.checkpoint_digest);
        assert_eq!(expert_id.shard_index, 1);

        // Open directly via open_admitted (may skip on non-Linux or Provenance::Bare hosts).
        let opened = SharedHostWeightBacking::open_admitted(&paths, &lens, false).expect("open");
        let backing = match opened {
            Ok(b) => b,
            Err(reason) => {
                assert!(
                    reason == "unverified_cgroup_provenance"
                        || reason == "cgroup_room_insufficient"
                        || reason == "host_spare_below_margin"
                        || reason == "host_spare_insufficient_for_backing"
                        || (!cfg!(target_os = "linux") && reason == "host_facts_unavailable"),
                    "unexpected admission refusal: {reason}"
                );
                // Still exercise the core SharedHostWeightBacking reader/staging/reclaim engine
                // directly over MappedFile on Provenance::Bare / non-Linux hosts.
                let mapped = vec![
                    MappedFile::open(&shard_a, payload_a.len() as u64).expect("map a"),
                    MappedFile::open(&shard_b, payload_b.len() as u64).expect("map b"),
                ];
                let mapped_id = LogicalBackingId::from_mapped_shards(
                    &mapped,
                    LogicalRegionKind::WholeCheckpoint,
                )
                .expect("mapped id");
                assert_eq!(mapped_id, id1);
                Arc::new(SharedHostWeightBacking {
                    logical_id: mapped_id,
                    class: HostBackingClass::ReclaimableFileBacked,
                    shards: mapped,
                    total_bytes: (payload_a.len() + payload_b.len()) as u64,
                    reclaim_lock: RwLock::new(false),
                    reclaimed_fast: AtomicBool::new(false),
                    fully_promoted: AtomicBool::new(false),
                    regions_staged: AtomicUsize::new(0),
                    bytes_served: AtomicU64::new(0),
                })
            }
        };

        assert_eq!(backing.logical_id(), id1);
        assert_eq!(backing.class(), HostBackingClass::ReclaimableFileBacked);
        assert_eq!(
            backing.total_bytes(),
            (payload_a.len() + payload_b.len()) as u64
        );

        // Concurrent readers across 4 threads.
        std::thread::scope(|scope| {
            for t in 0..4usize {
                let b = Arc::clone(&backing);
                let pa = &payload_a;
                let pb = &payload_b;
                scope.spawn(move || {
                    let guard = b.acquire_reader().expect("reader guard");
                    assert!(guard.verify_unchanged().is_ok());
                    let mut out_a = vec![0u8; pa.len()];
                    assert!(b.copy_range(0, 0, &mut out_a, (t % 2) + 1).expect("copy a"));
                    assert_eq!(out_a, *pa);
                    let mut out_b = vec![0u8; 16 * 1024];
                    assert!(b.copy_range(1, 8192, &mut out_b, 2).expect("copy b"));
                    assert_eq!(out_b, pb[8192..8192 + 16 * 1024]);
                });
            }
        });
        assert!(backing.bytes_served() >= (4 * (payload_a.len() + 16 * 1024)) as u64);

        // Independent weight-region staging: aborted stage does NOT increment `regions_staged`,
        // while clean completion (including unaligned tail-page ranges) does.
        let region = WeightRegionExtent::new(
            0,
            16 * 1024 + 90,
            64 * 1024 + 20,
            LogicalRegionKind::ExpertBlock {
                layer: 0,
                expert: 4,
            },
        );
        let cancel = AtomicBool::new(false);
        let aborted = backing
            .stage_region_with_pressure_check(region, &cancel, 8 * 1024, 16 * 1024, |_| false)
            .expect("stage abort");
        assert!(aborted.aborted_pressure);
        assert!(!aborted.canceled);
        assert!(aborted.bytes_touched > 0 && aborted.bytes_touched < region.len);
        assert_eq!(backing.regions_staged(), 0);

        let completed = backing
            .stage_region_with_pressure_check(region, &cancel, 8 * 1024, 16 * 1024, |_| true)
            .expect("stage complete");
        assert!(!completed.aborted_pressure);
        assert!(!completed.canceled);
        assert_eq!(completed.bytes_touched, region.len);
        assert_eq!(backing.regions_staged(), 1);

        // Shared headroom bridge projects active reclaimable file-backed bytes cleanly into
        // `MemoryHeadroomInput` across both uncapped hosts and bounded cgroups without breaching
        // `os_floor` or introducing a second memory authority.
        let sample_host = sample_facts(64, 48, None);
        let usable_uncapped = sample_host
            .total()
            .saturating_sub(sample_host.os_floor())
            .saturating_sub(sample_host.others_promised());
        let active_headroom = backing.headroom_input(&sample_host, 64 << 20, 2);
        assert_eq!(active_headroom.capacity_bytes, usable_uncapped);
        assert_eq!(
            active_headroom.free_physical_bytes(),
            sample_host.payload_spare()
        );
        assert_eq!(active_headroom.reclaimable_bytes, backing.total_bytes());
        assert!(active_headroom.available_with_reclaim_bytes() <= usable_uncapped);
        assert_eq!(active_headroom.transient_peak_bytes, 64 << 20);
        assert_eq!(active_headroom.active_sessions, 2);

        let bounded_host = sample_facts(64, 48, Some(16));
        let bounded_headroom = backing.headroom_input(&bounded_host, 32 << 20, 1);
        assert_eq!(
            bounded_headroom.free_physical_bytes(),
            bounded_host.payload_spare()
        );
        assert_eq!(bounded_headroom.reclaimable_bytes, backing.total_bytes());
        assert!(bounded_headroom.available_with_reclaim_bytes() <= usable_uncapped);

        // Pressure reclamation waits for active readers to finish before unmapping/evicting.
        let (tx, rx) = std::sync::mpsc::channel();
        let active_guard = backing.acquire_reader().expect("active reader");
        let b_reclaim = Arc::clone(&backing);
        let reclaim_thread = std::thread::spawn(move || {
            let _ = tx.send(());
            b_reclaim.reclaim_under_pressure()
        });
        rx.recv().expect("reclaim started");
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert!(
            !reclaim_thread.is_finished(),
            "reclaim must wait for active BackingReaderGuard to drop"
        );
        drop(active_guard);
        let freed = reclaim_thread.join().expect("reclaim join");
        assert_eq!(freed, (payload_a.len() + payload_b.len()) as u64);
        assert!(backing.is_reclaimed());
        assert_eq!(
            backing.headroom_input(&sample_host, 0, 1).reclaimable_bytes,
            0
        );
        assert_eq!(backing.reclaim_under_pressure(), 0);
        assert!(backing.acquire_reader().is_none());
        let mut fallback_buf = vec![0u8; 4096];
        assert!(
            !backing
                .copy_range(0, 0, &mut fallback_buf, 1)
                .expect("fallback")
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn open_admitted_refuses_non_local_nfs_shards() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shard = dir.path().join("model.gguf");
        std::fs::write(&shard, vec![0x5Au8; 8192]).expect("write");
        let res = crate::storage_guard::seam::with_nfs_at(dir.path(), || {
            SharedHostWeightBacking::open_admitted(std::slice::from_ref(&shard), &[8192], false)
                .expect("result")
        });
        assert_eq!(res.unwrap_err(), "non_local_storage");
    }
}
