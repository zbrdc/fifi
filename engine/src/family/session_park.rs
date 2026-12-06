//! Session-pool-independent idle-session parking, block-deduplicated KV storage, and budgeted
//! semantic GDN anchors.
//!
//! Host builds compile and test [`SessionParkConfig`], [`FreelistSpillStore`],
//! [`SessionParkStore`], [`SessionParkTelemetry`], and [`TierThroughputEstimator`]. Under
//! `native-cuda`, bounded ping-pong pinned staging transfers missing 128-token KV blocks, tail KV
//! rows, and exact byte-for-byte DeltaNet/conv buffers between GPU device memory and the tiered
//! host/peer/NVMe store.

#![cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "CUDA session parking hosts construct and drive SessionParkStore under native-cuda"
    )
)]

use std::collections::{HashMap, VecDeque};
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::EngError;
use crate::family::kv_disk::cost_model::{
    OverlapBackend, OverlapContext, PayloadSizeBucket, ReadDistributionTracker, RestoreAction,
    RestorePipelineMode, ShadowAuditCounters, StorageAccessPattern, StorageDeviceProfile,
    StorageWorkloadLoad, estimate_restore_cost, shadow_observe_restore,
};
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::mem::resource_cost::{
    ContentionState, HardwareClass, ResourceCostEstimator, TransferChannel,
};
#[cfg(any(feature = "native-cuda", test))]
use crate::family::parking::{PARK_FORMAT_VERSION, ParkProfile};
use crate::family::parking::{ParkIdentity, ParkKey, ParkStore, ParkedPayload};
use crate::family::step::chunk_identity::{
    CausalChunkNamespace, CausalNamespaceSpec, RollingPrefixChain, SequenceAtom,
    advance_recurrent_basis, gdn_zero_basis,
};
#[cfg(any(feature = "native-cuda", test))]
use crate::family::step::chunk_identity::{RopeAndLayoutSpec, park_template_digest};
use crate::family::step::dormant_stage::{BlockPlaneLayout, ChunkId};
use crate::family::step::peer_tier::PeerTierConfig;

#[cfg(feature = "native-cuda")]
use crate::family::decode_step::state_layout::{KvPool, StateLayout};
#[cfg(feature = "native-cuda")]
use crate::family::session::PrefixIdentity;
#[cfg(any(feature = "native-cuda", test))]
use crate::family::step::chunk_identity::{gguf_model_and_tokenizer_digests, step_text_digests};
#[cfg(feature = "native-cuda")]
use crate::family::step::dormant_exec::StepPlanSpec;
#[cfg(any(feature = "native-cuda", test))]
use crate::family::step::layout::PositionEncoding;
#[cfg(feature = "native-cuda")]
use crate::family::step::state::State;
#[cfg(feature = "native-cuda")]
use crate::family::step_dims::KvMode;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf};
#[cfg(any(feature = "native-cuda", test))]
use crate::tokenizer::TokenizerIdentity;
#[cfg(any(feature = "native-cuda", test))]
use crate::weights::GgufHeader;

pub(crate) const BLOCK_TOKENS: usize = 128;
pub(crate) const DEFAULT_ANCHOR_MAX_ENTRIES: usize = 8;
pub(crate) const DEFAULT_GDN_ANCHOR_BUDGET_MIB: u64 = 512;
pub(crate) const DEFAULT_PARK_BUDGET_MIB: u64 = 2048;
pub(crate) const DEFAULT_STAGING_SLOT_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const DEFAULT_LOW_WATERMARK_PCT: u8 = 70;
pub(crate) const DEFAULT_HIGH_WATERMARK_PCT: u8 = 85;
pub(crate) const DEFAULT_IDLE_TIMEOUT_MS: u64 = 15_000;
pub(crate) const DEFAULT_MAX_ANCHORS_PER_LINEAGE: usize = 3;
const DEFAULT_ENV_PARK_MODE: SessionParkMode = SessionParkMode::Off;
const MAX_STAGING_TOTAL_BYTES: usize = 4 * 1024 * 1024;
const MAX_RECYCLED_GDN_BUFFERS: usize = 8;
#[cfg(unix)]
const SPILL_WRITER_QUEUE_CAP: usize = 256;

const DEFAULT_PEER_BPS: f64 = 20.0e9;
const DEFAULT_HOST_RAM_BPS: f64 = 18.0e9;
const DEFAULT_NVME_BPS: f64 = 3.0e9;
const EWMA_ALPHA: f64 = 0.25;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("session_park: {}", detail.into()))
}

fn parse_bool_str(name: &str, raw: Option<&str>, default: bool) -> Result<bool, EngError> {
    let Some(v) = raw else {
        return Ok(default);
    };
    let trimmed = v.trim();
    if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("on")
    {
        Ok(true)
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Ok(false)
    } else {
        Err(bad_request(format!("invalid {name}={v:?}")))
    }
}

fn parse_env_opt(name: &str) -> Result<Option<String>, EngError> {
    match std::env::var(name) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
    }
}

/// Host-memory sizing and guard helpers shared across CUDA backends.
#[derive(Debug)]
pub(crate) struct SingleEngineGuard {
    flag: &'static AtomicBool,
    committed: bool,
}

impl SingleEngineGuard {
    pub(crate) fn acquire(flag: &'static AtomicBool, message: &str) -> Result<Self, EngError> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| EngError::BadRequest(message.to_owned()))?;
        Ok(Self {
            flag,
            committed: false,
        })
    }

    pub(crate) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for SingleEngineGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.flag.store(false, Ordering::Release);
        }
    }
}

#[cfg(feature = "native-cuda")]
pub(crate) const HOST_HEADROOM: usize = crate::family::mem::HOST_HEADROOM_BYTES as usize;

#[cfg(feature = "native-cuda")]
fn prefix_size_overflow() -> EngError {
    EngError::MemoryPlan("prefix entry: a size overflows".to_owned())
}

#[cfg(feature = "native-cuda")]
pub(crate) fn export_bytes(
    layout: &StateLayout,
    positions: usize,
) -> Result<(usize, usize), EngError> {
    let pool = layout.delta;
    let per_layer = pool
        .rec_values
        .checked_add(pool.conv_values)
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .and_then(|bytes| bytes.checked_mul(pool.layers))
        .ok_or_else(prefix_size_overflow)?;
    let mut total = per_layer;
    let mut temporary = if pool.layers == 0 {
        0
    } else {
        pool.rec_values
            .max(pool.conv_values)
            .checked_mul(size_of::<f32>())
            .ok_or_else(prefix_size_overflow)?
    };
    for ordinal in 0..layout.kv.layers {
        for range in layout.kv.prefix_ranges(ordinal, positions)? {
            total = total
                .checked_add(range.bytes)
                .ok_or_else(prefix_size_overflow)?;
            temporary = temporary.max(range.bytes.min(crate::kernels::CHUNK_LIMIT));
        }
    }
    Ok((total, temporary))
}

#[cfg(feature = "native-cuda")]
pub(crate) fn entry_bytes(layout: &StateLayout, positions: usize) -> Result<usize, EngError> {
    Ok(export_bytes(layout, positions)?.0)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn pageable_required<'a>(
    states: impl Iterator<Item = (&'a StateLayout, usize)>,
) -> Result<usize, EngError> {
    let mut payload = 0usize;
    let mut peak = 0;
    for (layout, positions) in states {
        let (bytes, temporary) = export_bytes(layout, positions)?;
        payload = payload
            .checked_add(bytes)
            .ok_or_else(prefix_size_overflow)?;
        peak = peak.max(
            payload
                .checked_add(temporary)
                .ok_or_else(prefix_size_overflow)?,
        );
    }
    peak.checked_add(HOST_HEADROOM)
        .ok_or_else(prefix_size_overflow)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn admit_pageable<'a>(
    states: impl Iterator<Item = (&'a StateLayout, usize)>,
) -> Result<bool, EngError> {
    let required = pageable_required(states)?;
    let available = match crate::family::mem::HostFacts::read(
        "q36 pageable prefix",
        "q36 pageable prefix",
    ) {
        Ok(host) => usize::try_from(host.budget()).unwrap_or(usize::MAX),
        Err(error) => {
            eprintln!(
                "q36 cuda: pageable prefix host budget: probe unavailable ({}); proceeding without the check",
                error.describe()
            );
            return Ok(true);
        }
    };
    Ok(admit_or_log(required, available))
}

#[cfg(feature = "native-cuda")]
pub(crate) fn admit_or_log(required: usize, available: usize) -> bool {
    if required > available {
        eprintln!(
            "q36 cuda: pageable prefix host budget: skip save (need {required} bytes, have {available} bytes); the request is unaffected"
        );
        return false;
    }
    true
}

#[cfg(feature = "native-cuda")]
pub(crate) fn byte_limit(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<Option<usize>, EngError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let bytes = value
        .to_str()
        .and_then(|value| value.trim().parse().ok())
        .ok_or_else(|| EngError::BadRequest(format!("{name} must be an unsigned byte count")))?;
    Ok(Some(bytes))
}

#[cfg(feature = "native-cuda")]
pub(crate) fn default_pin_bytes(
    checkpoint: usize,
    available: Option<usize>,
    max_retained: usize,
) -> usize {
    let full = checkpoint.saturating_mul(max_retained + 1);
    full.min(available.unwrap_or(0) / 2)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn planned_entries(
    checkpoint: usize,
    limit: usize,
    available: Option<usize>,
    max_retained: usize,
) -> usize {
    if checkpoint == 0 {
        return 0;
    }
    let retained = (limit / checkpoint).saturating_sub(1).min(max_retained);
    if retained == 0 {
        return 0;
    }
    for retained in (1..=retained).rev() {
        let required = checkpoint
            .checked_mul(retained + 1)
            .and_then(|bytes| bytes.checked_add(HOST_HEADROOM));
        if required.is_some_and(|bytes| available.is_some_and(|free| free >= bytes)) {
            return retained;
        }
    }
    0
}

#[cfg(feature = "native-cuda")]
pub(crate) fn admission_budget(probe: &'static str, refused: &str) -> Option<usize> {
    crate::family::mem::HostFacts::read(probe, "Qwen36")
        .map(|admission| usize::try_from(admission.budget()).ok())
        .inspect_err(|error| {
            eprintln!("q36 cuda: {probe} host probe failed ({error:?}); {refused}")
        })
        .ok()
        .flatten()
}

#[cfg(feature = "native-cuda")]
pub(crate) fn second_tiered_entry_refusal(
    payload: usize,
    capacity: usize,
    extra_budget: usize,
    available: Option<usize>,
) -> Option<&'static str> {
    if payload == 0 {
        return Some("the checkpoint payload is zero");
    }
    let Some(key) = capacity
        .checked_add(1)
        .and_then(|n| n.checked_mul(size_of::<u32>()))
    else {
        return Some("the full-context token key overflows");
    };
    let Some(entry) = payload.checked_add(key) else {
        return Some("the entry size overflows");
    };
    if entry > extra_budget {
        return Some("the extra budget is below the entry size");
    }
    match entry
        .checked_mul(2)
        .and_then(|both| both.checked_add(HOST_HEADROOM))
    {
        Some(required) if available.is_some_and(|free| free >= required) => None,
        _ => Some("available host memory is below two entries plus headroom"),
    }
}

/// Reason a pooled session was parked and its GPU resources reclaimed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParkReason {
    IdleTurnEnd,
    Cancelled,
    MemoryPressure,
    SeedIdle,
}

/// Storage tier currently holding a parked 128-token KV block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BlockTier {
    Peer,
    HostRam,
    Nvme,
}

/// Semantic boundary kind of a stored GDN anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnchorKind {
    Root,
    TurnPreThink,
    PostDecode,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "constructed by branch fork callers and tests")
    )]
    Fork,
}

/// Operating mode for Honeycomb session parking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SessionParkMode {
    #[default]
    Off,
    /// Retains recently active sessions warm in VRAM below `high_watermark_pct`, reclaiming
    /// oldest idle sessions down to `<= low_watermark_pct` on memory pressure, allocation demand,
    /// or `idle_timeout_ms`.
    Auto,
    /// Eagerly parks and reclaims every idle session immediately at turn end.
    Eager,
}

impl SessionParkMode {
    pub(crate) const fn is_armed(self) -> bool {
        !matches!(self, Self::Off)
    }
}

fn parse_session_park_mode(
    name: &str,
    raw: Option<&str>,
    default: SessionParkMode,
) -> Result<SessionParkMode, EngError> {
    let Some(v) = raw else {
        return Ok(default);
    };
    let trimmed = v.trim();
    if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Ok(SessionParkMode::Off)
    } else if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("pressure") {
        Ok(SessionParkMode::Auto)
    } else if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("eager")
    {
        Ok(SessionParkMode::Eager)
    } else {
        Err(bad_request(format!("invalid {name}={v:?}")))
    }
}

/// Sticky watermark hysteresis controller for pressure-aware session parking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PressureGate {
    low_wm_pct: u8,
    high_wm_pct: u8,
    under_pressure: bool,
}

impl Default for PressureGate {
    fn default() -> Self {
        Self::new(DEFAULT_LOW_WATERMARK_PCT, DEFAULT_HIGH_WATERMARK_PCT)
    }
}

impl PressureGate {
    pub(crate) const fn new(low_wm_pct: u8, high_wm_pct: u8) -> Self {
        Self {
            low_wm_pct,
            high_wm_pct,
            under_pressure: false,
        }
    }

    #[cfg(test)]
    pub(crate) const fn under_pressure(&self) -> bool {
        self.under_pressure
    }

    pub(crate) fn update(
        &mut self,
        allocated_cells: usize,
        total_cells: usize,
        vram_short: bool,
    ) -> bool {
        if total_cells == 0 {
            self.under_pressure = vram_short;
            return self.under_pressure;
        }
        let util_bps = (allocated_cells as u128 * 10_000) / (total_cells as u128);
        if vram_short || util_bps >= u128::from(self.high_wm_pct) * 100 {
            self.under_pressure = true;
        } else if util_bps <= u128::from(self.low_wm_pct) * 100 {
            self.under_pressure = false;
        }
        self.under_pressure
    }

    pub(crate) fn should_continue_reclaim(
        &self,
        allocated_cells: usize,
        total_cells: usize,
        vram_short: bool,
    ) -> bool {
        if vram_short {
            return true;
        }
        if total_cells == 0 {
            return false;
        }
        let util_bps = (allocated_cells as u128 * 10_000) / (total_cells as u128);
        util_bps > u128::from(self.low_wm_pct) * 100
    }
}

/// Runtime policy snapshot shared between [`SessionParkStore`] and [`PooledSessions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionParkPolicy {
    pub(crate) mode: Option<SessionParkMode>,
    pub(crate) low_watermark_pct: u8,
    pub(crate) high_watermark_pct: u8,
    pub(crate) idle_timeout_ms: u64,
}

impl Default for SessionParkPolicy {
    fn default() -> Self {
        Self {
            mode: None,
            low_watermark_pct: DEFAULT_LOW_WATERMARK_PCT,
            high_watermark_pct: DEFAULT_HIGH_WATERMARK_PCT,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
        }
    }
}

/// Single-thread coordination hint passed from `PooledSessions` into `SessionParkStore` on save.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SaveHint {
    #[default]
    Full,
    DeferBlocks {
        slot_id: u64,
    },
    MaterializeBlocksOnly {
        slot_id: u64,
        max_blocks: usize,
    },
}

/// Lightweight anchor metadata exposed to `PooledSessions` for warm-VRAM slot matching.
#[derive(Clone, Debug)]
pub(crate) struct AnchorSlotMeta {
    pub(crate) key: Arc<[u32]>,
    pub(crate) full_blocks: usize,
    pub(crate) vram_owner_slot: Option<u64>,
    pub(crate) namespace: CausalChunkNamespace,
}

impl AnchorSlotMeta {
    #[cfg(test)]
    pub(crate) fn untagged(
        key: Arc<[u32]>,
        full_blocks: usize,
        vram_owner_slot: Option<u64>,
    ) -> Self {
        Self {
            key,
            full_blocks,
            vram_owner_slot,
            namespace: CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [0u8; 32],
                tokenizer_digest: [0u8; 32],
                adapter_digest: [0u8; 32],
                rope_and_layout_digest: [0u8; 32],
                tenant_scope: [0u8; 32],
            }),
        }
    }
}

/// Explicit operator override for `FIFI_HONEYCOMB_NVME_DIR`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NvmeDirOverride {
    /// Unset or empty: eligible to auto-derive `<kv_cache_dir>/honeycomb-park` when `--kv-cache`
    /// is enabled and Honeycomb is armed.
    Unset,
    /// Explicitly disabled (`off`, `none`, `0`, `false`): disables Honeycomb disk spill even when
    /// `--kv-cache` is enabled.
    Disabled,
    /// Explicitly directed to a local directory path.
    Explicit(PathBuf),
}

pub(crate) fn parse_nvme_dir_override(raw: Option<&str>) -> NvmeDirOverride {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return NvmeDirOverride::Unset;
    };
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "off" | "none" | "0" | "false"
    ) {
        NvmeDirOverride::Disabled
    } else {
        NvmeDirOverride::Explicit(PathBuf::from(trimmed))
    }
}

/// Returns `true` when `a` and `b` resolve to the same underlying filesystem device (checking the
/// nearest existing ancestor when a subdirectory has not been created yet). Used so an explicit
/// `FIFI_HONEYCOMB_NVME_DIR` placed on the same drive as `--kv-cache` still shares physical quota
/// and contention accounting rather than double-claiming the same disk capacity.
fn same_storage_device(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fn ancestor_dev(path: &Path) -> Option<u64> {
            let mut cur = Some(path);
            while let Some(p) = cur {
                if let Ok(meta) = std::fs::metadata(p) {
                    return Some(meta.dev());
                }
                cur = p.parent();
            }
            None
        }
        matches!((ancestor_dev(a), ancestor_dev(b)), (Some(da), Some(db)) if da == db)
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

/// Subdirectory under a resolved `--kv-cache` directory where Honeycomb spills evicted blocks
/// when `FIFI_HONEYCOMB_NVME_DIR` is unset.
pub(crate) const HONEYCOMB_PARK_SUBDIR: &str = "honeycomb-park";

impl SessionParkConfig {
    /// Resolves Honeycomb NVMe spill directory and shared physical disk quota against an optional
    /// resolved `--kv-cache` configuration (`kv_cache`) and `FIFI_HONEYCOMB_NVME_DIR` override:
    ///
    /// - Honeycomb disabled (`!self.any_armed()`): no Honeycomb disk initialization (`kv_cache` keeps 100% quota).
    /// - `FIFI_HONEYCOMB_NVME_DIR=off|none|0|false`: disables Honeycomb disk spill (`kv_cache` keeps 100% quota).
    /// - Explicit `FIFI_HONEYCOMB_NVME_DIR=<path>`: validates local storage via `storage_guard::require_local`,
    ///   and when `--kv-cache` is also enabled on the same physical filesystem, coordinates capacity
    ///   limits and contention accounting via a shared [`crate::family::kv_disk::SharedDiskBudget`].
    /// - `--kv-cache` enabled & `FIFI_HONEYCOMB_NVME_DIR` unset: validates local storage via
    ///   `storage_guard::require_local`, derives `<kv_cache.dir>/honeycomb-park`, and partitions
    ///   `kv_cache.quota_bytes` into a non-overlapping [`crate::family::kv_disk::SharedDiskBudget`].
    /// - `--kv-cache` disabled & `FIFI_HONEYCOMB_NVME_DIR` unset: no automatic disk spill.
    pub(crate) fn apply_kv_cache_nvme_default(
        &mut self,
        nvme_dir_raw: Option<&str>,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
        share_with_kv_disk: bool,
    ) -> Result<
        Option<(
            crate::family::kv_disk::Resolved,
            Arc<crate::family::kv_disk::SharedDiskBudget>,
        )>,
        EngError,
    > {
        self.apply_kv_cache_nvme_default_with_guard(
            nvme_dir_raw,
            kv_cache,
            share_with_kv_disk,
            |p| crate::storage_guard::require_local(p, "session park NVMe spill directory"),
        )
    }

    pub(crate) fn apply_kv_cache_nvme_default_with_guard(
        &mut self,
        nvme_dir_raw: Option<&str>,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
        share_with_kv_disk: bool,
        check_local: impl Fn(&Path) -> Result<(), EngError>,
    ) -> Result<
        Option<(
            crate::family::kv_disk::Resolved,
            Arc<crate::family::kv_disk::SharedDiskBudget>,
        )>,
        EngError,
    > {
        if !self.any_armed() {
            self.nvme_dir = None;
            return Ok(None);
        }
        match parse_nvme_dir_override(nvme_dir_raw) {
            NvmeDirOverride::Disabled => {
                self.nvme_dir = None;
                Ok(None)
            }
            NvmeDirOverride::Explicit(path) => {
                check_local(&path)?;
                self.nvme_dir = Some(path.clone());
                if let Some(resolved) = kv_cache
                    && same_storage_device(&resolved.dir, &path)
                {
                    let budget = crate::family::kv_disk::SharedDiskBudget::partition(
                        resolved.quota_bytes,
                        self.nvme_max_bytes,
                        share_with_kv_disk,
                    );
                    self.nvme_max_bytes = Some(budget.honeycomb_quota_bytes());
                    let mut adjusted = resolved.clone();
                    adjusted.quota_bytes = budget.kv_disk_quota_bytes();
                    return Ok(Some((adjusted, budget)));
                }
                Ok(None)
            }
            NvmeDirOverride::Unset => {
                let Some(resolved) = kv_cache else {
                    self.nvme_dir = None;
                    return Ok(None);
                };
                check_local(&resolved.dir)?;
                let budget = crate::family::kv_disk::SharedDiskBudget::partition(
                    resolved.quota_bytes,
                    self.nvme_max_bytes,
                    share_with_kv_disk,
                );
                let derived_dir = resolved.dir.join(HONEYCOMB_PARK_SUBDIR);
                self.nvme_dir = Some(derived_dir);
                self.nvme_max_bytes = Some(budget.honeycomb_quota_bytes());
                let mut adjusted = resolved.clone();
                adjusted.quota_bytes = budget.kv_disk_quota_bytes();
                Ok(Some((adjusted, budget)))
            }
        }
    }
}

/// Configuration for idle-session parking and budgeted semantic GDN anchors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionParkConfig {
    pub(crate) session_park: bool,
    pub(crate) park_mode: Option<SessionParkMode>,
    pub(crate) semantic_anchors: bool,
    pub(crate) max_entries: usize,
    pub(crate) max_anchors_per_lineage: usize,
    pub(crate) gdn_budget_bytes: u64,
    pub(crate) park_budget_bytes: u64,
    pub(crate) nvme_dir: Option<PathBuf>,
    pub(crate) nvme_max_bytes: Option<u64>,
    pub(crate) peer: Option<PeerTierConfig>,
    pub(crate) block_tokens: usize,
    pub(crate) staging_slot_bytes: usize,
    pub(crate) low_watermark_pct: u8,
    pub(crate) high_watermark_pct: u8,
    pub(crate) idle_timeout_ms: u64,
}

impl Default for SessionParkConfig {
    fn default() -> Self {
        Self {
            session_park: false,
            park_mode: None,
            semantic_anchors: false,
            max_entries: DEFAULT_ANCHOR_MAX_ENTRIES,
            max_anchors_per_lineage: DEFAULT_MAX_ANCHORS_PER_LINEAGE,
            gdn_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_MIB * 1024 * 1024,
            park_budget_bytes: DEFAULT_PARK_BUDGET_MIB * 1024 * 1024,
            nvme_dir: None,
            nvme_max_bytes: None,
            peer: None,
            block_tokens: BLOCK_TOKENS,
            staging_slot_bytes: DEFAULT_STAGING_SLOT_BYTES,
            low_watermark_pct: DEFAULT_LOW_WATERMARK_PCT,
            high_watermark_pct: DEFAULT_HIGH_WATERMARK_PCT,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
        }
    }
}

pub(crate) fn auto_park_qualified_geometry(
    family: &str,
    slots: (usize, usize),
    heads: (usize, usize, usize),
) -> bool {
    let (delta_slots, attend_slots) = slots;
    let (heads_q, heads_kv, head_dim) = heads;
    family == "qwen"
        && delta_slots > 0
        && attend_slots > 0
        && heads_q == 16
        && heads_kv == 2
        && head_dim == 256
}

/// Default `FIFI_HONEYCOMB_SESSION_PARK` mode when unset.
///
/// Auto session parking is qualified on Ampere+ (`sm_80`+) discrete CUDA devices
/// (e.g. RTX 3090 `sm_86`). Pre-Ampere / unified-memory Jetson Xavier (`sm_72`)
/// stays default-off so `CardHost::save_prefix`'s live host-budget reclamation
/// protects the OS memory floor; explicit `FIFI_HONEYCOMB_SESSION_PARK=auto|1`
/// remains available on all devices.
pub(crate) fn auto_park_default_mode(
    geometry_qualified: bool,
    is_ampere_or_newer: bool,
) -> SessionParkMode {
    if geometry_qualified && is_ampere_or_newer {
        SessionParkMode::Auto
    } else {
        DEFAULT_ENV_PARK_MODE
    }
}

/// Minimum CUDA-allocatable total device VRAM required for scoped automatic pooled + Honeycomb
/// `Auto` activation (`20 GiB`, matching qualified 24 GiB discrete Ampere+ cards and excluding
/// constrained cards such as 6 GiB RTX 4050 until independently qualified).
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) const SCOPED_AUTO_POOLED_MIN_TOTAL_VRAM_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// Session-pooling preference parsed from a family's pooled-sessions environment variable.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolPreference {
    /// Explicit rollback to single-session serial serving (`0|false|off|no`).
    ForceSerial,
    /// Explicit opt-in to pooled multi-session serving (`1|true|on|yes`).
    ForcePooled(usize),
    /// Scoped automatic policy: enable pooled + Honeycomb `Auto` only when hardware qualification
    /// and actual post-weight VRAM admission preserve the full single-session context ceiling.
    Auto(usize),
}

/// Parses a three-way pooled-sessions env switch (`auto`/unset, `0|false|off|no`, `1|true|on|yes`)
/// alongside an optional `1..=max_limit` session ceiling.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn parse_pool_preference(
    flag_var: &str,
    raw_flag: Option<&str>,
    max_seqs_var: &str,
    raw_max_seqs: Option<&str>,
    default_max_seqs: usize,
    max_limit: usize,
) -> Result<PoolPreference, EngError> {
    let max_seqs = match raw_max_seqs {
        None => default_max_seqs,
        Some(text) => {
            let n = text.trim().parse::<usize>().map_err(|_| {
                EngError::BadRequest(format!("{max_seqs_var}={text:?} is not a valid integer"))
            })?;
            if !(1..=max_limit).contains(&n) {
                return Err(EngError::BadRequest(format!(
                    "{max_seqs_var}={n} must be in 1..={max_limit}"
                )));
            }
            n
        }
    };
    let Some(raw) = raw_flag.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(PoolPreference::Auto(max_seqs));
    };
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(PoolPreference::Auto(max_seqs)),
        "0" | "false" | "off" | "no" => Ok(PoolPreference::ForceSerial),
        "1" | "true" | "on" | "yes" => Ok(PoolPreference::ForcePooled(max_seqs)),
        _ => Err(EngError::BadRequest(format!(
            "{flag_var}={raw:?} must be auto, 0|false|off|no, or 1|true|on|yes"
        ))),
    }
}

/// Inputs to the shared scoped automatic pooling + Honeycomb `Auto` admission check.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopedAutoPoolInput {
    pub(crate) is_ampere: bool,
    pub(crate) is_integrated: bool,
    pub(crate) total_vram_bytes: u64,
    pub(crate) free_after_weights_bytes: u64,
    pub(crate) ceiling_cells: usize,
    pub(crate) recurrent_state_bytes: u64,
    pub(crate) part_bytes_at_ceiling: u64,
    pub(crate) initial_part_bytes: u64,
    pub(crate) headroom_bytes: u64,
}

impl ScopedAutoPoolInput {
    /// Post-weight free VRAM required so pooled serving preserves the full single-session ceiling
    /// plus the idle placeholder part, at least two concurrent recurrent states, and headroom.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) const fn required_free_bytes(self) -> u64 {
        self.part_bytes_at_ceiling
            .saturating_add(self.initial_part_bytes)
            .saturating_add(self.recurrent_state_bytes.saturating_mul(2))
            .saturating_add(self.headroom_bytes)
    }
}

/// Returns `true` iff hardware qualification and actual post-weight VRAM admission allow scoped
/// automatic `Pooled + Auto` activation without reducing the single-session context ceiling.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) const fn scoped_auto_pooled_admitted(input: ScopedAutoPoolInput) -> bool {
    let min_ceiling = crate::family::cell_pool::INITIAL_CELLS.saturating_mul(2);
    input.is_ampere
        && !input.is_integrated
        && input.total_vram_bytes >= SCOPED_AUTO_POOLED_MIN_TOTAL_VRAM_BYTES
        && input.ceiling_cells >= min_ceiling
        && input.free_after_weights_bytes >= input.required_free_bytes()
}

/// Evaluates [`scoped_auto_pooled_admitted`] and logs the exact hardware + post-weight VRAM
/// admission numbers for operator diagnostics.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn eval_and_log_scoped_auto_pool(family: &str, input: ScopedAutoPoolInput) -> bool {
    let admitted = scoped_auto_pooled_admitted(input);
    eprintln!(
        "{family} cuda: scoped auto-pool {} (ampere={}, integrated={}, total={:.1} MiB, free_after_weights={:.1} MiB, required={:.1} MiB, ceiling={})",
        if admitted {
            "admitted (Pooled + Auto + R5)"
        } else {
            "fell back to serial/Off"
        },
        input.is_ampere,
        input.is_integrated,
        input.total_vram_bytes as f64 / (1024.0 * 1024.0),
        input.free_after_weights_bytes as f64 / (1024.0 * 1024.0),
        input.required_free_bytes() as f64 / (1024.0 * 1024.0),
        input.ceiling_cells,
    );
    admitted
}

/// Evaluates [`scoped_auto_pooled_admitted`] directly from a loaded CUDA context's post-weight
/// VRAM info and family per-position KV geometry.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cuda_scoped_auto_pool(
    ctx: &CudaContext,
    family: &str,
    ceiling_cells: usize,
    recurrent_state_bytes: u64,
    kv_bytes_per_position: u64,
    step_params_bytes: u64,
    headroom_bytes: u64,
    log: bool,
) -> Result<bool, EngError> {
    let mem = ctx.memory_info()?;
    let min_initial = crate::family::cell_pool::INITIAL_CELLS.min(ceiling_cells);
    let part_at = |cells: usize| {
        recurrent_state_bytes
            .saturating_add((cells as u64).saturating_mul(kv_bytes_per_position))
            .saturating_add(step_params_bytes)
    };
    let input = ScopedAutoPoolInput {
        is_ampere: ctx.is_ampere().unwrap_or(false),
        is_integrated: crate::kernels::cuda::device_is_integrated().unwrap_or(true),
        total_vram_bytes: u64::try_from(mem.total).unwrap_or(0),
        free_after_weights_bytes: u64::try_from(mem.free).unwrap_or(0),
        ceiling_cells,
        recurrent_state_bytes,
        part_bytes_at_ceiling: part_at(ceiling_cells),
        initial_part_bytes: part_at(min_initial),
        headroom_bytes,
    };
    Ok(if log {
        eval_and_log_scoped_auto_pool(family, input)
    } else {
        scoped_auto_pooled_admitted(input)
    })
}

impl SessionParkConfig {
    pub(crate) fn effective_mode(&self) -> SessionParkMode {
        self.park_mode.unwrap_or(if self.session_park {
            SessionParkMode::Eager
        } else {
            SessionParkMode::Off
        })
    }

    pub(crate) fn policy(&self) -> SessionParkPolicy {
        SessionParkPolicy {
            mode: Some(self.effective_mode()),
            low_watermark_pct: self.low_watermark_pct,
            high_watermark_pct: self.high_watermark_pct,
            idle_timeout_ms: self.idle_timeout_ms,
        }
    }

    pub(crate) fn from_env_with_default(default_mode: SessionParkMode) -> Result<Self, EngError> {
        Self::from_env_with_options(default_mode, true)
    }

    pub(crate) fn from_env_with_options(
        default_mode: SessionParkMode,
        imply_semantic_anchors: bool,
    ) -> Result<Self, EngError> {
        let park_raw = parse_env_opt("FIFI_HONEYCOMB_SESSION_PARK")?;
        let anchors_raw = parse_env_opt("FIFI_SEMANTIC_GDN_ANCHORS")?;
        let max_entries_raw = parse_env_opt("FIFI_GDN_ANCHOR_MAX_ENTRIES")?;
        let gdn_mib_raw = parse_env_opt("FIFI_GDN_ANCHOR_BUDGET_MIB")?;
        let park_mib_raw = parse_env_opt("FIFI_HONEYCOMB_PARK_BUDGET_MIB")?;
        let nvme_dir_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let nvme_max_mib_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_MAX_MIB")?;
        let low_wm_raw = parse_env_opt("FIFI_HONEYCOMB_LOW_WM_PCT")?;
        let high_wm_raw = parse_env_opt("FIFI_HONEYCOMB_HIGH_WM_PCT")?;
        let idle_ms_raw = parse_env_opt("FIFI_HONEYCOMB_IDLE_TIMEOUT_MS")?;
        let lineage_raw = parse_env_opt("FIFI_GDN_ANCHOR_MAX_PER_LINEAGE")?;
        let peer = PeerTierConfig::from_env()?;
        let mut cfg = Self::from_raw_with_options(
            (default_mode, imply_semantic_anchors),
            park_raw.as_deref(),
            anchors_raw.as_deref(),
            max_entries_raw.as_deref(),
            gdn_mib_raw.as_deref(),
            park_mib_raw.as_deref(),
            nvme_dir_raw.as_deref(),
            nvme_max_mib_raw.as_deref(),
            peer,
        )?;
        if let Some(raw) = low_wm_raw.as_deref() {
            cfg.low_watermark_pct = raw.trim().parse::<u8>().map_err(|e| {
                bad_request(format!("invalid FIFI_HONEYCOMB_LOW_WM_PCT={raw:?}: {e}"))
            })?;
        }
        if let Some(raw) = high_wm_raw.as_deref() {
            cfg.high_watermark_pct = raw.trim().parse::<u8>().map_err(|e| {
                bad_request(format!("invalid FIFI_HONEYCOMB_HIGH_WM_PCT={raw:?}: {e}"))
            })?;
        }
        if let Some(raw) = idle_ms_raw.as_deref() {
            cfg.idle_timeout_ms = raw.trim().parse::<u64>().map_err(|e| {
                bad_request(format!(
                    "invalid FIFI_HONEYCOMB_IDLE_TIMEOUT_MS={raw:?}: {e}"
                ))
            })?;
        }
        if let Some(raw) = lineage_raw.as_deref() {
            cfg.max_anchors_per_lineage = raw.trim().parse::<usize>().map_err(|e| {
                bad_request(format!(
                    "invalid FIFI_GDN_ANCHOR_MAX_PER_LINEAGE={raw:?}: {e}"
                ))
            })?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw(
        session_park_raw: Option<&str>,
        semantic_anchors_raw: Option<&str>,
        max_entries_raw: Option<&str>,
        gdn_mib_raw: Option<&str>,
        park_mib_raw: Option<&str>,
        nvme_dir_raw: Option<&str>,
        nvme_max_mib_raw: Option<&str>,
        peer: Option<PeerTierConfig>,
    ) -> Result<Self, EngError> {
        Self::from_raw_with_default(
            DEFAULT_ENV_PARK_MODE,
            session_park_raw,
            semantic_anchors_raw,
            max_entries_raw,
            gdn_mib_raw,
            park_mib_raw,
            nvme_dir_raw,
            nvme_max_mib_raw,
            peer,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_with_default(
        default_mode: SessionParkMode,
        session_park_raw: Option<&str>,
        semantic_anchors_raw: Option<&str>,
        max_entries_raw: Option<&str>,
        gdn_mib_raw: Option<&str>,
        park_mib_raw: Option<&str>,
        nvme_dir_raw: Option<&str>,
        nvme_max_mib_raw: Option<&str>,
        peer: Option<PeerTierConfig>,
    ) -> Result<Self, EngError> {
        Self::from_raw_with_options(
            (default_mode, true),
            session_park_raw,
            semantic_anchors_raw,
            max_entries_raw,
            gdn_mib_raw,
            park_mib_raw,
            nvme_dir_raw,
            nvme_max_mib_raw,
            peer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_with_options(
        (default_mode, imply_semantic_anchors): (SessionParkMode, bool),
        session_park_raw: Option<&str>,
        semantic_anchors_raw: Option<&str>,
        max_entries_raw: Option<&str>,
        gdn_mib_raw: Option<&str>,
        park_mib_raw: Option<&str>,
        nvme_dir_raw: Option<&str>,
        nvme_max_mib_raw: Option<&str>,
        peer: Option<PeerTierConfig>,
    ) -> Result<Self, EngError> {
        let mode = parse_session_park_mode(
            "FIFI_HONEYCOMB_SESSION_PARK",
            session_park_raw,
            default_mode,
        )?;
        let session_park = mode.is_armed();
        let default_semantic = session_park && imply_semantic_anchors;
        let semantic_anchors = parse_bool_str(
            "FIFI_SEMANTIC_GDN_ANCHORS",
            semantic_anchors_raw,
            default_semantic,
        )?;

        let max_entries = match max_entries_raw {
            None => DEFAULT_ANCHOR_MAX_ENTRIES,
            Some(raw) => raw.trim().parse::<usize>().map_err(|e| {
                bad_request(format!("invalid FIFI_GDN_ANCHOR_MAX_ENTRIES={raw:?}: {e}"))
            })?,
        };
        let gdn_mib = match gdn_mib_raw {
            None => DEFAULT_GDN_ANCHOR_BUDGET_MIB,
            Some(raw) => raw.trim().parse::<u64>().map_err(|e| {
                bad_request(format!("invalid FIFI_GDN_ANCHOR_BUDGET_MIB={raw:?}: {e}"))
            })?,
        };
        let park_mib = match park_mib_raw {
            None => DEFAULT_PARK_BUDGET_MIB,
            Some(raw) => raw.trim().parse::<u64>().map_err(|e| {
                bad_request(format!(
                    "invalid FIFI_HONEYCOMB_PARK_BUDGET_MIB={raw:?}: {e}"
                ))
            })?,
        };
        let nvme_dir = match parse_nvme_dir_override(nvme_dir_raw) {
            NvmeDirOverride::Unset | NvmeDirOverride::Disabled => None,
            NvmeDirOverride::Explicit(path) => Some(path),
        };
        let nvme_max_bytes = match nvme_max_mib_raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(raw) => {
                let mib = raw.parse::<u64>().map_err(|e| {
                    bad_request(format!("invalid FIFI_HONEYCOMB_NVME_MAX_MIB={raw:?}: {e}"))
                })?;
                Some(
                    mib.checked_mul(1024 * 1024)
                        .ok_or_else(|| bad_request("FIFI_HONEYCOMB_NVME_MAX_MIB overflows u64"))?,
                )
            }
        };

        let gdn_budget_bytes = gdn_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| bad_request("FIFI_GDN_ANCHOR_BUDGET_MIB overflows u64"))?;
        let park_budget_bytes = park_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| bad_request("FIFI_HONEYCOMB_PARK_BUDGET_MIB overflows u64"))?;

        let cfg = Self {
            session_park,
            park_mode: Some(mode),
            semantic_anchors,
            max_entries,
            max_anchors_per_lineage: DEFAULT_MAX_ANCHORS_PER_LINEAGE,
            gdn_budget_bytes,
            park_budget_bytes,
            nvme_dir,
            nvme_max_bytes,
            peer,
            block_tokens: BLOCK_TOKENS,
            staging_slot_bytes: DEFAULT_STAGING_SLOT_BYTES,
            low_watermark_pct: DEFAULT_LOW_WATERMARK_PCT,
            high_watermark_pct: DEFAULT_HIGH_WATERMARK_PCT,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub(crate) fn any_armed(&self) -> bool {
        self.effective_mode().is_armed() || self.semantic_anchors
    }

    pub(crate) fn accepts_anchor_kind(&self, kind: AnchorKind) -> bool {
        match kind {
            AnchorKind::PostDecode => self.any_armed(),
            AnchorKind::Root | AnchorKind::TurnPreThink | AnchorKind::Fork => self.semantic_anchors,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.block_tokens == 0 || !self.block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({}) must be a positive power of two",
                self.block_tokens
            )));
        }
        if self.staging_slot_bytes == 0
            || self.staging_slot_bytes.saturating_mul(2) > MAX_STAGING_TOTAL_BYTES
        {
            return Err(bad_request(format!(
                "staging_slot_bytes ({}) * 2 must be in 1..={MAX_STAGING_TOTAL_BYTES}",
                self.staging_slot_bytes
            )));
        }
        if self.low_watermark_pct == 0
            || self.low_watermark_pct >= self.high_watermark_pct
            || self.high_watermark_pct > 100
        {
            return Err(bad_request(format!(
                "invalid pressure watermarks low={}%, high={}% (require 0 < low < high <= 100)",
                self.low_watermark_pct, self.high_watermark_pct
            )));
        }
        if !self.any_armed() {
            return Ok(());
        }
        if self.max_entries == 0 {
            return Err(bad_request(
                "FIFI_GDN_ANCHOR_MAX_ENTRIES must be >= 1 when armed",
            ));
        }
        if self.max_anchors_per_lineage == 0 {
            return Err(bad_request(
                "FIFI_GDN_ANCHOR_MAX_PER_LINEAGE must be >= 1 when armed",
            ));
        }
        if self.gdn_budget_bytes == 0 {
            return Err(bad_request(
                "FIFI_GDN_ANCHOR_BUDGET_MIB must be > 0 when armed",
            ));
        }
        if self.park_budget_bytes == 0 {
            return Err(bad_request(
                "FIFI_HONEYCOMB_PARK_BUDGET_MIB must be > 0 when armed",
            ));
        }
        if let Some(dir) = &self.nvme_dir {
            crate::storage_guard::require_local(dir, "session park NVMe spill directory")?;
        }
        if self.nvme_max_bytes == Some(0) {
            return Err(bad_request("FIFI_HONEYCOMB_NVME_MAX_MIB must be > 0"));
        }
        if let Some(peer) = &self.peer {
            let _ = peer.budget_bytes()?;
        }
        Ok(())
    }
}

/// Per-stage wall-clock timing breakdown of the most recent [`SessionParkStore`] restoration.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct RestoreStageBreakdown {
    pub(crate) plan_ns: u64,
    pub(crate) io_verify_ns: u64,
    pub(crate) gdn_h2d_ns: u64,
    pub(crate) kv_h2d_ns: u64,
    pub(crate) drain_ns: u64,
    pub(crate) total_ns: u64,
    pub(crate) waves: u64,
    pub(crate) coalesced_reads: u64,
    pub(crate) blocks_restored: u64,
}

/// Atomic counters and gauges for idle-session parking and semantic GDN anchors.
#[derive(Default)]
pub(crate) struct SessionParkTelemetry {
    armed: AtomicBool,
    park_idle_turn_end: AtomicU64,
    park_cancelled: AtomicU64,
    park_memory_pressure: AtomicU64,
    park_seed_idle: AtomicU64,
    parked_blocks_peer: AtomicU64,
    parked_blocks_host_ram: AtomicU64,
    parked_blocks_nvme: AtomicU64,
    reclaimed_vram_bytes_total: AtomicU64,
    reclaimed_cells_total: AtomicU64,
    block_dedup_reused_total: AtomicU64,
    block_writes_total: AtomicU64,
    restore_count_peer: AtomicU64,
    restore_count_host_ram: AtomicU64,
    restore_count_nvme: AtomicU64,
    restore_duration_ns_peer: AtomicU64,
    restore_duration_ns_host_ram: AtomicU64,
    restore_duration_ns_nvme: AtomicU64,
    gdn_anchors_live: AtomicU64,
    gdn_anchors_bytes: AtomicU64,
    gdn_anchors_evicted_total: AtomicU64,
    peak_allocated_cells: AtomicU64,
    live_allocated_cells: AtomicU64,
    reclaim_duration_ns_total: AtomicU64,
    reclaim_count_total: AtomicU64,
    alloc_deferrals_total: AtomicU64,
    anchor_hits_root: AtomicU64,
    anchor_hits_turn_pre_think: AtomicU64,
    anchor_hits_post_decode: AtomicU64,
    anchor_hits_fork: AtomicU64,
    arbitrage_shadow_park_kv: AtomicU64,
    arbitrage_shadow_evict_expert: AtomicU64,
    arbitrage_shadow_tie: AtomicU64,
    ram_used_bytes: AtomicU64,
    last_restore_hit: AtomicU64,
    last_restore_source: AtomicU64,
    last_restore_disk_bytes: AtomicU64,
    last_restore_disk_ms: AtomicU64,
    nvme_written_entries: AtomicU64,
    nvme_written_bytes: AtomicU64,
    nvme_evicted_entries: AtomicU64,
    shared_disk_autowire_failures: AtomicU64,
    cell_pool: OnceLock<Arc<crate::family::cell_pool::CellPool>>,
    shared_disk_budget: OnceLock<Arc<crate::family::kv_disk::SharedDiskBudget>>,
    policy: Mutex<SessionParkPolicy>,
    save_hint: Mutex<SaveHint>,
    restore_skip_blocks: Mutex<Option<usize>>,
    anchor_meta: Mutex<Vec<AnchorSlotMeta>>,
    last_restore_stages: Mutex<RestoreStageBreakdown>,
    active_namespace: Mutex<Option<CausalChunkNamespace>>,
}

impl SessionParkTelemetry {
    pub(crate) fn set_active_namespace(&self, namespace: Option<CausalChunkNamespace>) {
        *self
            .active_namespace
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = namespace;
    }
    pub(crate) fn attach_cell_pool(&self, pool: &Arc<crate::family::cell_pool::CellPool>) {
        let _ = self.cell_pool.set(Arc::clone(pool));
    }

    pub(crate) fn set_armed(&self, armed: bool) {
        self.armed.store(armed, Ordering::Relaxed);
    }

    pub(crate) fn set_policy(&self, policy: SessionParkPolicy) {
        *self.policy.lock().unwrap_or_else(|e| e.into_inner()) = policy;
    }

    pub(crate) fn policy(&self) -> SessionParkPolicy {
        *self.policy.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn set_save_hint(&self, hint: SaveHint) {
        *self.save_hint.lock().unwrap_or_else(|e| e.into_inner()) = hint;
    }

    pub(crate) fn take_save_hint(&self) -> SaveHint {
        std::mem::take(&mut *self.save_hint.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(crate) fn set_restore_skip_blocks(&self, skip_blocks: Option<usize>) {
        *self
            .restore_skip_blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = skip_blocks;
    }

    pub(crate) fn take_restore_skip_blocks(&self) -> Option<usize> {
        self.restore_skip_blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    pub(crate) fn set_anchor_meta(&self, meta: Vec<AnchorSlotMeta>) {
        *self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner()) = meta;
    }

    pub(crate) fn set_last_restore_stages(&self, stages: RestoreStageBreakdown) {
        *self
            .last_restore_stages
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = stages;
    }

    #[cfg(test)]
    pub(crate) fn last_restore_stages(&self) -> RestoreStageBreakdown {
        *self
            .last_restore_stages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn best_anchor_meta(&self, prompt: &[u32], limit: usize) -> Option<AnchorSlotMeta> {
        if prompt.len() < 2 {
            return None;
        }
        let max_len = limit.min(prompt.len() - 1);
        let active_ns = *self
            .active_namespace
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let guard = self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|a| {
                active_ns.is_none_or(|ns| a.namespace == ns)
                    && a.key.len() <= max_len
                    && prompt.starts_with(&a.key)
            })
            .max_by_key(|a| a.key.len())
            .cloned()
    }

    pub(crate) fn max_vram_owned_blocks(&self, slot_id: u64) -> Option<usize> {
        let guard = self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|a| a.vram_owner_slot == Some(slot_id))
            .map(|a| a.full_blocks)
            .max()
    }

    pub(crate) fn record_warm_device_hit(&self, kind: AnchorKind) {
        let hit = match kind {
            AnchorKind::Root => crate::sched::job::PrefixHit::Root,
            AnchorKind::Fork => crate::sched::job::PrefixHit::Block,
            AnchorKind::TurnPreThink | AnchorKind::PostDecode => crate::sched::job::PrefixHit::Tip,
        };
        self.set_last_restore(hit, crate::sched::job::PrefixSource::Device, 0, 0);
        self.record_anchor_hit(kind);
    }

    pub(crate) fn record_park(&self, reason: ParkReason, vram_freed: u64, cells_freed: usize) {
        let counter = match reason {
            ParkReason::IdleTurnEnd => &self.park_idle_turn_end,
            ParkReason::Cancelled => &self.park_cancelled,
            ParkReason::MemoryPressure => &self.park_memory_pressure,
            ParkReason::SeedIdle => &self.park_seed_idle,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        self.reclaimed_vram_bytes_total
            .fetch_add(vram_freed, Ordering::Relaxed);
        self.reclaimed_cells_total
            .fetch_add(cells_freed as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_dedup_reused(&self, count: u64) {
        if count > 0 {
            self.block_dedup_reused_total
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_block_writes(&self, count: u64) {
        if count > 0 {
            self.block_writes_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_restore(&self, tier: BlockTier, duration_ns: u64) {
        match tier {
            BlockTier::Peer => {
                self.restore_count_peer.fetch_add(1, Ordering::Relaxed);
                self.restore_duration_ns_peer
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            BlockTier::HostRam => {
                self.restore_count_host_ram.fetch_add(1, Ordering::Relaxed);
                self.restore_duration_ns_host_ram
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            BlockTier::Nvme => {
                self.restore_count_nvme.fetch_add(1, Ordering::Relaxed);
                self.restore_duration_ns_nvme
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn set_tier_counts(&self, peer: u64, host_ram: u64, nvme: u64) {
        self.parked_blocks_peer.store(peer, Ordering::Relaxed);
        self.parked_blocks_host_ram
            .store(host_ram, Ordering::Relaxed);
        self.parked_blocks_nvme.store(nvme, Ordering::Relaxed);
    }

    pub(crate) fn set_anchor_gauges(&self, live: u64, bytes: u64) {
        self.gdn_anchors_live.store(live, Ordering::Relaxed);
        self.gdn_anchors_bytes.store(bytes, Ordering::Relaxed);
    }

    pub(crate) fn set_storage_gauges(
        &self,
        ram_bytes: u64,
        nvme_written_entries: u32,
        nvme_written_bytes: u64,
        nvme_evicted_entries: u32,
    ) {
        self.ram_used_bytes.store(ram_bytes, Ordering::Relaxed);
        self.nvme_written_entries
            .store(u64::from(nvme_written_entries), Ordering::Relaxed);
        self.nvme_written_bytes
            .store(nvme_written_bytes, Ordering::Relaxed);
        self.nvme_evicted_entries
            .store(u64::from(nvme_evicted_entries), Ordering::Relaxed);
    }

    pub(crate) fn set_last_restore(
        &self,
        hit: crate::sched::job::PrefixHit,
        source: crate::sched::job::PrefixSource,
        disk_bytes: u64,
        disk_ms: u32,
    ) {
        let h = match hit {
            crate::sched::job::PrefixHit::Miss => 0,
            crate::sched::job::PrefixHit::Root => 1,
            crate::sched::job::PrefixHit::Block => 2,
            crate::sched::job::PrefixHit::Periodic => 3,
            crate::sched::job::PrefixHit::Tip => 4,
        };
        let s = match source {
            crate::sched::job::PrefixSource::None => 0,
            crate::sched::job::PrefixSource::Device => 1,
            crate::sched::job::PrefixSource::Pinned => 2,
            crate::sched::job::PrefixSource::Disk => 3,
        };
        self.last_restore_hit.store(h, Ordering::Relaxed);
        self.last_restore_source.store(s, Ordering::Relaxed);
        self.last_restore_disk_bytes
            .store(disk_bytes, Ordering::Relaxed);
        self.last_restore_disk_ms
            .store(u64::from(disk_ms), Ordering::Relaxed);
    }

    pub(crate) fn prefix_report(&self) -> crate::sched::job::PrefixReport {
        let r = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let hit = match r(&self.last_restore_hit) {
            1 => crate::sched::job::PrefixHit::Root,
            2 => crate::sched::job::PrefixHit::Block,
            3 => crate::sched::job::PrefixHit::Periodic,
            4 => crate::sched::job::PrefixHit::Tip,
            _ => crate::sched::job::PrefixHit::Miss,
        };
        let source = match r(&self.last_restore_source) {
            1 => crate::sched::job::PrefixSource::Device,
            2 => crate::sched::job::PrefixSource::Pinned,
            3 => crate::sched::job::PrefixSource::Disk,
            _ => crate::sched::job::PrefixSource::None,
        };
        crate::sched::job::PrefixReport {
            entries: u32::try_from(r(&self.gdn_anchors_live)).unwrap_or(u32::MAX),
            bytes: r(&self.gdn_anchors_bytes).saturating_add(r(&self.ram_used_bytes)),
            hit,
            evictions: u32::try_from(r(&self.gdn_anchors_evicted_total)).unwrap_or(u32::MAX),
            tier: crate::sched::job::PrefixTier {
                source,
                disk_bytes: r(&self.last_restore_disk_bytes),
                disk_ms: u32::try_from(r(&self.last_restore_disk_ms)).unwrap_or(u32::MAX),
                disk_written_entries: u32::try_from(r(&self.nvme_written_entries))
                    .unwrap_or(u32::MAX),
                disk_written_bytes: r(&self.nvme_written_bytes),
                disk_dropped: u32::try_from(r(&self.nvme_evicted_entries)).unwrap_or(u32::MAX),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub(crate) fn inc_anchors_evicted(&self, count: u64) {
        if count > 0 {
            self.gdn_anchors_evicted_total
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(crate) fn set_allocated_cells(&self, live: usize) {
        let live_u64 = live as u64;
        self.live_allocated_cells.store(live_u64, Ordering::Relaxed);
        self.peak_allocated_cells
            .fetch_max(live_u64, Ordering::Relaxed);
    }

    pub(crate) fn record_reclaim_duration(&self, duration_ns: u64) {
        self.reclaim_count_total.fetch_add(1, Ordering::Relaxed);
        self.reclaim_duration_ns_total
            .fetch_add(duration_ns, Ordering::Relaxed);
    }

    pub(crate) fn record_alloc_deferral(&self) {
        self.alloc_deferrals_total.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_anchor_hit(&self, kind: AnchorKind) {
        let counter = match kind {
            AnchorKind::Root => &self.anchor_hits_root,
            AnchorKind::TurnPreThink => &self.anchor_hits_turn_pre_think,
            AnchorKind::PostDecode => &self.anchor_hits_post_decode,
            AnchorKind::Fork => &self.anchor_hits_fork,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_arbitrage_shadow(&self, decision: ArbitrageShadowDecision) {
        let counter = match decision {
            ArbitrageShadowDecision::ParkKv => &self.arbitrage_shadow_park_kv,
            ArbitrageShadowDecision::EvictExpert => &self.arbitrage_shadow_evict_expert,
            ArbitrageShadowDecision::Tie => &self.arbitrage_shadow_tie,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_shared_disk_autowire_failures(&self, n: u64) {
        self.shared_disk_autowire_failures
            .fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> SessionParkSnapshot {
        let r = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let live_cells = self.cell_pool.get().map_or_else(
            || r(&self.live_allocated_cells),
            |pool| pool.total().saturating_sub(pool.free()) as u64,
        );
        let peak_cells = self
            .peak_allocated_cells
            .fetch_max(live_cells, Ordering::Relaxed)
            .max(live_cells);
        SessionParkSnapshot {
            armed: self.armed.load(Ordering::Relaxed),
            park_idle_turn_end: r(&self.park_idle_turn_end),
            park_cancelled: r(&self.park_cancelled),
            park_memory_pressure: r(&self.park_memory_pressure),
            park_seed_idle: r(&self.park_seed_idle),
            parked_blocks_peer: r(&self.parked_blocks_peer),
            parked_blocks_host_ram: r(&self.parked_blocks_host_ram),
            parked_blocks_nvme: r(&self.parked_blocks_nvme),
            reclaimed_vram_bytes_total: r(&self.reclaimed_vram_bytes_total),
            reclaimed_cells_total: r(&self.reclaimed_cells_total),
            block_dedup_reused_total: r(&self.block_dedup_reused_total),
            block_writes_total: r(&self.block_writes_total),
            restore_count_peer: r(&self.restore_count_peer),
            restore_count_host_ram: r(&self.restore_count_host_ram),
            restore_count_nvme: r(&self.restore_count_nvme),
            restore_duration_ns_peer: r(&self.restore_duration_ns_peer),
            restore_duration_ns_host_ram: r(&self.restore_duration_ns_host_ram),
            restore_duration_ns_nvme: r(&self.restore_duration_ns_nvme),
            gdn_anchors_live: r(&self.gdn_anchors_live),
            gdn_anchors_bytes: r(&self.gdn_anchors_bytes),
            gdn_anchors_evicted_total: r(&self.gdn_anchors_evicted_total),
            peak_allocated_cells: peak_cells,
            live_allocated_cells: live_cells,
            reclaim_duration_ns_total: r(&self.reclaim_duration_ns_total),
            reclaim_count_total: r(&self.reclaim_count_total),
            alloc_deferrals_total: r(&self.alloc_deferrals_total),
            anchor_hits_root: r(&self.anchor_hits_root),
            anchor_hits_turn_pre_think: r(&self.anchor_hits_turn_pre_think),
            anchor_hits_post_decode: r(&self.anchor_hits_post_decode),
            anchor_hits_fork: r(&self.anchor_hits_fork),
            arbitrage_shadow_park_kv: r(&self.arbitrage_shadow_park_kv),
            arbitrage_shadow_evict_expert: r(&self.arbitrage_shadow_evict_expert),
            arbitrage_shadow_tie: r(&self.arbitrage_shadow_tie),
            shared_disk_autowire_failures: r(&self.shared_disk_autowire_failures),
            shared_disk: self
                .shared_disk_budget
                .get()
                .map(|b| b.snapshot())
                .unwrap_or_default(),
        }
    }

    pub(crate) fn attach_shared_disk_budget(
        &self,
        budget: Arc<crate::family::kv_disk::SharedDiskBudget>,
    ) {
        let _ = self.shared_disk_budget.set(budget);
    }

    pub(crate) fn set_shared_disk_honeycomb_state(&self, used_bytes: u64, evictions: u64) {
        if let Some(budget) = self.shared_disk_budget.get() {
            budget.set_honeycomb_state(used_bytes, evictions);
        }
    }
}

/// Shadow-mode recommendation emitted by [`crate::family::mem::kv_expert_arbitrage::VramBoundaryArbitrator`]
/// when both warm-idle KV reclamation and physical MoE expert eviction are available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArbitrageShadowDecision {
    ParkKv,
    EvictExpert,
    Tie,
}

/// Point-in-time snapshot of [`SessionParkTelemetry`] for `/metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SessionParkSnapshot {
    pub(crate) armed: bool,
    pub(crate) park_idle_turn_end: u64,
    pub(crate) park_cancelled: u64,
    pub(crate) park_memory_pressure: u64,
    pub(crate) park_seed_idle: u64,
    pub(crate) parked_blocks_peer: u64,
    pub(crate) parked_blocks_host_ram: u64,
    pub(crate) parked_blocks_nvme: u64,
    pub(crate) reclaimed_vram_bytes_total: u64,
    pub(crate) reclaimed_cells_total: u64,
    pub(crate) block_dedup_reused_total: u64,
    pub(crate) block_writes_total: u64,
    pub(crate) restore_count_peer: u64,
    pub(crate) restore_count_host_ram: u64,
    pub(crate) restore_count_nvme: u64,
    pub(crate) restore_duration_ns_peer: u64,
    pub(crate) restore_duration_ns_host_ram: u64,
    pub(crate) restore_duration_ns_nvme: u64,
    pub(crate) gdn_anchors_live: u64,
    pub(crate) gdn_anchors_bytes: u64,
    pub(crate) gdn_anchors_evicted_total: u64,
    pub(crate) peak_allocated_cells: u64,
    pub(crate) live_allocated_cells: u64,
    pub(crate) reclaim_duration_ns_total: u64,
    pub(crate) reclaim_count_total: u64,
    pub(crate) alloc_deferrals_total: u64,
    pub(crate) anchor_hits_root: u64,
    pub(crate) anchor_hits_turn_pre_think: u64,
    pub(crate) anchor_hits_post_decode: u64,
    pub(crate) anchor_hits_fork: u64,
    pub(crate) arbitrage_shadow_park_kv: u64,
    pub(crate) arbitrage_shadow_evict_expert: u64,
    pub(crate) arbitrage_shadow_tie: u64,
    pub(crate) shared_disk_autowire_failures: u64,
    pub(crate) shared_disk: crate::family::kv_disk::SharedDiskBudgetSnapshot,
}

impl SessionParkSnapshot {
    pub(crate) fn any_nonzero(&self) -> bool {
        self.park_idle_turn_end
            | self.park_cancelled
            | self.park_memory_pressure
            | self.park_seed_idle
            | self.parked_blocks_peer
            | self.parked_blocks_host_ram
            | self.parked_blocks_nvme
            | self.reclaimed_vram_bytes_total
            | self.reclaimed_cells_total
            | self.block_dedup_reused_total
            | self.block_writes_total
            | self.restore_count_peer
            | self.restore_count_host_ram
            | self.restore_count_nvme
            | self.gdn_anchors_live
            | self.gdn_anchors_evicted_total
            | self.peak_allocated_cells
            | self.live_allocated_cells
            | self.reclaim_count_total
            | self.alloc_deferrals_total
            | self.anchor_hits_root
            | self.anchor_hits_turn_pre_think
            | self.anchor_hits_post_decode
            | self.anchor_hits_fork
            | self.arbitrage_shadow_park_kv
            | self.arbitrage_shadow_evict_expert
            | self.arbitrage_shadow_tie
            | self.shared_disk_autowire_failures
            | self.shared_disk.total_quota_bytes
            != 0
    }
}

/// Compact per-request report carried in `JobUsage` / `reqlog` when parking or semantic anchors
/// are active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SessionParkReport {
    pub(crate) gdn_anchors_live: u64,
    pub(crate) gdn_anchors_bytes: u64,
    pub(crate) gdn_anchors_evicted_total: u64,
    pub(crate) block_dedup_reused_total: u64,
    pub(crate) block_writes_total: u64,
    pub(crate) reclaimed_vram_bytes_total: u64,
    pub(crate) reclaimed_cells_total: u64,
    pub(crate) restore_count_peer: u64,
    pub(crate) restore_count_host_ram: u64,
    pub(crate) restore_count_nvme: u64,
    pub(crate) peak_allocated_cells: u64,
    pub(crate) alloc_deferrals_total: u64,
}

impl From<SessionParkSnapshot> for SessionParkReport {
    fn from(s: SessionParkSnapshot) -> Self {
        Self {
            gdn_anchors_live: s.gdn_anchors_live,
            gdn_anchors_bytes: s.gdn_anchors_bytes,
            gdn_anchors_evicted_total: s.gdn_anchors_evicted_total,
            block_dedup_reused_total: s.block_dedup_reused_total,
            block_writes_total: s.block_writes_total,
            reclaimed_vram_bytes_total: s.reclaimed_vram_bytes_total,
            reclaimed_cells_total: s.reclaimed_cells_total,
            restore_count_peer: s.restore_count_peer,
            restore_count_host_ram: s.restore_count_host_ram,
            restore_count_nvme: s.restore_count_nvme,
            peak_allocated_cells: s.peak_allocated_cells,
            alloc_deferrals_total: s.alloc_deferrals_total,
        }
    }
}

/// Rolling observed EWMA throughput per tier for restore latency hint estimation.
#[derive(Clone, Debug)]
pub(crate) struct TierThroughputEstimator {
    peer_bps: f64,
    host_ram_bps: f64,
    nvme_bps: f64,
}

impl Default for TierThroughputEstimator {
    fn default() -> Self {
        Self {
            peer_bps: DEFAULT_PEER_BPS,
            host_ram_bps: DEFAULT_HOST_RAM_BPS,
            nvme_bps: DEFAULT_NVME_BPS,
        }
    }
}

impl TierThroughputEstimator {
    pub(crate) fn record(&mut self, tier: BlockTier, bytes: u64, duration_ns: u64) {
        if bytes == 0 || duration_ns == 0 {
            return;
        }
        let sample_bps = (bytes as f64) / ((duration_ns as f64) / 1.0e9);
        if !sample_bps.is_finite() || sample_bps <= 0.0 {
            return;
        }
        let slot = match tier {
            BlockTier::Peer => &mut self.peer_bps,
            BlockTier::HostRam => &mut self.host_ram_bps,
            BlockTier::Nvme => &mut self.nvme_bps,
        };
        *slot = (1.0 - EWMA_ALPHA) * (*slot) + EWMA_ALPHA * sample_bps;
    }

    pub(crate) fn rate_bps(&self, tier: BlockTier) -> f64 {
        match tier {
            BlockTier::Peer => self.peer_bps,
            BlockTier::HostRam => self.host_ram_bps,
            BlockTier::Nvme => self.nvme_bps,
        }
    }
}

/// Read-only shadow-mode telemetry bridge feeding Honeycomb's observed NVMe/RAM restoration
/// latencies and wave-overlapped NVMe+H2D stage overlap into the shared
/// [`ResourceCostEstimator`] and [`ReadDistributionTracker`] without altering live parking,
/// eviction, or restoration decisions (`FIFI_COST_MODEL_SHADOW=1`, default OFF).
#[derive(Clone, Debug)]
pub(crate) struct HoneycombCostShadow {
    estimator: ResourceCostEstimator,
    read_dist: ReadDistributionTracker,
    audit: ShadowAuditCounters,
    ewma_nvme_bps: Option<f64>,
    ewma_nvme_dev_bps: Option<f64>,
    nvme_samples: u32,
    started_at: Instant,
    /// Set by wave-overlapped CUDA restore so the immediately following `commit_loaded_restore`
    /// does not double-record the same restoration into shadow audit counters.
    skip_next_commit_shadow: bool,
}

impl Default for HoneycombCostShadow {
    fn default() -> Self {
        Self::new()
    }
}

impl HoneycombCostShadow {
    pub(crate) fn new() -> Self {
        let hardware = if cfg!(feature = "native-cuda") {
            HardwareClass::DiscreteCuda
        } else if cfg!(all(
            feature = "native-mlx",
            target_os = "macos",
            target_arch = "aarch64"
        )) {
            HardwareClass::UnifiedMlx
        } else {
            HardwareClass::CpuHost
        };
        Self {
            estimator: ResourceCostEstimator::new(hardware),
            read_dist: ReadDistributionTracker::default(),
            audit: ShadowAuditCounters::default(),
            ewma_nvme_bps: None,
            ewma_nvme_dev_bps: None,
            nvme_samples: 0,
            started_at: Instant::now(),
            skip_next_commit_shadow: false,
        }
    }

    fn overlap_backend() -> OverlapBackend {
        if cfg!(feature = "native-cuda") {
            OverlapBackend::Cuda
        } else if cfg!(all(
            feature = "native-mlx",
            target_os = "macos",
            target_arch = "aarch64"
        )) {
            OverlapBackend::Mlx
        } else {
            OverlapBackend::Host
        }
    }

    fn storage_profile_for(&self, bytes: u64, fallback_nvme_bps: f64) -> StorageDeviceProfile {
        let bucket = self.read_dist.bucket_calibration(bytes);
        let q = bucket
            .map(|b| b.quantiles)
            .unwrap_or_else(|| self.read_dist.quantiles());
        let (read_bps, read_dev_bps, samples) = match bucket {
            Some(b) => (Some(b.ewma_bps), Some(b.dev_bps), b.samples),
            None => (
                self.ewma_nvme_bps,
                self.ewma_nvme_dev_bps,
                self.nvme_samples,
            ),
        };
        let mut prof = StorageDeviceProfile::from_calibration(
            fallback_nvme_bps.max(100.0 * 1024.0 * 1024.0),
            read_bps,
            read_dev_bps,
            q.p95_tail_bps,
            samples,
            0,
            self.read_dist.max_observed_bytes(),
            None,
            None,
            0,
            None,
            None,
            false,
        );
        prof.seq_read_p99_bps = q.p99_tail_bps;
        prof.recovery_trend = self.read_dist.recovery_trend();
        let ctx = OverlapContext {
            backend: Self::overlap_backend(),
            size_bucket: PayloadSizeBucket::of_bytes(bytes),
            contended: false,
        };
        prof.learned_overlap_ratio = self.read_dist.learned_overlap_for(ctx);
        prof
    }

    /// Records one completed Honeycomb restoration (either serialized or wave-overlapped) in
    /// read-only shadow mode: audits out-of-sample predicted vs. actual latency, updates the
    /// shared [`ResourceCostEstimator`], and learns empirical NVMe+H2D stage overlap when
    /// `waves > 1`.
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit scalar stage timings avoid intermediate allocations on restore path"
    )]
    pub(crate) fn record_restore_shadow(
        &mut self,
        nvme_bytes: u64,
        io_verify_ms: f64,
        h2d_bytes: u64,
        h2d_ms: f64,
        wall_body_ms: f64,
        prefix_tokens: usize,
        waves: u64,
        chunk_bytes: u64,
        fallback_nvme_bps: f64,
    ) {
        let now_secs = self.started_at.elapsed().as_secs_f64();
        let include_h2d = h2d_bytes > 0 && h2d_ms.is_finite() && h2d_ms > 0.0;
        let pipeline = if waves > 1 {
            RestorePipelineMode::Pipelined {
                chunk_bytes: chunk_bytes.max(64 << 10),
                overlaps_verify: true,
                overlaps_h2d: include_h2d,
            }
        } else {
            RestorePipelineMode::Serialized
        };

        if nvme_bytes > 0 && wall_body_ms.is_finite() && wall_body_ms > 0.0 {
            let pre_profile = self.storage_profile_for(nvme_bytes, fallback_nvme_bps);
            let pre_est = estimate_restore_cost(
                nvme_bytes,
                &pre_profile,
                StorageAccessPattern::Sequential,
                pipeline,
                StorageWorkloadLoad::default(),
                include_h2d,
            );
            shadow_observe_restore(
                &mut self.audit,
                "honeycomb_restore",
                nvme_bytes,
                prefix_tokens,
                None,
                &pre_profile,
                pre_est,
                wall_body_ms,
                Some(RestoreAction::Restore),
            );

            let io_ms = if io_verify_ms.is_finite() && io_verify_ms > 0.0 {
                io_verify_ms
            } else {
                wall_body_ms
            };
            let sample_bps = (nvme_bytes as f64) / (io_ms / 1_000.0);
            if sample_bps.is_finite() && sample_bps > 0.0 {
                let baseline = self.ewma_nvme_bps.unwrap_or(sample_bps);
                self.read_dist.record_read(nvme_bytes, sample_bps, baseline);
                match self.ewma_nvme_bps {
                    Some(prev) => {
                        let abs_err = (sample_bps - prev).abs();
                        self.ewma_nvme_bps = Some(0.30 * sample_bps + 0.70 * prev);
                        self.ewma_nvme_dev_bps = Some(match self.ewma_nvme_dev_bps {
                            Some(d) => 0.30 * abs_err + 0.70 * d,
                            None => abs_err,
                        });
                    }
                    None => {
                        self.ewma_nvme_bps = Some(sample_bps);
                        self.ewma_nvme_dev_bps = Some(sample_bps * 0.15);
                    }
                }
                self.nvme_samples = self.nvme_samples.saturating_add(1);
            }

            if waves > 1 && io_verify_ms.is_finite() && io_verify_ms > 0.0 && include_h2d {
                let serial_sum_ms = io_verify_ms + h2d_ms;
                let bottleneck_ms = io_verify_ms.max(h2d_ms);
                let ctx = OverlapContext {
                    backend: Self::overlap_backend(),
                    size_bucket: PayloadSizeBucket::of_bytes(nvme_bytes),
                    contended: false,
                };
                self.read_dist.record_pipeline_overlap(
                    ctx,
                    serial_sum_ms,
                    bottleneck_ms,
                    wall_body_ms,
                );
                let max_savings = serial_sum_ms - bottleneck_ms;
                if max_savings.is_finite() && max_savings > 1.0 && serial_sum_ms > 0.0 {
                    // Convert inter-stage overlap into exposed-latency reduction fraction so
                    // `ResourceCostEstimator::estimate_kv_restore` (`nv_exp * (1 - overlap)`)
                    // never double-discounts the non-overlapped bottleneck stage.
                    let hidden_frac =
                        ((serial_sum_ms - wall_body_ms) / serial_sum_ms).clamp(0.0, 0.95);
                    self.estimator.record_transfer_overlap(
                        TransferChannel::NvmeRead,
                        nvme_bytes,
                        hidden_frac,
                    );
                }
            }

            self.estimator.record_transfer(
                TransferChannel::NvmeRead,
                nvme_bytes,
                io_ms,
                ContentionState::Idle,
                now_secs,
            );
            let post_profile = self.storage_profile_for(nvme_bytes, fallback_nvme_bps);
            let mut post_input = post_profile.to_resource_calibration_input(nvme_bytes);
            // Overlap for `ResourceCostEstimator` is recorded directly as exposed-latency
            // reduction above rather than overwritten with the inter-stage ratio.
            post_input.learned_overlap = None;
            self.estimator.ingest_storage_profile(post_input, now_secs);
        }

        if include_h2d {
            self.estimator.record_transfer(
                TransferChannel::HostToDevicePcie,
                h2d_bytes,
                h2d_ms,
                ContentionState::Idle,
                now_secs,
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn audit(&self) -> ShadowAuditCounters {
        self.audit
    }

    #[cfg(test)]
    pub(crate) fn estimator(&self) -> &ResourceCostEstimator {
        &self.estimator
    }

    #[cfg(test)]
    pub(crate) fn read_dist(&self) -> &ReadDistributionTracker {
        &self.read_dist
    }
}

#[derive(Clone, Copy, Debug)]
struct SpillSlotMeta {
    slot_idx: usize,
    len: usize,
    op_seq: u64,
    digest: Option<[u8; 32]>,
}

#[cfg(unix)]
struct SpillJob {
    op_seq: u64,
    offset: u64,
    bytes: Arc<Vec<u8>>,
}

#[cfg(unix)]
enum SpillMsg {
    Write(SpillJob),
    Flush(mpsc::SyncSender<()>),
}

#[cfg(unix)]
#[derive(Default)]
struct SpillShared {
    inflight: HashMap<u64, Arc<Vec<u8>>>,
    completed_digests: HashMap<u64, [u8; 32]>,
    failed_ops: HashMap<u64, String>,
    write_err: Option<String>,
}

#[cfg(unix)]
static PARK_SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(target_os = "linux")]
fn try_set_nocow(path: &Path) {
    let _ = std::process::Command::new("chattr")
        .arg("+C")
        .arg(path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(unix)]
fn write_exact_at(file: &File, mut offset: u64, mut bytes: &[u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = file.write_at(bytes, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "zero-byte write_at to session park NVMe spill file",
            ));
        }
        offset += n as u64;
        bytes = &bytes[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut bytes: &mut [u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = file.read_at(bytes, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading session park NVMe spill file",
            ));
        }
        offset += n as u64;
        bytes = &mut bytes[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn run_spill_writer(
    worker_file: File,
    rx: mpsc::Receiver<SpillMsg>,
    shared: Arc<Mutex<SpillShared>>,
) {
    while let Ok(msg) = rx.recv() {
        match msg {
            SpillMsg::Write(job) => {
                let digest: [u8; 32] = Sha256::digest(job.bytes.as_slice()).into();
                let res = write_exact_at(&worker_file, job.offset, job.bytes.as_slice());
                let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&job.op_seq);
                match res {
                    Ok(()) => {
                        guard.completed_digests.insert(job.op_seq, digest);
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        guard.failed_ops.insert(job.op_seq, msg.clone());
                        if guard.write_err.is_none() {
                            guard.write_err = Some(msg);
                        }
                    }
                }
            }
            SpillMsg::Flush(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

type DiskReadErr = (Vec<ChunkId>, EngError);
type PreparedDiskReads = (Vec<(usize, Vec<u8>)>, Vec<DiskReadItem>);
type VerifiedBatch = (Vec<(usize, Vec<u8>)>, usize);
type RunResult = Result<VerifiedDiskRun, DiskReadErr>;

/// Immutable descriptor for one verified on-disk NVMe spill read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiskReadItem {
    pub(crate) out_idx: usize,
    pub(crate) chunk_id: ChunkId,
    pub(crate) slot_idx: usize,
    pub(crate) len: usize,
    pub(crate) expected_digest: [u8; 32],
}

/// Coalesced slab read buffer plus verified `(out_idx, byte_offset, byte_len)` slices inside `buf`.
pub(crate) struct VerifiedDiskRun {
    pub(crate) items: Vec<(usize, usize, usize)>,
    pub(crate) buf: Vec<u8>,
}

/// Bounded reusable freelist NVMe spill file for cold 128-token KV blocks with digest verification.
pub(crate) struct FreelistSpillStore {
    #[cfg(unix)]
    file: File,
    #[cfg(unix)]
    path: PathBuf,
    #[cfg(unix)]
    writer_tx: Option<mpsc::SyncSender<SpillMsg>>,
    #[cfg(unix)]
    writer_join: Option<std::thread::JoinHandle<()>>,
    #[cfg(unix)]
    shared: Arc<Mutex<SpillShared>>,
    #[cfg(not(unix))]
    mem_slots: Vec<Vec<u8>>,
    slot_stride_bytes: usize,
    max_slots: Option<usize>,
    free_slots: Vec<usize>,
    high_water_slots: usize,
    next_op_seq: u64,
    slots: HashMap<ChunkId, SpillSlotMeta>,
    lru: VecDeque<ChunkId>,
    written_entries: u32,
    written_bytes: u64,
    evicted_entries: u32,
    #[cfg(test)]
    inject_write_failure: bool,
}

impl FreelistSpillStore {
    pub(crate) fn open(
        dir: &Path,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
    ) -> Result<Self, EngError> {
        if slot_stride_bytes == 0 {
            return Err(bad_request("NVMe spill slot_stride_bytes must be nonzero"));
        }
        let max_slots = match max_bytes {
            None => None,
            Some(0) => return Err(bad_request("NVMe spill max_bytes must be nonzero")),
            Some(b) => {
                let stride_u64 = slot_stride_bytes as u64;
                if b < stride_u64 {
                    return Err(EngError::MemoryPlan(format!(
                        "session_park: NVMe max_bytes ({b}) is below one block stride ({slot_stride_bytes} B)"
                    )));
                }
                Some(usize::try_from(b / stride_u64).unwrap_or(usize::MAX))
            }
        };
        #[cfg(unix)]
        let (file, path, writer_tx, writer_join, shared) = {
            let pid = std::process::id();
            let (file, path) = crate::family::step::dormant_stage::open_locked_slab(
                dir,
                &["fifi-session-park-"],
                || {
                    let seq = PARK_SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
                    format!("fifi-session-park-{pid}-{seq}.slab")
                },
                "session park NVMe spill directory",
            )?;
            #[cfg(target_os = "linux")]
            try_set_nocow(&path);
            let worker_file = file.try_clone().map_err(|e| {
                let _ = std::fs::remove_file(&path);
                EngError::Checkpoint(format!(
                    "session_park: failed to clone NVMe spill fd {}: {e}",
                    path.display()
                ))
            })?;
            let (tx, rx) = mpsc::sync_channel::<SpillMsg>(SPILL_WRITER_QUEUE_CAP);
            let shared = Arc::new(Mutex::new(SpillShared::default()));
            let shared_bg = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name("fifi-spill-wr".to_owned())
                .spawn(move || run_spill_writer(worker_file, rx, shared_bg))
                .map_err(|e| {
                    let _ = std::fs::remove_file(&path);
                    EngError::Checkpoint(format!(
                        "session_park: failed to spawn NVMe spill writer: {e}"
                    ))
                })?;
            (file, path, Some(tx), Some(handle), shared)
        };
        #[cfg(not(unix))]
        let _ = dir;
        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(unix)]
            path,
            #[cfg(unix)]
            writer_tx,
            #[cfg(unix)]
            writer_join,
            #[cfg(unix)]
            shared,
            #[cfg(not(unix))]
            mem_slots: Vec::new(),
            slot_stride_bytes,
            max_slots,
            free_slots: Vec::new(),
            high_water_slots: 0,
            next_op_seq: 1,
            slots: HashMap::new(),
            lru: VecDeque::new(),
            written_entries: 0,
            written_bytes: 0,
            evicted_entries: 0,
            #[cfg(test)]
            inject_write_failure: false,
        })
    }

    pub(crate) fn flush(&mut self) {
        #[cfg(unix)]
        {
            if let Some(tx) = &self.writer_tx {
                let (ack_tx, ack_rx) = mpsc::sync_channel(1);
                if tx.send(SpillMsg::Flush(ack_tx)).is_ok() {
                    let _ = ack_rx.recv();
                }
            }
            self.drain_completed_digests();
        }
    }

    #[cfg(unix)]
    fn drain_completed_digests(&mut self) {
        let completed: Vec<(u64, [u8; 32])> = {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.completed_digests.drain().collect()
        };
        if completed.is_empty() {
            return;
        }
        let map: HashMap<u64, [u8; 32]> = completed.into_iter().collect();
        for meta in self.slots.values_mut() {
            if let Some(&d) = map.get(&meta.op_seq) {
                meta.digest = Some(d);
            }
        }
    }

    pub(crate) fn contains(&self, chunk_id: &ChunkId) -> bool {
        self.slots.contains_key(chunk_id)
    }

    pub(crate) fn touch(&mut self, chunk_id: &ChunkId) -> bool {
        if !self.slots.contains_key(chunk_id) {
            return false;
        }
        if let Some(pos) = self.lru.iter().position(|id| id == chunk_id) {
            self.lru.remove(pos);
        }
        self.lru.push_back(*chunk_id);
        true
    }

    /// Moves all present `cids` to the MRU tail in one `O(N)` pass, preserving exact sequential
    /// `touch()` eviction ordering (including repeated touches and duplicate block identities).
    pub(crate) fn touch_batch(&mut self, cids: &[ChunkId]) {
        if cids.is_empty() || self.lru.is_empty() {
            return;
        }
        let mut seen = std::collections::HashSet::with_capacity(cids.len());
        let mut moved = Vec::with_capacity(cids.len());
        // Walk in reverse so the last occurrence of any duplicate wins, matching repeated `touch()`.
        for &cid in cids.iter().rev() {
            if self.slots.contains_key(&cid) && seen.insert(cid) {
                moved.push(cid);
            }
        }
        if moved.is_empty() {
            return;
        }
        moved.reverse();
        self.lru.retain(|id| !seen.contains(id));
        self.lru.extend(moved);
    }

    fn alloc_slot(&mut self) -> Result<(usize, bool), EngError> {
        if let Some(slot_idx) = self.free_slots.pop() {
            return Ok((slot_idx, true));
        }
        if let Some(max) = self.max_slots
            && self.high_water_slots >= max
        {
            return Err(EngError::MemoryPlan(format!(
                "session_park: NVMe spill capacity reached ({max} slots)"
            )));
        }
        let slot_idx = self.high_water_slots;
        self.high_water_slots += 1;
        Ok((slot_idx, false))
    }

    fn release_slot_alloc(&mut self, slot_idx: usize, from_free: bool) {
        if from_free {
            self.free_slots.push(slot_idx);
        } else if self.high_water_slots == slot_idx + 1 {
            self.high_water_slots -= 1;
        } else {
            self.free_slots.push(slot_idx);
        }
    }

    fn compact_if_empty(&mut self) {
        if self.slots.is_empty() {
            self.flush();
            self.high_water_slots = 0;
            self.free_slots.clear();
            #[cfg(unix)]
            let _ = self.file.set_len(0);
            #[cfg(not(unix))]
            self.mem_slots.clear();
        }
    }

    pub(crate) fn enqueue_spill(
        &mut self,
        chunk_id: ChunkId,
        bytes: Vec<u8>,
    ) -> Result<(), EngError> {
        let byte_len = bytes.len();
        if byte_len > self.slot_stride_bytes {
            return Err(bad_request(format!(
                "NVMe spill block ({byte_len} B) exceeds slot_stride_bytes ({})",
                self.slot_stride_bytes
            )));
        }
        if let Some(existing) = self.slots.get(&chunk_id)
            && existing.len == byte_len
        {
            self.touch(&chunk_id);
            return Ok(());
        }
        let (slot_idx, from_free) = self.alloc_slot()?;
        #[cfg(test)]
        if self.inject_write_failure {
            self.release_slot_alloc(slot_idx, from_free);
            return Err(EngError::Checkpoint(
                "session_park: injected NVMe spill write failure".to_owned(),
            ));
        }
        let op_seq = self.next_op_seq;
        self.next_op_seq = self.next_op_seq.wrapping_add(1);
        #[cfg(unix)]
        let digest_opt = {
            let prev_err = self
                .shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .write_err
                .take();
            if let Some(err) = prev_err {
                self.release_slot_alloc(slot_idx, from_free);
                return Err(EngError::Checkpoint(format!(
                    "session_park: NVMe spill write failed: {err}"
                )));
            }
            let offset = (slot_idx as u64).saturating_mul(self.slot_stride_bytes as u64);
            let arc_bytes = Arc::new(bytes);
            {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.insert(op_seq, Arc::clone(&arc_bytes));
            }
            let sent = self.writer_tx.as_ref().is_some_and(|tx| {
                tx.send(SpillMsg::Write(SpillJob {
                    op_seq,
                    offset,
                    bytes: arc_bytes,
                }))
                .is_ok()
            });
            if !sent {
                self.shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .inflight
                    .remove(&op_seq);
                self.release_slot_alloc(slot_idx, from_free);
                return Err(EngError::Checkpoint(
                    "session_park: NVMe spill writer channel closed".to_owned(),
                ));
            }
            None
        };
        #[cfg(not(unix))]
        let digest_opt = {
            let d: [u8; 32] = Sha256::digest(&bytes).into();
            if slot_idx >= self.mem_slots.len() {
                self.mem_slots
                    .resize_with(slot_idx + 1, || vec![0u8; self.slot_stride_bytes]);
            }
            self.mem_slots[slot_idx][..byte_len].copy_from_slice(&bytes);
            Some(d)
        };
        if let Some(old) = self.slots.insert(
            chunk_id,
            SpillSlotMeta {
                slot_idx,
                len: byte_len,
                op_seq,
                digest: digest_opt,
            },
        ) {
            #[cfg(unix)]
            {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&old.op_seq);
                guard.completed_digests.remove(&old.op_seq);
                guard.failed_ops.remove(&old.op_seq);
            }
            self.free_slots.push(old.slot_idx);
        }
        self.written_entries = self.written_entries.saturating_add(1);
        self.written_bytes = self.written_bytes.saturating_add(byte_len as u64);
        self.touch(&chunk_id);
        Ok(())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn read_verified(
        &mut self,
        chunk_id: &ChunkId,
    ) -> Result<Option<Vec<u8>>, EngError> {
        #[cfg(unix)]
        self.drain_completed_digests();
        let Some(meta) = self.slots.get(chunk_id).copied() else {
            return Ok(None);
        };
        #[cfg(unix)]
        let expected_digest = {
            let inflight_hit = {
                let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.get(&meta.op_seq).cloned()
            };
            if let Some(arc_bytes) = inflight_hit {
                self.touch(chunk_id);
                return Ok(Some((*arc_bytes).clone()));
            }
            match meta.digest {
                Some(d) => d,
                None => {
                    self.flush();
                    let refreshed = self.slots.get(chunk_id).and_then(|m| m.digest);
                    let Some(d) = refreshed else {
                        let err = {
                            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                            guard
                                .failed_ops
                                .remove(&meta.op_seq)
                                .or_else(|| guard.write_err.take())
                        }
                        .unwrap_or_else(|| "missing background spill digest".to_owned());
                        self.remove(chunk_id);
                        return Err(EngError::Checkpoint(format!(
                            "session_park: NVMe spill write failed: {err}"
                        )));
                    };
                    d
                }
            }
        };
        #[cfg(not(unix))]
        let expected_digest = meta.digest.unwrap_or_default();

        let mut buf = vec![0u8; meta.len];
        #[cfg(unix)]
        {
            let offset = (meta.slot_idx as u64).saturating_mul(self.slot_stride_bytes as u64);
            read_exact_at(&self.file, offset, &mut buf).map_err(|e| {
                EngError::Checkpoint(format!("session_park: NVMe spill read failed: {e}"))
            })?;
        }
        #[cfg(not(unix))]
        {
            buf.copy_from_slice(&self.mem_slots[meta.slot_idx][..meta.len]);
        }
        let actual: [u8; 32] = Sha256::digest(&buf).into();
        if actual != expected_digest {
            self.remove(chunk_id);
            return Err(EngError::Checkpoint(
                "session_park: NVMe spill block failed sha256 verification".to_owned(),
            ));
        }
        self.touch(chunk_id);
        Ok(Some(buf))
    }

    /// Resolves a batch of `ChunkId`s into ready inflight payloads or immutable on-disk read
    /// descriptors so callers can execute coalesced parallel `pread` + parallel digest checks
    /// without holding `&mut self`.
    pub(crate) fn prepare_disk_read_items(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<PreparedDiskReads, DiskReadErr> {
        #[cfg(unix)]
        self.drain_completed_digests();

        let mut ready = Vec::new();
        let mut disk_items = Vec::new();
        let mut bad_cids = Vec::new();
        let mut first_err: Option<EngError> = None;

        for &(out_idx, cid) in requests {
            let Some(meta) = self.slots.get(&cid).copied() else {
                bad_cids.push(cid);
                first_err.get_or_insert_with(|| {
                    EngError::Checkpoint("session_park: NVMe block missing".into())
                });
                continue;
            };
            #[cfg(unix)]
            let expected_digest = if let Some(d) = meta.digest {
                d
            } else {
                // Check inflight, completed_digests, and failed_ops under one lock acquisition so
                // a concurrent completion in `run_spill_writer` cannot slip between checks.
                let state = {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(arc_bytes) = guard.inflight.get(&meta.op_seq).cloned() {
                        Ok(Err(arc_bytes))
                    } else if let Some(d) = guard.completed_digests.remove(&meta.op_seq) {
                        Ok(Ok(d))
                    } else {
                        let err = guard
                            .failed_ops
                            .remove(&meta.op_seq)
                            .or_else(|| guard.write_err.take())
                            .unwrap_or_else(|| "missing background spill digest".to_owned());
                        Err(err)
                    }
                };
                match state {
                    Ok(Err(arc_bytes)) => {
                        ready.push((out_idx, (*arc_bytes).clone()));
                        continue;
                    }
                    Ok(Ok(d)) => {
                        if let Some(slot_meta) = self.slots.get_mut(&cid) {
                            slot_meta.digest = Some(d);
                        }
                        d
                    }
                    Err(err) => {
                        bad_cids.push(cid);
                        first_err.get_or_insert_with(|| {
                            EngError::Checkpoint(format!(
                                "session_park: NVMe spill write failed: {err}"
                            ))
                        });
                        continue;
                    }
                }
            };
            #[cfg(not(unix))]
            let expected_digest = meta.digest.unwrap_or_default();

            disk_items.push(DiskReadItem {
                out_idx,
                chunk_id: cid,
                slot_idx: meta.slot_idx,
                len: meta.len,
                expected_digest,
            });
        }

        if !bad_cids.is_empty() {
            for cid in &bad_cids {
                self.remove(cid);
            }
            return Err((
                bad_cids,
                first_err.unwrap_or_else(|| {
                    EngError::Checkpoint("session_park: NVMe block missing".into())
                }),
            ));
        }
        Ok((ready, disk_items))
    }

    /// Executes coalesced parallel NVMe reads and parallel digest verification for `disk_items`
    /// using an immutable borrow of the underlying slab store, optionally reusing pre-faulted run
    /// buffers from `recycle_pool` to avoid repeated `mmap`/`munmap` TLB shootdowns across waves.
    pub(crate) fn execute_disk_read_items_with_pool(
        &self,
        disk_items: &[DiskReadItem],
        recycle_pool: Option<&Mutex<Vec<Vec<u8>>>>,
    ) -> Result<(Vec<VerifiedDiskRun>, usize), DiskReadErr> {
        if disk_items.is_empty() {
            return Ok((Vec::new(), 0));
        }
        const MAX_COALESCED_RUN_BYTES: usize = 4 * 1024 * 1024;
        let stride = self.slot_stride_bytes;
        let max_run_slots = (MAX_COALESCED_RUN_BYTES / stride).max(1);

        let mut sorted: Vec<DiskReadItem> = disk_items.to_vec();
        sorted.sort_unstable_by_key(|item| item.slot_idx);

        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut run_start = 0usize;
        for i in 1..sorted.len() {
            let prev = sorted[i - 1].slot_idx;
            let cur = sorted[i].slot_idx;
            let contiguous = cur == prev || cur == prev.saturating_add(1);
            let span_slots = cur.saturating_sub(sorted[run_start].slot_idx) + 1;
            if !contiguous || span_slots > max_run_slots {
                runs.push((run_start, i));
                run_start = i;
            }
        }
        runs.push((run_start, sorted.len()));
        let coalesced_count = runs.len();

        let run_one = |start: usize, end: usize| -> RunResult {
            let slice = &sorted[start..end];
            let first_slot = slice[0].slot_idx;
            let last_slot = slice[slice.len() - 1].slot_idx;
            let last_len = slice
                .iter()
                .rev()
                .take_while(|it| it.slot_idx == last_slot)
                .map(|it| it.len)
                .max()
                .unwrap_or(0);
            let run_bytes = last_slot
                .saturating_sub(first_slot)
                .saturating_mul(stride)
                .saturating_add(last_len);
            let mut buf = recycle_pool
                .and_then(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()).pop())
                .unwrap_or_default();
            if buf.len() != run_bytes {
                buf.resize(run_bytes, 0);
            }
            #[cfg(unix)]
            {
                let file_off = (first_slot as u64).saturating_mul(stride as u64);
                if let Err(e) = read_exact_at(&self.file, file_off, &mut buf) {
                    let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                    return Err((
                        bad,
                        EngError::Checkpoint(format!("session_park: NVMe spill read failed: {e}")),
                    ));
                }
            }
            #[cfg(not(unix))]
            {
                let span_slots = last_slot.saturating_sub(first_slot) + 1;
                for s in 0..span_slots {
                    let dst_off = s * stride;
                    let src = &self.mem_slots[first_slot + s];
                    let copy_len = src.len().min(run_bytes.saturating_sub(dst_off));
                    buf[dst_off..dst_off + copy_len].copy_from_slice(&src[..copy_len]);
                }
            }
            let mut bad_cids = Vec::new();
            let mut locs = Vec::with_capacity(slice.len());
            for item in slice {
                let off = (item.slot_idx - first_slot).saturating_mul(stride);
                let payload = &buf[off..off + item.len];
                let actual: [u8; 32] = Sha256::digest(payload).into();
                if actual != item.expected_digest {
                    bad_cids.push(item.chunk_id);
                } else {
                    locs.push((item.out_idx, off, item.len));
                }
            }
            if !bad_cids.is_empty() {
                return Err((
                    bad_cids,
                    EngError::Checkpoint(
                        "session_park: NVMe spill block failed digest verification".to_owned(),
                    ),
                ));
            }
            Ok(VerifiedDiskRun { items: locs, buf })
        };

        let results: Vec<RunResult> = if runs.len() <= 1 {
            runs.iter().map(|&(s, e)| run_one(s, e)).collect()
        } else {
            let workers = runs
                .len()
                .min(std::thread::available_parallelism().map_or(8, |n| n.get()))
                .min(12);
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let collected: Mutex<Vec<RunResult>> = Mutex::new(Vec::with_capacity(runs.len()));
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let runs_ref = &runs;
                    let run_one_ref = &run_one;
                    let next_ref = &next_idx;
                    let out_ref = &collected;
                    scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= runs_ref.len() {
                                break;
                            }
                            let (s, e) = runs_ref[i];
                            local.push(run_one_ref(s, e));
                        }
                        out_ref
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(local);
                    });
                }
            });
            collected.into_inner().unwrap_or_else(|e| e.into_inner())
        };

        let mut verified = Vec::with_capacity(results.len());
        let mut all_bad = Vec::new();
        let mut first_err: Option<EngError> = None;
        for r in results {
            match r {
                Ok(run) => verified.push(run),
                Err((bad, err)) => {
                    all_bad.extend(bad);
                    first_err.get_or_insert(err);
                }
            }
        }
        if !all_bad.is_empty() {
            return Err((
                all_bad,
                first_err.unwrap_or_else(|| {
                    EngError::Checkpoint(
                        "session_park: NVMe spill block failed digest verification".to_owned(),
                    )
                }),
            ));
        }
        Ok((verified, coalesced_count))
    }

    pub(crate) fn read_verified_batch(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<VerifiedBatch, DiskReadErr> {
        let (mut ready, disk_items) = self.prepare_disk_read_items(requests)?;
        let (runs, coalesced) = match self.execute_disk_read_items_with_pool(&disk_items, None) {
            Ok(ok) => ok,
            Err((bad, err)) => {
                for cid in &bad {
                    self.remove(cid);
                }
                return Err((bad, err));
            }
        };
        let cids: Vec<ChunkId> = requests.iter().map(|&(_, cid)| cid).collect();
        self.touch_batch(&cids);
        for run in runs {
            for (out_idx, off, len) in run.items {
                ready.push((out_idx, run.buf[off..off + len].to_vec()));
            }
        }
        Ok((ready, coalesced))
    }

    pub(crate) fn remove(&mut self, chunk_id: &ChunkId) -> bool {
        let Some(meta) = self.slots.remove(chunk_id) else {
            return false;
        };
        #[cfg(unix)]
        {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.inflight.remove(&meta.op_seq);
            guard.completed_digests.remove(&meta.op_seq);
            guard.failed_ops.remove(&meta.op_seq);
        }
        if let Some(pos) = self.lru.iter().position(|id| id == chunk_id) {
            self.lru.remove(pos);
        }
        self.free_slots.push(meta.slot_idx);
        self.compact_if_empty();
        true
    }

    pub(crate) fn pop_lru_unpinned(
        &mut self,
        is_pinned: impl Fn(&ChunkId) -> bool,
    ) -> Option<ChunkId> {
        let pos = self.lru.iter().position(|id| !is_pinned(id))?;
        let victim = self.lru.remove(pos)?;
        if let Some(meta) = self.slots.remove(&victim) {
            #[cfg(unix)]
            {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&meta.op_seq);
                guard.completed_digests.remove(&meta.op_seq);
                guard.failed_ops.remove(&meta.op_seq);
            }
            self.evicted_entries = self.evicted_entries.saturating_add(1);
            self.free_slots.push(meta.slot_idx);
            self.compact_if_empty();
        }
        Some(victim)
    }

    #[cfg(test)]
    pub(crate) fn corrupt_slot_for_test(&mut self, chunk_id: &ChunkId) -> bool {
        self.flush();
        let Some(&meta) = self.slots.get(chunk_id) else {
            return false;
        };
        #[cfg(unix)]
        {
            let offset = (meta.slot_idx as u64).saturating_mul(self.slot_stride_bytes as u64);
            let mut byte = [0u8; 1];
            if read_exact_at(&self.file, offset, &mut byte).is_err() {
                return false;
            }
            byte[0] ^= 0xFF;
            write_exact_at(&self.file, offset, &byte).is_ok()
        }
        #[cfg(not(unix))]
        {
            self.mem_slots[meta.slot_idx][0] ^= 0xFF;
            true
        }
    }

    /// Physical byte footprint currently allocated by this reusable freelist slab on disk
    /// (`high_water_slots * slot_stride_bytes`), bounded by the shared Honeycomb disk quota.
    pub(crate) fn physical_bytes(&self) -> u64 {
        (self.high_water_slots as u64).saturating_mul(self.slot_stride_bytes as u64)
    }

    /// Tightens the slot cap to `max_bytes` (rounded down to whole block strides) when sharing
    /// physical storage quota with `--kv-cache`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn cap_max_bytes(&mut self, max_bytes: u64) -> Result<(), EngError> {
        let stride_u64 = self.slot_stride_bytes as u64;
        if max_bytes < stride_u64 {
            return Err(EngError::MemoryPlan(format!(
                "session_park: NVMe max_bytes ({max_bytes}) is below one block stride ({} B)",
                self.slot_stride_bytes
            )));
        }
        let capped = usize::try_from(max_bytes / stride_u64).unwrap_or(usize::MAX);
        self.max_slots = Some(self.max_slots.map_or(capped, |cur| cur.min(capped)));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_inject_write_failure(&mut self, fail: bool) {
        self.inject_write_failure = fail;
    }

    #[cfg(all(test, unix))]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(unix)]
impl Drop for FreelistSpillStore {
    fn drop(&mut self) {
        drop(self.writer_tx.take());
        if let Some(handle) = self.writer_join.take() {
            let _ = handle.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Storage layout of one attention visit slot in [`SessionParkStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionVisitKind {
    /// Linear full-context KV cache (`0..fed`) persisted as 128-token content-addressed
    /// blocks plus `< 128` tail rows.
    Global,
    /// Bounded sliding-window modular ring (`physical_row = logical_row % window_rows`),
    /// where only the trailing `min(fed, window_rows)` logical rows are live.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    LocalWindow { window_rows: usize },
}

/// Per-slot attention metadata describing one visit in a model's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttentionVisitMeta {
    pub(crate) kind: AttentionVisitKind,
    /// Byte length of one logical `(K, V)` (or single-plane latent) row for this visit slot.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    pub(crate) row_bytes: usize,
}

/// Recurrent state flavor carried alongside attention visits in [`GdnSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecurrentKind {
    /// No recurrent state (`buffers` empty).
    None,
    /// Gated DeltaNet (`ring` + `record` buffers per recurrent slot).
    DeltaNet,
    /// 1D causal convolution ring only (`record_bytes == 0`, e.g. Inkling2).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    ConvOnly,
}

/// Physical row spans `(physical_start_row, count)` covering the live trailing
/// `min(fed, window_rows)` logical rows of a modular sliding-window ring
/// (`physical_row = logical_row % window_rows`), ordered oldest-to-newest logical row.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
    )
)]
pub(crate) fn modular_ring_live_spans(fed: usize, window_rows: usize) -> Vec<(usize, usize)> {
    if fed == 0 || window_rows == 0 {
        return Vec::new();
    }
    let live = fed.min(window_rows);
    let oldest = fed.saturating_sub(live);
    let start = oldest % window_rows;
    let first_len = (window_rows - start).min(live);
    let rem = live - first_len;
    if rem == 0 {
        vec![(start, first_len)]
    } else {
        vec![(start, first_len), (0, rem)]
    }
}

/// Maps logical chronological rows `[0 .. min(fed, window_rows))` of a serialized sliding-window
/// payload back onto physical modular ring spans `(logical_offset_rows, physical_start_row, count)`
/// so each logical row `r in fed.saturating_sub(window_rows)..fed` lands at `r % window_rows`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
    )
)]
pub(crate) fn modular_ring_restore_spans(
    fed: usize,
    window_rows: usize,
) -> Vec<(usize, usize, usize)> {
    let mut logical_off = 0usize;
    let mut out = Vec::new();
    for (phys_start, count) in modular_ring_live_spans(fed, window_rows) {
        out.push((logical_off, phys_start, count));
        logical_off += count;
    }
    out
}

/// Exact byte-for-byte GDN recurrent and convolution state snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GdnSnapshot {
    /// Raw little-endian f32 buffers (for `LoopStep`: `[ring, record]`; for `ResidentState`:
    /// `[layer0_rec, layer0_conv, ...]`; for `RecurrentKind::ConvOnly`: `[conv0, ...]`).
    pub(crate) buffers: Vec<Vec<u8>>,
}

impl GdnSnapshot {
    pub(crate) fn byte_len(&self) -> u64 {
        self.buffers.iter().map(|b| b.len() as u64).sum()
    }
}

/// Anchored prefix checkpoint holding references to deduplicated 128-token KV blocks (Global
/// visits), tail KV rows (`< 128`, Global visits), trailing modular-ring rows (LocalWindow
/// visits), and exact byte-for-byte recurrent/conv state.
#[derive(Clone, Debug)]
pub(crate) struct SemanticGdnAnchor {
    pub(crate) namespace: CausalChunkNamespace,
    pub(crate) key: Arc<[u32]>,
    pub(crate) kind: AnchorKind,
    pub(crate) full_blocks: usize,
    pub(crate) block_chunks: Vec<ChunkId>,
    pub(crate) tail_rows: usize,
    pub(crate) tail_kv: Vec<Vec<u8>>,
    pub(crate) local_window_kv: Vec<Vec<u8>>,
    pub(crate) gdn: GdnSnapshot,
    pub(crate) last_used_seq: u64,
    pub(crate) vram_owner_slot: Option<u64>,
}

impl SemanticGdnAnchor {
    pub(crate) fn gdn_plus_tail_bytes(&self) -> u64 {
        let tail_bytes: u64 = self.tail_kv.iter().map(|v| v.len() as u64).sum();
        let local_bytes: u64 = self.local_window_kv.iter().map(|v| v.len() as u64).sum();
        self.gdn
            .byte_len()
            .saturating_add(tail_bytes)
            .saturating_add(local_bytes)
    }
}

/// Fallible zeroed host allocation helper shared by state export and session parking.
pub(crate) fn host_zeroed(len: usize) -> Result<Vec<u8>, EngError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|error| {
        EngError::MemoryPlan(format!("session_park: {len} host bytes: {error}"))
    })?;
    bytes.resize(len, 0);
    Ok(bytes)
}

pub(crate) fn f32_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

pub(crate) fn f32_to_le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn chunk_id_to_tokens(id: &ChunkId) -> Vec<u32> {
    id.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn tokens_to_chunk_id(tokens: &[u32]) -> Option<ChunkId> {
    if tokens.len() != 8 {
        return None;
    }
    let mut out = [0u8; 32];
    for (dst, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    Some(out)
}

fn compute_block_chunks(
    namespace: CausalChunkNamespace,
    block_tokens: usize,
    attend_slots: usize,
    delta_slots: usize,
    committed_tokens: &[u32],
) -> Result<Vec<ChunkId>, EngError> {
    let full_blocks = committed_tokens.len() / block_tokens;
    if full_blocks == 0 || attend_slots == 0 {
        return Ok(Vec::new());
    }
    let prefix_len = full_blocks * block_tokens;
    let atoms: Vec<SequenceAtom> = committed_tokens[..prefix_len]
        .iter()
        .copied()
        .map(SequenceAtom::TokenId)
        .collect();
    let mut chain = RollingPrefixChain::new(namespace, block_tokens)?;
    chain.write_atoms_at(0, &atoms, |_, prev| match prev {
        None => gdn_zero_basis(),
        Some(entry) => {
            advance_recurrent_basis(entry.recurrent_basis, entry.rolling_digest, delta_slots)
        }
    })?;
    let mut out = Vec::with_capacity(full_blocks * attend_slots);
    for b in 0..full_blocks {
        let entry = chain
            .block(b)
            .ok_or_else(|| bad_request(format!("missing rolling prefix block {b}")))?;
        for layer_slot in 0..attend_slots {
            out.push(entry.chunk_id(layer_slot));
        }
    }
    Ok(out)
}

#[cfg(feature = "native-cuda")]
pub(crate) struct PingPongStaging {
    slots: [PinnedBuf; 2],
    events: [DeviceEvent; 2],
    slot_bytes: usize,
    next: usize,
}

#[cfg(feature = "native-cuda")]
impl PingPongStaging {
    pub(crate) fn new(ctx: &CudaContext, slot_bytes: usize) -> Result<Self, EngError> {
        let slot_bytes = slot_bytes.max(1);
        if slot_bytes.saturating_mul(2) > MAX_STAGING_TOTAL_BYTES {
            return Err(bad_request("ping-pong staging exceeds 4 MiB cap"));
        }
        Ok(Self {
            slots: [ctx.pinned_buf(slot_bytes)?, ctx.pinned_buf(slot_bytes)?],
            events: [ctx.host_sync_event()?, ctx.host_sync_event()?],
            slot_bytes,
            next: 0,
        })
    }

    fn drain_all(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        for i in 0..2 {
            if self.slots[i].pending_stream().is_some() {
                self.slots[i].synchronize(stream)?;
            }
        }
        Ok(())
    }

    /// Reads `bytes` starting at `offset` from `buf` into a newly allocated host `Vec<u8>` via
    /// the bounded `<= 4 MiB` ping-pong pinned staging pair. Returns `Ok(None)` if `cancel` fires.
    #[cfg(test)]
    pub(crate) fn read_device_chunked(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        offset: usize,
        bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<u8>>, EngError> {
        if bytes == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut out = host_zeroed(bytes)?;
        if !self.read_into_chunked(ctx, stream, buf, offset, &mut out, cancel)? {
            return Ok(None);
        }
        Ok(Some(out))
    }

    pub(crate) fn read_into_chunked(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        offset: usize,
        dst: &mut [u8],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if dst.is_empty() {
            return Ok(true);
        }
        let total = dst.len();
        let mut cursor = 0usize;
        let mut pending: [Option<(usize, usize)>; 2] = [None, None];
        while cursor < total || pending[0].is_some() || pending[1].is_some() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if let Some((dst_off, len)) = pending[slot_idx].take()
                && let Err(e) = self.slots[slot_idx]
                    .wait(&self.events[slot_idx])
                    .and_then(|()| self.slots[slot_idx].read(0, &mut dst[dst_off..dst_off + len]))
            {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                return Ok(false);
            }
            if cursor < total {
                let chunk_len = self.slot_bytes.min(total - cursor);
                let range = buf.range(offset + cursor, chunk_len)?;
                if let Err(e) = ctx.copy_to_pinned(stream, range, &mut self.slots[slot_idx], 0) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                if let Err(e) = stream.record(&self.events[slot_idx]) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                pending[slot_idx] = Some((cursor, chunk_len));
                cursor += chunk_len;
            }
        }
        Ok(true)
    }

    /// Writes `src` into `buf` at `offset` via the bounded `<= 4 MiB` ping-pong pinned staging pair
    /// WITHOUT synchronizing at the end; callers must invoke [`Self::drain_all`] before relying on
    /// completion or reusing staging across streams.
    pub(crate) fn write_device_chunked_async(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        offset: usize,
        src: &[u8],
    ) -> Result<(), EngError> {
        if src.is_empty() {
            return Ok(());
        }
        let mut cursor = 0usize;
        while cursor < src.len() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if self.slots[slot_idx].pending_stream().is_some() {
                self.slots[slot_idx].wait(&self.events[slot_idx])?;
            }
            let chunk_len = self.slot_bytes.min(src.len() - cursor);
            self.slots[slot_idx].write(0, &src[cursor..cursor + chunk_len])?;
            let range = buf.range(offset + cursor, chunk_len)?;
            if let Err(e) = ctx.copy_from_pinned(stream, &mut self.slots[slot_idx], 0, range) {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            if let Err(e) = stream.record(&self.events[slot_idx]) {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            cursor += chunk_len;
        }
        Ok(())
    }

    /// Packs consecutive equal-sized slices into up to `slot_bytes` of a ping-pong pinned slot
    /// and issues one large async H2D copy per slot instead of one copy per block.
    pub(crate) fn write_contiguous_blocks_async(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        start_offset: usize,
        block_bytes: usize,
        blocks: &[&[u8]],
    ) -> Result<(), EngError> {
        if blocks.is_empty() || block_bytes == 0 {
            return Ok(());
        }
        if block_bytes > self.slot_bytes {
            for (i, blk) in blocks.iter().enumerate() {
                self.write_device_chunked_async(
                    ctx,
                    stream,
                    buf,
                    start_offset + i * block_bytes,
                    blk,
                )?;
            }
            return Ok(());
        }
        let max_per_slot = (self.slot_bytes / block_bytes).max(1);
        let mut blk_idx = 0usize;
        while blk_idx < blocks.len() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if self.slots[slot_idx].pending_stream().is_some() {
                self.slots[slot_idx].wait(&self.events[slot_idx])?;
            }
            let batch_count = max_per_slot.min(blocks.len() - blk_idx);
            let mut pin_off = 0usize;
            for blk in &blocks[blk_idx..blk_idx + batch_count] {
                if blk.len() != block_bytes {
                    return Err(bad_request("contiguous block payload length mismatch"));
                }
                self.slots[slot_idx].write(pin_off, blk)?;
                pin_off += block_bytes;
            }
            let dev_off = start_offset + blk_idx * block_bytes;
            let range = buf.range(dev_off, pin_off)?;
            if let Err(e) = ctx.copy_from_pinned(stream, &mut self.slots[slot_idx], 0, range) {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            if let Err(e) = stream.record(&self.events[slot_idx]) {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            blk_idx += batch_count;
        }
        Ok(())
    }

    /// Writes `src` into `buf` at `offset` via the bounded `<= 4 MiB` ping-pong pinned staging pair.
    pub(crate) fn write_device_chunked(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        offset: usize,
        src: &[u8],
    ) -> Result<(), EngError> {
        self.write_device_chunked_async(ctx, stream, buf, offset, src)?;
        self.drain_all(stream)
    }
}

struct SaveTransaction {
    ram_snap: crate::family::parking::ParkStoreSnapshot,
    prev_block_tier: HashMap<ChunkId, BlockTier>,
    prev_refcount: HashMap<ChunkId, usize>,
    spilled_to_nvme: Vec<ChunkId>,
    nvme_evicted: Vec<ChunkId>,
    temp_pinned: Vec<ChunkId>,
}

fn same_conversation_chain(a: &[u32], b: &[u32]) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(any(feature = "native-cuda", test))]
fn take_recycled_buf(pool: &mut Vec<Vec<u8>>, len: usize) -> Result<Vec<u8>, EngError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if let Some(pos) = pool.iter().position(|b| b.len() == len) {
        return Ok(pool.swap_remove(pos));
    }
    host_zeroed(len)
}

fn recycle_gdn_snapshot(pool: &mut Vec<Vec<u8>>, gdn: GdnSnapshot) {
    for buf in gdn.buffers {
        if !buf.is_empty() && pool.len() < MAX_RECYCLED_GDN_BUFFERS {
            pool.push(buf);
        }
    }
}

/// Session-pool-independent block-deduplicated KV and semantic GDN anchor store.
pub(crate) struct SessionParkStore {
    config: SessionParkConfig,
    instance_id: u64,
    base_namespace: CausalChunkNamespace,
    base_spec: Option<CausalNamespaceSpec>,
    namespace: CausalChunkNamespace,
    park_identity: ParkIdentity,
    attend_slots: usize,
    delta_slots: usize,
    visit_meta: Vec<AttentionVisitMeta>,
    global_slot_indices: Vec<usize>,
    local_slot_indices: Vec<(usize, usize)>,
    recurrent_kind: RecurrentKind,
    heads_kv: usize,
    head_dim: usize,
    q8_kv: bool,
    kv_transform: crate::family::kv_format::KvTransformMeta,
    single_plane: bool,
    full_block_bytes: usize,
    ram: ParkStore,
    block_tier: HashMap<ChunkId, BlockTier>,
    chunk_refcount: HashMap<ChunkId, usize>,
    nvme: Option<FreelistSpillStore>,
    #[cfg(feature = "native-cuda")]
    staging: Option<PingPongStaging>,
    #[cfg(feature = "native-cuda")]
    copy_stream: Option<DeviceStream>,
    #[cfg(feature = "native-cuda")]
    copy_fence: Option<DeviceEvent>,
    gdn_buf_pool: Vec<Vec<u8>>,
    anchors: Vec<SemanticGdnAnchor>,
    anchor_seq: u64,
    throughput: TierThroughputEstimator,
    cost_shadow: HoneycombCostShadow,
    telemetry: Arc<SessionParkTelemetry>,
}

static NEXT_STORE_INSTANCE: AtomicU64 = AtomicU64::new(1);

pub(crate) type LoadedBlock = (BlockTier, Vec<u8>, u64);
pub(crate) type AnchorRestorePlan = (usize, SemanticGdnAnchor, Vec<LoadedBlock>);

impl SessionParkStore {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_host(
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
    ) -> Result<Self, EngError> {
        Self::new_host_with_planes(
            config,
            namespace,
            park_identity,
            attend_slots,
            delta_slots,
            heads_kv,
            head_dim,
            q8_kv,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_host_with_planes(
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
        single_plane: bool,
    ) -> Result<Self, EngError> {
        config.validate()?;
        let full_block_bytes = Self::compute_block_bytes(
            config.block_tokens,
            heads_kv,
            head_dim,
            q8_kv,
            single_plane,
        )?;
        let row_bytes = if q8_kv {
            full_block_bytes / config.block_tokens.max(1)
        } else {
            let planes = if single_plane { 1usize } else { 2usize };
            heads_kv.saturating_mul(head_dim).saturating_mul(2 * planes)
        };
        let visit_meta = vec![
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes,
            };
            attend_slots
        ];
        let recurrent_kind = if delta_slots > 0 {
            RecurrentKind::DeltaNet
        } else {
            RecurrentKind::None
        };
        Self::new_host_mixed(
            config,
            namespace,
            park_identity,
            visit_meta,
            delta_slots,
            recurrent_kind,
            heads_kv,
            head_dim,
            q8_kv,
            single_plane,
            full_block_bytes,
        )
    }

    /// Constructs a host [`SessionParkStore`] supporting heterogeneous per-slot Global and
    /// LocalWindow sliding-window attention visits plus selectable [`RecurrentKind`] (including
    /// `ConvOnly` with `record_bytes == 0` for Inkling2 and `None` for pure attention models).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_host_mixed(
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        visit_meta: Vec<AttentionVisitMeta>,
        delta_slots: usize,
        recurrent_kind: RecurrentKind,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
        single_plane: bool,
        full_block_bytes: usize,
    ) -> Result<Self, EngError> {
        config.validate()?;
        let attend_slots = visit_meta.len();
        let mut global_slot_indices = Vec::new();
        let mut local_slot_indices = Vec::new();
        for (idx, meta) in visit_meta.iter().enumerate() {
            match meta.kind {
                AttentionVisitKind::Global => global_slot_indices.push(idx),
                AttentionVisitKind::LocalWindow { window_rows } => {
                    if window_rows == 0 {
                        return Err(bad_request(
                            "session_park: LocalWindow visit requires window_rows > 0",
                        ));
                    }
                    local_slot_indices.push((idx, window_rows));
                }
            }
        }
        let nvme = match &config.nvme_dir {
            Some(dir) if config.any_armed() => Some(FreelistSpillStore::open(
                dir,
                full_block_bytes.max(1),
                config.nvme_max_bytes,
            )?),
            _ => None,
        };
        let telemetry = Arc::new(SessionParkTelemetry::default());
        telemetry.set_armed(config.any_armed());
        telemetry.set_policy(config.policy());
        telemetry.set_active_namespace(Some(namespace));
        let ram_budget = if config.any_armed() {
            config.park_budget_bytes
        } else {
            0
        };
        Ok(Self {
            config,
            instance_id: NEXT_STORE_INSTANCE.fetch_add(1, Ordering::Relaxed),
            base_namespace: namespace,
            base_spec: None,
            namespace,
            park_identity,
            attend_slots,
            delta_slots,
            visit_meta,
            global_slot_indices,
            local_slot_indices,
            recurrent_kind,
            heads_kv,
            head_dim,
            q8_kv,
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
            single_plane,
            full_block_bytes,
            ram: ParkStore::new(ram_budget),
            block_tier: HashMap::new(),
            chunk_refcount: HashMap::new(),
            nvme,
            #[cfg(feature = "native-cuda")]
            staging: None,
            #[cfg(feature = "native-cuda")]
            copy_stream: None,
            #[cfg(feature = "native-cuda")]
            copy_fence: None,
            gdn_buf_pool: Vec::new(),
            anchors: Vec::new(),
            anchor_seq: 0,
            throughput: TierThroughputEstimator::default(),
            cost_shadow: HoneycombCostShadow::new(),
            telemetry,
        })
    }

    pub(crate) fn global_slots(&self) -> usize {
        self.global_slot_indices.len()
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    pub(crate) fn visit_meta(&self) -> &[AttentionVisitMeta] {
        &self.visit_meta
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    pub(crate) fn recurrent_kind(&self) -> RecurrentKind {
        self.recurrent_kind
    }

    #[cfg(feature = "native-cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda(
        ctx: &CudaContext,
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
    ) -> Result<Self, EngError> {
        Self::new_cuda_with_planes(
            ctx,
            config,
            namespace,
            park_identity,
            attend_slots,
            delta_slots,
            heads_kv,
            head_dim,
            q8_kv,
            false,
        )
    }

    #[cfg(feature = "native-cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda_with_planes(
        ctx: &CudaContext,
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
        single_plane: bool,
    ) -> Result<Self, EngError> {
        let mut store = if single_plane {
            Self::new_host_with_planes(
                config,
                namespace,
                park_identity,
                attend_slots,
                delta_slots,
                heads_kv,
                head_dim,
                q8_kv,
                true,
            )?
        } else {
            Self::new_host(
                config,
                namespace,
                park_identity,
                attend_slots,
                delta_slots,
                heads_kv,
                head_dim,
                q8_kv,
            )?
        };
        if store.config.any_armed() {
            match PingPongStaging::new(ctx, store.config.staging_slot_bytes) {
                Ok(staging) => store.staging = Some(staging),
                Err(e @ EngError::BadRequest(_)) => return Err(e),
                Err(_) => store.staging = None,
            }
            store.copy_stream = ctx.stream().ok();
            store.copy_fence = ctx.event().ok();
        }
        Ok(store)
    }

    pub(crate) fn compute_block_bytes(
        block_tokens: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
        single_plane: bool,
    ) -> Result<usize, EngError> {
        if heads_kv == 0 || head_dim == 0 {
            return Ok(0);
        }
        if q8_kv {
            let fmt = KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            };
            let shape = KvRowShape {
                heads_kv: heads_kv as u64,
                head_dim: head_dim as u64,
            };
            let layout = if single_plane {
                BlockPlaneLayout::single_plane(fmt, shape, block_tokens, block_tokens)?
            } else {
                BlockPlaneLayout::symmetric(fmt, shape, block_tokens, block_tokens)?
            };
            layout.block_payload_bytes(block_tokens)
        } else {
            let plane_bytes_per_elem = if single_plane { 2 } else { 4 }; // K(f16) vs K(f16)+V(f16)
            block_tokens
                .checked_mul(heads_kv)
                .and_then(|n| n.checked_mul(head_dim))
                .and_then(|n| n.checked_mul(plane_bytes_per_elem))
                .ok_or_else(|| bad_request("F16 block byte size overflows usize"))
        }
    }

    #[cfg(test)]
    pub(crate) fn is_single_plane(&self) -> bool {
        self.single_plane
    }

    #[cfg(test)]
    pub(crate) fn full_block_bytes(&self) -> usize {
        self.full_block_bytes
    }

    pub(crate) fn session_parking_armed(&self) -> bool {
        self.config.effective_mode().is_armed()
    }

    pub(crate) fn semantic_anchors_armed(&self) -> bool {
        self.config.semantic_anchors
    }

    pub(crate) fn telemetry_arc(&self) -> &Arc<SessionParkTelemetry> {
        &self.telemetry
    }

    pub(crate) fn set_identity(&mut self, namespace: CausalChunkNamespace, identity: ParkIdentity) {
        self.base_namespace = namespace;
        self.namespace = namespace;
        self.park_identity = identity;
        self.telemetry.set_active_namespace(Some(self.namespace));
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn with_namespace_spec(mut self, spec: CausalNamespaceSpec) -> Self {
        let ns = CausalChunkNamespace::from_spec(&spec);
        self.base_spec = Some(spec);
        self.base_namespace = ns;
        self.namespace = ns;
        self.telemetry.set_active_namespace(Some(ns));
        self
    }

    /// Binds active authenticated tenant/namespace scope into this store's
    /// `CausalChunkNamespace` (rebuilding `CausalNamespaceSpec.tenant_scope` cleanly when known).
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.namespace = match scope.filter(|s| !s.is_empty()) {
            Some(s) => match &self.base_spec {
                Some(spec) => CausalChunkNamespace::from_spec(&(*spec).with_tenant_scope(s)),
                None => CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                    model_digest: *self.base_namespace.as_bytes(),
                    tokenizer_digest: [0u8; 32],
                    adapter_digest: [0u8; 32],
                    rope_and_layout_digest: [0u8; 32],
                    tenant_scope: crate::family::step::chunk_identity::tenant_scope_digest(s),
                }),
            },
            None => self.base_namespace,
        };
        self.telemetry.set_active_namespace(Some(self.namespace));
    }

    #[cfg(test)]
    pub(crate) fn active_namespace(&self) -> CausalChunkNamespace {
        self.namespace
    }

    #[cfg(test)]
    pub(crate) fn anchors(&self) -> &[SemanticGdnAnchor] {
        &self.anchors
    }

    pub(crate) fn total_gdn_bytes(&self) -> u64 {
        self.anchors
            .iter()
            .map(SemanticGdnAnchor::gdn_plus_tail_bytes)
            .sum()
    }

    pub(crate) fn has_block(&self, chunk_id: &ChunkId) -> bool {
        self.block_tier.contains_key(chunk_id)
    }

    #[cfg(test)]
    pub(crate) fn block_tier(&self, chunk_id: &ChunkId) -> Option<BlockTier> {
        self.block_tier.get(chunk_id).copied()
    }

    pub(crate) fn longest_match_len(&self, prompt: &[u32], limit: usize) -> usize {
        if !self.config.any_armed() || prompt.len() < 2 {
            return 0;
        }
        let max_len = limit.min(prompt.len() - 1);
        self.anchors
            .iter()
            .filter(|a| {
                a.namespace == self.namespace
                    && a.key.len() <= max_len
                    && prompt.starts_with(&a.key)
            })
            .map(|a| a.key.len())
            .max()
            .unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn nvme_mut(&mut self) -> Option<&mut FreelistSpillStore> {
        self.nvme.as_mut()
    }

    #[cfg(test)]
    pub(crate) fn ram_used_bytes(&self) -> u64 {
        self.ram.used_bytes()
    }

    #[cfg(test)]
    pub(crate) fn chunk_refcount_len(&self) -> usize {
        self.chunk_refcount.len()
    }

    #[cfg(test)]
    pub(crate) fn nvme_slot_count(&self) -> usize {
        self.nvme.as_ref().map_or(0, |nv| nv.slots.len())
    }

    #[cfg(test)]
    pub(crate) fn clear_all_anchors_for_test(&mut self) {
        while !self.anchors.is_empty() {
            self.evict_anchor_at(0);
        }
        self.sync_tier_gauges();
    }

    /// Corrupts one NVMe-resident block owned by `key` at block index `>= min_block_idx`
    /// so tests can inject a targeted digest mismatch without touching shallower Root blocks.
    #[cfg(test)]
    pub(crate) fn corrupt_nvme_block_of_anchor_for_test(
        &mut self,
        key: &[u32],
        min_block_idx: usize,
    ) -> bool {
        let start_chunk = min_block_idx.saturating_mul(self.attend_slots);
        let target_cid = self
            .anchors
            .iter()
            .find(|a| a.key.as_ref() == key)
            .and_then(|a| {
                a.block_chunks
                    .iter()
                    .skip(start_chunk)
                    .copied()
                    .find(|cid| self.block_tier.get(cid) == Some(&BlockTier::Nvme))
            });
        let Some(cid) = target_cid else {
            return false;
        };
        self.nvme
            .as_mut()
            .is_some_and(|nv| nv.corrupt_slot_for_test(&cid))
    }

    fn park_key_for(&self, chunk_id: &ChunkId) -> ParkKey {
        ParkKey {
            identity: self.park_identity.clone(),
            tokens: chunk_id_to_tokens(chunk_id),
        }
    }

    fn is_chunk_pinned(&self, chunk_id: &ChunkId) -> bool {
        self.chunk_refcount.get(chunk_id).copied().unwrap_or(0) > 0
    }

    fn sync_tier_gauges(&self) {
        let (mut peer, mut ram, mut nvme) = (0u64, 0u64, 0u64);
        for &tier in self.block_tier.values() {
            match tier {
                BlockTier::Peer => peer += 1,
                BlockTier::HostRam => ram += 1,
                BlockTier::Nvme => nvme += 1,
            }
        }
        self.telemetry.set_tier_counts(peer, ram, nvme);
        self.telemetry
            .set_anchor_gauges(self.anchors.len() as u64, self.total_gdn_bytes());
        let (we, wb, ev, phys) = self.nvme.as_ref().map_or((0, 0, 0, 0), |nv| {
            (
                nv.written_entries,
                nv.written_bytes,
                nv.evicted_entries,
                nv.physical_bytes(),
            )
        });
        self.telemetry
            .set_storage_gauges(self.ram.used_bytes(), we, wb, ev);
        self.telemetry
            .set_shared_disk_honeycomb_state(phys, u64::from(ev));
        let meta = self
            .anchors
            .iter()
            .map(|a| AnchorSlotMeta {
                key: Arc::clone(&a.key),
                full_blocks: a.full_blocks,
                vram_owner_slot: a.vram_owner_slot,
                namespace: a.namespace,
            })
            .collect();
        self.telemetry.set_anchor_meta(meta);
    }

    fn touch_blocks_batch(&mut self, cids: &[ChunkId]) {
        if cids.is_empty() {
            return;
        }
        let mut nvme_cids = Vec::new();
        for &cid in cids {
            match self.block_tier.get(&cid).copied() {
                Some(BlockTier::HostRam) => {
                    let key = self.park_key_for(&cid);
                    let _ = self.ram.touch_exact(&key);
                }
                Some(BlockTier::Nvme) => nvme_cids.push(cid),
                _ => {}
            }
        }
        if !nvme_cids.is_empty()
            && let Some(nvme) = &mut self.nvme
        {
            nvme.touch_batch(&nvme_cids);
        }
    }

    fn begin_tx(&self) -> SaveTransaction {
        SaveTransaction {
            ram_snap: self.ram.snapshot(),
            prev_block_tier: self.block_tier.clone(),
            prev_refcount: self.chunk_refcount.clone(),
            spilled_to_nvme: Vec::new(),
            nvme_evicted: Vec::new(),
            temp_pinned: Vec::new(),
        }
    }

    fn temp_pin(&mut self, tx: &mut SaveTransaction, chunk_id: ChunkId) {
        tx.temp_pinned.push(chunk_id);
        self.pin_anchor_chunks(&[chunk_id]);
    }

    fn pin_anchor_chunks(&mut self, block_chunks: &[ChunkId]) {
        let has_nvme = self.nvme.is_some();
        for &cid in block_chunks {
            *self.chunk_refcount.entry(cid).or_insert(0) += 1;
            let key = self.park_key_for(&cid);
            self.ram.set_clean_shadow(&key, false);
            if !has_nvme {
                self.ram.set_pinned(&key, true);
            }
        }
    }

    fn release_anchor_chunks(&mut self, block_chunks: &[ChunkId]) {
        let has_nvme = self.nvme.is_some();
        for &cid in block_chunks {
            let next = if let Some(count) = self.chunk_refcount.get_mut(&cid) {
                *count = count.saturating_sub(1);
                Some(*count)
            } else {
                None
            };
            if let Some(count) = next {
                let key = self.park_key_for(&cid);
                if count == 0 {
                    self.chunk_refcount.remove(&cid);
                    self.ram.set_pinned(&key, false);
                    self.ram.set_clean_shadow(&key, true);
                } else if has_nvme {
                    self.ram.set_pinned(&key, false);
                }
            }
        }
    }

    fn insert_ram_block_in_tx(
        &mut self,
        tx: &mut SaveTransaction,
        chunk_id: ChunkId,
        bytes: Vec<u8>,
    ) -> Result<(), EngError> {
        let key = self.park_key_for(&chunk_id);
        let payload = ParkedPayload {
            state: Vec::new(),
            kv_rows: bytes,
        };
        let charge = key.byte_len() + payload.byte_len();
        if charge > self.ram.budget_bytes() {
            return Err(EngError::MemoryPlan(format!(
                "session_park: single KV block ({charge} B) exceeds park budget ({} B)",
                self.ram.budget_bytes()
            )));
        }
        // In-process `HostRam` payloads live in immutable `Arc<ParkedPayload>` allocations;
        // SHA-256 hashing and `pwrite` execute off-thread in `FreelistSpillStore` only when cold
        // blocks spill from `HostRam` to NVMe.
        let clean_shadow = !self.is_chunk_pinned(&chunk_id);
        let evicted = match self
            .ram
            .park_with_evictions_shadow(key.clone(), payload, clean_shadow)
        {
            Ok(ev) => ev,
            Err(_) => {
                return Err(EngError::MemoryPlan(
                    "session_park: Host RAM park store full of pinned blocks".to_owned(),
                ));
            }
        };
        if self.nvme.is_none() && self.is_chunk_pinned(&chunk_id) {
            self.ram.set_pinned(&key, true);
        }

        let mut spilled_to_nvme = Vec::new();
        let mut nvme_dropped = Vec::new();
        let mut ram_dropped = Vec::new();
        for (ev_key, ev_payload, _was_clean) in evicted {
            let Some(ev_cid) = tokens_to_chunk_id(&ev_key.tokens) else {
                continue;
            };
            let ev_pinned = self.is_chunk_pinned(&ev_cid);
            if let Some(nvme) = &mut self.nvme {
                let spill_bytes = ev_payload.kv_rows;
                let res = match nvme.enqueue_spill(ev_cid, spill_bytes.clone()) {
                    Err(EngError::MemoryPlan(_)) => {
                        let refcounts = &self.chunk_refcount;
                        while let Some(dropped_nvme) =
                            nvme.pop_lru_unpinned(|id| refcounts.get(id).copied().unwrap_or(0) > 0)
                        {
                            nvme_dropped.push(dropped_nvme);
                            if nvme.enqueue_spill(ev_cid, spill_bytes.clone()).is_ok() {
                                break;
                            }
                        }
                        if nvme.contains(&ev_cid) {
                            Ok(())
                        } else {
                            Err(EngError::MemoryPlan(
                                "session_park: NVMe spill full of pinned blocks".to_owned(),
                            ))
                        }
                    }
                    other => other,
                };
                if let Err(err) = res {
                    if ev_pinned {
                        tx.spilled_to_nvme.extend(spilled_to_nvme);
                        tx.nvme_evicted.extend(nvme_dropped);
                        return Err(err);
                    } else {
                        ram_dropped.push(ev_cid);
                    }
                } else {
                    spilled_to_nvme.push(ev_cid);
                }
            } else {
                if ev_pinned {
                    return Err(EngError::MemoryPlan(
                        "session_park: cannot evict pinned block without NVMe spill".to_owned(),
                    ));
                }
                ram_dropped.push(ev_cid);
            }
        }
        for ev_cid in &spilled_to_nvme {
            self.block_tier.insert(*ev_cid, BlockTier::Nvme);
        }
        for dropped in nvme_dropped.iter().chain(ram_dropped.iter()) {
            self.block_tier.remove(dropped);
        }
        tx.spilled_to_nvme.extend(spilled_to_nvme);
        tx.nvme_evicted.extend(nvme_dropped);
        self.block_tier.insert(chunk_id, BlockTier::HostRam);
        Ok(())
    }

    fn evict_anchor_at(&mut self, index: usize) {
        let evicted = self.anchors.remove(index);
        self.telemetry.inc_anchors_evicted(1);
        self.release_anchor_chunks(&evicted.block_chunks);
        recycle_gdn_snapshot(&mut self.gdn_buf_pool, evicted.gdn);
    }

    fn non_root_chain_count(&self, key: &[u32], incoming_key: Option<&[u32]>) -> usize {
        let existing = self
            .anchors
            .iter()
            .filter(|a| {
                a.namespace == self.namespace
                    && matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode)
                    && same_conversation_chain(&a.key, key)
            })
            .count();
        let extra = usize::from(incoming_key.is_some_and(|inc| same_conversation_chain(inc, key)));
        existing + extra
    }

    /// Promotes the deepest stored [`AnchorKind::TurnPreThink`] ancestor shared by two mutually
    /// diverging non-`PostDecode` keys (`incoming_key` and an existing `TurnPreThink`/`Fork`
    /// anchor) to [`AnchorKind::Fork`]. Sequential `<think>`-stripped turns never false-trigger
    /// promotion because their `TurnPreThink` anchors remain on a single prefix chain.
    fn promote_fork_ancestor_for_key(&mut self, incoming_key: &[u32]) -> bool {
        let mut promote_indices = Vec::new();
        for other in &self.anchors {
            if other.namespace != self.namespace
                || !matches!(other.kind, AnchorKind::TurnPreThink | AnchorKind::Fork)
                || same_conversation_chain(&other.key, incoming_key)
            {
                continue;
            }
            let lcp = common_prefix_len(&other.key, incoming_key);
            if lcp < 2 {
                continue;
            }
            let best_ancestor = self
                .anchors
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    a.namespace == self.namespace
                        && a.key.len() <= lcp
                        && incoming_key.starts_with(&a.key)
                })
                .max_by_key(|(_, a)| a.key.len());
            if let Some((idx, anc)) = best_ancestor
                && anc.kind == AnchorKind::TurnPreThink
                && !promote_indices.contains(&idx)
            {
                promote_indices.push(idx);
            }
        }
        let promoted = !promote_indices.is_empty();
        for idx in promote_indices {
            self.anchors[idx].kind = AnchorKind::Fork;
        }
        promoted
    }

    fn pick_anchor_victim(&self, incoming_key: Option<&[u32]>) -> Option<usize> {
        let oldest_of = |pred: &dyn Fn(&SemanticGdnAnchor) -> bool| -> Option<usize> {
            self.anchors
                .iter()
                .enumerate()
                .filter(|(_, a)| pred(a))
                .min_by_key(|(_, a)| a.last_used_seq)
                .map(|(i, _)| i)
        };
        let lineage_cap = self.config.max_anchors_per_lineage;
        // 1. Drop redundant PostDecode anchors whose chain still retains another non-Root anchor
        //    (e.g., TurnPreThink for <think> stripping) before touching any sole surviving anchor.
        oldest_of(&|a| {
            a.kind == AnchorKind::PostDecode && self.non_root_chain_count(&a.key, incoming_key) > 1
        })
        .or_else(|| {
            // 2. Evict leaf TurnPreThink anchors from chains exceeding `max_anchors_per_lineage`.
            oldest_of(&|a| {
                a.kind == AnchorKind::TurnPreThink
                    && self.non_root_chain_count(&a.key, incoming_key) > lineage_cap
            })
        })
        .or_else(|| {
            // 3. Evict from chains holding multiple leaf anchors so sibling users keep at least
            //    one anchor under multi-client contention.
            oldest_of(&|a| {
                matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode)
                    && self.non_root_chain_count(&a.key, incoming_key) > 1
            })
        })
        .or_else(|| {
            // 4. Once every remaining chain holds a single leaf anchor, evict pure LRU across
            //    TurnPreThink and PostDecode so a freshly parked PostDecode is not evicted behind
            //    a stale TurnPreThink belonging to another user.
            oldest_of(&|a| matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode))
        })
        .or_else(|| oldest_of(&|a| a.kind == AnchorKind::Fork))
        .or_else(|| oldest_of(&|a| a.kind == AnchorKind::Root))
    }

    fn clear_satisfied_vram_owners(&mut self) {
        let block_tier = &self.block_tier;
        for anchor in &mut self.anchors {
            if anchor.vram_owner_slot.is_some()
                && anchor
                    .block_chunks
                    .iter()
                    .all(|cid| block_tier.contains_key(cid))
            {
                anchor.vram_owner_slot = None;
            }
        }
    }

    fn commit_anchor(&mut self, mut anchor: SemanticGdnAnchor) -> Result<bool, EngError> {
        let new_bytes = anchor.gdn_plus_tail_bytes();
        if new_bytes > self.config.gdn_budget_bytes {
            recycle_gdn_snapshot(&mut self.gdn_buf_pool, anchor.gdn);
            return Ok(false);
        }
        self.anchor_seq = self.anchor_seq.wrapping_add(1);
        anchor.last_used_seq = self.anchor_seq;

        if let Some(pos) = self
            .anchors
            .iter()
            .position(|a| a.namespace == anchor.namespace && a.key.as_ref() == anchor.key.as_ref())
        {
            if self.anchors[pos].kind == AnchorKind::Root {
                anchor.kind = AnchorKind::Root;
            } else if self.anchors[pos].kind == AnchorKind::Fork
                && anchor.kind == AnchorKind::TurnPreThink
            {
                anchor.kind = AnchorKind::Fork;
            }
            let old = self.anchors.remove(pos);
            self.release_anchor_chunks(&old.block_chunks);
            recycle_gdn_snapshot(&mut self.gdn_buf_pool, old.gdn);
        }

        if matches!(anchor.kind, AnchorKind::TurnPreThink | AnchorKind::Fork) {
            self.promote_fork_ancestor_for_key(&anchor.key);
        }

        if anchor.kind == AnchorKind::PostDecode {
            let mut idx = 0;
            while idx < self.anchors.len() {
                if self.anchors[idx].kind == AnchorKind::PostDecode
                    && anchor.key.starts_with(&self.anchors[idx].key)
                {
                    self.evict_anchor_at(idx);
                } else {
                    idx += 1;
                }
            }
        }

        let inc_non_root = (anchor.kind != AnchorKind::Root).then_some(anchor.key.as_ref());
        while self.anchors.len() >= self.config.max_entries
            || self.total_gdn_bytes().saturating_add(new_bytes) > self.config.gdn_budget_bytes
        {
            let Some(victim) = self.pick_anchor_victim(inc_non_root) else {
                recycle_gdn_snapshot(&mut self.gdn_buf_pool, anchor.gdn);
                return Ok(false);
            };
            self.evict_anchor_at(victim);
        }

        self.pin_anchor_chunks(&anchor.block_chunks);
        self.anchors.push(anchor);
        self.clear_satisfied_vram_owners();
        self.sync_tier_gauges();
        Ok(true)
    }

    /// Saves a [`SemanticGdnAnchor`] with strict 128-token block deduplication across Global
    /// visits (existing uniform-Global helper).
    pub(crate) fn save_anchor_with_blocks(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        read_block: impl FnMut(usize, usize) -> Result<Option<Vec<u8>>, EngError>,
        read_tail_and_gdn: impl FnMut() -> Result<Option<(Vec<Vec<u8>>, GdnSnapshot)>, EngError>,
    ) -> Result<bool, EngError> {
        let hint = self.telemetry.take_save_hint();
        self.save_anchor_with_hint(key, kind, cancel, hint, read_block, read_tail_and_gdn)
    }

    fn save_anchor_with_hint(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        hint: SaveHint,
        read_block: impl FnMut(usize, usize) -> Result<Option<Vec<u8>>, EngError>,
        mut read_tail_and_gdn: impl FnMut() -> Result<Option<(Vec<Vec<u8>>, GdnSnapshot)>, EngError>,
    ) -> Result<bool, EngError> {
        self.save_mixed_anchor_with_hint(key, kind, cancel, hint, read_block, move || {
            Ok(read_tail_and_gdn()?.map(|(tail, gdn)| (tail, Vec::new(), gdn)))
        })
    }

    /// Saves a [`SemanticGdnAnchor`] for heterogeneous Global + LocalWindow attention visits plus
    /// selectable recurrent state (`DeltaNet`, `ConvOnly`, or `None`).
    ///
    /// Only `Global` visits allocate 128-token content-addressed blocks (`read_block(block_idx,
    /// global_visit_slot)` receives the physical visit index). `LocalWindow` visits persist their
    /// trailing `min(fed, window_rows)` logical rows directly in `local_window_kv`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    pub(crate) fn save_mixed_anchor_with_blocks(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        read_block: impl FnMut(usize, usize) -> Result<Option<Vec<u8>>, EngError>,
        read_tail_local_and_recurrent: impl FnMut() -> Result<
            Option<(Vec<Vec<u8>>, Vec<Vec<u8>>, GdnSnapshot)>,
            EngError,
        >,
    ) -> Result<bool, EngError> {
        let hint = self.telemetry.take_save_hint();
        self.save_mixed_anchor_with_hint(
            key,
            kind,
            cancel,
            hint,
            read_block,
            read_tail_local_and_recurrent,
        )
    }

    fn save_mixed_anchor_with_hint(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        hint: SaveHint,
        mut read_block: impl FnMut(usize, usize) -> Result<Option<Vec<u8>>, EngError>,
        mut read_tail_local_and_recurrent: impl FnMut() -> Result<
            Option<(Vec<Vec<u8>>, Vec<Vec<u8>>, GdnSnapshot)>,
            EngError,
        >,
    ) -> Result<bool, EngError> {
        if !self.config.accepts_anchor_kind(kind) || key.len() < 2 || cancel.load(Ordering::SeqCst)
        {
            return Ok(false);
        }
        let fed = key.len() - 1;
        let full_blocks = fed / self.config.block_tokens;
        let tail_rows = fed % self.config.block_tokens;
        let global_slots = self.global_slot_indices.len();

        // Shared Root and Fork anchors, as well as R4 physical parking when mid-prompt semantic
        // anchors are unarmed, always export missing blocks immediately so complete recurrent and
        // attention state is preserved without deferred partial-block state.
        let effective_hint = match (hint, kind, self.config.semantic_anchors) {
            (SaveHint::DeferBlocks { .. }, _, false)
            | (SaveHint::DeferBlocks { .. }, AnchorKind::Root | AnchorKind::Fork, _) => {
                SaveHint::Full
            }
            (h, _, _) => h,
        };
        let export_blocks = match effective_hint {
            SaveHint::MaterializeBlocksOnly { max_blocks, .. } => max_blocks.min(full_blocks),
            SaveHint::Full | SaveHint::DeferBlocks { .. } => full_blocks,
        };
        let block_chunks = if global_slots > 0 && export_blocks > 0 {
            compute_block_chunks(
                self.namespace,
                self.config.block_tokens,
                global_slots,
                self.delta_slots,
                &key[..export_blocks * self.config.block_tokens],
            )?
        } else {
            Vec::new()
        };

        let mut tx = self.begin_tx();
        let mut reused = 0u64;
        let mut reused_cids: Vec<ChunkId> = Vec::new();
        let mut written = 0u64;
        let mut deferred_owner: Option<u64> = None;

        for b in 0..export_blocks {
            for global_ord in 0..global_slots {
                if cancel.load(Ordering::SeqCst) {
                    self.rollback_save(tx);
                    return Ok(false);
                }
                let visit_slot = self.global_slot_indices[global_ord];
                let cid = block_chunks[b * global_slots + global_ord];
                if self.has_block(&cid) {
                    reused_cids.push(cid);
                    self.temp_pin(&mut tx, cid);
                    reused += 1;
                    continue;
                }
                if let SaveHint::DeferBlocks { slot_id } = effective_hint {
                    deferred_owner = Some(slot_id);
                    continue;
                }
                let bytes = match read_block(b, visit_slot) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => {
                        self.rollback_save(tx);
                        return Ok(false);
                    }
                    Err(err) => {
                        self.rollback_save(tx);
                        return Err(err);
                    }
                };
                if let Err(err) = self.insert_ram_block_in_tx(&mut tx, cid, bytes) {
                    self.rollback_save(tx);
                    let inc_non_root = (kind != AnchorKind::Root).then_some(key);
                    if self.nvme.is_none()
                        && matches!(err, EngError::MemoryPlan(_))
                        && !self.anchors.is_empty()
                        && let Some(victim) = self.pick_anchor_victim(inc_non_root)
                    {
                        self.evict_anchor_at(victim);
                        return self.save_mixed_anchor_with_hint(
                            key,
                            kind,
                            cancel,
                            effective_hint,
                            read_block,
                            read_tail_local_and_recurrent,
                        );
                    }
                    return Err(err);
                }
                self.temp_pin(&mut tx, cid);
                written += 1;
            }
        }

        self.touch_blocks_batch(&reused_cids);
        if let SaveHint::MaterializeBlocksOnly { slot_id, .. } = effective_hint {
            for anchor in &mut self.anchors {
                if anchor.vram_owner_slot == Some(slot_id)
                    && anchor
                        .block_chunks
                        .iter()
                        .all(|cid| self.block_tier.contains_key(cid))
                {
                    anchor.vram_owner_slot = None;
                }
            }
            self.release_anchor_chunks(&tx.temp_pinned);
            self.telemetry.record_dedup_reused(reused);
            self.telemetry.record_block_writes(written);
            self.sync_tier_gauges();
            return Ok(true);
        }

        let (tail_kv, local_window_kv, gdn) = match read_tail_local_and_recurrent() {
            Ok(Some(triple)) => triple,
            Ok(None) => {
                self.rollback_save(tx);
                return Ok(false);
            }
            Err(err) => {
                self.rollback_save(tx);
                return Err(err);
            }
        };
        if !self.local_slot_indices.is_empty()
            && local_window_kv.len() != self.local_slot_indices.len()
        {
            recycle_gdn_snapshot(&mut self.gdn_buf_pool, gdn);
            self.rollback_save(tx);
            return Err(bad_request(format!(
                "session_park: local_window_kv count {} != local_slots {}",
                local_window_kv.len(),
                self.local_slot_indices.len()
            )));
        }
        if cancel.load(Ordering::SeqCst) {
            recycle_gdn_snapshot(&mut self.gdn_buf_pool, gdn);
            self.rollback_save(tx);
            return Ok(false);
        }

        let anchor = SemanticGdnAnchor {
            namespace: self.namespace,
            key: Arc::from(key),
            kind,
            full_blocks,
            block_chunks,
            tail_rows,
            tail_kv,
            local_window_kv,
            gdn,
            last_used_seq: 0,
            vram_owner_slot: deferred_owner,
        };
        match self.commit_anchor(anchor) {
            Ok(true) => {}
            Ok(false) => {
                self.rollback_save(tx);
                return Ok(false);
            }
            Err(err) => {
                self.rollback_save(tx);
                return Err(err);
            }
        }
        self.release_anchor_chunks(&tx.temp_pinned);
        self.telemetry.record_dedup_reused(reused);
        self.telemetry.record_block_writes(written);
        self.sync_tier_gauges();
        Ok(true)
    }

    fn rollback_save(&mut self, tx: SaveTransaction) {
        self.ram.restore_snapshot(tx.ram_snap);
        if let Some(nvme) = &mut self.nvme {
            for cid in &tx.spilled_to_nvme {
                nvme.remove(cid);
            }
        }
        self.block_tier = tx.prev_block_tier;
        self.chunk_refcount = tx.prev_refcount;
        for dropped in &tx.nvme_evicted {
            if self.block_tier.get(dropped) == Some(&BlockTier::Nvme) {
                self.block_tier.remove(dropped);
            }
        }
        self.sync_tier_gauges();
    }

    /// Reads and verifies all blocks for `anchor` from their current tiers BEFORE mutating device
    /// memory. Blocks in `0..skip_blocks` that are already valid in the target VRAM slot emit an
    /// empty placeholder `Vec::new()` so device apply skips rewriting them.
    fn load_verified_blocks(
        &mut self,
        anchor: &SemanticGdnAnchor,
        skip_blocks: usize,
    ) -> Result<Vec<LoadedBlock>, EngError> {
        let total = anchor.block_chunks.len();
        let mut out: Vec<LoadedBlock> = (0..total)
            .map(|_| (BlockTier::Peer, Vec::new(), 0))
            .collect();
        let skip_chunks = skip_blocks.min(anchor.full_blocks) * self.global_slots();
        let mut nvme_reqs: Vec<(usize, ChunkId)> = Vec::new();

        for (idx, &cid) in anchor.block_chunks.iter().enumerate() {
            if idx < skip_chunks {
                continue;
            }
            let tier = self.block_tier.get(&cid).copied().ok_or_else(|| {
                EngError::Checkpoint("session_park: anchor block missing from tier index".into())
            })?;
            match tier {
                BlockTier::HostRam => {
                    let began = Instant::now();
                    let key = self.park_key_for(&cid);
                    let Some(payload) = self.ram.restore_exact(&key) else {
                        self.block_tier.remove(&cid);
                        return Err(EngError::Checkpoint(
                            "session_park: HostRam block missing".into(),
                        ));
                    };
                    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    out[idx] = (BlockTier::HostRam, payload.kv_rows.clone(), ns);
                }
                BlockTier::Nvme => {
                    nvme_reqs.push((idx, cid));
                }
                BlockTier::Peer => {
                    return Err(EngError::Checkpoint(
                        "session_park: peer tier inactive".into(),
                    ));
                }
            }
        }

        if !nvme_reqs.is_empty() {
            let began = Instant::now();
            let Some(nvme) = self.nvme.as_mut() else {
                for &(_, cid) in &nvme_reqs {
                    self.block_tier.remove(&cid);
                }
                return Err(EngError::Checkpoint(
                    "session_park: NVMe store absent".into(),
                ));
            };
            let (loaded, _coalesced) = match nvme.read_verified_batch(&nvme_reqs) {
                Ok(ok) => ok,
                Err((bad_cids, err)) => {
                    for cid in &bad_cids {
                        self.block_tier.remove(cid);
                    }
                    return Err(err);
                }
            };
            let elapsed_ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let per_block_ns = (elapsed_ns / (loaded.len().max(1) as u64)).max(1);
            for (idx, bytes) in loaded {
                out[idx] = (BlockTier::Nvme, bytes, per_block_ns);
            }
        }

        Ok(out)
    }

    pub(crate) fn find_and_load_longest(
        &mut self,
        prompt: &[u32],
        limit: usize,
    ) -> Result<Option<AnchorRestorePlan>, EngError> {
        let skip_blocks = self.telemetry.take_restore_skip_blocks().unwrap_or(0);
        if !self.config.any_armed() || prompt.len() < 2 {
            self.record_restore_miss();
            return Ok(None);
        }
        let max_len = limit.min(prompt.len() - 1);
        let mut allow_skip = skip_blocks;
        loop {
            let mut best: Option<(usize, usize)> = None;
            for (idx, anchor) in self.anchors.iter().enumerate() {
                if anchor.namespace == self.namespace
                    && anchor.key.len() <= max_len
                    && prompt.starts_with(&anchor.key)
                    && best.is_none_or(|(_, best_len)| anchor.key.len() > best_len)
                {
                    best = Some((idx, anchor.key.len()));
                }
            }
            let Some((idx, _)) = best else {
                self.record_restore_miss();
                return Ok(None);
            };
            if self.promote_fork_ancestor_for_key(prompt) {
                self.sync_tier_gauges();
            }
            let anchor_snapshot = self.anchors[idx].clone();
            match self.load_verified_blocks(&anchor_snapshot, allow_skip) {
                Ok(blocks) => return Ok(Some((idx, anchor_snapshot, blocks))),
                Err(_) => {
                    allow_skip = 0;
                    self.evict_anchor_at(idx);
                    self.sync_tier_gauges();
                }
            }
        }
    }

    pub(crate) fn record_restore_miss(&mut self) {
        self.telemetry.set_last_restore(
            crate::sched::job::PrefixHit::Miss,
            crate::sched::job::PrefixSource::None,
            0,
            0,
        );
    }

    #[cfg(test)]
    pub(crate) fn prefix_report(&self) -> crate::sched::job::PrefixReport {
        self.telemetry.prefix_report()
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "read-only Honeycomb cost shadow accessor for live shadow qualification"
        )
    )]
    #[cfg(not(test))]
    pub(crate) fn cost_shadow(&self) -> &HoneycombCostShadow {
        &self.cost_shadow
    }

    pub(crate) fn commit_loaded_restore(
        &mut self,
        idx: usize,
        anchor: &SemanticGdnAnchor,
        timings: Vec<(BlockTier, u64, u64)>,
    ) {
        self.anchor_seq = self.anchor_seq.wrapping_add(1);
        if let Some(slot) = self.anchors.get_mut(idx) {
            slot.last_used_seq = self.anchor_seq;
        }
        let vram_only = anchor.full_blocks > 0 && timings.is_empty();
        let mut nvme_bytes = 0u64;
        let mut nvme_ns = 0u64;
        let mut ram_bytes = 0u64;
        let mut ram_ns = 0u64;
        for (tier, bytes, ns) in timings {
            match tier {
                BlockTier::Nvme => {
                    nvme_bytes = nvme_bytes.saturating_add(bytes);
                    nvme_ns = nvme_ns.saturating_add(ns);
                }
                BlockTier::HostRam => {
                    ram_bytes = ram_bytes.saturating_add(bytes);
                    ram_ns = ram_ns.saturating_add(ns);
                }
                BlockTier::Peer => {}
            }
            self.telemetry.record_restore(tier, ns);
            self.throughput.record(tier, bytes, ns);
        }
        if self.cost_shadow.skip_next_commit_shadow {
            self.cost_shadow.skip_next_commit_shadow = false;
        } else if nvme_bytes > 0 || ram_bytes > 0 {
            let nvme_ms = (nvme_ns as f64) / 1.0e6;
            let ram_ms = (ram_ns as f64) / 1.0e6;
            self.cost_shadow.record_restore_shadow(
                nvme_bytes,
                nvme_ms,
                ram_bytes,
                ram_ms,
                nvme_ms,
                anchor.key.len(),
                1,
                self.full_block_bytes as u64,
                self.throughput.rate_bps(BlockTier::Nvme),
            );
        }
        let hit = match anchor.kind {
            AnchorKind::Root => crate::sched::job::PrefixHit::Root,
            AnchorKind::Fork => crate::sched::job::PrefixHit::Block,
            AnchorKind::TurnPreThink | AnchorKind::PostDecode => crate::sched::job::PrefixHit::Tip,
        };
        let source = if nvme_bytes > 0 {
            crate::sched::job::PrefixSource::Disk
        } else if vram_only {
            crate::sched::job::PrefixSource::Device
        } else {
            crate::sched::job::PrefixSource::Pinned
        };
        let disk_ms =
            u32::try_from(nvme_ns.saturating_add(500_000) / 1_000_000).unwrap_or(u32::MAX);
        self.telemetry
            .set_last_restore(hit, source, nvme_bytes, disk_ms);
        self.telemetry.record_anchor_hit(anchor.kind);
        self.sync_tier_gauges();
    }

    /// Finds the longest valid stored [`SemanticGdnAnchor`] covering a strict prefix of `prompt`
    /// (`key.len() <= limit && key.len() < prompt.len()`), verifies every block before calling
    /// `apply`, and drops any corrupted/stale anchor to fall back cleanly to the next-longest one.
    #[cfg(test)]
    pub(crate) fn restore_longest_prefix(
        &mut self,
        prompt: &[u32],
        limit: usize,
        mut apply: impl FnMut(
            &SemanticGdnAnchor,
            &[LoadedBlock],
        ) -> Result<Vec<(BlockTier, u64, u64)>, EngError>,
    ) -> Result<usize, EngError> {
        let Some((idx, anchor_snapshot, loaded)) = self.find_and_load_longest(prompt, limit)?
        else {
            return Ok(0);
        };
        let timings = apply(&anchor_snapshot, &loaded)?;
        self.commit_loaded_restore(idx, &anchor_snapshot, timings);
        Ok(anchor_snapshot.key.len())
    }

    /// Estimates restoration latency in milliseconds for `anchor` using rolling tier throughput.
    pub(crate) fn estimate_restore_ms(&self, anchor: &SemanticGdnAnchor) -> f64 {
        let mut peer_bytes = 0u64;
        let mut ram_bytes = anchor.gdn_plus_tail_bytes();
        let mut nvme_bytes = 0u64;
        let blk = self.full_block_bytes as u64;
        for cid in &anchor.block_chunks {
            match self
                .block_tier
                .get(cid)
                .copied()
                .unwrap_or(BlockTier::HostRam)
            {
                BlockTier::Peer => peer_bytes = peer_bytes.saturating_add(blk),
                BlockTier::HostRam => ram_bytes = ram_bytes.saturating_add(blk),
                BlockTier::Nvme => nvme_bytes = nvme_bytes.saturating_add(blk),
            }
        }
        let secs = (peer_bytes as f64) / self.throughput.rate_bps(BlockTier::Peer)
            + (ram_bytes as f64) / self.throughput.rate_bps(BlockTier::HostRam)
            + (nvme_bytes as f64) / self.throughput.rate_bps(BlockTier::Nvme);
        secs * 1000.0
    }

    /// Total payload bytes (GDN state + tail KV rows + full 128-token blocks) required to restore
    /// `anchor` onto the device.
    pub(crate) fn estimate_restore_bytes(&self, anchor: &SemanticGdnAnchor) -> u64 {
        let block_bytes =
            (anchor.block_chunks.len() as u64).saturating_mul(self.full_block_bytes as u64);
        anchor.gdn_plus_tail_bytes().saturating_add(block_bytes)
    }

    /// Exposes `(key, is_root, restore_ms_hint, restore_bytes)` for prefix-aware SLO routing.
    pub(crate) fn catalog_hints(&self) -> Vec<(Arc<[u32]>, bool, f64, u64)> {
        self.anchors
            .iter()
            .filter(|a| a.namespace == self.namespace)
            .map(|a| {
                (
                    Arc::clone(&a.key),
                    a.kind == AnchorKind::Root,
                    self.estimate_restore_ms(a),
                    self.estimate_restore_bytes(a),
                )
            })
            .collect()
    }
}

pub(crate) fn merge_park_catalog(
    out: &mut Vec<crate::sched::slo::PrefixCatalogEntry>,
    park: Option<&SessionParkStore>,
) {
    if let Some(park) = park {
        for (key, pinned, ms, restore_bytes) in park.catalog_hints() {
            out.push(crate::sched::slo::PrefixCatalogEntry {
                key,
                pinned,
                restore_ms_hint: Some(ms),
                restore_bytes,
            });
        }
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_card_disk(
    limits: crate::family::session::StoreLimits,
    identity: &crate::family::session::PrefixIdentity,
    dormant: bool,
    shape: &crate::family::step::state::SnapshotShape,
    resolved: &crate::family::kv_disk::Resolved,
    shared: Option<&(
        crate::family::kv_disk::Resolved,
        Arc<crate::family::kv_disk::SharedDiskBudget>,
    )>,
    origin: &'static str,
    step_numeric_path: &str,
    batched_window: bool,
    position_encoding: &crate::family::step::layout::PositionEncoding,
) -> Option<crate::family::kv_disk::HostStoreDisk> {
    let off = if limits.entries == 0 && limits.roots == 0 {
        Some("prefix reuse is off")
    } else if !identity.is_persistable() {
        Some("the load has no weights, tokenizer and template digest to name its entries")
    } else if dormant {
        Some("dormant KV recall keeps part of the cache outside a prefix snapshot")
    } else {
        None
    };
    if let Some(reason) = off {
        eprintln!(
            "{}: kv disk tier off: {reason}",
            crate::family::step::state_disk::TIER_LABEL
        );
        return None;
    }
    let pos_desc = position_encoding.describe();
    let num = format!(
        "card step: {step_numeric_path}; pos {pos_desc}; batched window {batched_window}; prefill float gemm tf32 {}; prefill codebook gemm_q {}; {}",
        crate::kernels::cuda::resident::dense_gemv::fp_tc_enabled(),
        crate::kernels::cuda::prefill::gemm_q::codebook_prefill_enabled(),
        crate::kernels::cuda::numeric_switches(),
    );
    let contract = crate::family::step::state_disk::family_contract(
        "step.card",
        "cuda.single-card",
        shape,
        position_encoding,
        "chat",
    );
    let load = crate::family::step::state_disk::load_identity(identity, shape, contract, num);
    let mut disk = crate::family::kv_disk::HostStoreDisk::open(
        crate::family::step::state_disk::TIER_LABEL,
        shared.map_or(resolved, |(r, _)| r),
        origin,
        &load,
        (limits.roots + limits.entries).max(1),
    )?;
    if let Some((_, budget)) = shared {
        disk.attach_shared_budget(Arc::clone(budget));
    }
    Some(disk)
}

/// Coordinates an already-constructed [`SessionParkStore`] (e.g. `QwenResidentStep`) with a
/// `--kv-cache` [`crate::family::kv_disk::Resolved`] directory, opening `HostStoreDisk` with the
/// partitioned quota and attaching a [`crate::family::kv_disk::SharedDiskBudget`] to both tiers.
#[cfg(feature = "native-cuda")]
pub(crate) fn open_shared_host_store_disk(
    label: &'static str,
    resolved: &crate::family::kv_disk::Resolved,
    origin: &str,
    load: &crate::family::kv_disk::LoadIdentity,
    retained: usize,
    park: Option<&mut SessionParkStore>,
) -> Option<crate::family::kv_disk::HostStoreDisk> {
    let shared = park.and_then(|store| match store.attach_kv_cache_nvme_default(resolved) {
        Ok(s) => s,
        Err(err) => {
            store
                .telemetry_arc()
                .inc_shared_disk_autowire_failures(1);
            eprintln!(
                "{label}: honeycomb NVMe auto-wiring skipped, falling back to unpartitioned quotas: {err:?}"
            );
            None
        }
    });
    let mut disk = crate::family::kv_disk::HostStoreDisk::open(
        label,
        shared.as_ref().map_or(resolved, |(r, _)| r),
        origin,
        load,
        retained,
    )?;
    if let Some((_, budget)) = shared {
        disk.attach_shared_budget(budget);
    }
    Some(disk)
}

impl SessionParkStore {
    /// Late-binds a resolved `--kv-cache` directory onto an already-constructed [`SessionParkStore`],
    /// auto-deriving `<kv_cache.dir>/honeycomb-park` when `FIFI_HONEYCOMB_NVME_DIR` is unset and
    /// coordinating a non-overlapping [`crate::family::kv_disk::SharedDiskBudget`] whenever both
    /// tiers share the same physical filesystem.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn attach_kv_cache_nvme_default(
        &mut self,
        kv_cache: &crate::family::kv_disk::Resolved,
    ) -> Result<
        Option<(
            crate::family::kv_disk::Resolved,
            Arc<crate::family::kv_disk::SharedDiskBudget>,
        )>,
        EngError,
    > {
        if !self.config.any_armed() {
            return Ok(None);
        }
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared =
            self.config
                .apply_kv_cache_nvme_default(nvme_raw.as_deref(), Some(kv_cache), true)?;
        if let Some((_, ref budget)) = shared {
            if let Some(nvme) = self.nvme.as_mut() {
                nvme.cap_max_bytes(budget.honeycomb_quota_bytes())?;
            } else if let Some(dir) = &self.config.nvme_dir {
                self.nvme = Some(FreelistSpillStore::open(
                    dir,
                    self.full_block_bytes.max(1),
                    self.config.nvme_max_bytes,
                )?);
            }
            self.telemetry.attach_shared_disk_budget(Arc::clone(budget));
            self.sync_tier_gauges();
        }
        Ok(shared)
    }
}

#[cfg(feature = "native-cuda")]
fn q8_block_layout(
    heads_kv: usize,
    head_dim: usize,
    capacity: usize,
    block_tokens: usize,
) -> Result<BlockPlaneLayout, EngError> {
    q8_block_layout_with_planes(heads_kv, head_dim, capacity, block_tokens, false)
}

#[cfg(feature = "native-cuda")]
fn q8_block_layout_with_planes(
    heads_kv: usize,
    head_dim: usize,
    capacity: usize,
    block_tokens: usize,
    single_plane: bool,
) -> Result<BlockPlaneLayout, EngError> {
    let fmt = KvFormat::Int8 {
        group: 32,
        scale_bytes: 2,
    };
    let shape = KvRowShape {
        heads_kv: heads_kv as u64,
        head_dim: head_dim as u64,
    };
    if single_plane {
        BlockPlaneLayout::single_plane(fmt, shape, capacity, block_tokens)
    } else {
        BlockPlaneLayout::symmetric(fmt, shape, capacity, block_tokens)
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_q8_slices_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    block_idx: usize,
    valid_tokens: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<u8>>, EngError> {
    let slices = layout.slice_ranges(block_idx, valid_tokens)?;
    let total = layout.block_payload_bytes(valid_tokens)?;
    let mut out = host_zeroed(total)?;
    let mut cursor = 0usize;
    for slice in slices {
        let (buf, base) = planes[slice.plane_idx];
        let dst = &mut out[cursor..cursor + slice.byte_len];
        if !staging.read_into_chunked(ctx, stream, buf, base + slice.byte_offset, dst, cancel)? {
            return Ok(None);
        }
        cursor += slice.byte_len;
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_q8_slices_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    block_idx: usize,
    valid_tokens: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    write_q8_slices_chunked_async(
        ctx,
        stream,
        staging,
        layout,
        planes,
        block_idx,
        valid_tokens,
        payload,
    )?;
    staging.drain_all(stream)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_q8_slices_chunked_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    block_idx: usize,
    valid_tokens: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    let slices = layout.slice_ranges(block_idx, valid_tokens)?;
    let unpacked = layout.unpack_block_slices(valid_tokens, payload)?;
    for (slice, (_, _, src)) in slices.into_iter().zip(unpacked) {
        let (buf, base) = planes[slice.plane_idx];
        staging.write_device_chunked_async(ctx, stream, buf, base + slice.byte_offset, src)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_f16_span_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<u8>>, EngError> {
    if rows == 0 {
        return Ok(Some(Vec::new()));
    }
    let plane_len = rows * row_bytes;
    let mut out = host_zeroed(plane_len * 2)?;
    let off = start_row * row_bytes;
    if !staging.read_into_chunked(
        ctx,
        stream,
        k_buf.0,
        k_buf.1 + off,
        &mut out[..plane_len],
        cancel,
    )? {
        return Ok(None);
    }
    if !staging.read_into_chunked(
        ctx,
        stream,
        v_buf.0,
        v_buf.1 + off,
        &mut out[plane_len..],
        cancel,
    )? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_span_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    write_f16_span_chunked_async(
        ctx, stream, staging, k_buf, v_buf, start_row, rows, row_bytes, payload,
    )?;
    staging.drain_all(stream)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_span_chunked_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    if rows == 0 {
        return Ok(());
    }
    let plane_len = rows * row_bytes;
    if payload.len() != plane_len * 2 {
        return Err(bad_request("F16 span payload length mismatch"));
    }
    let off = start_row * row_bytes;
    staging.write_device_chunked_async(
        ctx,
        stream,
        k_buf.0,
        k_buf.1 + off,
        &payload[..plane_len],
    )?;
    staging.write_device_chunked_async(
        ctx,
        stream,
        v_buf.0,
        v_buf.1 + off,
        &payload[plane_len..],
    )?;
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_f16_single_span_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<u8>>, EngError> {
    if rows == 0 {
        return Ok(Some(Vec::new()));
    }
    let plane_len = rows * row_bytes;
    let mut out = host_zeroed(plane_len)?;
    let off = start_row * row_bytes;
    if !staging.read_into_chunked(ctx, stream, k_buf.0, k_buf.1 + off, &mut out, cancel)? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_single_span_chunked_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    if rows == 0 {
        return Ok(());
    }
    let plane_len = rows * row_bytes;
    if payload.len() != plane_len {
        return Err(bad_request("single-plane F16 span payload length mismatch"));
    }
    let off = start_row * row_bytes;
    staging.write_device_chunked_async(ctx, stream, k_buf.0, k_buf.1 + off, payload)
}

#[cfg(feature = "native-cuda")]
fn write_q8_slices_sync(
    stream: &DeviceStream,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    block_idx: usize,
    valid_tokens: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    let slices = layout.slice_ranges(block_idx, valid_tokens)?;
    let unpacked = layout.unpack_block_slices(valid_tokens, payload)?;
    for (slice, (_, _, src)) in slices.into_iter().zip(unpacked) {
        let (buf, base) = planes[slice.plane_idx];
        buf.write_at(stream, base + slice.byte_offset, src)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_span_sync(
    stream: &DeviceStream,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    if rows == 0 {
        return Ok(());
    }
    let plane_len = rows * row_bytes;
    if payload.len() != plane_len * 2 {
        return Err(bad_request("F16 span payload length mismatch"));
    }
    let off = start_row * row_bytes;
    k_buf
        .0
        .write_at(stream, k_buf.1 + off, &payload[..plane_len])?;
    v_buf
        .0
        .write_at(stream, v_buf.1 + off, &payload[plane_len..])?;
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn write_f16_single_span_sync(
    stream: &DeviceStream,
    k_buf: (&DeviceBuffer, usize),
    start_row: usize,
    rows: usize,
    row_bytes: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    if rows == 0 {
        return Ok(());
    }
    let plane_len = rows * row_bytes;
    if payload.len() != plane_len {
        return Err(bad_request("single-plane F16 span payload length mismatch"));
    }
    let off = start_row * row_bytes;
    k_buf.0.write_at(stream, k_buf.1 + off, payload)
}

#[cfg(feature = "native-cuda")]
pub(crate) type OpenedSessionPark = (
    Option<SessionParkStore>,
    Option<(
        crate::family::kv_disk::Resolved,
        Arc<crate::family::kv_disk::SharedDiskBudget>,
    )>,
);

#[cfg(feature = "native-cuda")]
impl SessionParkStore {
    pub(crate) fn from_loop_step_env_with_kv_cache(
        ctx: &CudaContext,
        spec: &StepPlanSpec,
        q8_kv: bool,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
    ) -> Result<OpenedSessionPark, EngError> {
        let default_mode = auto_park_default_mode(
            auto_park_qualified_geometry(
                spec.family,
                (spec.delta_slots, spec.attend_slots),
                (spec.heads_q, spec.heads_kv, spec.head_dim),
            ),
            ctx.is_ampere().unwrap_or(false),
        );
        let mut cfg = SessionParkConfig::from_env_with_default(default_mode)?;
        if !cfg.any_armed() {
            return Ok((None, None));
        }
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared = cfg.apply_kv_cache_nvme_default(nvme_raw.as_deref(), kv_cache, true)?;
        let store = Self::from_loop_step_config(ctx, spec, q8_kv, cfg)?;
        if let Some((_, ref budget)) = shared {
            store
                .telemetry
                .attach_shared_disk_budget(Arc::clone(budget));
            store.sync_tier_gauges();
        }
        Ok((Some(store), shared))
    }

    pub(crate) fn from_loop_step_config(
        ctx: &CudaContext,
        spec: &StepPlanSpec,
        q8_kv: bool,
        cfg: SessionParkConfig,
    ) -> Result<Self, EngError> {
        let (ns_spec, ns, ident) = namespace_for_loop_step(spec, q8_kv, cfg.block_tokens);
        let mut store = Self::new_cuda(
            ctx,
            cfg,
            ns,
            ident,
            spec.attend_slots,
            spec.delta_slots,
            spec.heads_kv,
            spec.head_dim,
            q8_kv,
        )?
        .with_namespace_spec(ns_spec);
        store.kv_transform = spec.kv_transform;
        Ok(store)
    }

    /// Opens a [`SessionParkStore`] from a GGUF-backed [`State`] when explicitly opted into via
    /// environment variables (strictly default-off: [`DEFAULT_ENV_PARK_MODE`] = `Off`). When
    /// session parking is opted into (`FIFI_HONEYCOMB_SESSION_PARK=auto|eager`), R5 semantic
    /// anchors arm together with R4 parking unless explicitly rolled back via
    /// `FIFI_SEMANTIC_GDN_ANCHORS=0`.
    #[cfg(test)]
    pub(crate) fn from_step_state_env(
        ctx: &CudaContext,
        state: &State,
        header: &GgufHeader,
        text_identity: &TokenizerIdentity,
        position_encoding: &PositionEncoding,
    ) -> Result<Option<Self>, EngError> {
        Self::from_step_state_env_with_kv_cache(
            ctx,
            state,
            header,
            text_identity,
            position_encoding,
            DEFAULT_ENV_PARK_MODE,
            None,
        )
        .map(|(store, _)| store)
    }

    /// Opens a [`SessionParkStore`] from a GGUF-backed [`State`] using `default_mode` when
    /// `FIFI_HONEYCOMB_SESSION_PARK` is unset and auto-deriving `<kv_cache.dir>/honeycomb-park`
    /// with a shared physical disk budget when `--kv-cache` is enabled and `FIFI_HONEYCOMB_NVME_DIR`
    /// is unset. Explicit `FIFI_HONEYCOMB_SESSION_PARK=off`, `FIFI_SEMANTIC_GDN_ANCHORS=0`, and
    /// `FIFI_HONEYCOMB_NVME_DIR=off|none` always override unconditionally.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_step_state_env_with_kv_cache(
        ctx: &CudaContext,
        state: &State,
        header: &GgufHeader,
        text_identity: &TokenizerIdentity,
        position_encoding: &PositionEncoding,
        default_mode: SessionParkMode,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
    ) -> Result<OpenedSessionPark, EngError> {
        let mut cfg = SessionParkConfig::from_env_with_options(default_mode, true)?;
        if !cfg.any_armed() {
            return Ok((None, None));
        }
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared = cfg.apply_kv_cache_nvme_default(nvme_raw.as_deref(), kv_cache, true)?;
        let store = Self::from_step_state_config(
            ctx,
            state,
            header,
            text_identity,
            position_encoding,
            cfg,
        )?;
        if let Some((_, ref budget)) = shared {
            store
                .telemetry
                .attach_shared_disk_budget(Arc::clone(budget));
            store.sync_tier_gauges();
        }
        Ok((Some(store), shared))
    }

    /// Constructs a [`SessionParkStore`] validated against `state`'s uniform single-plane MLA or
    /// symmetric two-plane attention visits and recurrent slot count.
    pub(crate) fn from_step_state_config(
        ctx: &CudaContext,
        state: &State,
        header: &GgufHeader,
        text_identity: &TokenizerIdentity,
        position_encoding: &PositionEncoding,
        cfg: SessionParkConfig,
    ) -> Result<Self, EngError> {
        let attend_slots = state.attention_slots();
        let delta_slots = state.recurrent_slots();
        let (single_plane, heads_kv, head_dim, q8_kv, kv_transform) = if attend_slots == 0 {
            (
                false,
                0,
                0,
                false,
                crate::family::kv_format::KvTransformMeta::NONE,
            )
        } else {
            let first = state.visit_spec(0)?;
            if first.sliding.is_some() {
                return Err(bad_request(
                    "SessionParkStore requires non-sliding attention visits",
                ));
            }
            for slot in 1..attend_slots {
                let cur = state.visit_spec(slot)?;
                if cur.sliding.is_some()
                    || cur.row_shape != first.row_shape
                    || cur.k_format != first.k_format
                    || cur.v_format != first.v_format
                    || cur.transform != first.transform
                {
                    return Err(bad_request(format!(
                        "SessionParkStore requires uniform non-sliding attention visits across 0..{attend_slots}"
                    )));
                }
            }
            let single = first.v_format.is_none();
            if !single && first.v_format != Some(first.k_format) {
                return Err(bad_request(
                    "SessionParkStore requires symmetric K/V formats on two-plane visits",
                ));
            }
            let q8 = match first.k_format {
                KvFormat::F16 => false,
                KvFormat::Int8 {
                    group: 32,
                    scale_bytes: 2,
                } => true,
                other => {
                    return Err(bad_request(format!(
                        "unsupported SessionParkStore KV format {other:?}"
                    )));
                }
            };
            let hkv = usize::try_from(first.row_shape.heads_kv)
                .map_err(|_| bad_request("heads_kv overflows usize"))?;
            let hd = usize::try_from(first.row_shape.head_dim)
                .map_err(|_| bad_request("head_dim overflows usize"))?;
            (single, hkv, hd, q8, first.transform)
        };
        let instance_id = NEXT_STORE_INSTANCE.fetch_add(1, Ordering::Relaxed);
        let (ns_spec, ns, ident) = namespace_for_step_state(
            header,
            text_identity,
            position_encoding,
            (attend_slots, delta_slots, heads_kv, head_dim),
            (q8_kv, single_plane),
            kv_transform,
            cfg.block_tokens,
            instance_id,
        );
        let mut store = Self::new_cuda_with_planes(
            ctx,
            cfg,
            ns,
            ident,
            attend_slots,
            delta_slots,
            heads_kv,
            head_dim,
            q8_kv,
            single_plane,
        )?
        .with_namespace_spec(ns_spec);
        store.kv_transform = kv_transform;
        store.instance_id = instance_id;
        Ok(store)
    }

    pub(crate) fn from_qwen36_env(
        ctx: &CudaContext,
        layout: &StateLayout,
        rotary_dim: usize,
        theta: f32,
        identity: &PrefixIdentity,
    ) -> Result<Option<Self>, EngError> {
        let default_mode = auto_park_default_mode(true, ctx.is_ampere().unwrap_or(false));
        let cfg = SessionParkConfig::from_env_with_default(default_mode)?;
        if !cfg.any_armed() {
            return Ok(None);
        }
        Self::from_qwen36_config(ctx, layout, rotary_dim, theta, identity, cfg).map(Some)
    }

    pub(crate) fn from_qwen36_config(
        ctx: &CudaContext,
        layout: &StateLayout,
        rotary_dim: usize,
        theta: f32,
        identity: &PrefixIdentity,
        cfg: SessionParkConfig,
    ) -> Result<Self, EngError> {
        let q8_kv = layout.kv.mode == KvMode::Int8G32;
        let instance_id = NEXT_STORE_INSTANCE.fetch_add(1, Ordering::Relaxed);
        let (ns_spec, ns, ident) = namespace_for_qwen36(
            layout,
            rotary_dim,
            theta,
            identity,
            cfg.block_tokens,
            instance_id,
            crate::family::kv_format::KvTransformMeta::NONE,
        );
        let mut store = Self::new_cuda(
            ctx,
            cfg,
            ns,
            ident,
            layout.kv.layers,
            layout.delta.layers,
            layout.kv.kv_heads,
            layout.kv.head_dim,
            q8_kv,
        )?
        .with_namespace_spec(ns_spec);
        store.instance_id = instance_id;
        Ok(store)
    }

    pub(crate) fn set_qwen36_identity_with_transform(
        &mut self,
        layout: &StateLayout,
        rotary_dim: usize,
        theta: f32,
        identity: &PrefixIdentity,
        kv_transform: crate::family::kv_format::KvTransformMeta,
    ) {
        let (ns_spec, ns, ident) = namespace_for_qwen36(
            layout,
            rotary_dim,
            theta,
            identity,
            self.config.block_tokens,
            self.instance_id,
            kv_transform,
        );
        self.kv_transform = kv_transform;
        self.base_spec = Some(ns_spec);
        self.set_identity(ns, ident);
    }

    fn ensure_loop_step_transform(&self, state: &State) -> Result<(), EngError> {
        for slot in 0..self.attend_slots {
            let actual = state.visit_spec(slot)?.transform;
            if actual != self.kv_transform {
                return Err(bad_request(format!(
                    "loop step anchor KV transform mismatch at slot {slot}: state has {}, store expects {}",
                    actual.tag(),
                    self.kv_transform.tag()
                )));
            }
        }
        Ok(())
    }

    /// Saves a semantic GDN anchor from a [`LoopStep`] [`State`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_loop_step_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if !self.config.accepts_anchor_kind(kind) || key.len() < 2 || cancel.load(Ordering::SeqCst)
        {
            let _ = self.telemetry.take_save_hint();
            return Ok(false);
        }
        let fed = key.len() - 1;
        if fed > state.rows() {
            let _ = self.telemetry.take_save_hint();
            return Err(bad_request(format!(
                "loop step anchor fed {fed} exceeds state capacity {}",
                state.rows()
            )));
        }
        if state.attention_slots() != self.attend_slots {
            let _ = self.telemetry.take_save_hint();
            return Err(bad_request(format!(
                "loop step anchor attention slot mismatch: state has {}, store expects {}",
                state.attention_slots(),
                self.attend_slots
            )));
        }
        if let Err(err) = self.ensure_loop_step_transform(state) {
            let _ = self.telemetry.take_save_hint();
            return Err(err);
        }
        let capacity = state.rows();
        let full_blocks = fed / self.config.block_tokens;
        let tail_rows = fed % self.config.block_tokens;
        let (hkv, hd, q8, single_plane) =
            (self.heads_kv, self.head_dim, self.q8_kv, self.single_plane);
        let attend_slots = self.attend_slots;
        let block_tokens = self.config.block_tokens;
        let layout = if q8 {
            Some(
                q8_block_layout_with_planes(hkv, hd, capacity, block_tokens, single_plane)
                    .inspect_err(|_| {
                        let _ = self.telemetry.take_save_hint();
                    })?,
            )
        } else {
            None
        };
        let staging = std::cell::RefCell::new(self.staging.take().ok_or_else(|| {
            let _ = self.telemetry.take_save_hint();
            bad_request("ping-pong staging uninitialized")
        })?);
        let copy_stream = self.copy_stream.take();
        let copy_fence = self.copy_fence.take();
        let d2h_stream = if let (Some(cs), Some(fence)) = (&copy_stream, &copy_fence) {
            if let Err(err) = stream.record(fence).and_then(|()| cs.wait(fence)) {
                self.staging = Some(staging.into_inner());
                self.copy_stream = copy_stream;
                self.copy_fence = copy_fence;
                let _ = self.telemetry.take_save_hint();
                return Err(err);
            }
            cs
        } else {
            stream
        };
        let buf_pool = std::cell::RefCell::new(std::mem::take(&mut self.gdn_buf_pool));
        let row_bytes = hkv * hd * 2;
        let tail_start_block = full_blocks;

        let res = self.save_anchor_with_blocks(
            key,
            kind,
            cancel,
            |b, slot| {
                let spec = state.visit_spec(slot)?;
                let k = state.key_buffer(slot)?;
                let v_opt = state.value_buffer(slot)?;
                let mut stg = staging.borrow_mut();
                match (single_plane, v_opt) {
                    (true, None) => {
                        if let Some(layout) = &layout {
                            let planes = [(k, 0), (k, spec.k_scales_offset)];
                            read_q8_slices_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                layout,
                                &planes,
                                b,
                                block_tokens,
                                cancel,
                            )
                        } else {
                            read_f16_single_span_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                (k, 0),
                                b * block_tokens,
                                block_tokens,
                                row_bytes,
                                cancel,
                            )
                        }
                    }
                    (false, Some(v)) => {
                        if let Some(layout) = &layout {
                            let planes = [
                                (k, 0),
                                (k, spec.k_scales_offset),
                                (v, 0),
                                (v, spec.v_scales_offset),
                            ];
                            read_q8_slices_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                layout,
                                &planes,
                                b,
                                block_tokens,
                                cancel,
                            )
                        } else {
                            read_f16_span_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                (k, 0),
                                (v, 0),
                                b * block_tokens,
                                block_tokens,
                                row_bytes,
                                cancel,
                            )
                        }
                    }
                    (true, Some(_)) => Err(bad_request(
                        "unexpected attention value plane on single-plane park store",
                    )),
                    (false, None) => Err(bad_request("missing attention value plane")),
                }
            },
            || {
                let mut stg = staging.borrow_mut();
                let mut tail_kv = Vec::with_capacity(attend_slots);
                if tail_rows > 0 {
                    for slot in 0..attend_slots {
                        let spec = state.visit_spec(slot)?;
                        let k = state.key_buffer(slot)?;
                        let v_opt = state.value_buffer(slot)?;
                        let bytes = match (single_plane, v_opt) {
                            (true, None) => {
                                if let Some(layout) = &layout {
                                    read_q8_slices_chunked(
                                        ctx,
                                        d2h_stream,
                                        &mut stg,
                                        layout,
                                        &[(k, 0), (k, spec.k_scales_offset)],
                                        tail_start_block,
                                        tail_rows,
                                        cancel,
                                    )?
                                } else {
                                    read_f16_single_span_chunked(
                                        ctx,
                                        d2h_stream,
                                        &mut stg,
                                        (k, 0),
                                        tail_start_block * block_tokens,
                                        tail_rows,
                                        row_bytes,
                                        cancel,
                                    )?
                                }
                            }
                            (false, Some(v)) => {
                                if let Some(layout) = &layout {
                                    read_q8_slices_chunked(
                                        ctx,
                                        d2h_stream,
                                        &mut stg,
                                        layout,
                                        &[
                                            (k, 0),
                                            (k, spec.k_scales_offset),
                                            (v, 0),
                                            (v, spec.v_scales_offset),
                                        ],
                                        tail_start_block,
                                        tail_rows,
                                        cancel,
                                    )?
                                } else {
                                    read_f16_span_chunked(
                                        ctx,
                                        d2h_stream,
                                        &mut stg,
                                        (k, 0),
                                        (v, 0),
                                        tail_start_block * block_tokens,
                                        tail_rows,
                                        row_bytes,
                                        cancel,
                                    )?
                                }
                            }
                            (true, Some(_)) => {
                                return Err(bad_request(
                                    "unexpected attention value plane on single-plane park store",
                                ));
                            }
                            (false, None) => {
                                return Err(bad_request("missing attention value plane"));
                            }
                        };
                        let Some(bytes) = bytes else {
                            return Ok(None);
                        };
                        tail_kv.push(bytes);
                    }
                }
                let mut buffers = Vec::new();
                if let Some((ring, record)) = state.delta_buffers_opt() {
                    let mut ring_bytes =
                        take_recycled_buf(&mut buf_pool.borrow_mut(), ring.bytes())?;
                    if !stg.read_into_chunked(ctx, d2h_stream, ring, 0, &mut ring_bytes, cancel)? {
                        recycle_gdn_snapshot(
                            &mut buf_pool.borrow_mut(),
                            GdnSnapshot {
                                buffers: vec![ring_bytes],
                            },
                        );
                        return Ok(None);
                    }
                    let mut rec_bytes =
                        take_recycled_buf(&mut buf_pool.borrow_mut(), record.bytes())?;
                    if !stg.read_into_chunked(ctx, d2h_stream, record, 0, &mut rec_bytes, cancel)? {
                        recycle_gdn_snapshot(
                            &mut buf_pool.borrow_mut(),
                            GdnSnapshot {
                                buffers: vec![ring_bytes, rec_bytes],
                            },
                        );
                        return Ok(None);
                    }
                    buffers.push(ring_bytes);
                    buffers.push(rec_bytes);
                }
                Ok(Some((tail_kv, GdnSnapshot { buffers })))
            },
        );
        for buf in buf_pool.into_inner() {
            if self.gdn_buf_pool.len() < MAX_RECYCLED_GDN_BUFFERS {
                self.gdn_buf_pool.push(buf);
            }
        }
        if !matches!(res, Ok(true))
            && let Some(cs) = &copy_stream
        {
            let _ = cs.synchronize();
        }
        self.staging = Some(staging.into_inner());
        self.copy_stream = copy_stream;
        self.copy_fence = copy_fence;
        res
    }

    /// Restores the longest valid [`SemanticGdnAnchor`] into a [`LoopStep`] [`State`] using a
    /// wave-overlapped pipeline: coalesced parallel NVMe `pread` + parallel digest verification
    /// for wave `w + 1` runs concurrently with layer-contiguous async ping-pong H2D for wave `w`,
    /// terminating with a single stream drain/synchronize.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_loop_step_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        const RESTORE_WAVE_BLOCKS: usize = 64;
        let total_t0 = Instant::now();
        if !self.config.any_armed() || prompt.len() < 2 {
            let _ = self.telemetry.take_restore_skip_blocks();
            self.record_restore_miss();
            return Ok(0);
        }
        if state.attention_slots() != self.attend_slots {
            let _ = self.telemetry.take_restore_skip_blocks();
            return Err(bad_request(format!(
                "loop step anchor attention slot mismatch: state has {}, store expects {}",
                state.attention_slots(),
                self.attend_slots
            )));
        }
        if let Err(err) = self.ensure_loop_step_transform(state) {
            let _ = self.telemetry.take_restore_skip_blocks();
            return Err(err);
        }
        let capacity = state.rows();
        let max_len = limit.min(capacity).min(prompt.len() - 1);
        let (hkv, hd, q8, single_plane) =
            (self.heads_kv, self.head_dim, self.q8_kv, self.single_plane);
        let attend_slots = self.attend_slots;
        let block_tokens = self.config.block_tokens;
        let layout = if q8 {
            Some(
                q8_block_layout_with_planes(hkv, hd, capacity, block_tokens, single_plane)
                    .inspect_err(|_| {
                        let _ = self.telemetry.take_restore_skip_blocks();
                    })?,
            )
        } else {
            None
        };
        let row_bytes = hkv * hd * 2;
        let full_block_bytes = self.full_block_bytes;
        let Some(mut staging) = self.staging.take() else {
            return self.restore_loop_step_anchor_sync(
                stream,
                state,
                prompt,
                limit,
                layout.as_ref(),
            );
        };
        let mut allow_skip = self.telemetry.take_restore_skip_blocks().unwrap_or(0);

        struct WavePlan {
            start_b: usize,
            w_blocks: usize,
            ram_blocks: Vec<(usize, Vec<u8>)>,
            ready_nvme: Vec<(usize, Vec<u8>)>,
            disk_items: Vec<DiskReadItem>,
        }
        struct WavePayload {
            start_b: usize,
            w_blocks: usize,
            ram_blocks: Vec<(usize, Vec<u8>)>,
            ready_nvme: Vec<(usize, Vec<u8>)>,
            disk_runs: Vec<VerifiedDiskRun>,
            coalesced: usize,
            io_ns: u64,
        }

        let res: Result<usize, EngError> = loop {
            let plan_t0 = Instant::now();
            let mut best: Option<(usize, usize)> = None;
            for (idx, anchor) in self.anchors.iter().enumerate() {
                if anchor.key.len() <= max_len
                    && prompt.starts_with(&anchor.key)
                    && best.is_none_or(|(_, best_len)| anchor.key.len() > best_len)
                {
                    best = Some((idx, anchor.key.len()));
                }
            }
            let Some((idx, _)) = best else {
                self.record_restore_miss();
                break Ok(0);
            };
            if self.promote_fork_ancestor_for_key(prompt) {
                self.sync_tier_gauges();
            }
            let anchor = self.anchors[idx].clone();
            let fed = anchor.key.len() - 1;
            if fed > capacity {
                break Err(bad_request("anchor exceeds session capacity"));
            }
            if anchor.tail_rows > 0 && anchor.tail_kv.len() != attend_slots {
                break Err(EngError::Checkpoint(
                    "LoopStep tail_kv slot count mismatch".into(),
                ));
            }
            let mut layout_err: Option<EngError> = None;
            for slot in 0..attend_slots {
                match state.value_buffer(slot) {
                    Ok(v_opt) => match (single_plane, v_opt) {
                        (true, None) | (false, Some(_)) => {}
                        (true, Some(_)) => {
                            layout_err = Some(bad_request(
                                "unexpected attention value plane on single-plane park store",
                            ));
                            break;
                        }
                        (false, None) => {
                            layout_err = Some(bad_request("missing attention value plane"));
                            break;
                        }
                    },
                    Err(e) => {
                        layout_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = layout_err {
                break Err(e);
            }
            if let Some((ring, record)) = state.delta_buffers_opt()
                && (anchor.gdn.buffers.len() != 2
                    || anchor.gdn.buffers[0].len() != ring.bytes()
                    || anchor.gdn.buffers[1].len() != record.bytes())
            {
                break Err(EngError::Checkpoint(
                    "LoopStep GDN snapshot buffer length mismatch".into(),
                ));
            }

            let skip_blocks = allow_skip.min(anchor.full_blocks);
            let mut waves: Vec<WavePlan> = Vec::new();
            let mut restored_cids: Vec<ChunkId> = Vec::new();
            let mut plan_failed = false;

            let mut wave_start = skip_blocks;
            while wave_start < anchor.full_blocks {
                let wave_end = (wave_start + RESTORE_WAVE_BLOCKS).min(anchor.full_blocks);
                let w_blocks = wave_end - wave_start;
                let mut ram_blocks = Vec::new();
                let mut nvme_reqs = Vec::new();

                for b in wave_start..wave_end {
                    let local_b = b - wave_start;
                    for slot in 0..attend_slots {
                        let global_idx = b * attend_slots + slot;
                        let local_idx = local_b * attend_slots + slot;
                        let cid = anchor.block_chunks[global_idx];
                        let Some(tier) = self.block_tier.get(&cid).copied() else {
                            plan_failed = true;
                            break;
                        };
                        match tier {
                            BlockTier::HostRam => {
                                let key = self.park_key_for(&cid);
                                let Some(payload) = self.ram.restore_exact(&key) else {
                                    self.block_tier.remove(&cid);
                                    plan_failed = true;
                                    break;
                                };
                                ram_blocks.push((local_idx, payload.kv_rows.clone()));
                                restored_cids.push(cid);
                            }
                            BlockTier::Nvme => {
                                nvme_reqs.push((local_idx, cid));
                                restored_cids.push(cid);
                            }
                            BlockTier::Peer => {
                                plan_failed = true;
                                break;
                            }
                        }
                    }
                    if plan_failed {
                        break;
                    }
                }
                if plan_failed {
                    break;
                }

                let (ready_nvme, disk_items) = if nvme_reqs.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    let Some(nvme) = self.nvme.as_mut() else {
                        for &(_, cid) in &nvme_reqs {
                            self.block_tier.remove(&cid);
                        }
                        plan_failed = true;
                        break;
                    };
                    match nvme.prepare_disk_read_items(&nvme_reqs) {
                        Ok(pair) => pair,
                        Err((bad_cids, _)) => {
                            for cid in &bad_cids {
                                self.block_tier.remove(cid);
                            }
                            plan_failed = true;
                            break;
                        }
                    }
                };

                waves.push(WavePlan {
                    start_b: wave_start,
                    w_blocks,
                    ram_blocks,
                    ready_nvme,
                    disk_items,
                });
                wave_start = wave_end;
            }

            if plan_failed {
                allow_skip = 0;
                self.evict_anchor_at(idx);
                self.sync_tier_gauges();
                continue;
            }
            let plan_ns = u64::try_from(plan_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

            // Reset or rewind KV rows, then enqueue async GDN transfer immediately so GPU DMA
            // overlaps with Wave 0 NVMe read + digest verification.
            if skip_blocks == 0 {
                if let Err(e) = state.reset(stream) {
                    break Err(e);
                }
            } else if let Err(e) = zero_loop_step_kv_from_row(
                stream,
                state,
                layout.as_ref(),
                single_plane,
                row_bytes,
                skip_blocks * block_tokens,
                capacity,
            ) {
                break Err(e);
            }

            let gdn_t0 = Instant::now();
            if let Some((ring, record)) = state.delta_buffers_opt()
                && let Err(e) = staging
                    .write_device_chunked_async(ctx, stream, ring, 0, &anchor.gdn.buffers[0])
                    .and_then(|()| {
                        staging.write_device_chunked_async(
                            ctx,
                            stream,
                            record,
                            0,
                            &anchor.gdn.buffers[1],
                        )
                    })
            {
                let _ = staging.drain_all(stream);
                let _ = state.reset(stream);
                break Err(e);
            }
            let gdn_h2d_ns = u64::try_from(gdn_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

            let num_waves = waves.len() as u64;
            let mut timings: Vec<(BlockTier, u64, u64)> =
                Vec::with_capacity(anchor.block_chunks.len());
            let mut io_wait_ns = 0u64;
            let mut total_wave_io_ns = 0u64;
            let mut kv_h2d_ns = 0u64;
            let mut total_nvme_bytes = 0u64;
            let mut total_h2d_bytes = 0u64;
            let mut wave_wall_ns = 0u64;
            let mut total_coalesced = 0u64;
            let mut total_blocks = 0u64;
            let mut io_corruption: Option<Vec<ChunkId>> = None;
            let mut gpu_err: Option<EngError> = None;

            if !waves.is_empty() {
                let wave_loop_t0 = Instant::now();
                let nvme_ref = self.nvme.as_ref();
                let recycle_pool: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
                std::thread::scope(|scope| {
                    let (tx, rx) =
                        mpsc::sync_channel::<Result<WavePayload, (Vec<ChunkId>, EngError)>>(1);
                    let pool_ref = &recycle_pool;
                    scope.spawn(move || {
                        for wp in waves {
                            let w_t0 = Instant::now();
                            let (disk_runs, coalesced) = if wp.disk_items.is_empty() {
                                (Vec::new(), 0)
                            } else {
                                let Some(nv) = nvme_ref else {
                                    let bad: Vec<ChunkId> =
                                        wp.disk_items.iter().map(|d| d.chunk_id).collect();
                                    let _ = tx.send(Err((
                                        bad,
                                        EngError::Checkpoint("session_park: NVMe absent".into()),
                                    )));
                                    return;
                                };
                                match nv.execute_disk_read_items_with_pool(
                                    &wp.disk_items,
                                    Some(pool_ref),
                                ) {
                                    Ok(ok) => ok,
                                    Err(err_pair) => {
                                        let _ = tx.send(Err(err_pair));
                                        return;
                                    }
                                }
                            };
                            let io_ns =
                                u64::try_from(w_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            if tx
                                .send(Ok(WavePayload {
                                    start_b: wp.start_b,
                                    w_blocks: wp.w_blocks,
                                    ram_blocks: wp.ram_blocks,
                                    ready_nvme: wp.ready_nvme,
                                    disk_runs,
                                    coalesced,
                                    io_ns,
                                }))
                                .is_err()
                            {
                                return;
                            }
                        }
                    });

                    loop {
                        let recv_t0 = Instant::now();
                        let msg = rx.recv();
                        io_wait_ns = io_wait_ns.saturating_add(
                            u64::try_from(recv_t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                        let Ok(wave_res) = msg else {
                            break;
                        };
                        let wave = match wave_res {
                            Ok(w) => w,
                            Err((bad_cids, _)) => {
                                io_corruption = Some(bad_cids);
                                break;
                            }
                        };
                        total_coalesced = total_coalesced.saturating_add(wave.coalesced as u64);
                        total_wave_io_ns = total_wave_io_ns.saturating_add(wave.io_ns);

                        let wave_chunks = wave.w_blocks * attend_slots;
                        let mut slice_map: Vec<(&[u8], BlockTier)> =
                            vec![(&[], BlockTier::Peer); wave_chunks];
                        for (loc, bytes) in &wave.ram_blocks {
                            slice_map[*loc] = (bytes.as_slice(), BlockTier::HostRam);
                        }
                        for (loc, bytes) in &wave.ready_nvme {
                            slice_map[*loc] = (bytes.as_slice(), BlockTier::Nvme);
                        }
                        for run in &wave.disk_runs {
                            for &(loc, off, len) in &run.items {
                                slice_map[loc] = (&run.buf[off..off + len], BlockTier::Nvme);
                            }
                        }

                        let h2d_t0 = Instant::now();
                        let wave_h2d_res: Result<(), EngError> = (|| {
                            if single_plane && layout.is_none() {
                                let mut layer_slices: Vec<&[u8]> =
                                    Vec::with_capacity(wave.w_blocks);
                                for slot in 0..attend_slots {
                                    let k = state.key_buffer(slot)?;
                                    layer_slices.clear();
                                    for local_b in 0..wave.w_blocks {
                                        let (bytes, _) = slice_map[local_b * attend_slots + slot];
                                        layer_slices.push(bytes);
                                    }
                                    staging.write_contiguous_blocks_async(
                                        ctx,
                                        stream,
                                        k,
                                        wave.start_b * block_tokens * row_bytes,
                                        full_block_bytes,
                                        &layer_slices,
                                    )?;
                                }
                            } else {
                                for local_b in 0..wave.w_blocks {
                                    let b = wave.start_b + local_b;
                                    for slot in 0..attend_slots {
                                        let (bytes, _) = slice_map[local_b * attend_slots + slot];
                                        if bytes.is_empty() && full_block_bytes > 0 {
                                            continue;
                                        }
                                        let spec = state.visit_spec(slot)?;
                                        let k = state.key_buffer(slot)?;
                                        if single_plane {
                                            if let Some(layout) = &layout {
                                                write_q8_slices_chunked_async(
                                                    ctx,
                                                    stream,
                                                    &mut staging,
                                                    layout,
                                                    &[(k, 0), (k, spec.k_scales_offset)],
                                                    b,
                                                    block_tokens,
                                                    bytes,
                                                )?;
                                            } else {
                                                write_f16_single_span_chunked_async(
                                                    ctx,
                                                    stream,
                                                    &mut staging,
                                                    (k, 0),
                                                    b * block_tokens,
                                                    block_tokens,
                                                    row_bytes,
                                                    bytes,
                                                )?;
                                            }
                                        } else {
                                            let v = state.value_buffer(slot)?.ok_or_else(|| {
                                                bad_request("missing attention value plane")
                                            })?;
                                            if let Some(layout) = &layout {
                                                write_q8_slices_chunked_async(
                                                    ctx,
                                                    stream,
                                                    &mut staging,
                                                    layout,
                                                    &[
                                                        (k, 0),
                                                        (k, spec.k_scales_offset),
                                                        (v, 0),
                                                        (v, spec.v_scales_offset),
                                                    ],
                                                    b,
                                                    block_tokens,
                                                    bytes,
                                                )?;
                                            } else {
                                                write_f16_span_chunked_async(
                                                    ctx,
                                                    stream,
                                                    &mut staging,
                                                    (k, 0),
                                                    (v, 0),
                                                    b * block_tokens,
                                                    block_tokens,
                                                    row_bytes,
                                                    bytes,
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(())
                        })();
                        let h2d_ns = u64::try_from(h2d_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        kv_h2d_ns = kv_h2d_ns.saturating_add(h2d_ns);

                        if let Err(e) = wave_h2d_res {
                            gpu_err = Some(e);
                            break;
                        }

                        let per_chunk_ns = (wave.io_ns.saturating_add(h2d_ns)
                            / (wave_chunks.max(1) as u64))
                            .max(1);
                        for &(bytes, tier) in &slice_map {
                            if bytes.is_empty() && full_block_bytes > 0 {
                                continue;
                            }
                            let blen = bytes.len() as u64;
                            if tier == BlockTier::Nvme {
                                total_nvme_bytes = total_nvme_bytes.saturating_add(blen);
                            }
                            total_h2d_bytes = total_h2d_bytes.saturating_add(blen);
                            total_blocks = total_blocks.saturating_add(1);
                            timings.push((tier, blen, per_chunk_ns));
                        }
                        // Return pre-faulted run buffers to the bounded wave pool (<= 16 x 4 MiB =
                        // 64 MiB cap; dropped automatically when restore exits -> zero RSS retention).
                        drop(slice_map);
                        if !wave.disk_runs.is_empty() {
                            let mut pool = recycle_pool.lock().unwrap_or_else(|e| e.into_inner());
                            for run in wave.disk_runs {
                                if pool.len() < 16 {
                                    pool.push(run.buf);
                                }
                            }
                        }
                    }
                });
                wave_wall_ns = u64::try_from(wave_loop_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            }

            if let Some(bad_cids) = io_corruption {
                let _ = staging.drain_all(stream);
                let _ = state.reset(stream);
                for cid in &bad_cids {
                    if let Some(nvme) = self.nvme.as_mut() {
                        nvme.remove(cid);
                    }
                    self.block_tier.remove(cid);
                }
                allow_skip = 0;
                self.evict_anchor_at(idx);
                self.sync_tier_gauges();
                continue;
            }
            if let Some(e) = gpu_err {
                let _ = staging.drain_all(stream);
                let _ = state.reset(stream);
                break Err(e);
            }

            let drain_t0 = Instant::now();
            let tail_res: Result<(), EngError> = (|| {
                if anchor.tail_rows > 0 {
                    for (slot, tail_bytes) in anchor.tail_kv.iter().enumerate() {
                        let spec = state.visit_spec(slot)?;
                        let k = state.key_buffer(slot)?;
                        if single_plane {
                            if let Some(layout) = &layout {
                                write_q8_slices_chunked_async(
                                    ctx,
                                    stream,
                                    &mut staging,
                                    layout,
                                    &[(k, 0), (k, spec.k_scales_offset)],
                                    anchor.full_blocks,
                                    anchor.tail_rows,
                                    tail_bytes,
                                )?;
                            } else {
                                write_f16_single_span_chunked_async(
                                    ctx,
                                    stream,
                                    &mut staging,
                                    (k, 0),
                                    anchor.full_blocks * block_tokens,
                                    anchor.tail_rows,
                                    row_bytes,
                                    tail_bytes,
                                )?;
                            }
                        } else {
                            let v = state
                                .value_buffer(slot)?
                                .ok_or_else(|| bad_request("missing attention value plane"))?;
                            if let Some(layout) = &layout {
                                write_q8_slices_chunked_async(
                                    ctx,
                                    stream,
                                    &mut staging,
                                    layout,
                                    &[
                                        (k, 0),
                                        (k, spec.k_scales_offset),
                                        (v, 0),
                                        (v, spec.v_scales_offset),
                                    ],
                                    anchor.full_blocks,
                                    anchor.tail_rows,
                                    tail_bytes,
                                )?;
                            } else {
                                write_f16_span_chunked_async(
                                    ctx,
                                    stream,
                                    &mut staging,
                                    (k, 0),
                                    (v, 0),
                                    anchor.full_blocks * block_tokens,
                                    anchor.tail_rows,
                                    row_bytes,
                                    tail_bytes,
                                )?;
                            }
                        }
                    }
                }
                staging.drain_all(stream)?;
                stream.synchronize()?;
                Ok(())
            })();
            if let Err(e) = tail_res {
                let _ = staging.drain_all(stream);
                let _ = state.reset(stream);
                break Err(e);
            }
            let drain_ns = u64::try_from(drain_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

            self.touch_blocks_batch(&restored_cids);
            let total_ns = u64::try_from(total_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.telemetry
                .set_last_restore_stages(RestoreStageBreakdown {
                    plan_ns,
                    io_verify_ns: io_wait_ns,
                    gdn_h2d_ns,
                    kv_h2d_ns,
                    drain_ns,
                    total_ns,
                    waves: num_waves,
                    coalesced_reads: total_coalesced,
                    blocks_restored: total_blocks,
                });
            if total_nvme_bytes > 0 || total_h2d_bytes > 0 {
                let wave_chunk_bytes =
                    (RESTORE_WAVE_BLOCKS.max(1) * attend_slots.max(1) * full_block_bytes) as u64;
                self.cost_shadow.record_restore_shadow(
                    total_nvme_bytes,
                    (total_wave_io_ns as f64) / 1.0e6,
                    total_h2d_bytes,
                    (kv_h2d_ns as f64) / 1.0e6,
                    (wave_wall_ns as f64) / 1.0e6,
                    anchor.key.len(),
                    num_waves,
                    wave_chunk_bytes,
                    self.throughput.rate_bps(BlockTier::Nvme),
                );
                self.cost_shadow.skip_next_commit_shadow = true;
            }
            self.commit_loaded_restore(idx, &anchor, timings);
            break Ok(anchor.key.len());
        };
        self.staging = Some(staging);
        match res {
            Ok(n) => Ok(n),
            Err(e @ EngError::BadRequest(_)) => Err(e),
            Err(_) => {
                self.restore_loop_step_anchor_sync(stream, state, prompt, limit, layout.as_ref())
            }
        }
    }

    /// Synchronous recovery path for `LoopStep` anchor restoration when async ping-pong pinned
    /// staging is unavailable or fails admission/transfer. Uses stream-ordered `DeviceBuffer::write_at`
    /// without pinned staging or background wave threads.
    fn restore_loop_step_anchor_sync(
        &mut self,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
        layout: Option<&BlockPlaneLayout>,
    ) -> Result<usize, EngError> {
        let total_t0 = Instant::now();
        let capacity = state.rows();
        let max_len = limit.min(capacity).min(prompt.len().saturating_sub(1));
        self.ensure_loop_step_transform(state)?;
        let Some((idx, anchor, loaded)) = self.find_and_load_longest(prompt, max_len)? else {
            return Ok(0);
        };
        let fed = anchor.key.len() - 1;
        if fed > capacity {
            return Err(bad_request("anchor exceeds session capacity"));
        }
        let attend_slots = self.attend_slots;
        let block_tokens = self.config.block_tokens;
        let single_plane = self.single_plane;
        let row_bytes = self.heads_kv * self.head_dim * 2;
        let skip_chunks = loaded
            .iter()
            .take_while(|(t, b, _)| *t == BlockTier::Peer && b.is_empty())
            .count();
        let skip_blocks = skip_chunks
            .checked_div(attend_slots)
            .map_or(0, |b| b.min(anchor.full_blocks));
        if anchor.tail_rows > 0 && anchor.tail_kv.len() != attend_slots {
            return Err(EngError::Checkpoint(
                "LoopStep tail_kv slot count mismatch".into(),
            ));
        }
        if let Some((ring, record)) = state.delta_buffers_opt()
            && (anchor.gdn.buffers.len() != 2
                || anchor.gdn.buffers[0].len() != ring.bytes()
                || anchor.gdn.buffers[1].len() != record.bytes())
        {
            return Err(EngError::Checkpoint(
                "LoopStep GDN buffer byte length mismatch".into(),
            ));
        }

        if skip_blocks == 0 {
            state.reset(stream)?;
        } else {
            zero_loop_step_kv_from_row(
                stream,
                state,
                layout,
                single_plane,
                row_bytes,
                skip_blocks * block_tokens,
                capacity,
            )?;
        }

        let gdn_t0 = Instant::now();
        if let Some((ring, record)) = state.delta_buffers_opt() {
            ring.write_at(stream, 0, &anchor.gdn.buffers[0])?;
            record.write_at(stream, 0, &anchor.gdn.buffers[1])?;
        }
        let gdn_h2d_ns = u64::try_from(gdn_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let kv_t0 = Instant::now();
        let mut timings: Vec<(BlockTier, u64, u64)> = Vec::with_capacity(loaded.len());
        let mut blocks_restored = 0u64;
        for (chunk_idx, (tier, bytes, ns)) in loaded.iter().enumerate() {
            let b = chunk_idx / attend_slots;
            let slot = chunk_idx % attend_slots;
            if b < skip_blocks {
                continue;
            }
            if !bytes.is_empty() {
                let spec = state.visit_spec(slot)?;
                let k = state.key_buffer(slot)?;
                if single_plane {
                    if let Some(layout) = layout {
                        write_q8_slices_sync(
                            stream,
                            layout,
                            &[(k, 0), (k, spec.k_scales_offset)],
                            b,
                            block_tokens,
                            bytes,
                        )?;
                    } else {
                        write_f16_single_span_sync(
                            stream,
                            (k, 0),
                            b * block_tokens,
                            block_tokens,
                            row_bytes,
                            bytes,
                        )?;
                    }
                } else {
                    let v = state
                        .value_buffer(slot)?
                        .ok_or_else(|| bad_request("missing attention value plane"))?;
                    if let Some(layout) = layout {
                        write_q8_slices_sync(
                            stream,
                            layout,
                            &[
                                (k, 0),
                                (k, spec.k_scales_offset),
                                (v, 0),
                                (v, spec.v_scales_offset),
                            ],
                            b,
                            block_tokens,
                            bytes,
                        )?;
                    } else {
                        write_f16_span_sync(
                            stream,
                            (k, 0),
                            (v, 0),
                            b * block_tokens,
                            block_tokens,
                            row_bytes,
                            bytes,
                        )?;
                    }
                }
                blocks_restored = blocks_restored.saturating_add(1);
                timings.push((*tier, bytes.len() as u64, *ns));
            }
        }
        if anchor.tail_rows > 0 {
            for (slot, tail_bytes) in anchor.tail_kv.iter().enumerate() {
                let spec = state.visit_spec(slot)?;
                let k = state.key_buffer(slot)?;
                if single_plane {
                    if let Some(layout) = layout {
                        write_q8_slices_sync(
                            stream,
                            layout,
                            &[(k, 0), (k, spec.k_scales_offset)],
                            anchor.full_blocks,
                            anchor.tail_rows,
                            tail_bytes,
                        )?;
                    } else {
                        write_f16_single_span_sync(
                            stream,
                            (k, 0),
                            anchor.full_blocks * block_tokens,
                            anchor.tail_rows,
                            row_bytes,
                            tail_bytes,
                        )?;
                    }
                } else {
                    let v = state
                        .value_buffer(slot)?
                        .ok_or_else(|| bad_request("missing attention value plane"))?;
                    if let Some(layout) = layout {
                        write_q8_slices_sync(
                            stream,
                            layout,
                            &[
                                (k, 0),
                                (k, spec.k_scales_offset),
                                (v, 0),
                                (v, spec.v_scales_offset),
                            ],
                            anchor.full_blocks,
                            anchor.tail_rows,
                            tail_bytes,
                        )?;
                    } else {
                        write_f16_span_sync(
                            stream,
                            (k, 0),
                            (v, 0),
                            anchor.full_blocks * block_tokens,
                            anchor.tail_rows,
                            row_bytes,
                            tail_bytes,
                        )?;
                    }
                }
            }
        }
        stream.synchronize()?;
        let kv_h2d_ns = u64::try_from(kv_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let total_ns = u64::try_from(total_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.telemetry
            .set_last_restore_stages(RestoreStageBreakdown {
                plan_ns: 0,
                io_verify_ns: 0,
                gdn_h2d_ns,
                kv_h2d_ns,
                drain_ns: 0,
                total_ns,
                waves: 0,
                coalesced_reads: 0,
                blocks_restored,
            });
        let restored_len = anchor.key.len();
        self.commit_loaded_restore(idx, &anchor, timings);
        Ok(restored_len)
    }

    /// Saves a semantic GDN anchor from a [`QwenResidentStep`] `ResidentState`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_qwen36_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        kv_buf: &DeviceBuffer,
        delta_buf: &DeviceBuffer,
        layout: &StateLayout,
        fed: usize,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if !self.config.accepts_anchor_kind(kind) || key.len() < 2 || cancel.load(Ordering::SeqCst)
        {
            let _ = self.telemetry.take_save_hint();
            return Ok(false);
        }
        if fed + 1 != key.len() || fed > layout.kv.capacity {
            let _ = self.telemetry.take_save_hint();
            return Err(bad_request("qwen36 anchor position mismatch"));
        }
        let block_tokens = self.config.block_tokens;
        let full_blocks = fed / block_tokens;
        let tail_rows = fed % block_tokens;
        let q8 = layout.kv.mode == KvMode::Int8G32;
        let blk_layout = if q8 {
            Some(q8_block_layout(
                self.heads_kv,
                self.head_dim,
                layout.kv.capacity,
                block_tokens,
            )?)
        } else {
            None
        };
        let staging = std::cell::RefCell::new(
            self.staging
                .take()
                .ok_or_else(|| bad_request("ping-pong staging uninitialized"))?,
        );
        let copy_stream = self.copy_stream.take();
        let copy_fence = self.copy_fence.take();
        let d2h_stream = if let (Some(cs), Some(fence)) = (&copy_stream, &copy_fence) {
            if let Err(err) = stream.record(fence).and_then(|()| cs.wait(fence)) {
                self.staging = Some(staging.into_inner());
                self.copy_stream = copy_stream;
                self.copy_fence = copy_fence;
                let _ = self.telemetry.take_save_hint();
                return Err(err);
            }
            cs
        } else {
            stream
        };
        let buf_pool = std::cell::RefCell::new(std::mem::take(&mut self.gdn_buf_pool));
        let row_bytes = self.heads_kv * self.head_dim * 2;
        let attend_slots = layout.kv.layers;
        let pool = layout.delta;

        let res = self.save_anchor_with_blocks(
            key,
            kind,
            cancel,
            |b, ordinal| {
                let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                let mut stg = staging.borrow_mut();
                if let Some(bl) = &blk_layout {
                    let refs = [
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        (kv_buf, planes[2]),
                        (kv_buf, planes[3]),
                    ];
                    read_q8_slices_chunked(
                        ctx,
                        d2h_stream,
                        &mut stg,
                        bl,
                        &refs,
                        b,
                        block_tokens,
                        cancel,
                    )
                } else {
                    read_f16_span_chunked(
                        ctx,
                        d2h_stream,
                        &mut stg,
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        b * block_tokens,
                        block_tokens,
                        row_bytes,
                        cancel,
                    )
                }
            },
            || {
                let mut stg = staging.borrow_mut();
                let mut tail_kv = Vec::with_capacity(attend_slots);
                if tail_rows > 0 {
                    for ordinal in 0..attend_slots {
                        let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                        let bytes = if let Some(bl) = &blk_layout {
                            let refs = [
                                (kv_buf, planes[0]),
                                (kv_buf, planes[1]),
                                (kv_buf, planes[2]),
                                (kv_buf, planes[3]),
                            ];
                            read_q8_slices_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                bl,
                                &refs,
                                full_blocks,
                                tail_rows,
                                cancel,
                            )?
                        } else {
                            read_f16_span_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                (kv_buf, planes[0]),
                                (kv_buf, planes[1]),
                                full_blocks * block_tokens,
                                tail_rows,
                                row_bytes,
                                cancel,
                            )?
                        };
                        let Some(bytes) = bytes else {
                            return Ok(None);
                        };
                        tail_kv.push(bytes);
                    }
                }
                let mut buffers = Vec::with_capacity(pool.layers * 2);
                for ordinal in 0..pool.layers {
                    let mut rec =
                        take_recycled_buf(&mut buf_pool.borrow_mut(), pool.rec_values * 4)?;
                    if !stg.read_into_chunked(
                        ctx,
                        d2h_stream,
                        delta_buf,
                        pool.rec_offset(0, ordinal)?,
                        &mut rec,
                        cancel,
                    )? {
                        buffers.push(rec);
                        recycle_gdn_snapshot(&mut buf_pool.borrow_mut(), GdnSnapshot { buffers });
                        return Ok(None);
                    }
                    let mut conv =
                        take_recycled_buf(&mut buf_pool.borrow_mut(), pool.conv_values * 4)?;
                    if !stg.read_into_chunked(
                        ctx,
                        d2h_stream,
                        delta_buf,
                        pool.conv_offset(0, ordinal)?,
                        &mut conv,
                        cancel,
                    )? {
                        buffers.push(rec);
                        buffers.push(conv);
                        recycle_gdn_snapshot(&mut buf_pool.borrow_mut(), GdnSnapshot { buffers });
                        return Ok(None);
                    }
                    buffers.push(rec);
                    buffers.push(conv);
                }
                Ok(Some((tail_kv, GdnSnapshot { buffers })))
            },
        );
        for buf in buf_pool.into_inner() {
            if self.gdn_buf_pool.len() < MAX_RECYCLED_GDN_BUFFERS {
                self.gdn_buf_pool.push(buf);
            }
        }
        if !matches!(res, Ok(true))
            && let Some(cs) = &copy_stream
        {
            let _ = cs.synchronize();
        }
        self.staging = Some(staging.into_inner());
        self.copy_stream = copy_stream;
        self.copy_fence = copy_fence;
        res
    }

    /// Applies an already-verified [`SemanticGdnAnchor`] into a [`QwenResidentStep`] `ResidentState`
    /// after `begin_import`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_qwen36_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        kv_buf: &DeviceBuffer,
        delta_buf: &DeviceBuffer,
        layout: &StateLayout,
        anchor: &SemanticGdnAnchor,
        loaded: &[LoadedBlock],
    ) -> Result<Vec<(BlockTier, u64, u64)>, EngError> {
        let capacity = layout.kv.capacity;
        let q8 = layout.kv.mode == KvMode::Int8G32;
        let block_tokens = self.config.block_tokens;
        let pool = layout.delta;
        if anchor.gdn.buffers.len() != pool.layers * 2 {
            return Err(EngError::Checkpoint("corrupt qwen36 GDN snapshot".into()));
        }
        for ordinal in 0..pool.layers {
            if anchor.gdn.buffers[ordinal * 2].len() != pool.rec_values * 4
                || anchor.gdn.buffers[ordinal * 2 + 1].len() != pool.conv_values * 4
            {
                return Err(EngError::Checkpoint(
                    "qwen36 GDN snapshot buffer length mismatch".into(),
                ));
            }
        }
        let blk_layout = if q8 {
            Some(q8_block_layout(
                self.heads_kv,
                self.head_dim,
                capacity,
                block_tokens,
            )?)
        } else {
            None
        };
        let mut staging = self
            .staging
            .take()
            .ok_or_else(|| bad_request("ping-pong staging uninitialized"))?;
        let row_bytes = self.heads_kv * self.head_dim * 2;
        let attend_slots = layout.kv.layers;

        let apply_res = (|| -> Result<Vec<(BlockTier, u64, u64)>, EngError> {
            for ordinal in 0..pool.layers {
                staging.write_device_chunked(
                    ctx,
                    stream,
                    delta_buf,
                    pool.rec_offset(0, ordinal)?,
                    &anchor.gdn.buffers[ordinal * 2],
                )?;
                staging.write_device_chunked(
                    ctx,
                    stream,
                    delta_buf,
                    pool.conv_offset(0, ordinal)?,
                    &anchor.gdn.buffers[ordinal * 2 + 1],
                )?;
            }
            let mut timings = Vec::with_capacity(loaded.len());
            for (idx, (tier, bytes, read_ns)) in loaded.iter().enumerate() {
                if bytes.is_empty() && self.full_block_bytes > 0 {
                    continue;
                }
                let b = idx / attend_slots;
                let ordinal = idx % attend_slots;
                let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                let copy_began = Instant::now();
                if let Some(bl) = &blk_layout {
                    let refs = [
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        (kv_buf, planes[2]),
                        (kv_buf, planes[3]),
                    ];
                    write_q8_slices_chunked(
                        ctx,
                        stream,
                        &mut staging,
                        bl,
                        &refs,
                        b,
                        block_tokens,
                        bytes,
                    )?;
                } else {
                    write_f16_span_chunked(
                        ctx,
                        stream,
                        &mut staging,
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        b * block_tokens,
                        block_tokens,
                        row_bytes,
                        bytes,
                    )?;
                }
                let copy_ns = u64::try_from(copy_began.elapsed().as_nanos()).unwrap_or(u64::MAX);
                timings.push((*tier, bytes.len() as u64, read_ns.saturating_add(copy_ns)));
            }
            if anchor.tail_rows > 0 {
                for (ordinal, tail_bytes) in anchor.tail_kv.iter().enumerate() {
                    let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                    if let Some(bl) = &blk_layout {
                        let refs = [
                            (kv_buf, planes[0]),
                            (kv_buf, planes[1]),
                            (kv_buf, planes[2]),
                            (kv_buf, planes[3]),
                        ];
                        write_q8_slices_chunked(
                            ctx,
                            stream,
                            &mut staging,
                            bl,
                            &refs,
                            anchor.full_blocks,
                            anchor.tail_rows,
                            tail_bytes,
                        )?;
                    } else {
                        write_f16_span_chunked(
                            ctx,
                            stream,
                            &mut staging,
                            (kv_buf, planes[0]),
                            (kv_buf, planes[1]),
                            anchor.full_blocks * block_tokens,
                            anchor.tail_rows,
                            row_bytes,
                            tail_bytes,
                        )?;
                    }
                }
            }
            stream.synchronize()?;
            Ok(timings)
        })();
        self.staging = Some(staging);
        apply_res
    }
}

#[cfg(feature = "native-cuda")]
fn zero_loop_step_kv_from_row(
    stream: &DeviceStream,
    state: &State,
    layout: Option<&BlockPlaneLayout>,
    single_plane: bool,
    row_bytes: usize,
    start_row: usize,
    capacity: usize,
) -> Result<(), EngError> {
    if start_row >= capacity {
        return Ok(());
    }
    let attend_slots = state.attention_slots();
    let rows_rem = capacity - start_row;
    for slot in 0..attend_slots {
        let spec = state.visit_spec(slot)?;
        let k = state.key_buffer(slot)?;
        let v_opt = state.value_buffer(slot)?;
        match (single_plane, v_opt) {
            (true, None) => {
                if let Some(layout) = layout {
                    let planes = [(k, 0), (k, spec.k_scales_offset)];
                    let n_kv_head = layout.n_kv_head();
                    for (plane_idx, plane) in layout.planes().iter().enumerate() {
                        let (buf, base) = planes[plane_idx];
                        let len = rows_rem * plane.cell_bytes;
                        if len == 0 {
                            continue;
                        }
                        for head_idx in 0..n_kv_head {
                            let off = base + (head_idx * capacity + start_row) * plane.cell_bytes;
                            buf.zero_at(stream, off, len)?;
                        }
                    }
                } else {
                    let off = start_row * row_bytes;
                    let len = rows_rem * row_bytes;
                    if len > 0 {
                        k.zero_at(stream, off, len)?;
                    }
                }
            }
            (false, Some(v)) => {
                if let Some(layout) = layout {
                    let planes = [
                        (k, 0),
                        (k, spec.k_scales_offset),
                        (v, 0),
                        (v, spec.v_scales_offset),
                    ];
                    let n_kv_head = layout.n_kv_head();
                    for (plane_idx, plane) in layout.planes().iter().enumerate() {
                        let (buf, base) = planes[plane_idx];
                        let len = rows_rem * plane.cell_bytes;
                        if len == 0 {
                            continue;
                        }
                        for head_idx in 0..n_kv_head {
                            let off = base + (head_idx * capacity + start_row) * plane.cell_bytes;
                            buf.zero_at(stream, off, len)?;
                        }
                    }
                } else {
                    let off = start_row * row_bytes;
                    let len = rows_rem * row_bytes;
                    if len > 0 {
                        k.zero_at(stream, off, len)?;
                        v.zero_at(stream, off, len)?;
                    }
                }
            }
            (true, Some(_)) => {
                return Err(bad_request(
                    "unexpected attention value plane on single-plane park store",
                ));
            }
            (false, None) => return Err(bad_request("missing attention value plane")),
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "native-cuda"))]
#[allow(clippy::too_many_arguments)]
fn namespace_for_step_state(
    header: &GgufHeader,
    text_identity: &TokenizerIdentity,
    position_encoding: &PositionEncoding,
    geometry: (usize, usize, usize, usize),
    flags: (bool, bool),
    kv_transform: crate::family::kv_format::KvTransformMeta,
    block_tokens: usize,
    instance_id: u64,
) -> (CausalNamespaceSpec, CausalChunkNamespace, ParkIdentity) {
    let (attend_slots, delta_slots, heads_kv, head_dim) = geometry;
    let (q8_kv, single_plane) = flags;
    let fmt = if q8_kv {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        }
    } else {
        KvFormat::F16
    };
    let (rot_dims, rope_sections, freq_base, rope_factor, original_context) =
        match *position_encoding {
            PositionEncoding::Rotary {
                rot_dims,
                freq_base_bits,
                scaling_factor_bits,
                original_context,
                sections,
                local_freq_base_bits,
            } => (
                rot_dims,
                [
                    sections[0] as usize,
                    sections[1] as usize,
                    sections[2] as usize,
                    local_freq_base_bits.unwrap_or(0) as usize,
                ],
                f32::from_bits(freq_base_bits),
                f32::from_bits(scaling_factor_bits),
                original_context,
            ),
            PositionEncoding::Relative => (0, [1, 0, 0, 0], -1.0, 1.0, 0),
            PositionEncoding::None => (0, [0; 4], 0.0, 1.0, 0),
        };
    let rope_spec = RopeAndLayoutSpec {
        k_format: fmt,
        v_format: fmt,
        heads_kv,
        head_dim,
        block_tokens,
        attend_slots,
        delta_slots,
        rot_dims,
        rope_sections,
        freq_base,
        rope_factor,
        original_context,
    };
    let layout_digest = rope_spec.digest_with_transform(!single_plane, kv_transform);
    let (model_digest, gguf_tok_digest) = gguf_model_and_tokenizer_digests(header);
    let (tokenizer_digest, adapter_digest) = step_text_digests(gguf_tok_digest, text_identity);

    let mut scope_h = Sha256::new();
    scope_h.update(b"fifi-step-state-tenant-v1");
    scope_h.update(instance_id.to_le_bytes());
    let tenant_scope: [u8; 32] = scope_h.finalize().into();

    let spec = CausalNamespaceSpec {
        model_digest,
        tokenizer_digest,
        adapter_digest,
        rope_and_layout_digest: layout_digest,
        tenant_scope,
    };
    let ns = CausalChunkNamespace::from_spec(&spec);
    let ident = ParkIdentity {
        model: model_digest,
        template: park_template_digest(tokenizer_digest, adapter_digest),
        cache_config: layout_digest,
        format: PARK_FORMAT_VERSION,
        profile: if q8_kv {
            ParkProfile::Q8
        } else {
            ParkProfile::F16
        },
        images: Vec::new(),
    };
    (spec, ns, ident)
}

#[cfg(feature = "native-cuda")]
fn qwen36_plane_offsets(kv: &KvPool, ordinal: usize) -> Result<Vec<usize>, EngError> {
    let mut out = Vec::with_capacity(4);
    for &plane in kv.planes() {
        let (off, _) = kv.plane_extent(ordinal, plane)?;
        out.push(off);
    }
    Ok(out)
}

#[cfg(feature = "native-cuda")]
fn namespace_for_loop_step(
    spec: &StepPlanSpec,
    q8_kv: bool,
    block_tokens: usize,
) -> (CausalNamespaceSpec, CausalChunkNamespace, ParkIdentity) {
    let fmt = if q8_kv {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        }
    } else {
        KvFormat::F16
    };
    let (rot_dims, rope_sections, freq_base, rope_factor, original_context) = spec.rope_params;
    let layout_digest = RopeAndLayoutSpec {
        k_format: fmt,
        v_format: fmt,
        heads_kv: spec.heads_kv,
        head_dim: spec.head_dim,
        block_tokens,
        attend_slots: spec.attend_slots,
        delta_slots: spec.delta_slots,
        rot_dims,
        rope_sections,
        freq_base,
        rope_factor,
        original_context,
    }
    .digest_with_transform(true, spec.kv_transform);
    let ns_spec = CausalNamespaceSpec {
        model_digest: spec.model_digest,
        tokenizer_digest: spec.tokenizer_digest,
        adapter_digest: spec.adapter_digest,
        rope_and_layout_digest: layout_digest,
        tenant_scope: spec.tenant_scope,
    };
    let ns = CausalChunkNamespace::from_spec(&ns_spec);
    let ident = ParkIdentity {
        model: spec.model_digest,
        template: park_template_digest(spec.tokenizer_digest, spec.adapter_digest),
        cache_config: layout_digest,
        format: PARK_FORMAT_VERSION,
        profile: if q8_kv {
            ParkProfile::Q8
        } else {
            ParkProfile::F16
        },
        images: Vec::new(),
    };
    (ns_spec, ns, ident)
}

#[cfg(feature = "native-cuda")]
fn namespace_for_qwen36(
    layout: &StateLayout,
    rotary_dim: usize,
    theta: f32,
    identity: &PrefixIdentity,
    block_tokens: usize,
    instance_id: u64,
    kv_transform: crate::family::kv_format::KvTransformMeta,
) -> (CausalNamespaceSpec, CausalChunkNamespace, ParkIdentity) {
    let fmt = layout.kv.mode.format();
    let layout_digest = RopeAndLayoutSpec {
        k_format: fmt,
        v_format: fmt,
        heads_kv: layout.kv.kv_heads,
        head_dim: layout.kv.head_dim,
        block_tokens,
        attend_slots: layout.kv.layers,
        delta_slots: layout.delta.layers,
        rot_dims: rotary_dim,
        rope_sections: [0; 4],
        freq_base: theta,
        rope_factor: 1.0,
        original_context: 0,
    }
    .digest_with_transform(true, kv_transform);
    let tenant_scope: [u8; 32] = if identity.tenant.is_empty() {
        let mut scope_hasher = Sha256::new();
        scope_hasher.update(b"fifi-qwen36-tenant-v1");
        scope_hasher.update(instance_id.to_le_bytes());
        scope_hasher.finalize().into()
    } else {
        crate::family::step::chunk_identity::tenant_scope_digest(&identity.tenant)
    };
    let hash_str = |s: &str| -> [u8; 32] { Sha256::digest(s.as_bytes()).into() };
    let weights_digest = hash_str(&identity.weights);
    let tokenizer_digest = hash_str(&identity.tokenizer);
    let template_digest = hash_str(&identity.template);
    let ns_spec = CausalNamespaceSpec {
        model_digest: weights_digest,
        tokenizer_digest,
        adapter_digest: template_digest,
        rope_and_layout_digest: layout_digest,
        tenant_scope,
    };
    let ns = CausalChunkNamespace::from_spec(&ns_spec);
    let ident = ParkIdentity {
        model: weights_digest,
        template: park_template_digest(tokenizer_digest, template_digest),
        cache_config: layout_digest,
        format: PARK_FORMAT_VERSION,
        profile: if layout.kv.mode == KvMode::Int8G32 {
            ParkProfile::Q8
        } else {
            ParkProfile::F16
        },
        images: Vec::new(),
    };
    (ns_spec, ns, ident)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn shared_disk_autowire_failures_are_counted() {
        let telemetry = SessionParkTelemetry::default();
        telemetry.inc_shared_disk_autowire_failures(1);
        let snapshot = telemetry.snapshot();
        assert_eq!(snapshot.shared_disk_autowire_failures, 1);
        assert!(snapshot.any_nonzero());
    }

    #[test]
    fn honeycomb_cost_shadow_learns_pipelined_overlap_and_feeds_shared_estimator() {
        let mut shadow = HoneycombCostShadow::new();
        let bytes = 256 << 20;
        let chunk_bytes = 32 << 20;

        // Wave-overlapped restore #1: IO+verify 400 ms, H2D 200 ms, actual overlapped wall 450 ms.
        // Serial sum = 600 ms, bottleneck = 400 ms -> max savings 200 ms, actual savings 150 ms
        // -> empirical overlap ratio = 0.75.
        shadow.record_restore_shadow(
            bytes,
            400.0,
            bytes,
            200.0,
            450.0,
            32_768,
            8,
            chunk_bytes,
            DEFAULT_NVME_BPS,
        );
        assert_eq!(shadow.audit().observations, 1);

        let ctx = OverlapContext {
            backend: HoneycombCostShadow::overlap_backend(),
            size_bucket: PayloadSizeBucket::of_bytes(bytes),
            contended: false,
        };
        let dist_ov = shadow
            .read_dist()
            .learned_overlap_for(ctx)
            .expect("ReadDistributionTracker must record pipelined overlap");
        assert!(
            (dist_ov - 0.75).abs() < 1e-6,
            "expected learned overlap 0.75, got {dist_ov}"
        );

        let est_ov = shadow
            .estimator()
            .learned_overlap_ratio(TransferChannel::NvmeRead, bytes);
        assert!(
            (est_ov - 0.25).abs() < 1e-6,
            "shared ResourceCostEstimator must learn 0.25 exposed-latency reduction (150/600), got {est_ov}"
        );

        // Wave-overlapped restore #2 at matching rate: out-of-sample prediction must cover 450 ms
        // and keep MAPE low once calibrated.
        shadow.record_restore_shadow(
            bytes,
            400.0,
            bytes,
            200.0,
            450.0,
            32_768,
            8,
            chunk_bytes,
            DEFAULT_NVME_BPS,
        );
        assert_eq!(shadow.audit().observations, 2);
        assert!(shadow.audit().conservative_coverage() >= 0.5);

        // Shared ResourceCostEstimator must now serve calibrated NVMe restore estimates directly.
        let mut est = shadow.estimator().clone();
        est.sync_from_phase_throughput(
            crate::family::mem::phase_residency::PhaseThroughput {
                prefill_tok_s: 4_000.0,
                decode_tok_s: 80.0,
            },
            1.0,
        );
        let kv_eval = est
            .estimate_kv_restore(
                crate::family::mem::resource_cost::KvRestoreRequest {
                    total_prompt_tokens: 32_768,
                    ram_best_len: 0,
                    candidate_key_len: 32_768,
                    snapshot_bytes: bytes,
                    temporary_stage_bytes: 32 << 20,
                    contention: ContentionState::Idle,
                },
                1.0,
            )
            .expect("calibrated Honeycomb shadow estimator must evaluate KvRestore");
        assert!(kv_eval.confidence.sample_count >= 2);
        assert!(kv_eval.expected_latency_ms > 200.0);
        assert!(kv_eval.conservative_latency_ms >= kv_eval.expected_latency_ms);
    }

    fn test_ns_and_ident() -> (CausalChunkNamespace, ParkIdentity) {
        let model = [1u8; 32];
        let tok = [2u8; 32];
        let adapter = [3u8; 32];
        let layout = RopeAndLayoutSpec {
            k_format: KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            v_format: KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            heads_kv: 2,
            head_dim: 256,
            block_tokens: 128,
            attend_slots: 1,
            delta_slots: 1,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        }
        .digest();
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: model,
            tokenizer_digest: tok,
            adapter_digest: adapter,
            rope_and_layout_digest: layout,
            tenant_scope: [4u8; 32],
        });
        let ident = ParkIdentity {
            model,
            template: park_template_digest(tok, adapter),
            cache_config: layout,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::Q8,
            images: Vec::new(),
        };
        (ns, ident)
    }

    fn temp_nvme_dir(tag: &str) -> PathBuf {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "fifi-session-park-test-{}-{tag}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create test nvme dir");
        dir
    }

    #[test]
    fn config_defaults_off_and_implies_semantic_anchors_when_armed() {
        let off = SessionParkConfig::from_raw(None, None, None, None, None, None, None, None)
            .expect("default config");
        assert!(!off.session_park);
        assert!(!off.semantic_anchors);
        assert!(!off.any_armed());

        let parked =
            SessionParkConfig::from_raw(Some("1"), None, None, None, None, None, None, None)
                .expect("parked config");
        assert!(parked.session_park);
        assert!(parked.semantic_anchors);
        assert_eq!(parked.max_entries, 8);
        assert_eq!(parked.gdn_budget_bytes, 512 * 1024 * 1024);
        assert_eq!(parked.park_budget_bytes, 2048 * 1024 * 1024);

        let anchors_only = SessionParkConfig::from_raw(
            None,
            Some("1"),
            Some("4"),
            Some("256"),
            None,
            None,
            None,
            None,
        )
        .expect("anchors only");
        assert!(!anchors_only.session_park);
        assert!(anchors_only.semantic_anchors);
        assert_eq!(anchors_only.max_entries, 4);
        assert_eq!(anchors_only.gdn_budget_bytes, 256 * 1024 * 1024);

        assert!(
            SessionParkConfig::from_raw(Some("1"), None, Some("0"), None, None, None, None, None)
                .is_err()
        );
    }

    #[test]
    fn dedup_writes_unique_blocks_only_across_turns_and_sessions() {
        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024 * 1024,
            park_budget_bytes: 512 * 1024 * 1024,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let d2h_reads = Cell::new(0usize);

        // 4 turns growing 512 -> 640 -> 768 -> 896 committed rows (+1 pending each).
        for len in [513usize, 641, 769, 897] {
            let key: Vec<u32> = (0..len as u32).collect();
            let saved = store
                .save_anchor_with_blocks(
                    &key,
                    AnchorKind::PostDecode,
                    &cancel,
                    |b, slot| {
                        d2h_reads.set(d2h_reads.get() + 1);
                        Ok(Some(vec![((b + slot) as u8).wrapping_add(1); blk_bytes]))
                    },
                    || {
                        Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![len as u8; 1024]],
                            },
                        )))
                    },
                )
                .unwrap();
            assert!(saved);
        }
        // Only 7 unique 128-token blocks (896 / 128 = 7) should ever be read from GPU, NOT 4+5+6+7=22!
        assert_eq!(d2h_reads.get(), 7);
        let snap = store.telemetry_arc().snapshot();
        assert_eq!(snap.block_writes_total, 7);
        assert_eq!(snap.block_dedup_reused_total, 4 + 5 + 6);

        // Second session sharing 512-token system prefix reuses all 4 blocks with 0 GPU reads.
        let mut sess2_key: Vec<u32> = (0..512u32).collect();
        sess2_key.extend(10_000..10_129u32); // 640 committed + 1 pending
        let saved2 = store
            .save_anchor_with_blocks(
                &sess2_key,
                AnchorKind::TurnPreThink,
                &cancel,
                |b, slot| {
                    d2h_reads.set(d2h_reads.get() + 1);
                    Ok(Some(vec![((b + slot) as u8).wrapping_add(9); blk_bytes]))
                },
                || {
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0x55; 1024]],
                        },
                    )))
                },
            )
            .unwrap();
        assert!(saved2);
        // Only block 4 (tokens 512..640) was missing; blocks 0..4 were reused!
        assert_eq!(d2h_reads.get(), 8);
        assert_eq!(
            store.telemetry_arc().snapshot().block_dedup_reused_total,
            19
        );
    }

    #[test]
    fn budgeted_gdn_eviction_preserves_root_and_turn_pre_think_and_caps_bytes() {
        let (ns, ident) = test_ns_and_ident();
        let gdn_size = 1024u64;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 3 * gdn_size,
            park_budget_bytes: 64 * 1024 * 1024,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let save = |store: &mut SessionParkStore, key: &[u32], kind: AnchorKind| {
            store
                .save_anchor_with_blocks(
                    key,
                    kind,
                    &cancel,
                    |b, _| Ok(Some(vec![b as u8; blk_bytes])),
                    || {
                        Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![0x11; gdn_size as usize]],
                            },
                        )))
                    },
                )
                .unwrap()
        };

        let root: Vec<u32> = (0..129).collect();
        let pre_think: Vec<u32> = (0..257).collect();
        let post_1: Vec<u32> = (0..385).collect();
        let post_2: Vec<u32> = (0..513).collect();
        let fork: Vec<u32> = (0..129).chain(900..1028).collect();

        assert!(save(&mut store, &root, AnchorKind::Root));
        assert!(save(&mut store, &pre_think, AnchorKind::TurnPreThink));
        assert!(save(&mut store, &post_1, AnchorKind::PostDecode));
        assert!(store.total_gdn_bytes() <= 3 * gdn_size);

        // Superseding PostDecode retires post_1 while preserving Root and TurnPreThink.
        assert!(save(&mut store, &post_2, AnchorKind::PostDecode));
        assert!(store.anchors().iter().any(|a| a.kind == AnchorKind::Root));
        assert!(
            store
                .anchors()
                .iter()
                .any(|a| a.kind == AnchorKind::TurnPreThink)
        );
        assert!(
            store
                .anchors()
                .iter()
                .any(|a| a.key.as_ref() == post_2.as_slice())
        );
        assert!(
            !store
                .anchors()
                .iter()
                .any(|a| a.key.as_ref() == post_1.as_slice())
        );
        assert!(store.total_gdn_bytes() <= 3 * gdn_size);

        // Adding Fork must evict PostDecode before TurnPreThink or Root.
        assert!(save(&mut store, &fork, AnchorKind::Fork));
        assert!(store.anchors().iter().any(|a| a.kind == AnchorKind::Root));
        assert!(
            store
                .anchors()
                .iter()
                .any(|a| a.kind == AnchorKind::TurnPreThink)
        );
        assert!(store.anchors().iter().any(|a| a.kind == AnchorKind::Fork));
        assert!(store.total_gdn_bytes() <= 3 * gdn_size);

        // <think>-stripped continuation still hits TurnPreThink!
        let mut stripped_prompt = pre_think.clone();
        stripped_prompt.extend(5000..5050);
        let restored = store
            .restore_longest_prefix(&stripped_prompt, stripped_prompt.len() - 1, |a, _| {
                assert_eq!(a.kind, AnchorKind::TurnPreThink);
                Ok(vec![(BlockTier::HostRam, 1024, 1000)])
            })
            .unwrap();
        assert_eq!(restored, pre_think.len());
    }

    #[test]
    fn nvme_freelist_spill_and_corruption_fallback_stay_safe() {
        let dir = temp_nvme_dir("spill");
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        // Fit 1 block in HostRAM ParkStore so the 2nd block spills to NVMe.
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024 * 1024,
            park_budget_bytes: (blk_bytes + 256) as u64,
            nvme_dir: Some(dir.clone()),
            nvme_max_bytes: Some((blk_bytes * 4) as u64),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);

        let k1: Vec<u32> = (0..129).collect();
        let k2: Vec<u32> = (0..257).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::Root,
                    &cancel,
                    |b, _| Ok(Some(vec![(b + 1) as u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![1; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        assert!(
            store
                .save_anchor_with_blocks(
                    &k2,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, _| Ok(Some(vec![(b + 1) as u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![2; 64]]
                        }
                    ))),
                )
                .unwrap()
        );

        // Block 0 spilled from HostRam to NVMe; Block 1 sits in HostRam.
        let c0 = store.anchors()[0].block_chunks[0];
        let c1 = store.anchors()[1].block_chunks[1];
        assert_eq!(store.block_tier(&c0), Some(BlockTier::Nvme));
        assert_eq!(store.block_tier(&c1), Some(BlockTier::HostRam));
        assert!(store.estimate_restore_ms(&store.anchors()[1]) > 0.0);
        let hints = store.catalog_hints();
        assert_eq!(hints.len(), 2);
        let mut catalog = Vec::new();
        merge_park_catalog(&mut catalog, Some(&store));
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog[0].restore_bytes, 64 + blk_bytes as u64);
        assert_eq!(catalog[1].restore_bytes, 64 + (2 * blk_bytes) as u64);

        // Corrupt block 1's sibling on NVMe (c0) and verify TurnPreThink (which needs c0+c1)
        // cleanly drops and returns 0 without calling apply, and NVMe corruption is caught.
        assert!(store.nvme_mut().unwrap().corrupt_slot_for_test(&c0));
        let mut apply_called = false;
        let prompt: Vec<u32> = (0..300).collect();
        let restored = store
            .restore_longest_prefix(&prompt, prompt.len() - 1, |_, _| {
                apply_called = true;
                Ok(Vec::new())
            })
            .unwrap();
        assert_eq!(restored, 0);
        assert!(!apply_called, "corrupted NVMe block must never reach apply");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_spill_failure_rolls_back_ram_store_transactionally() {
        let dir = temp_nvme_dir("rollback");
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024 * 1024,
            park_budget_bytes: (blk_bytes + 256) as u64,
            nvme_dir: Some(dir.clone()),
            nvme_max_bytes: Some((blk_bytes * 2) as u64),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);

        let k1: Vec<u32> = (0..129).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::Root,
                    &cancel,
                    |b, _| Ok(Some(vec![(b + 7) as u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![7; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        let c0 = store.anchors()[0].block_chunks[0];
        let ram_used_before = store.ram_used_bytes();

        // Inject NVMe failure when spilling c0 to admit c1.
        store.nvme_mut().unwrap().set_inject_write_failure(true);
        let k2: Vec<u32> = (0..257).collect();
        let err = store
            .save_anchor_with_blocks(
                &k2,
                AnchorKind::TurnPreThink,
                &cancel,
                |b, _| Ok(Some(vec![(b + 8) as u8; blk_bytes])),
                || {
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![8; 64]],
                        },
                    )))
                },
            )
            .unwrap_err();
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert_eq!(store.anchors().len(), 1);
        assert_eq!(store.block_tier(&c0), Some(BlockTier::HostRam));
        assert_eq!(store.ram_used_bytes(), ram_used_before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancellation_mid_transfer_aborts_without_publishing_partial_anchor() {
        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let key: Vec<u32> = (0..257).collect();
        let saved = store
            .save_anchor_with_blocks(
                &key,
                AnchorKind::PostDecode,
                &cancel,
                |b, _| {
                    if b == 1 {
                        cancel.store(true, Ordering::SeqCst);
                    }
                    Ok(Some(vec![1u8; blk_bytes]))
                },
                || {
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![1; 64]],
                        },
                    )))
                },
            )
            .unwrap();
        assert!(!saved);
        assert!(store.anchors().is_empty());
        assert_eq!(store.ram_used_bytes(), 0);
    }

    #[test]
    fn coding_100_turns_with_4_branching_subagents_and_nvme_spill_holds_budgets() {
        let dir = std::env::temp_dir().join(format!(
            "fifi_sp_100turns_{}_{}",
            std::process::id(),
            PARK_SPILL_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let gdn_size = 512u64;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 8 * gdn_size + 4096,
            park_budget_bytes: 6 * (blk_bytes as u64 + 256),
            nvme_dir: Some(dir.clone()),
            nvme_max_bytes: Some(1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 256, true).unwrap();
        let cancel = AtomicBool::new(false);
        let d2h_reads = std::cell::Cell::new(0u64);

        let block_bytes_for = |b: usize, key: &[u32]| -> Vec<u8> {
            let tag = key[b * 128] as u8;
            vec![tag ^ (b as u8); blk_bytes]
        };
        let gdn_for = |key: &[u32]| -> GdnSnapshot {
            let sig = key.iter().fold(0u8, |acc, &x| acc.wrapping_add(x as u8));
            GdnSnapshot {
                buffers: vec![vec![sig; gdn_size as usize]],
            }
        };

        // Shared 128-token repo prefix + 1 pending token.
        let repo_root: Vec<u32> = (10..139u32).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &repo_root,
                    AnchorKind::Root,
                    &cancel,
                    |b, _| {
                        d2h_reads.set(d2h_reads.get() + 1);
                        Ok(Some(block_bytes_for(b, &repo_root)))
                    },
                    || Ok(Some((Vec::new(), gdn_for(&repo_root)))),
                )
                .unwrap()
        );

        let mut prompt = repo_root.clone();
        for turn in 1..=100u32 {
            // Append user prompt segment (8 tokens), anchor TurnPreThink, simulate <think>+answer.
            let seg: Vec<u32> = (0..8).map(|i| turn * 16 + i).collect();
            prompt.extend_from_slice(&seg);
            let pre_think_key = prompt.clone();

            // Mid-stream cancel on turn 50 must not corrupt existing anchors.
            if turn == 50 {
                let c_flag = AtomicBool::new(true);
                let res = store
                    .save_anchor_with_blocks(
                        &pre_think_key,
                        AnchorKind::TurnPreThink,
                        &c_flag,
                        |b, _| Ok(Some(block_bytes_for(b, &pre_think_key))),
                        || Ok(Some((Vec::new(), gdn_for(&pre_think_key)))),
                    )
                    .unwrap();
                assert!(!res);
            }

            let d2h_before = d2h_reads.get();
            assert!(
                store
                    .save_anchor_with_blocks(
                        &pre_think_key,
                        AnchorKind::TurnPreThink,
                        &cancel,
                        |b, _| {
                            d2h_reads.set(d2h_reads.get() + 1);
                            Ok(Some(block_bytes_for(b, &pre_think_key)))
                        },
                        || Ok(Some((Vec::new(), gdn_for(&pre_think_key)))),
                    )
                    .unwrap()
            );
            // Block 0 (repo_root) is already cached and never re-read from GPU!
            let full_blocks = (pre_think_key.len() - 1) / 128;
            assert!(d2h_reads.get() - d2h_before <= full_blocks as u64);

            // Simulate assistant <think> + tool-call tokens & PostDecode save.
            let mut post_key = pre_think_key.clone();
            post_key.extend_from_slice(&[9000 + turn, 9500 + turn]);
            assert!(
                store
                    .save_anchor_with_blocks(
                        &post_key,
                        AnchorKind::PostDecode,
                        &cancel,
                        |b, _| {
                            d2h_reads.set(d2h_reads.get() + 1);
                            Ok(Some(block_bytes_for(b, &post_key)))
                        },
                        || Ok(Some((Vec::new(), gdn_for(&post_key)))),
                    )
                    .unwrap()
            );

            // Next turn strips <think> and checks exact TurnPreThink restore.
            let mut next_probe = pre_think_key.clone();
            next_probe.push(777);
            let matched = store
                .restore_longest_prefix(&next_probe, next_probe.len() - 1, |anchor, loaded| {
                    assert_eq!(anchor.key.as_ref(), pre_think_key.as_slice());
                    assert_eq!(anchor.gdn, gdn_for(&pre_think_key));
                    for (b, (_, bytes, _)) in loaded.iter().enumerate() {
                        assert_eq!(bytes, &block_bytes_for(b, &pre_think_key));
                    }
                    Ok(vec![(BlockTier::HostRam, blk_bytes as u64, 1_000)])
                })
                .unwrap();
            assert_eq!(matched, pre_think_key.len());

            if turn % 25 == 0 {
                // 4 branching subagents share repo_root while parent is parked.
                for branch in 0..4u32 {
                    let mut fork_key = repo_root.clone();
                    fork_key.extend((0..128).map(|i| 50_000 + branch * 1000 + i));
                    let sub_matched = store
                        .restore_longest_prefix(&fork_key, fork_key.len() - 1, |anchor, loaded| {
                            assert!(fork_key.starts_with(&anchor.key));
                            for (b, (_, bytes, _)) in loaded.iter().enumerate() {
                                assert_eq!(bytes, &block_bytes_for(b, &fork_key));
                            }
                            Ok(vec![(BlockTier::HostRam, blk_bytes as u64, 1_000)])
                        })
                        .unwrap();
                    assert!(sub_matched >= repo_root.len());
                    assert!(
                        store
                            .save_anchor_with_blocks(
                                &fork_key,
                                AnchorKind::Fork,
                                &cancel,
                                |b, _| {
                                    d2h_reads.set(d2h_reads.get() + 1);
                                    Ok(Some(block_bytes_for(b, &fork_key)))
                                },
                                || Ok(Some((Vec::new(), gdn_for(&fork_key)))),
                            )
                            .unwrap()
                    );
                }
            }

            assert!(store.anchors().len() <= 8);
            assert!(store.total_gdn_bytes() <= 8 * gdn_size + 4096);
            prompt = pre_think_key;
        }

        let snap = store.telemetry_arc().snapshot();
        assert!(snap.block_dedup_reused_total >= 100);
        assert!(snap.gdn_anchors_evicted_total > 0);
        assert!(snap.anchor_hits_turn_pre_think >= 90);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn intra_tx_temp_pin_protects_clean_shadow_and_same_key_overwrite_checks_budget() {
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        // Budget holds 2 blocks cleanly; block 0 is a clean shadow from an evicted anchor.
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 512,
            park_budget_bytes: 2 * (blk_bytes as u64 + 64),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 32, true).expect("store");
        let cancel = AtomicBool::new(false);
        let k1: Vec<u32> = (1..=129).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![1u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 256]]
                        }
                    ))),
                )
                .unwrap()
        );
        // Same-key overwrite exceeding gdn_budget_bytes returns Ok(false) and preserves existing anchor.
        assert!(
            !store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![1u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 1024]]
                        }
                    ))),
                )
                .unwrap()
        );
        assert_eq!(store.anchors().len(), 1);

        // Zero-block anchor restore must not increment restore_count_host_ram.
        let k_short: Vec<u32> = vec![10, 11, 12, 13];
        assert!(
            store
                .save_anchor_with_blocks(
                    &k_short,
                    AnchorKind::Root,
                    &cancel,
                    |_, _| Ok(None),
                    || Ok(Some((
                        vec![vec![9u8; 8]],
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        let before_ram = store.telemetry_arc().snapshot().restore_count_host_ram;
        let restored = store
            .restore_longest_prefix(&[10, 11, 12, 13, 14], 5, |_, _| Ok(Vec::new()))
            .unwrap();
        assert_eq!(restored, 4);
        assert_eq!(
            store.telemetry_arc().snapshot().restore_count_host_ram,
            before_ram
        );
    }

    #[test]
    fn rollback_preserves_unpinned_host_ram_block_evicted_before_cancel() {
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 1,
            gdn_budget_bytes: 512,
            // Holds exactly 1 encoded block (389 B) so a 2nd evicts the unpinned HostRam shadow.
            park_budget_bytes: (blk_bytes * 2) as u64,
            nvme_dir: None,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 32, true).expect("store");
        let cancel = AtomicBool::new(false);

        let k1: Vec<u32> = (1..=129).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![1u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        let c1 = store.anchors()[0].block_chunks[0];
        // Evict anchor k1 (leaving c1 in HostRam as an unpinned clean shadow).
        store.evict_anchor_at(0);
        assert!(store.has_block(&c1));
        let ram_before = store.ram_used_bytes();

        // Save k2 (which inserts block c2 evicting unpinned c1), then cancel before commit.
        let k2: Vec<u32> = (1001..=1129).collect();
        let saved = store
            .save_anchor_with_blocks(
                &k2,
                AnchorKind::PostDecode,
                &cancel,
                |_, _| Ok(Some(vec![2u8; blk_bytes])),
                || {
                    cancel.store(true, Ordering::SeqCst);
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 64]],
                        },
                    )))
                },
            )
            .unwrap();
        assert!(!saved);
        assert!(store.has_block(&c1));
        assert_eq!(store.block_tier(&c1), Some(BlockTier::HostRam));
        assert_eq!(store.ram_used_bytes(), ram_before);
    }

    #[test]
    fn prefix_report_tracks_miss_pinned_root_and_nvme_tip_metrics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 4096,
            park_budget_bytes: (blk_bytes * 2) as u64,
            nvme_dir: Some(dir.path().to_path_buf()),
            nvme_max_bytes: Some(65_536),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 32, true).expect("store");
        let cancel = AtomicBool::new(false);

        let miss_prompt: Vec<u32> = (1..=16).collect();
        assert_eq!(
            store
                .restore_longest_prefix(&miss_prompt, 15, |_, _| Ok(Vec::new()))
                .unwrap(),
            0
        );
        let r0 = store.prefix_report();
        assert_eq!(r0.hit, crate::sched::job::PrefixHit::Miss);
        assert_eq!(r0.tier.source, crate::sched::job::PrefixSource::None);

        let root_key: Vec<u32> = (1..=129).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &root_key,
                    AnchorKind::Root,
                    &cancel,
                    |_, _| Ok(Some(vec![7u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        let mut hit_root = root_key.clone();
        hit_root.push(999);
        assert_eq!(
            store
                .restore_longest_prefix(&hit_root, 130, |_, loaded| {
                    Ok(loaded
                        .iter()
                        .map(|(t, b, ns)| (*t, b.len() as u64, *ns))
                        .collect())
                })
                .unwrap(),
            129
        );
        let r1 = store.prefix_report();
        assert_eq!(r1.entries, 1);
        assert!(r1.bytes >= 64);
        assert_eq!(r1.hit, crate::sched::job::PrefixHit::Root);
        assert_eq!(r1.tier.source, crate::sched::job::PrefixSource::Pinned);

        // Save a second 128-token block key so the first spills to NVMe, then restore Root from Disk!
        let tip_key: Vec<u32> = (500..=628).collect();
        assert!(
            store
                .save_anchor_with_blocks(
                    &tip_key,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |_, _| Ok(Some(vec![9u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 64]]
                        }
                    ))),
                )
                .unwrap()
        );
        // Flush background spill writer so restore exercises on-disk coalesced pread even when
        // blk_bytes < slot_stride_bytes.
        store.nvme_mut().unwrap().flush();
        assert_eq!(
            store
                .restore_longest_prefix(&hit_root, 130, |_, loaded| {
                    Ok(loaded
                        .iter()
                        .map(|(t, b, _)| (*t, b.len() as u64, 2_000_000))
                        .collect())
                })
                .unwrap(),
            129
        );
        let r2 = store.prefix_report();
        assert_eq!(r2.entries, 2);
        assert_eq!(r2.tier.source, crate::sched::job::PrefixSource::Disk);
        assert_eq!(r2.tier.disk_bytes, blk_bytes as u64);
        assert_eq!(r2.tier.disk_ms, 2);
        assert!(r2.tier.disk_written_entries >= 1);
        assert!(r2.tier.disk_written_bytes >= blk_bytes as u64);
    }

    #[test]
    fn freelist_spill_store_reads_flushed_short_blocks_without_eof() {
        let dir = temp_nvme_dir("short-slot-eof");
        let mut store = FreelistSpillStore::open(&dir, 9_216, None).unwrap();
        let c0: ChunkId = [0x11u8; 32];
        let c1: ChunkId = [0x22u8; 32];
        let p0 = vec![0xA5u8; 256];
        let p1 = vec![0x5Au8; 192];
        store.enqueue_spill(c0, p0.clone()).unwrap();
        store.enqueue_spill(c1, p1.clone()).unwrap();
        store.flush();

        let (single, _) = store.read_verified_batch(&[(0, c0)]).unwrap();
        assert_eq!(single, vec![(0, p0.clone())]);

        let (mut coalesced, runs) = store.read_verified_batch(&[(0, c0), (1, c1)]).unwrap();
        coalesced.sort_by_key(|(idx, _)| *idx);
        assert_eq!(runs, 1);
        assert_eq!(coalesced, vec![(0, p0), (1, p1)]);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_mode_and_pressure_gate_sticky_hysteresis_hold() {
        let off =
            SessionParkConfig::from_raw(None, None, None, None, None, None, None, None).unwrap();
        assert_eq!(off.effective_mode(), SessionParkMode::Off);
        assert!(!off.any_armed());

        let auto =
            SessionParkConfig::from_raw(Some("auto"), None, None, None, None, None, None, None)
                .unwrap();
        assert_eq!(auto.effective_mode(), SessionParkMode::Auto);
        assert!(auto.session_park);
        assert!(auto.semantic_anchors);

        let eager =
            SessionParkConfig::from_raw(Some("eager"), None, None, None, None, None, None, None)
                .unwrap();
        assert_eq!(eager.effective_mode(), SessionParkMode::Eager);

        let mut gate = PressureGate::new(70, 85);
        assert!(!gate.update(69, 100, false));
        // Between 70% and 84%, hysteresis stays false when rising from below.
        assert!(!gate.update(80, 100, false));
        assert!(!gate.update(84, 100, false));
        // Crossing 85% flips under_pressure = true.
        assert!(gate.update(85, 100, false));
        assert!(gate.under_pressure());
        // Between 71% and 84%, hysteresis stays true while draining down to <= 70%.
        assert!(gate.update(75, 100, false));
        assert!(gate.should_continue_reclaim(71, 100, false));
        assert!(!gate.should_continue_reclaim(70, 100, false));
        assert!(!gate.update(70, 100, false));
        assert!(!gate.under_pressure());
        // VRAM floor shortfall forces pressure even at low cell utilization.
        assert!(gate.update(10, 100, true));
    }

    #[test]
    fn qualified_qwen36_defaults_to_auto_and_preserves_explicit_off_rollback() {
        assert!(auto_park_qualified_geometry("qwen", (30, 10), (16, 2, 256)));
        assert!(!auto_park_qualified_geometry("qwen", (0, 40), (16, 2, 256)));
        assert!(!auto_park_qualified_geometry(
            "gemma4",
            (0, 34),
            (16, 2, 256)
        ));
        assert!(!auto_park_qualified_geometry(
            "sensenova",
            (30, 10),
            (16, 4, 256)
        ));
        assert_eq!(auto_park_default_mode(true, true), SessionParkMode::Auto);
        assert_eq!(auto_park_default_mode(true, false), SessionParkMode::Off);
        assert_eq!(auto_park_default_mode(false, true), SessionParkMode::Off);

        let pre_ampere_default = SessionParkConfig::from_raw_with_default(
            auto_park_default_mode(true, false),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("pre-ampere default");
        assert_eq!(pre_ampere_default.effective_mode(), SessionParkMode::Off);
        assert!(!pre_ampere_default.any_armed());

        let auto_default = SessionParkConfig::from_raw_with_default(
            SessionParkMode::Auto,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("qualified default");
        assert_eq!(auto_default.effective_mode(), SessionParkMode::Auto);
        assert!(auto_default.session_park);
        assert!(auto_default.semantic_anchors);
        assert!(auto_default.any_armed());

        for rollback in ["0", "off", "false", "OFF"] {
            let off = SessionParkConfig::from_raw_with_default(
                SessionParkMode::Auto,
                Some(rollback),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("rollback config");
            assert_eq!(off.effective_mode(), SessionParkMode::Off);
            assert!(!off.session_park);
            assert!(!off.semantic_anchors);
            assert!(!off.any_armed());
        }
    }

    #[test]
    fn lineage_fairness_protects_sibling_users_from_noisy_client_eviction() {
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            max_anchors_per_lineage: 3,
            gdn_budget_bytes: 64 * 1024,
            park_budget_bytes: 64 * 1024,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 32, true).unwrap();
        let cancel = AtomicBool::new(false);
        let shared_sys: Vec<u32> = (1..=128).collect();

        // 8 distinct concurrent users sharing the same 128-token system prompt each save Turn 1.
        for user in 0..8u32 {
            let mut key = shared_sys.clone();
            key.extend_from_slice(&[1000 + user, 2000 + user]);
            assert!(
                store
                    .save_anchor_with_blocks(
                        &key,
                        AnchorKind::TurnPreThink,
                        &cancel,
                        |_, _| Ok(Some(vec![1u8; blk_bytes])),
                        || Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![user as u8; 64]]
                            }
                        ))),
                    )
                    .unwrap()
            );
        }
        assert_eq!(store.anchors().len(), 8);

        // User 0 runs 5 rapid follow-up turns; sibling users 1..8 must all keep their TurnPreThink!
        let mut u0_prompt = shared_sys.clone();
        u0_prompt.extend_from_slice(&[1000, 2000]);
        for step in 1..=5u32 {
            u0_prompt.push(9000 + step);
            assert!(
                store
                    .save_anchor_with_blocks(
                        &u0_prompt,
                        AnchorKind::TurnPreThink,
                        &cancel,
                        |_, _| Ok(Some(vec![1u8; blk_bytes])),
                        || Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![0xAA; 64]]
                            }
                        ))),
                    )
                    .unwrap()
            );
        }
        assert_eq!(store.anchors().len(), 8);
        for user in 1..8u32 {
            let mut probe = shared_sys.clone();
            probe.extend_from_slice(&[1000 + user, 2000 + user, 5555]);
            assert_eq!(
                store.longest_match_len(&probe, probe.len() - 1),
                shared_sys.len() + 2,
                "sibling user {user} anchor was unfairly evicted by noisy user 0"
            );
        }
    }

    #[test]
    fn defer_blocks_and_materialize_before_eviction_roundtrip_cleanly() {
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 8192,
            park_budget_bytes: 64 * 1024,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 32, true).unwrap();
        let tel = Arc::clone(store.telemetry_arc());
        let cancel = AtomicBool::new(false);

        // Save TurnPreThink with DeferBlocks on slot 77: zero KV block D2H reads!
        let key: Vec<u32> = (1..=260).collect(); // 2 full blocks + 3 tail rows + 1 pending
        let block_d2h = Cell::new(0usize);
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 77 });
        assert!(
            store
                .save_anchor_with_blocks(
                    &key,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |_, _| {
                        block_d2h.set(block_d2h.get() + 1);
                        Ok(Some(vec![0x42; blk_bytes]))
                    },
                    || Ok(Some((
                        vec![vec![0x99; 16]],
                        GdnSnapshot {
                            buffers: vec![vec![0x77; 128]]
                        }
                    ))),
                )
                .unwrap()
        );
        assert_eq!(block_d2h.get(), 0, "DeferBlocks must skip block D2H");
        assert_eq!(tel.max_vram_owned_blocks(77), Some(2));

        // Warm <think>-strip restore skipping 2 VRAM-valid blocks succeeds with 0 RAM block reads!
        let mut probe = key.clone();
        probe.push(999);
        tel.set_restore_skip_blocks(Some(2));
        let restored = store
            .restore_longest_prefix(&probe, probe.len() - 1, |a, loaded| {
                assert_eq!(a.full_blocks, 2);
                assert!(loaded.iter().all(|(_, b, _)| b.is_empty()));
                Ok(Vec::new())
            })
            .unwrap();
        assert_eq!(restored, key.len());
        assert_eq!(
            store.prefix_report().tier.source,
            crate::sched::job::PrefixSource::Device
        );

        // MaterializeBlocksOnly exports the 2 deferred blocks before slot 77 is evicted, with 0 GDN reads!
        let gdn_d2h = Cell::new(0usize);
        tel.set_save_hint(SaveHint::MaterializeBlocksOnly {
            slot_id: 77,
            max_blocks: 2,
        });
        assert!(
            store
                .save_anchor_with_blocks(
                    &key,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, _| {
                        block_d2h.set(block_d2h.get() + 1);
                        Ok(Some(vec![(b + 10) as u8; blk_bytes]))
                    },
                    || {
                        gdn_d2h.set(gdn_d2h.get() + 1);
                        Ok(None)
                    },
                )
                .unwrap()
        );
        assert_eq!(block_d2h.get(), 2);
        assert_eq!(gdn_d2h.get(), 0);
        assert_eq!(tel.max_vram_owned_blocks(77), None);

        // Cold restore into a new session now loads both materialized blocks from HostRam!
        let cold_restored = store
            .restore_longest_prefix(&probe, probe.len() - 1, |_, loaded| {
                assert_eq!(loaded.len(), 2);
                assert_eq!(loaded[0].1, vec![10u8; blk_bytes]);
                assert_eq!(loaded[1].1, vec![11u8; blk_bytes]);
                Ok(vec![(BlockTier::HostRam, (blk_bytes * 2) as u64, 500)])
            })
            .unwrap();
        assert_eq!(cold_restored, key.len());
    }

    #[test]
    fn raon_single_plane_mla_byte_accounting_rollback_cancel_no_orphans_and_default_off() {
        // 1. Raon parking remains strictly default-off.
        assert!(!auto_park_qualified_geometry(
            "raon1",
            (18, 7),
            (16, 1, 576)
        ));
        let default_cfg =
            SessionParkConfig::from_raw(None, None, None, None, None, None, None, None)
                .expect("default off");
        assert!(!default_cfg.any_armed());

        // 2. Exact byte accounting for 128-token single-plane MLA blocks vs two-plane K+V.
        assert_eq!(
            SessionParkStore::compute_block_bytes(128, 1, 576, false, true).unwrap(),
            147_456
        );
        assert_eq!(
            SessionParkStore::compute_block_bytes(128, 1, 576, false, false).unwrap(),
            294_912
        );
        assert_eq!(
            SessionParkStore::compute_block_bytes(128, 1, 576, true, true).unwrap(),
            78_336
        );
        assert_eq!(
            SessionParkStore::compute_block_bytes(128, 1, 576, true, false).unwrap(),
            156_672
        );

        // 3. Single-plane F16 host + NVMe roundtrip, transactional rollback, cancel, and 0 orphans.
        let model = [7u8; 32];
        let tok = [8u8; 32];
        let layout = RopeAndLayoutSpec {
            k_format: KvFormat::F16,
            v_format: KvFormat::F16,
            heads_kv: 1,
            head_dim: 576,
            block_tokens: 128,
            attend_slots: 7,
            delta_slots: 18,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        }
        .digest_single_plane();
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: model,
            tokenizer_digest: tok,
            adapter_digest: [9u8; 32],
            rope_and_layout_digest: layout,
            tenant_scope: [10u8; 32],
        });
        let ident = ParkIdentity {
            model,
            template: park_template_digest(tok, [9u8; 32]),
            cache_config: layout,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let spill_dir = temp_nvme_dir("raon-single-plane");
        let blk_bytes = 147_456usize;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Eager),
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 8 * 1024 * 1024,
            park_budget_bytes: 4 * (blk_bytes as u64 + 512),
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host_with_planes(cfg, ns, ident, 7, 18, 1, 576, false, true)
                .unwrap();
        assert!(store.is_single_plane());
        assert_eq!(store.full_block_bytes(), blk_bytes);

        let key1: Vec<u32> = (1..=261).collect(); // 260 committed (2 full blocks + 4 tail rows) + 1 pending
        let cancel = AtomicBool::new(false);
        assert!(
            store
                .save_anchor_with_blocks(
                    &key1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |b, slot| Ok(Some(vec![
                        ((b * 17 + slot * 3 + 1) & 0xFF) as u8;
                        blk_bytes
                    ])),
                    || Ok(Some((
                        (0..7).map(|s| vec![(s + 0x20) as u8; 4 * 1_152]).collect(),
                        GdnSnapshot {
                            buffers: vec![vec![0x33; 2048], vec![0x44; 4096]],
                        },
                    ))),
                )
                .unwrap()
        );
        assert_eq!(store.chunk_refcount_len(), 14);
        assert!(store.nvme_slot_count() >= 10);

        // Transactional rollback on NVMe spill failure leaves existing anchor & refcounts intact.
        store.nvme_mut().unwrap().set_inject_write_failure(true);
        let key_fail: Vec<u32> = (10_000..=10_260).collect();
        let err = store.save_anchor_with_blocks(
            &key_fail,
            AnchorKind::TurnPreThink,
            &cancel,
            |b, slot| Ok(Some(vec![((b + slot + 99) & 0xFF) as u8; blk_bytes])),
            || {
                Ok(Some((
                    vec![vec![0x11; 4 * 1_152]; 7],
                    GdnSnapshot {
                        buffers: vec![vec![0x55; 2048], vec![0x66; 4096]],
                    },
                )))
            },
        );
        assert!(err.is_err(), "injected NVMe failure must abort save");
        store.nvme_mut().unwrap().set_inject_write_failure(false);
        assert_eq!(store.anchors().len(), 1);
        assert_eq!(store.chunk_refcount_len(), 14);

        // Mid-transfer AtomicBool cancellation rolls back partial block inserts with 0 leaks.
        let mid_cancel = AtomicBool::new(false);
        let reads = Cell::new(0usize);
        let key_cancel: Vec<u32> = (20_000..=20_260).collect();
        let saved_cancel = store
            .save_anchor_with_blocks(
                &key_cancel,
                AnchorKind::TurnPreThink,
                &mid_cancel,
                |b, slot| {
                    let n = reads.get() + 1;
                    reads.set(n);
                    if n == 3 {
                        mid_cancel.store(true, Ordering::SeqCst);
                    }
                    Ok(Some(vec![((b + slot + 5) & 0xFF) as u8; blk_bytes]))
                },
                || Ok(None),
            )
            .unwrap();
        assert!(!saved_cancel);
        assert_eq!(store.anchors().len(), 1);
        assert_eq!(store.chunk_refcount_len(), 14);

        // Cold NVMe promotion restores all 14 blocks bit-for-bit.
        let mut probe = key1.clone();
        probe.push(99_999);
        let restored = store
            .restore_longest_prefix(&probe, probe.len() - 1, |anchor, loaded| {
                assert_eq!(anchor.full_blocks, 2);
                assert_eq!(anchor.tail_rows, 4);
                assert_eq!(loaded.len(), 14);
                for (idx, (_, bytes, _)) in loaded.iter().enumerate() {
                    let b = idx / 7;
                    let slot = idx % 7;
                    assert_eq!(bytes.len(), blk_bytes);
                    assert!(
                        bytes
                            .iter()
                            .all(|&x| x == ((b * 17 + slot * 3 + 1) & 0xFF) as u8)
                    );
                }
                Ok(vec![(BlockTier::Nvme, (10 * blk_bytes) as u64, 1_000)])
            })
            .unwrap();
        assert_eq!(restored, key1.len());

        // Anchor eviction drops all chunk_refcounts to 0 with zero orphaned pinned objects.
        store.clear_all_anchors_for_test();
        assert_eq!(store.anchors().len(), 0);
        assert_eq!(store.chunk_refcount_len(), 0);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_loop_step_defer_blocks_warm_skip_and_materialize_roundtrip() {
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::OnDevice;
        use crate::kernels::cuda::device_present;

        const NAME: &str = "cuda_loop_step_defer_blocks_warm_skip_and_materialize_roundtrip";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let rows = 512usize;
        let hkv = 2usize;
        let hd = 256usize;
        let attend_slots = 2usize;
        let state_layout = StepStateLayout::builder(rows)
            .recurrent(2, 128, 256)
            .attention_uniform(
                attend_slots,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: hkv as u64,
                    head_dim: hd as u64,
                },
                None,
            )
            .finalize()
            .unwrap();
        let spec = StepPlanSpec::from_parts(
            "session_park_auto_devtest",
            [2, 128, 256, attend_slots],
            [8, hkv, hd],
            true,
            (64, [16, 16, 16, 16], 10_000.0, 1.0, 4096),
        );
        let spill_dir = tempfile::tempdir().unwrap();
        let blk_bytes = hkv * 128 * (hd + 16) * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024 * 1024,
            // Tight RAM budget so materialized + second anchor spills cold blocks via SpillWriter!
            park_budget_bytes: 2 * (blk_bytes as u64 + 512),
            nvme_dir: Some(spill_dir.path().to_path_buf()),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::from_loop_step_config(&ctx, &spec, true, cfg).unwrap();
        let tel = Arc::clone(store.telemetry_arc());
        let cancel = AtomicBool::new(false);
        let mut rw = PingPongStaging::new(&ctx, 64 * 1024).unwrap();

        let state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let plane = state.key_buffer(0).unwrap().bytes();
        let fed = 260usize; // 2 full 128-token blocks + 4 tail rows
        let so = state.visit_spec(0).unwrap().k_scales_offset;
        let scale_bytes_per_row = (hd / 32) * 2;

        // Populate rows 0..260 across both Q8 head-major planes and both GDN delta buffers.
        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        for slot in 0..attend_slots {
            let mut kb = vec![0u8; plane];
            let mut vb = vec![0u8; plane];
            for head in 0..hkv {
                for r in 0..fed {
                    let doff = (head * rows + r) * hd;
                    let soff = so + (head * rows + r) * scale_bytes_per_row;
                    kb[doff..doff + hd].fill(((slot * 37 + head * 13 + r + 1) & 0xFF) as u8);
                    vb[doff..doff + hd].fill(((slot * 53 + head * 19 + r + 3) & 0xFF) as u8);
                    kb[soff..soff + scale_bytes_per_row].fill(((r + head + 7) & 0xFF) as u8);
                    vb[soff..soff + scale_bytes_per_row].fill(((r + head + 11) & 0xFF) as u8);
                }
            }
            rw.write_device_chunked(&ctx, &stream, state.key_buffer(slot).unwrap(), 0, &kb)
                .unwrap();
            rw.write_device_chunked(
                &ctx,
                &stream,
                state.value_buffer(slot).unwrap().unwrap(),
                0,
                &vb,
            )
            .unwrap();
            expected_k.push(kb);
            expected_v.push(vb);
        }
        let (ring_buf, rec_buf) = state.delta_buffers_opt().unwrap();
        let expected_ring: Vec<u8> = (0..ring_buf.bytes())
            .map(|i| ((i * 7 + 5) & 0xFF) as u8)
            .collect();
        let expected_rec: Vec<u8> = (0..rec_buf.bytes())
            .map(|i| ((i * 11 + 9) & 0xFF) as u8)
            .collect();
        rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &expected_ring)
            .unwrap();
        rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &expected_rec)
            .unwrap();
        stream.synchronize().unwrap();

        // 1. Save TurnPreThink with DeferBlocks: 0 KV block writes, copy_stream + gdn_buf_pool active.
        let key: Vec<u32> = (1..=(fed as u32 + 1)).collect();
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 42 });
        assert!(
            store
                .save_loop_step_anchor(
                    &ctx,
                    &stream,
                    &state,
                    &key,
                    AnchorKind::TurnPreThink,
                    &cancel
                )
                .unwrap()
        );
        assert_eq!(tel.snapshot().block_writes_total, 0);
        assert_eq!(tel.max_vram_owned_blocks(42), Some(2));

        // 2. Clobber rows 256..512 (simulating <think> decode) and clobber GDN buffers, leaving blocks 0..2 intact.
        for slot in 0..attend_slots {
            let mut dirty_k = expected_k[slot].clone();
            let mut dirty_v = expected_v[slot].clone();
            for head in 0..hkv {
                for r in 256..rows {
                    let doff = (head * rows + r) * hd;
                    let soff = so + (head * rows + r) * scale_bytes_per_row;
                    dirty_k[doff..doff + hd].fill(0xEE);
                    dirty_v[doff..doff + hd].fill(0xDD);
                    dirty_k[soff..soff + scale_bytes_per_row].fill(0xCC);
                    dirty_v[soff..soff + scale_bytes_per_row].fill(0xBB);
                }
            }
            rw.write_device_chunked(&ctx, &stream, state.key_buffer(slot).unwrap(), 0, &dirty_k)
                .unwrap();
            rw.write_device_chunked(
                &ctx,
                &stream,
                state.value_buffer(slot).unwrap().unwrap(),
                0,
                &dirty_v,
            )
            .unwrap();
        }
        rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &vec![0xAA; expected_ring.len()])
            .unwrap();
        rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &vec![0x99; expected_rec.len()])
            .unwrap();

        // 3. Warm restore with skip_blocks = 2: zeroes rows >= 256 and restores tail 256..260 + GDN!
        let mut probe = key.clone();
        probe.push(9999);
        tel.set_restore_skip_blocks(Some(2));
        let restored = store
            .restore_loop_step_anchor(&ctx, &stream, &state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(restored, key.len());
        assert_eq!(
            store.prefix_report().tier.source,
            crate::sched::job::PrefixSource::Device
        );
        for slot in 0..attend_slots {
            let got_k = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    state.key_buffer(slot).unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            let got_v = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    state.value_buffer(slot).unwrap().unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            assert_eq!(got_k, expected_k[slot], "warm skip K mismatch slot {slot}");
            assert_eq!(got_v, expected_v[slot], "warm skip V mismatch slot {slot}");
        }
        let got_ring = rw
            .read_device_chunked(&ctx, &stream, ring_buf, 0, expected_ring.len(), &cancel)
            .unwrap()
            .unwrap();
        let got_rec = rw
            .read_device_chunked(&ctx, &stream, rec_buf, 0, expected_rec.len(), &cancel)
            .unwrap()
            .unwrap();
        assert_eq!(got_ring, expected_ring);
        assert_eq!(got_rec, expected_rec);

        // 4. MaterializeBlocksOnly before eviction, spill older blocks via async SpillWriter, and cold-restore!
        tel.set_save_hint(SaveHint::MaterializeBlocksOnly {
            slot_id: 42,
            max_blocks: 2,
        });
        assert!(
            store
                .save_loop_step_anchor(
                    &ctx,
                    &stream,
                    &state,
                    &key,
                    AnchorKind::TurnPreThink,
                    &cancel
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(42), None);
        assert_eq!(tel.snapshot().block_writes_total, 4);

        let other_key: Vec<u32> = (5000..=(5000 + fed as u32)).collect();
        assert!(
            store
                .save_loop_step_anchor(
                    &ctx,
                    &stream,
                    &state,
                    &other_key,
                    AnchorKind::PostDecode,
                    &cancel
                )
                .unwrap()
        );
        assert!(tel.snapshot().parked_blocks_nvme > 0);

        let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let cold_n = store
            .restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(cold_n, key.len());
        assert!(tel.snapshot().restore_count_nvme > 0);
        for slot in 0..attend_slots {
            let got_k = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    cold_state.key_buffer(slot).unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            let got_v = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    cold_state.value_buffer(slot).unwrap().unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                got_k, expected_k[slot],
                "cold restore K mismatch slot {slot}"
            );
            assert_eq!(
                got_v, expected_v[slot],
                "cold restore V mismatch slot {slot}"
            );
        }

        // 5. Synchronous recovery fallback when async ping-pong staging is absent / unadmitted.
        let saved_staging = store.staging.take();
        let sync_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let sync_n = store
            .restore_loop_step_anchor(&ctx, &stream, &sync_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(sync_n, key.len());
        for slot in 0..attend_slots {
            let got_k = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    sync_state.key_buffer(slot).unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            let got_v = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    sync_state.value_buffer(slot).unwrap().unwrap(),
                    0,
                    plane,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                got_k, expected_k[slot],
                "sync fallback restore K mismatch slot {slot}"
            );
            assert_eq!(
                got_v, expected_v[slot],
                "sync fallback restore V mismatch slot {slot}"
            );
        }
        let (sync_ring, sync_rec) = sync_state.delta_buffers_opt().unwrap();
        assert_eq!(
            rw.read_device_chunked(&ctx, &stream, sync_ring, 0, expected_ring.len(), &cancel)
                .unwrap()
                .unwrap(),
            expected_ring
        );
        assert_eq!(
            rw.read_device_chunked(&ctx, &stream, sync_rec, 0, expected_rec.len(), &cancel)
                .unwrap()
                .unwrap(),
            expected_rec
        );
        store.staging = saved_staging;
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_single_plane_mla_f16_and_q8_nvme_spill_cancel_and_two_plane_regression() {
        use crate::family::step::layout::{AttentionSpec, KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::OnDevice;
        use crate::kernels::cuda::device_present;

        const NAME: &str =
            "cuda_single_plane_mla_f16_and_q8_nvme_spill_cancel_and_two_plane_regression";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let rows = 512usize;
        let mla_slots = 7usize;
        let delta_slots = 18usize;
        let mla_dim = 576usize;
        let fed = 260usize; // 2 full 128-token MLA blocks + 4 tail rows

        // Exercise both single-plane F16 (`[7][512][576]`) and single-plane Q8 (`Int8G32`).
        for q8 in [false, true] {
            let fmt = if q8 { KV_INT8_G32 } else { KvFormat::F16 };
            let mla_spec = AttentionSpec::single_plane(
                fmt,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: mla_dim as u64,
                },
                None,
            );
            let mut builder = StepStateLayout::builder(rows).recurrent(delta_slots, 384, 512);
            for _ in 0..mla_slots {
                builder = builder.push_attention(mla_spec);
            }
            let state_layout = builder.finalize().unwrap();
            let state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
            assert_eq!(state.attention_slots(), mla_slots);
            assert_eq!(state.recurrent_slots(), delta_slots);
            assert!(state.value_buffer(0).unwrap().is_none());

            let blk_bytes =
                SessionParkStore::compute_block_bytes(128, 1, mla_dim, q8, true).unwrap();
            assert_eq!(blk_bytes, if q8 { 78_336 } else { 147_456 });

            let rope_digest = RopeAndLayoutSpec {
                k_format: fmt,
                v_format: fmt,
                heads_kv: 1,
                head_dim: mla_dim,
                block_tokens: 128,
                attend_slots: mla_slots,
                delta_slots,
                rot_dims: 64,
                rope_sections: [0; 4],
                freq_base: 10_000.0,
                rope_factor: 1.0,
                original_context: 0,
            }
            .digest_single_plane();
            let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [0x11; 32],
                tokenizer_digest: [0x22; 32],
                adapter_digest: [0x33; 32],
                rope_and_layout_digest: rope_digest,
                tenant_scope: [if q8 { 2 } else { 1 }; 32],
            });
            let ident = ParkIdentity {
                model: [0x11; 32],
                template: [0x22; 32],
                cache_config: rope_digest,
                format: PARK_FORMAT_VERSION,
                profile: if q8 {
                    ParkProfile::Q8
                } else {
                    ParkProfile::F16
                },
                images: Vec::new(),
            };
            let spill_dir = temp_nvme_dir(if q8 { "cuda-mla-q8" } else { "cuda-mla-f16" });
            let cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 16 * 1024 * 1024,
                park_budget_bytes: 4 * (blk_bytes as u64 + 512),
                nvme_dir: Some(spill_dir.clone()),
                nvme_max_bytes: Some(32 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let mut store = SessionParkStore::new_cuda_with_planes(
                &ctx,
                cfg.clone(),
                ns,
                ident.clone(),
                mla_slots,
                delta_slots,
                1,
                mla_dim,
                q8,
                true,
            )
            .unwrap();
            // Mismatched two-plane store must fail closed on single-plane State!
            let mut wrong_store = SessionParkStore::new_cuda_with_planes(
                &ctx,
                cfg,
                ns,
                ident,
                mla_slots,
                delta_slots,
                1,
                mla_dim,
                q8,
                false,
            )
            .unwrap();

            let tel = Arc::clone(store.telemetry_arc());
            let cancel = AtomicBool::new(false);
            let mut rw = PingPongStaging::new(&ctx, 64 * 1024).unwrap();
            let plane_bytes = state.key_buffer(0).unwrap().bytes();
            let so = state.visit_spec(0).unwrap().k_scales_offset;
            let scale_row = (mla_dim / 32) * 2; // 36 B

            let mut expected_k = Vec::with_capacity(mla_slots);
            for slot in 0..mla_slots {
                let mut kb = vec![0u8; plane_bytes];
                for r in 0..fed {
                    if q8 {
                        let doff = r * mla_dim;
                        let soff = so + r * scale_row;
                        kb[doff..doff + mla_dim].fill(((slot * 29 + r + 1) & 0xFF) as u8);
                        kb[soff..soff + scale_row].fill(((slot * 7 + r + 3) & 0xFF) as u8);
                    } else {
                        let off = r * mla_dim * 2;
                        kb[off..off + mla_dim * 2].fill(((slot * 31 + r + 5) & 0xFF) as u8);
                    }
                }
                rw.write_device_chunked(&ctx, &stream, state.key_buffer(slot).unwrap(), 0, &kb)
                    .unwrap();
                expected_k.push(kb);
            }
            let (ring_buf, rec_buf) = state.delta_buffers_opt().unwrap();
            let expected_ring: Vec<u8> = (0..ring_buf.bytes())
                .map(|i| ((i * 5 + 3) & 0xFF) as u8)
                .collect();
            let expected_rec: Vec<u8> = (0..rec_buf.bytes())
                .map(|i| ((i * 13 + 7) & 0xFF) as u8)
                .collect();
            rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &expected_ring)
                .unwrap();
            rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &expected_rec)
                .unwrap();
            stream.synchronize().unwrap();

            let key: Vec<u32> = (1..=(fed as u32 + 1)).collect();
            assert!(
                wrong_store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &state,
                        &key,
                        AnchorKind::PostDecode,
                        &cancel
                    )
                    .is_err(),
                "two-plane store must reject single-plane MLA state"
            );

            // Pre-cancelled save returns Ok(false) cleanly without consuming staging/streams.
            let pre_cancel = AtomicBool::new(true);
            assert!(
                !store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &state,
                        &key,
                        AnchorKind::PostDecode,
                        &pre_cancel
                    )
                    .unwrap()
            );

            // 1. DeferBlocks + warm skip restore (exercises zero_loop_step_kv_from_row on single plane).
            tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 9 });
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &state,
                        &key,
                        AnchorKind::TurnPreThink,
                        &cancel
                    )
                    .unwrap()
            );
            for (slot, exp_k) in expected_k.iter().enumerate() {
                let mut dirty = exp_k.clone();
                for r in 256..rows {
                    if q8 {
                        dirty[r * mla_dim..(r + 1) * mla_dim].fill(0xEE);
                        dirty[so + r * scale_row..so + (r + 1) * scale_row].fill(0xCC);
                    } else {
                        dirty[r * mla_dim * 2..(r + 1) * mla_dim * 2].fill(0xEE);
                    }
                }
                rw.write_device_chunked(&ctx, &stream, state.key_buffer(slot).unwrap(), 0, &dirty)
                    .unwrap();
            }
            let mut probe = key.clone();
            probe.push(77_777);
            tel.set_restore_skip_blocks(Some(2));
            let warm_n = store
                .restore_loop_step_anchor(&ctx, &stream, &state, &probe, probe.len() - 1)
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(warm_n, key.len());
            for (slot, exp_k) in expected_k.iter().enumerate() {
                let got = rw
                    .read_device_chunked(
                        &ctx,
                        &stream,
                        state.key_buffer(slot).unwrap(),
                        0,
                        plane_bytes,
                        &cancel,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(&got, exp_k, "q8={q8} warm skip slot {slot}");
            }

            // 2. MaterializeBlocksOnly + second save forcing Samsung 990 PRO NVMe spill + cold promote!
            tel.set_save_hint(SaveHint::MaterializeBlocksOnly {
                slot_id: 9,
                max_blocks: 2,
            });
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &state,
                        &key,
                        AnchorKind::TurnPreThink,
                        &cancel
                    )
                    .unwrap()
            );
            assert_eq!(tel.snapshot().block_writes_total, 14);
            assert!(tel.snapshot().parked_blocks_nvme >= 10);

            let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
            let cold_n = store
                .restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1)
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(cold_n, key.len());
            assert!(tel.snapshot().restore_count_nvme >= 10);
            for (slot, exp_k) in expected_k.iter().enumerate() {
                let got = rw
                    .read_device_chunked(
                        &ctx,
                        &stream,
                        cold_state.key_buffer(slot).unwrap(),
                        0,
                        plane_bytes,
                        &cancel,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(&got, exp_k, "q8={q8} cold NVMe promote slot {slot}");
            }
            let (c_ring, c_rec) = cold_state.delta_buffers_opt().unwrap();
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, c_ring, 0, expected_ring.len(), &cancel)
                    .unwrap()
                    .unwrap(),
                expected_ring
            );
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, c_rec, 0, expected_rec.len(), &cancel)
                    .unwrap()
                    .unwrap(),
                expected_rec
            );

            store.clear_all_anchors_for_test();
            assert_eq!(store.chunk_refcount_len(), 0);
            let _ = std::fs::remove_dir_all(&spill_dir);
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    #[ignore = "needs RAON_Q4_KM and a device; run with --ignored"]
    fn cuda_raon1_real_model_single_plane_nvme_cold_promote_exact_continuation() {
        use crate::family::raon::raon1::cuda::{HeadRows, Raon1Device};
        use crate::kernels::cuda::device_present;
        use crate::tokenizer::TokenizerIdentity;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M file"),
        );
        assert!(
            device_present(
                "cuda_raon1_real_model_single_plane_nvme_cold_promote_exact_continuation"
            ),
            "needs a CUDA device"
        );
        let mut device = Raon1Device::load(&path, Some(2048), &mut |_| {}).expect("load Raon-1");
        let text_ident = TokenizerIdentity {
            tokenizer_json: [0x11; 32],
            tokenizer_config_json: [0x22; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x44; 32],
        };
        // Verify default-off for Raon-1 when FIFI_HONEYCOMB_SESSION_PARK is unset.
        {
            let io = device.shortlist_io();
            let (state, _) = device.step_state();
            let env_store = SessionParkStore::from_step_state_env(
                io.ctx,
                state,
                device.weights_header(),
                &text_ident,
                &device.position_encoding(),
            )
            .expect("from_step_state_env");
            assert!(
                env_store.is_none(),
                "Raon SessionParkStore must default off"
            );
        }

        // Build deterministic 261-token key (260 committed = 2x128 MLA blocks + 4 tail rows + 1 pending)
        // plus 16 continuation tokens and 8 greedy decode steps.
        let base_vocab = [
            166_863u32, 54_935, 7_821, 44, 11_456, 189_096, 257_706, 142_907, 189_286, 9_305,
            39_154, 166_294,
        ];
        let full_prompt: Vec<u32> = (0..277)
            .map(|i| base_vocab[(i * 7 + i / 12) % base_vocab.len()])
            .collect();
        let anchor_key = &full_prompt[..261]; // 260 fed + token[260] pending
        let suffix_with_pending = &full_prompt[260..]; // 17 tokens starting at pos 260

        let argmax = |row: &[f32]| -> u32 {
            row.iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i as u32)
                .unwrap()
        };

        // 1. Uninterrupted reference execution on Raon1Device.
        device.reset().expect("reset ref");
        device
            .feed(&anchor_key[..260], 0, HeadRows::None)
            .expect("ref prefix 260");
        let mut ref_logits = device
            .feed(suffix_with_pending, 260, HeadRows::Last)
            .expect("ref suffix");
        let mut ref_greedy = Vec::with_capacity(8);
        for pos in (full_prompt.len()..).take(8) {
            let next = argmax(ref_logits.last().unwrap());
            ref_greedy.push(next);
            let mut step_out = device
                .feed(&[next], pos, HeadRows::Last)
                .expect("ref decode");
            ref_logits.append(&mut step_out);
        }

        // 2. Prefix run -> single-plane SessionParkStore save -> Samsung 990 PRO NVMe spill ->
        //    full device.reset() -> cold NVMe promotion -> continuation + greedy decode!
        let spill_dir = temp_nvme_dir("raon1-real-q4km-r2");
        let blk_bytes = 147_456u64;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Eager),
            semantic_anchors: true,
            max_entries: 4,
            gdn_budget_bytes: 256 * 1024 * 1024,
            // Hold at most 4 blocks in HostRam so >= 10 of the 14 MLA blocks spill to NVMe!
            park_budget_bytes: 4 * (blk_bytes + 512),
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(64 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        device.reset().expect("reset before park");
        device
            .feed(&anchor_key[..260], 0, HeadRows::None)
            .expect("park prefix 260");

        let mut store = {
            let io = device.shortlist_io();
            let (state, stream) = device.step_state();
            let mut s = SessionParkStore::from_step_state_config(
                io.ctx,
                state,
                device.weights_header(),
                &text_ident,
                &device.position_encoding(),
                cfg,
            )
            .expect("from_step_state_config");
            assert!(s.is_single_plane());
            assert_eq!(s.full_block_bytes(), 147_456);
            let cancel = AtomicBool::new(false);
            assert!(
                s.save_loop_step_anchor(
                    io.ctx,
                    stream,
                    state,
                    anchor_key,
                    AnchorKind::PostDecode,
                    &cancel,
                )
                .expect("save raon1 anchor")
            );
            s
        };
        let snap_after_save = store.telemetry_arc().snapshot();
        assert_eq!(snap_after_save.block_writes_total, 14);
        assert!(
            snap_after_save.parked_blocks_nvme >= 10,
            "expected >= 10 single-plane MLA blocks spilled to NVMe, got {snap_after_save:?}"
        );

        // Wipe all 7 MLA planes + 18 DeltaNet rings/records to zero before cold NVMe promote!
        device.reset().expect("wipe device before cold promote");
        {
            let io = device.shortlist_io();
            let (state, stream) = device.step_state();
            let restored = store
                .restore_loop_step_anchor(
                    io.ctx,
                    stream,
                    state,
                    &full_prompt,
                    full_prompt.len() - 1,
                )
                .expect("cold restore raon1 anchor");
            assert_eq!(restored, anchor_key.len());
        }
        device.clear_cursor();
        let snap_after_restore = store.telemetry_arc().snapshot();
        assert!(snap_after_restore.restore_count_nvme >= 10);
        assert_eq!(
            store.prefix_report().tier.source,
            crate::sched::job::PrefixSource::Disk
        );

        let mut got_logits = device
            .feed(suffix_with_pending, 260, HeadRows::Last)
            .expect("restored suffix");
        let mut got_greedy = Vec::with_capacity(8);
        for got_pos in (full_prompt.len()..).take(8) {
            let next = argmax(got_logits.last().unwrap());
            got_greedy.push(next);
            let mut step_out = device
                .feed(&[next], got_pos, HeadRows::Last)
                .expect("restored decode");
            got_logits.append(&mut step_out);
        }

        assert_eq!(
            got_greedy, ref_greedy,
            "greedy continuation after cold NVMe single-plane MLA promote must match exactly"
        );
        assert_eq!(got_logits.len(), ref_logits.len());
        for (step_idx, (got_row, ref_row)) in got_logits.iter().zip(&ref_logits).enumerate() {
            let got_bits: Vec<u32> = got_row.iter().map(|v| v.to_bits()).collect();
            let ref_bits: Vec<u32> = ref_row.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, ref_bits,
                "logits bit mismatch at continuation step {step_idx}"
            );
        }

        store.clear_all_anchors_for_test();
        assert_eq!(store.chunk_refcount_len(), 0);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    fn r4_post_decode_parking_preserves_complete_state_while_r5_semantic_anchors_stay_off() {
        // 1. Default-off when FIFI_HONEYCOMB_SESSION_PARK is unset on step-state families (Raon).
        let default_off = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, false),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!default_off.session_park);
        assert!(!default_off.semantic_anchors);
        assert!(!default_off.any_armed());

        // 2. R4 physical parking (`FIFI_HONEYCOMB_SESSION_PARK=auto`) keeps R5 semantic anchors OFF
        // unless `FIFI_SEMANTIC_GDN_ANCHORS=1` is explicitly passed.
        let r4_cfg = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, false),
            Some("auto"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(r4_cfg.session_park);
        assert!(!r4_cfg.semantic_anchors);
        assert_eq!(r4_cfg.park_mode, Some(SessionParkMode::Auto));
        assert!(r4_cfg.accepts_anchor_kind(AnchorKind::PostDecode));
        assert!(!r4_cfg.accepts_anchor_kind(AnchorKind::Root));
        assert!(!r4_cfg.accepts_anchor_kind(AnchorKind::TurnPreThink));
        assert!(!r4_cfg.accepts_anchor_kind(AnchorKind::Fork));

        let r5_cfg = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, false),
            Some("auto"),
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(r5_cfg.session_park);
        assert!(r5_cfg.semantic_anchors);
        assert!(r5_cfg.accepts_anchor_kind(AnchorKind::Root));
        assert!(r5_cfg.accepts_anchor_kind(AnchorKind::TurnPreThink));

        // 3. With R4 armed and R5 unarmed, mid-prompt anchors are rejected while PostDecode forces
        // SaveHint::Full (complete MLA + recurrent state, never deferred VRAM ownership).
        let mla_slots = 7usize;
        let delta_slots = 18usize;
        let mla_dim = 576usize;
        let rope_digest = RopeAndLayoutSpec {
            k_format: KvFormat::F16,
            v_format: KvFormat::F16,
            heads_kv: 1,
            head_dim: mla_dim,
            block_tokens: 128,
            attend_slots: mla_slots,
            delta_slots,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        }
        .digest_single_plane();
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x41; 32],
            tokenizer_digest: [0x42; 32],
            adapter_digest: [0x43; 32],
            rope_and_layout_digest: rope_digest,
            tenant_scope: [0x44; 32],
        });
        let ident = ParkIdentity {
            model: [0x41; 32],
            template: [0x42; 32],
            cache_config: rope_digest,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let spill_dir = temp_nvme_dir("r4-post-decode-only");
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: false,
            max_entries: 4,
            gdn_budget_bytes: 8 * 1024 * 1024,
            park_budget_bytes: 4 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host_with_planes(
            cfg,
            ns,
            ident,
            mla_slots,
            delta_slots,
            1,
            mla_dim,
            false,
            true,
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let fed = 260usize; // 2x128 MLA blocks + 4 tail rows
        let key: Vec<u32> = (10..=(10 + fed as u32)).collect();

        for rejected in [AnchorKind::Root, AnchorKind::TurnPreThink, AnchorKind::Fork] {
            let saved = store
                .save_anchor_with_hint(
                    &key,
                    rejected,
                    &cancel,
                    SaveHint::Full,
                    |_, _| panic!("must not read blocks for rejected anchor {rejected:?}"),
                    || panic!("must not read GDN for rejected anchor {rejected:?}"),
                )
                .unwrap();
            assert!(!saved, "{rejected:?} must stay unarmed in R4");
        }
        assert_eq!(store.longest_match_len(&key, key.len()), 0);

        let saved_post = store
            .save_anchor_with_hint(
                &key,
                AnchorKind::PostDecode,
                &cancel,
                SaveHint::DeferBlocks { slot_id: 77 },
                |blk_idx, slot| {
                    Ok(Some(vec![
                        ((blk_idx * 17 + slot + 3) & 0xFF) as u8;
                        147_456
                    ]))
                },
                || {
                    let tails = (0..mla_slots)
                        .map(|s| vec![(s as u8) ^ 0x5A; 4 * mla_dim * 2])
                        .collect();
                    let gdn = GdnSnapshot {
                        buffers: vec![vec![0xAB; 4096], vec![0xCD; 8192]],
                    };
                    Ok(Some((tails, gdn)))
                },
            )
            .unwrap();
        assert!(saved_post);
        // Even though DeferBlocks was passed, R4 forced SaveHint::Full so all 14 blocks exported
        // immediately and slot 77 holds zero deferred VRAM ownership!
        assert_eq!(store.telemetry_arc().max_vram_owned_blocks(77), None);
        assert_eq!(store.telemetry_arc().snapshot().block_writes_total, 14);
        assert!(store.telemetry_arc().snapshot().parked_blocks_nvme > 0);

        let mut followup = key.clone();
        followup.push(999);
        assert_eq!(
            store.longest_match_len(&followup, followup.len() - 1),
            key.len()
        );
        let (skip_blocks, anchor, blocks) = store
            .find_and_load_longest(&followup, followup.len() - 1)
            .unwrap()
            .expect("R4 PostDecode restore plan");
        assert_eq!(skip_blocks, 0);
        assert_eq!(anchor.key.len(), key.len());
        assert_eq!(blocks.len(), 14);
        assert_eq!(anchor.gdn.buffers[0], vec![0xAB; 4096]);
        assert_eq!(anchor.gdn.buffers[1], vec![0xCD; 8192]);

        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_r4_single_plane_post_decode_only_and_copy_stream_cancel_safety() {
        use crate::family::step::layout::{AttentionSpec, StepStateLayout};
        use crate::family::step::scratch::OnDevice;
        use crate::kernels::cuda::device_present;

        const NAME: &str = "cuda_r4_single_plane_post_decode_only_and_copy_stream_cancel_safety";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let stream = ctx.stream().unwrap();
        let rows = 320usize;
        let mla_slots = 7usize;
        let delta_slots = 18usize;
        let mla_dim = 576usize;
        let fed = 260usize;

        let mla_spec = AttentionSpec::single_plane(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: mla_dim as u64,
            },
            None,
        );
        let mut builder = StepStateLayout::builder(rows).recurrent(delta_slots, 384, 512);
        for _ in 0..mla_slots {
            builder = builder.push_attention(mla_spec);
        }
        let state_layout = builder.finalize().unwrap();
        let state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();

        let rope_digest = RopeAndLayoutSpec {
            k_format: KvFormat::F16,
            v_format: KvFormat::F16,
            heads_kv: 1,
            head_dim: mla_dim,
            block_tokens: 128,
            attend_slots: mla_slots,
            delta_slots,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        }
        .digest_single_plane();
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x51; 32],
            tokenizer_digest: [0x52; 32],
            adapter_digest: [0x53; 32],
            rope_and_layout_digest: rope_digest,
            tenant_scope: [0x54; 32],
        });
        let ident = ParkIdentity {
            model: [0x51; 32],
            template: [0x52; 32],
            cache_config: rope_digest,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let spill_dir = temp_nvme_dir("cuda-r4-mla-cancel");
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: false,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024 * 1024,
            park_budget_bytes: 4 * (147_456 + 512),
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(32 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_cuda_with_planes(
            &ctx,
            cfg,
            ns,
            ident,
            mla_slots,
            delta_slots,
            1,
            mla_dim,
            false,
            true,
        )
        .unwrap();
        assert!(store.session_parking_armed());
        assert!(!store.semantic_anchors_armed());

        let cancel = AtomicBool::new(false);
        let mut rw = PingPongStaging::new(&ctx, 64 * 1024).unwrap();
        let plane_bytes = state.key_buffer(0).unwrap().bytes();
        let mut expected_k = Vec::with_capacity(mla_slots);
        for slot in 0..mla_slots {
            let mut kb = vec![0u8; plane_bytes];
            for r in 0..fed {
                let off = r * mla_dim * 2;
                kb[off..off + mla_dim * 2].fill(((slot * 23 + r + 9) & 0xFF) as u8);
            }
            rw.write_device_chunked(&ctx, &stream, state.key_buffer(slot).unwrap(), 0, &kb)
                .unwrap();
            expected_k.push(kb);
        }
        let (ring_buf, rec_buf) = state.delta_buffers_opt().unwrap();
        let expected_ring: Vec<u8> = (0..ring_buf.bytes())
            .map(|i| ((i * 7 + 11) & 0xFF) as u8)
            .collect();
        let expected_rec: Vec<u8> = (0..rec_buf.bytes())
            .map(|i| ((i * 19 + 5) & 0xFF) as u8)
            .collect();
        rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &expected_ring)
            .unwrap();
        rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &expected_rec)
            .unwrap();
        stream.synchronize().unwrap();

        let key: Vec<u32> = (100..=(100 + fed as u32)).collect();
        // R5 mid-prompt anchors remain rejected on CUDA when semantic_anchors == false.
        for rejected in [AnchorKind::Root, AnchorKind::TurnPreThink, AnchorKind::Fork] {
            assert!(
                !store
                    .save_loop_step_anchor(&ctx, &stream, &state, &key, rejected, &cancel)
                    .unwrap()
            );
        }
        assert_eq!(store.telemetry_arc().snapshot().block_writes_total, 0);

        // PostDecode forces SaveHint::Full even when DeferBlocks was hinted, spilling to NVMe.
        let tel = Arc::clone(store.telemetry_arc());
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 3 });
        assert!(
            store
                .save_loop_step_anchor(&ctx, &stream, &state, &key, AnchorKind::PostDecode, &cancel)
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(3), None);
        assert_eq!(tel.snapshot().block_writes_total, 14);
        assert!(tel.snapshot().parked_blocks_nvme >= 10);

        // Exercise cancelled save on an ephemeral State that is immediately dropped afterward so
        // compute-sanitizer verifies copy_stream is synchronized before buffer release.
        {
            let eph_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
            let cancelled = AtomicBool::new(true);
            let eph_key: Vec<u32> = (900..=(900 + fed as u32)).collect();
            assert!(
                !store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &eph_state,
                        &eph_key,
                        AnchorKind::PostDecode,
                        &cancelled,
                    )
                    .unwrap()
            );
        }

        // Cold NVMe restore into fresh zeroed State recovers exact 7-layer MLA + 18-layer DeltaNet.
        let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let mut probe = key.clone();
        probe.push(55_555);
        let restored = store
            .restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(restored, key.len());
        assert!(tel.snapshot().restore_count_nvme >= 10);
        for (slot, exp_k) in expected_k.iter().enumerate() {
            let got = rw
                .read_device_chunked(
                    &ctx,
                    &stream,
                    cold_state.key_buffer(slot).unwrap(),
                    0,
                    plane_bytes,
                    &cancel,
                )
                .unwrap()
                .unwrap();
            assert_eq!(&got, exp_k, "R4 cold NVMe restore MLA slot {slot}");
        }
        let (c_ring, c_rec) = cold_state.delta_buffers_opt().unwrap();
        assert_eq!(
            rw.read_device_chunked(&ctx, &stream, c_ring, 0, expected_ring.len(), &cancel)
                .unwrap()
                .unwrap(),
            expected_ring
        );
        assert_eq!(
            rw.read_device_chunked(&ctx, &stream, c_rec, 0, expected_rec.len(), &cancel)
                .unwrap()
                .unwrap(),
            expected_rec
        );

        store.clear_all_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    fn r5_raon1_semantic_anchor_lifecycle_defer_materialize_lineage_and_root_protection() {
        // 1. Verify opt-in env matrix for Raon step-state store:
        //    default-off -> R4-only (auto) -> R5 (auto + FIFI_SEMANTIC_GDN_ANCHORS=1)
        //    and anchors-only (off + FIFI_SEMANTIC_GDN_ANCHORS=1).
        let r5_cfg = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, false),
            Some("auto"),
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(r5_cfg.session_park);
        assert!(r5_cfg.semantic_anchors);
        assert_eq!(r5_cfg.effective_mode(), SessionParkMode::Auto);
        for kind in [
            AnchorKind::Root,
            AnchorKind::TurnPreThink,
            AnchorKind::Fork,
            AnchorKind::PostDecode,
        ] {
            assert!(
                r5_cfg.accepts_anchor_kind(kind),
                "R5 must accept {kind:?} when FIFI_SEMANTIC_GDN_ANCHORS=1"
            );
        }

        let anchors_only = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, false),
            None,
            Some("1"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!anchors_only.session_park);
        assert!(anchors_only.semantic_anchors);
        assert!(anchors_only.any_armed());
        assert!(anchors_only.accepts_anchor_kind(AnchorKind::Root));
        assert!(anchors_only.accepts_anchor_kind(AnchorKind::TurnPreThink));
        assert!(anchors_only.accepts_anchor_kind(AnchorKind::Fork));
        assert!(anchors_only.accepts_anchor_kind(AnchorKind::PostDecode));

        // 2. Host single-plane Raon-1 geometry: 7 MLA slots (1x576 F16 = 147,456 B/block) +
        //    18 DeltaNet recurrent slots, tight HostRAM cap so older blocks spill to NVMe.
        let spill_dir = temp_nvme_dir("raon1-r5-host");
        let blk_bytes = SessionParkStore::compute_block_bytes(128, 1, 576, false, true).unwrap();
        assert_eq!(blk_bytes, 147_456);
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 6,
            max_anchors_per_lineage: 2,
            gdn_budget_bytes: 512 * 1024 * 1024,
            // Hold at most 8 blocks in HostRAM so 4-block anchors spill older blocks to NVMe.
            park_budget_bytes: 8 * (blk_bytes as u64 + 512),
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(128 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let rope_digest = RopeAndLayoutSpec {
            k_format: KvFormat::F16,
            v_format: KvFormat::F16,
            heads_kv: 1,
            head_dim: 576,
            block_tokens: 128,
            attend_slots: 7,
            delta_slots: 18,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        }
        .digest_single_plane();
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x51; 32],
            tokenizer_digest: [0x52; 32],
            adapter_digest: [0x53; 32],
            rope_and_layout_digest: rope_digest,
            tenant_scope: [0x54; 32],
        });
        let ident = ParkIdentity {
            model: [0x51; 32],
            template: [0x52; 32],
            cache_config: rope_digest,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let mut store =
            SessionParkStore::new_host_with_planes(cfg, ns, ident, 7, 18, 1, 576, false, true)
                .unwrap();
        let tel = Arc::clone(store.telemetry_arc());
        let cancel = AtomicBool::new(false);

        let mk_block = |b: usize, slot: usize| -> Vec<u8> {
            vec![((b * 13 + slot * 7 + 5) & 0xff) as u8; blk_bytes]
        };
        let mk_gdn = |tag: u8| -> GdnSnapshot {
            GdnSnapshot {
                buffers: vec![vec![tag; 4096], vec![tag.wrapping_add(1); 8192]],
            }
        };

        // Save Root (257 tokens => 2 full blocks = 14 single-plane blocks). Even if DeferBlocks
        // is hinted, Root must force SaveHint::Full and export all 14 blocks immediately.
        let root: Vec<u32> = (0..257u32).map(|i| 100 + i).collect();
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 1 });
        assert!(
            store
                .save_anchor_with_blocks(
                    &root,
                    AnchorKind::Root,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(1)))),
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(1), None);
        assert_eq!(tel.snapshot().block_writes_total, 14);

        // Save TurnPreThink (513 tokens => 4 full blocks) with DeferBlocks on slot_id=1:
        // blocks 0..2 dedup-reuse Root (14 reused), blocks 2..4 defer (0 written).
        let mut tpt = root.clone();
        tpt.extend((0..256u32).map(|i| 1_000 + i));
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 1 });
        assert!(
            store
                .save_anchor_with_blocks(
                    &tpt,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(2)))),
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(1), Some(4));
        assert_eq!(tel.snapshot().block_writes_total, 14);
        assert_eq!(tel.snapshot().block_dedup_reused_total, 14);

        // Materialize deferred blocks 2..4 via MaterializeBlocksOnly before slot reclaim.
        tel.set_save_hint(SaveHint::MaterializeBlocksOnly {
            slot_id: 1,
            max_blocks: 4,
        });
        assert!(
            store
                .save_anchor_with_blocks(
                    &tpt,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || panic!("MaterializeBlocksOnly must not re-read tail/GDN"),
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(1), None);
        assert_eq!(tel.snapshot().block_writes_total, 28);
        assert!(tel.snapshot().parked_blocks_nvme > 0);

        // Save Fork (385 tokens => 3 full blocks) with DeferBlocks hinted: Fork forces Full,
        // dedup-reusing Root blocks 0..2 and writing only block 2 (7 single-plane blocks).
        let mut fork = root.clone();
        fork.extend((0..128u32).map(|i| 2_000 + i));
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 2 });
        assert!(
            store
                .save_anchor_with_blocks(
                    &fork,
                    AnchorKind::Fork,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(3)))),
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(2), None);
        assert_eq!(tel.snapshot().block_writes_total, 35);

        // Force spill of tpt blocks 2..4 to NVMe by adding sibling turns that fill the 8-block RAM
        // tier, then verify Root protection and redundant PostDecode eviction under max_entries=6.
        for turn in 0..4u32 {
            let mut sib = if turn == 0 { tpt.clone() } else { root.clone() };
            sib.extend((0..256u32).map(|i| 5_000 + turn * 500 + i));
            let kind = if turn == 0 {
                AnchorKind::PostDecode
            } else {
                AnchorKind::TurnPreThink
            };
            assert!(
                store
                    .save_anchor_with_blocks(
                        &sib,
                        kind,
                        &cancel,
                        |b, s| Ok(Some(mk_block(b, s))),
                        || Ok(Some((Vec::new(), mk_gdn(10 + turn as u8)))),
                    )
                    .unwrap()
            );
        }
        assert!(
            store.anchors().iter().any(|a| a.kind == AnchorKind::Root),
            "Root anchor must survive max_entries eviction pressure"
        );
        assert!(
            !store
                .anchors()
                .iter()
                .any(|a| a.kind == AnchorKind::PostDecode),
            "PostDecode anchor must evict before Root/TurnPreThink/Fork under pressure"
        );

        // Re-save tpt and spill its non-Root blocks to NVMe, then corrupt one NVMe block at idx>=2:
        // restore must reject the damaged TurnPreThink and fall back cleanly to intact Root.
        assert!(
            store
                .save_anchor_with_blocks(
                    &tpt,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(2)))),
                )
                .unwrap()
        );
        let mut pusher = root.clone();
        pusher.extend((0..256u32).map(|i| 9_000 + i));
        assert!(
            store
                .save_anchor_with_blocks(
                    &pusher,
                    AnchorKind::PostDecode,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(99)))),
                )
                .unwrap()
        );
        assert!(
            store.corrupt_nvme_block_of_anchor_for_test(&tpt, 2),
            "expected at least one tpt non-Root block on NVMe to corrupt"
        );
        let mut probe = tpt.clone();
        probe.push(77_777);
        let restored = store
            .restore_longest_prefix(&probe, probe.len() - 1, |anchor, loaded| {
                assert_eq!(anchor.kind, AnchorKind::Root);
                assert_eq!(anchor.key.as_ref(), root.as_slice());
                assert_eq!(loaded.len(), 14);
                Ok(loaded
                    .iter()
                    .map(|(tier, b, ns)| (*tier, b.len() as u64, *ns))
                    .collect())
            })
            .unwrap();
        assert_eq!(restored, root.len());
        assert_eq!(tel.snapshot().anchor_hits_root, 1);

        // Subsequent healing: re-saving `tpt` after the corrupt block was purged from `block_tier`
        // must rewrite the missing block instead of skipping via stale dedup, spill cleanly to
        // NVMe, and restore the full healed `TurnPreThink` anchor.
        assert!(
            store
                .save_anchor_with_blocks(
                    &tpt,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(2)))),
                )
                .unwrap()
        );
        let mut pusher2 = root.clone();
        pusher2.extend((0..256u32).map(|i| 11_000 + i));
        assert!(
            store
                .save_anchor_with_blocks(
                    &pusher2,
                    AnchorKind::PostDecode,
                    &cancel,
                    |b, s| Ok(Some(mk_block(b, s))),
                    || Ok(Some((Vec::new(), mk_gdn(100)))),
                )
                .unwrap()
        );
        let healed = store
            .restore_longest_prefix(&probe, probe.len() - 1, |anchor, loaded| {
                assert_eq!(anchor.kind, AnchorKind::TurnPreThink);
                assert_eq!(anchor.key.as_ref(), tpt.as_slice());
                assert_eq!(loaded.len(), 28);
                Ok(loaded
                    .iter()
                    .map(|(tier, b, ns)| (*tier, b.len() as u64, *ns))
                    .collect())
            })
            .unwrap();
        assert_eq!(
            healed,
            tpt.len(),
            "healed TurnPreThink must restore in full"
        );

        store.clear_all_anchors_for_test();
        assert_eq!(store.chunk_refcount_len(), 0);
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    fn modular_ring_live_and_restore_spans_exact_across_all_wrap_positions() {
        for window in 1..=17usize {
            for fed in 0..=(4 * window) {
                let mut ring = vec![None::<usize>; window];
                for logical in 0..fed {
                    ring[logical % window] = Some(logical);
                }
                let live_spans = modular_ring_live_spans(fed, window);
                let mut extracted = Vec::new();
                for &(phys_start, count) in &live_spans {
                    for item in &ring[phys_start..phys_start + count] {
                        extracted.push(item.expect("live slot populated"));
                    }
                }
                let oldest = fed.saturating_sub(window);
                let expected: Vec<usize> = (oldest..fed).collect();
                assert_eq!(
                    extracted, expected,
                    "live extraction mismatch for fed={fed}, window={window}"
                );

                // Restore extracted chronological payload onto a fresh modular ring and verify
                // every live logical row lands at exact `logical_row % window`.
                let mut restored = vec![None::<usize>; window];
                for (logical_off, phys_start, count) in modular_ring_restore_spans(fed, window) {
                    for i in 0..count {
                        restored[phys_start + i] = Some(extracted[logical_off + i]);
                    }
                }
                for logical in oldest..fed {
                    assert_eq!(
                        restored[logical % window],
                        Some(logical),
                        "restore mismatch at logical={logical} (fed={fed}, window={window})"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_global_and_local_window_with_conv_only_roundtrips_dedup_nvme_and_corrupt_fallback() {
        let dir = temp_nvme_dir("mixed_global_local_conv");
        let (ns, ident) = test_ns_and_ident();
        let row_bytes = 32usize;
        let block_tokens = 128usize;
        let full_block_bytes = block_tokens * row_bytes;
        let window_rows = 64usize;
        // Inkling-style heterogeneous visit layout: Global(0), Local(1), Global(2), Local(3) + ConvOnly.
        let visit_meta = vec![
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes,
            },
        ];
        // Tight HostRam budget (holds ~2 blocks) forces older Global blocks onto NVMe spill.
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024 * 1024,
            park_budget_bytes: (2 * full_block_bytes + 512) as u64,
            nvme_dir: Some(dir.clone()),
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host_mixed(
            cfg,
            ns,
            ident,
            visit_meta,
            2,
            RecurrentKind::ConvOnly,
            2,
            4,
            false,
            false,
            full_block_bytes,
        )
        .expect("mixed store");
        assert_eq!(store.global_slots(), 2);
        assert_eq!(store.visit_meta().len(), 4);
        assert_eq!(store.recurrent_kind(), RecurrentKind::ConvOnly);
        let cancel = AtomicBool::new(false);

        // Save 1 (fed = 40 < window_rows, 0 full blocks): Root anchor carries tail + partial local ring + ConvOnly.
        let k1: Vec<u32> = (1..=41).collect();
        let local_40_a = vec![0x11u8; 40 * row_bytes];
        let local_40_b = vec![0x22u8; 40 * row_bytes];
        let conv_40 = vec![0x33u8; 96];
        let mut read_slots_1 = Vec::new();
        assert!(
            store
                .save_mixed_anchor_with_blocks(
                    &k1,
                    AnchorKind::Root,
                    &cancel,
                    |b, slot| {
                        read_slots_1.push((b, slot));
                        Ok(Some(vec![0u8; full_block_bytes]))
                    },
                    || Ok(Some((
                        vec![vec![0xA1u8; 40 * row_bytes], vec![0xA2u8; 40 * row_bytes]],
                        vec![local_40_a.clone(), local_40_b.clone()],
                        GdnSnapshot {
                            buffers: vec![conv_40.clone()],
                        },
                    ))),
                )
                .unwrap()
        );
        assert!(read_slots_1.is_empty());

        // Save 2 (fed = 160 > block_tokens and > window_rows): 1 full block for Global slots {0, 2} ONLY,
        // plus wrapped LocalWindow payload (exact 64 rows), plus ConvOnly ring.
        let k2: Vec<u32> = (1..=161).collect();
        let mut read_slots_2 = Vec::new();
        let local_160_a = vec![0x44u8; window_rows * row_bytes];
        let local_160_b = vec![0x55u8; window_rows * row_bytes];
        let conv_160 = vec![0x66u8; 96];
        assert!(
            store
                .save_mixed_anchor_with_blocks(
                    &k2,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, slot| {
                        read_slots_2.push((b, slot));
                        Ok(Some(vec![(slot as u8) + 10; full_block_bytes]))
                    },
                    || Ok(Some((
                        vec![vec![0xB1u8; 32 * row_bytes], vec![0xB2u8; 32 * row_bytes]],
                        vec![local_160_a.clone(), local_160_b.clone()],
                        GdnSnapshot {
                            buffers: vec![conv_160.clone()],
                        },
                    ))),
                )
                .unwrap()
        );
        // Only physical Global visit slots 0 and 2 were exported as 128-token blocks!
        assert_eq!(read_slots_2, vec![(0, 0), (0, 2)]);
        assert_eq!(store.anchors()[1].block_chunks.len(), 2);

        // Save 3 (fed = 290, 2 full blocks): block 0 dedups (0 reads for block 0!), block 1 spills block 0 to NVMe!
        let k3: Vec<u32> = (1..=291).collect();
        let mut read_slots_3 = Vec::new();
        let local_290_a = vec![0x77u8; window_rows * row_bytes];
        let local_290_b = vec![0x88u8; window_rows * row_bytes];
        let conv_290 = vec![0x99u8; 96];
        assert!(
            store
                .save_mixed_anchor_with_blocks(
                    &k3,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |b, slot| {
                        read_slots_3.push((b, slot));
                        Ok(Some(vec![(b as u8) * 16 + (slot as u8); full_block_bytes]))
                    },
                    || Ok(Some((
                        vec![vec![0xC1u8; 34 * row_bytes], vec![0xC2u8; 34 * row_bytes]],
                        vec![local_290_a.clone(), local_290_b.clone()],
                        GdnSnapshot {
                            buffers: vec![conv_290.clone()],
                        },
                    ))),
                )
                .unwrap()
        );
        assert_eq!(
            read_slots_3,
            vec![(1, 0), (1, 2)],
            "block 0 Global slots must deduplicate"
        );
        let c0 = store.anchors()[1].block_chunks[0];
        assert_eq!(
            store.block_tier(&c0),
            Some(BlockTier::Nvme),
            "older Global block must spill to NVMe under tight HostRam budget"
        );

        // Restore k3 prefix: verifies NVMe + HostRam Global blocks + LocalWindow rings + ConvOnly.
        let mut prompt_3 = k3.clone();
        prompt_3.push(999);
        let got_len = store
            .restore_longest_prefix(&prompt_3, prompt_3.len() - 1, |anchor, loaded| {
                assert_eq!(loaded.len(), 4);
                assert_eq!(loaded[0].1, vec![10u8; full_block_bytes]);
                assert_eq!(loaded[1].1, vec![12u8; full_block_bytes]);
                assert_eq!(loaded[2].1, vec![16u8; full_block_bytes]);
                assert_eq!(loaded[3].1, vec![18u8; full_block_bytes]);
                assert_eq!(
                    anchor.local_window_kv,
                    vec![local_290_a.clone(), local_290_b.clone()]
                );
                assert_eq!(anchor.gdn.buffers, vec![conv_290.clone()]);
                Ok(loaded
                    .iter()
                    .map(|(t, b, ns)| (*t, b.len() as u64, *ns))
                    .collect())
            })
            .unwrap();
        assert_eq!(got_len, k3.len());

        // Corrupt Global block 0 on NVMe -> k3 and k2 fall back cleanly to Root (k1, 0 blocks)!
        assert!(store.nvme_mut().unwrap().corrupt_slot_for_test(&c0));
        let fallback_len = store
            .restore_longest_prefix(&prompt_3, prompt_3.len() - 1, |anchor, loaded| {
                assert!(loaded.is_empty());
                assert_eq!(anchor.key.as_ref(), k1.as_slice());
                assert_eq!(
                    anchor.local_window_kv,
                    vec![local_40_a.clone(), local_40_b.clone()]
                );
                assert_eq!(anchor.gdn.buffers, vec![conv_40.clone()]);
                Ok(Vec::new())
            })
            .unwrap();
        assert_eq!(fallback_len, k1.len());

        store.clear_all_anchors_for_test();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn touch_batch_matches_sequential_touch_including_duplicates_and_large_scale() {
        let dir_a = temp_nvme_dir("touch-batch-seq");
        let dir_b = temp_nvme_dir("touch-batch-bulk");
        let mut seq_store = FreelistSpillStore::open(&dir_a, 64, None).unwrap();
        let mut bulk_store = FreelistSpillStore::open(&dir_b, 64, None).unwrap();
        let mk_id = |n: u64| -> ChunkId {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            bytes
        };
        let payload = vec![0xA5u8; 64];
        for i in 0..8u64 {
            seq_store.enqueue_spill(mk_id(i), payload.clone()).unwrap();
            bulk_store.enqueue_spill(mk_id(i), payload.clone()).unwrap();
        }
        seq_store.flush();
        bulk_store.flush();
        let pattern = [
            mk_id(0),
            mk_id(3),
            mk_id(1),
            mk_id(0),
            mk_id(999), // absent
            mk_id(2),
            mk_id(1),
            mk_id(4),
            mk_id(0),
        ];
        for id in &pattern {
            seq_store.touch(id);
        }
        bulk_store.touch_batch(&pattern);
        assert_eq!(
            bulk_store.lru, seq_store.lru,
            "touch_batch must match sequential touch eviction ordering on duplicates and misses"
        );
        // Verify pop_lru_unpinned evicts the exact same sequence from both stores.
        for _ in 0..8 {
            assert_eq!(
                bulk_store.pop_lru_unpinned(|_| false),
                seq_store.pop_lru_unpinned(|_| false)
            );
        }
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);

        // Synthetic 1M-context scale (57,344 blocks = 8,192 x 7 MLA layers): verify O(N) latency.
        let dir_1m = temp_nvme_dir("touch-batch-1m");
        let mut store_1m = FreelistSpillStore::open(&dir_1m, 64, None).unwrap();
        let n = 57_344usize;
        let ids: Vec<ChunkId> = (0..n as u64).map(mk_id).collect();
        for (idx, &id) in ids.iter().enumerate() {
            store_1m.slots.insert(
                id,
                SpillSlotMeta {
                    slot_idx: idx,
                    len: 64,
                    #[cfg(unix)]
                    op_seq: idx as u64,
                    digest: Some([0u8; 32]),
                },
            );
            store_1m.lru.push_back(id);
        }
        let subset: Vec<ChunkId> = ids.iter().step_by(2).copied().collect();
        let t0 = Instant::now();
        store_1m.touch_batch(&subset);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(store_1m.lru.len(), n);
        assert_eq!(store_1m.lru.front().copied(), Some(ids[1]));
        assert_eq!(store_1m.lru.back().copied(), subset.last().copied());
        assert!(
            elapsed_ms < 500.0,
            "1M-scale O(N) touch_batch took {elapsed_ms:.1} ms (expected well below 500 ms)"
        );
        let _ = std::fs::remove_dir_all(&dir_1m);
    }

    #[test]
    fn scoped_auto_pool_and_default_r5_admission_and_rollback_contract() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let deltanet = 49 * MIB;
        let part_256k = 2016 * MIB + deltanet;
        let part_1k = 8 * MIB + deltanet;

        // 1. Three-way pool preference parser: unset/auto -> Auto, 0/false/off/no -> ForceSerial,
        // 1/true/on/yes -> ForcePooled, invalid values rejected.
        assert_eq!(
            parse_pool_preference(
                "FIFI_RAON_POOLED_SESSIONS",
                None,
                "FIFI_RAON_MAX_SEQS",
                None,
                4,
                16
            )
            .unwrap(),
            PoolPreference::Auto(4)
        );
        assert_eq!(
            parse_pool_preference(
                "FIFI_RAON_POOLED_SESSIONS",
                Some("auto"),
                "FIFI_RAON_MAX_SEQS",
                Some("8"),
                4,
                16
            )
            .unwrap(),
            PoolPreference::Auto(8)
        );
        for off in ["0", "false", "FALSE", "off", "no"] {
            assert_eq!(
                parse_pool_preference(
                    "FIFI_RAON_POOLED_SESSIONS",
                    Some(off),
                    "FIFI_RAON_MAX_SEQS",
                    None,
                    4,
                    16
                )
                .unwrap(),
                PoolPreference::ForceSerial
            );
        }
        for on in ["1", "TRUE", "yes", "on"] {
            assert_eq!(
                parse_pool_preference(
                    "FIFI_RAON_POOLED_SESSIONS",
                    Some(on),
                    "FIFI_RAON_MAX_SEQS",
                    Some("6"),
                    4,
                    16
                )
                .unwrap(),
                PoolPreference::ForcePooled(6)
            );
        }
        assert!(
            parse_pool_preference(
                "FIFI_RAON_POOLED_SESSIONS",
                Some("maybe"),
                "FIFI_RAON_MAX_SEQS",
                None,
                4,
                16
            )
            .is_err()
        );
        assert!(
            parse_pool_preference(
                "FIFI_RAON_POOLED_SESSIONS",
                None,
                "FIFI_RAON_MAX_SEQS",
                Some("0"),
                4,
                16
            )
            .is_err()
        );
        assert!(
            parse_pool_preference(
                "FIFI_RAON_POOLED_SESSIONS",
                None,
                "FIFI_RAON_MAX_SEQS",
                Some("17"),
                4,
                16
            )
            .is_err()
        );

        // 2. Hardware + post-weight VRAM admission check (not SM80+ alone).
        let rtx3090 = ScopedAutoPoolInput {
            is_ampere: true,
            is_integrated: false,
            total_vram_bytes: 24 * GIB,
            free_after_weights_bytes: 3400 * MIB,
            ceiling_cells: 262_144,
            recurrent_state_bytes: deltanet,
            part_bytes_at_ceiling: part_256k,
            initial_part_bytes: part_1k,
            headroom_bytes: crate::family::mem::DEVICE.raon_headroom,
        };
        assert!(scoped_auto_pooled_admitted(rtx3090));

        // Constrained 6 GiB RTX 4050 (Ada sm_89): rejected despite sm_80+.
        let rtx4050 = ScopedAutoPoolInput {
            total_vram_bytes: 6 * GIB,
            ..rtx3090
        };
        assert!(rtx4050.total_vram_bytes < SCOPED_AUTO_POOLED_MIN_TOTAL_VRAM_BYTES);
        assert!(!scoped_auto_pooled_admitted(rtx4050));

        // Integrated / unified-memory (Xavier) and pre-Ampere rejected.
        assert!(!scoped_auto_pooled_admitted(ScopedAutoPoolInput {
            is_integrated: true,
            ..rtx3090
        }));
        assert!(!scoped_auto_pooled_admitted(ScopedAutoPoolInput {
            is_ampere: false,
            ..rtx3090
        }));

        // Tight post-weight VRAM that would jeopardize single-session ceiling or 2-session headroom.
        assert!(!scoped_auto_pooled_admitted(ScopedAutoPoolInput {
            free_after_weights_bytes: rtx3090.required_free_bytes() - 1,
            ..rtx3090
        }));
        assert!(!scoped_auto_pooled_admitted(ScopedAutoPoolInput {
            ceiling_cells: 1024,
            ..rtx3090
        }));

        // 3. When scoped default is Auto, both Auto parking & R5 semantic anchors arm together,
        // while explicit FIFI_HONEYCOMB_SESSION_PARK=off and FIFI_SEMANTIC_GDN_ANCHORS=0 roll back.
        let auto_r5 = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Auto, true),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(auto_r5.effective_mode(), SessionParkMode::Auto);
        assert!(auto_r5.semantic_anchors);
        assert!(auto_r5.accepts_anchor_kind(AnchorKind::TurnPreThink));
        assert!(auto_r5.accepts_anchor_kind(AnchorKind::Fork));

        let rollback_off = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Auto, true),
            Some("off"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rollback_off.effective_mode(), SessionParkMode::Off);
        assert!(!rollback_off.any_armed());

        let rollback_r4 = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Auto, true),
            None,
            Some("0"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rollback_r4.effective_mode(), SessionParkMode::Auto);
        assert!(!rollback_r4.semantic_anchors);
        assert!(rollback_r4.accepts_anchor_kind(AnchorKind::PostDecode));
        assert!(!rollback_r4.accepts_anchor_kind(AnchorKind::TurnPreThink));
    }

    #[test]
    fn r5_fork_promotion_protects_shared_milestone_and_rollback_flags_work() {
        // 1. Default-off (Raon/step-state contract): opt-in with semantic_anchors enabled by
        // default once parking is opted into, and explicit FIFI_SEMANTIC_GDN_ANCHORS=0 rollback.
        let default_off = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, true),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!default_off.session_park);
        assert!(!default_off.semantic_anchors);
        assert!(!default_off.any_armed());

        let r4_rollback = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, true),
            Some("auto"),
            Some("0"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(r4_rollback.session_park);
        assert!(!r4_rollback.semantic_anchors);
        assert!(r4_rollback.accepts_anchor_kind(AnchorKind::PostDecode));
        assert!(!r4_rollback.accepts_anchor_kind(AnchorKind::TurnPreThink));

        let r5_armed = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Off, true),
            Some("auto"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(r5_armed.session_park);
        assert!(r5_armed.semantic_anchors);
        assert!(r5_armed.accepts_anchor_kind(AnchorKind::Root));
        assert!(r5_armed.accepts_anchor_kind(AnchorKind::TurnPreThink));
        assert!(r5_armed.accepts_anchor_kind(AnchorKind::Fork));
        assert!(r5_armed.accepts_anchor_kind(AnchorKind::PostDecode));

        // 2. Dynamic Fork promotion and eviction protection under tight max_entries = 4.
        let (ns, ident) = test_ns_and_ident();
        let gdn_size = 2_048u64;
        let blk_bytes = 128 * 576 * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            max_anchors_per_lineage: 2,
            gdn_budget_bytes: 16 * gdn_size,
            park_budget_bytes: 64 * 1024 * 1024,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host_with_planes(cfg, ns, ident, 1, 1, 1, 576, false, true)
                .unwrap();
        let cancel = AtomicBool::new(false);
        let save = |store: &mut SessionParkStore, key: &[u32], kind: AnchorKind| {
            store
                .save_anchor_with_blocks(
                    key,
                    kind,
                    &cancel,
                    |b, _| Ok(Some(vec![(b as u8).wrapping_add(1); blk_bytes])),
                    || {
                        Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![0x5A; gdn_size as usize]],
                            },
                        )))
                    },
                )
                .unwrap()
        };

        let root: Vec<u32> = (0..129).collect();
        let turn1: Vec<u32> = (0..257).collect();
        let post1: Vec<u32> = (0..257).chain(900..960).collect();
        let turn2_seq: Vec<u32> = (0..257).chain(1000..1128).collect();
        let fork_a: Vec<u32> = turn2_seq.iter().copied().chain(2000..2128).collect();
        let fork_b_prompt: Vec<u32> = turn2_seq.iter().copied().chain(3000..3128).collect();
        let fork_c: Vec<u32> = turn2_seq.iter().copied().chain(4000..4128).collect();

        assert!(save(&mut store, &root, AnchorKind::Root));
        assert!(save(&mut store, &turn1, AnchorKind::TurnPreThink));
        assert!(save(&mut store, &post1, AnchorKind::PostDecode));

        // Sequential <think>-stripped Turn 2 extends turn1 (diverges only from PostDecode post1):
        // turn1 must stay TurnPreThink (no false Fork promotion).
        let r_seq = store
            .restore_longest_prefix(&turn2_seq, turn2_seq.len() - 1, |a, _| {
                assert_eq!(a.kind, AnchorKind::TurnPreThink);
                Ok(vec![(BlockTier::HostRam, blk_bytes as u64, 1_000)])
            })
            .unwrap();
        assert_eq!(r_seq, turn1.len());
        assert!(save(&mut store, &turn2_seq, AnchorKind::TurnPreThink));
        assert_eq!(
            store
                .anchors()
                .iter()
                .find(|a| a.key.as_ref() == turn1.as_slice())
                .unwrap()
                .kind,
            AnchorKind::TurnPreThink
        );

        // Branch A commits TurnPreThink after turn2_seq; Branch B restores against turn2_seq and
        // diverges from Branch A -> turn2_seq promotes immediately to AnchorKind::Fork!
        assert!(save(&mut store, &fork_a, AnchorKind::TurnPreThink));
        let r_fork_b = store
            .restore_longest_prefix(&fork_b_prompt, fork_b_prompt.len() - 1, |a, _| {
                assert_eq!(a.key.as_ref(), turn2_seq.as_slice());
                assert_eq!(a.kind, AnchorKind::Fork);
                Ok(vec![(BlockTier::HostRam, blk_bytes as u64, 1_000)])
            })
            .unwrap();
        assert_eq!(r_fork_b, turn2_seq.len());
        assert_eq!(store.telemetry_arc().snapshot().anchor_hits_fork, 1);

        // Committing fork_b and fork_c under max_entries = 4 must evict leaf TurnPreThink entries
        // while preserving Root and the promoted Fork milestone turn2_seq!
        assert!(save(&mut store, &fork_b_prompt, AnchorKind::TurnPreThink));
        assert!(save(&mut store, &fork_c, AnchorKind::TurnPreThink));
        assert_eq!(store.anchors().len(), 4);
        assert!(store.anchors().iter().any(|a| a.kind == AnchorKind::Root));
        assert!(
            store
                .anchors()
                .iter()
                .any(|a| a.key.as_ref() == turn2_seq.as_slice() && a.kind == AnchorKind::Fork),
            "promoted Fork milestone must survive leaf TurnPreThink churn"
        );

        store.clear_all_anchors_for_test();
        assert!(store.anchors().is_empty());
        assert!(store.chunk_refcount.is_empty());
    }

    #[test]
    fn r5_sole_post_decode_survives_over_stale_other_user_pre_think() {
        let (ns, ident) = test_ns_and_ident();
        let gdn_size = 2_048u64;
        let blk_bytes = 128 * 576 * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 3,
            max_anchors_per_lineage: 2,
            gdn_budget_bytes: 16 * gdn_size,
            park_budget_bytes: 64 * 1024 * 1024,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host_with_planes(cfg, ns, ident, 1, 1, 1, 576, false, true)
                .unwrap();
        let cancel = AtomicBool::new(false);
        let save = |store: &mut SessionParkStore, key: &[u32], kind: AnchorKind| {
            store
                .save_anchor_with_blocks(
                    key,
                    kind,
                    &cancel,
                    |b, _| Ok(Some(vec![(b as u8).wrapping_add(1); blk_bytes])),
                    || {
                        Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![0x3C; gdn_size as usize]],
                            },
                        )))
                    },
                )
                .unwrap()
        };

        let stale_b: Vec<u32> = (1000..1129).collect();
        let mid_c: Vec<u32> = (2000..2129).collect();
        let fresh_a_post: Vec<u32> = (3000..3145).collect();
        let incoming_d: Vec<u32> = (4000..4129).collect();

        // User B (stale) and User C hold TurnPreThink; User A parks a fresh sole PostDecode.
        assert!(save(&mut store, &stale_b, AnchorKind::TurnPreThink));
        assert!(save(&mut store, &mid_c, AnchorKind::TurnPreThink));
        assert!(save(&mut store, &fresh_a_post, AnchorKind::PostDecode));

        // Incoming User D must evict stale User B's TurnPreThink (oldest sole leaf), NOT User A's
        // freshly parked sole PostDecode!
        assert!(save(&mut store, &incoming_d, AnchorKind::TurnPreThink));
        assert!(
            store
                .anchors()
                .iter()
                .any(|a| a.key.as_ref() == fresh_a_post.as_slice()
                    && a.kind == AnchorKind::PostDecode),
            "fresh sole PostDecode must survive over stale TurnPreThink from another user"
        );
        assert!(
            !store
                .anchors()
                .iter()
                .any(|a| a.key.as_ref() == stale_b.as_slice()),
            "oldest single-anchor TurnPreThink must be evicted first under pure leaf LRU"
        );

        store.clear_all_anchors_for_test();
        assert!(store.chunk_refcount.is_empty());
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_r5_single_plane_defer_materialize_warm_skip_fork_and_cancel_safety() {
        use crate::family::step::{
            layout::{AttentionSpec, StepStateLayout},
            scratch::OnDevice,
            state::State,
        };
        use crate::kernels::cuda::{CudaContext, device_present};

        if !device_present(
            "cuda_r5_single_plane_defer_materialize_warm_skip_fork_and_cancel_safety",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let cancel = AtomicBool::new(false);

        let mla_slots = 7usize;
        let delta_slots = 18usize;
        let mla_dim = 576usize;
        let capacity = 512usize;

        for q8_kv in [false, true] {
            let spill_dir = temp_nvme_dir(if q8_kv { "r5-q8" } else { "r5-f16" });
            let k_fmt = if q8_kv {
                KvFormat::Int8 {
                    group: 32,
                    scale_bytes: 2,
                }
            } else {
                KvFormat::F16
            };
            let mla_spec = AttentionSpec::single_plane(
                k_fmt,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: mla_dim as u64,
                },
                None,
            );
            let mut builder = StepStateLayout::builder(capacity).recurrent(delta_slots, 384, 512);
            for _ in 0..mla_slots {
                builder = builder.push_attention(mla_spec);
            }
            let state_layout = builder.finalize().unwrap();
            let src_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
            let plane_bytes = src_state.key_buffer(0).unwrap().bytes();
            let (ring_buf, rec_buf) = src_state.delta_buffers_opt().unwrap();
            let ring_bytes_total = ring_buf.bytes();
            let rec_bytes_total = rec_buf.bytes();

            let blk_bytes = if q8_kv {
                q8_block_layout_with_planes(1, mla_dim, capacity, 128, true)
                    .unwrap()
                    .block_payload_bytes(128)
                    .unwrap()
            } else {
                128 * mla_dim * 2
            };
            let rope_digest = RopeAndLayoutSpec {
                k_format: k_fmt,
                v_format: k_fmt,
                heads_kv: 1,
                head_dim: mla_dim,
                block_tokens: 128,
                attend_slots: mla_slots,
                delta_slots,
                rot_dims: 64,
                rope_sections: [0; 4],
                freq_base: 10_000.0,
                rope_factor: 1.0,
                original_context: 0,
            }
            .digest_single_plane();
            let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [if q8_kv { 0xE2 } else { 0xE1 }; 32],
                tokenizer_digest: [0x22; 32],
                adapter_digest: [0x33; 32],
                rope_and_layout_digest: rope_digest,
                tenant_scope: [0x44; 32],
            });
            let ident = ParkIdentity {
                model: [if q8_kv { 0xE2 } else { 0xE1 }; 32],
                template: [0x22; 32],
                cache_config: rope_digest,
                format: PARK_FORMAT_VERSION,
                profile: if q8_kv {
                    ParkProfile::Q8
                } else {
                    ParkProfile::F16
                },
                images: Vec::new(),
            };
            let cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 6,
                gdn_budget_bytes: 32 * 1024 * 1024,
                // Fit only 4 single-plane blocks in HostRAM so materializing 2x7=14 blocks spills to NVMe.
                park_budget_bytes: (4 * (blk_bytes + 512)) as u64,
                nvme_dir: Some(spill_dir.clone()),
                nvme_max_bytes: Some(32 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let mut store = SessionParkStore::new_cuda_with_planes(
                &ctx,
                cfg,
                ns,
                ident,
                mla_slots,
                delta_slots,
                1,
                mla_dim,
                q8_kv,
                true,
            )
            .unwrap();
            let mut rw = PingPongStaging::new(&ctx, 1024 * 1024).unwrap();
            let tel = Arc::clone(store.telemetry_arc());

            // Fill 260 committed rows (2 full 128-token blocks + 4 tail rows) + 18-layer DeltaNet.
            let fed_root = 128usize;
            let fed_tip = 260usize;
            let mut root_k = Vec::with_capacity(mla_slots);
            let mut tip_k = Vec::with_capacity(mla_slots);
            for slot in 0..mla_slots {
                let mut host = vec![0u8; plane_bytes];
                for (i, b) in host.iter_mut().enumerate() {
                    *b = ((slot * 41 + i * 17 + usize::from(q8_kv) * 7) % 251 + 1) as u8;
                }
                rw.write_device_chunked(
                    &ctx,
                    &stream,
                    src_state.key_buffer(slot).unwrap(),
                    0,
                    &host,
                )
                .unwrap();
                root_k.push(host.clone());
                tip_k.push(host);
            }
            let tip_ring: Vec<u8> = (0..ring_bytes_total)
                .map(|i| ((i * 19 + 5) % 251 + 1) as u8)
                .collect();
            let tip_rec: Vec<u8> = (0..rec_bytes_total)
                .map(|i| ((i * 23 + 11) % 251 + 1) as u8)
                .collect();
            rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &tip_ring)
                .unwrap();
            rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &tip_rec)
                .unwrap();
            stream.synchronize().unwrap();

            // 1. Save Root (always Full even if DeferBlocks was hinted).
            let key_root: Vec<u32> = (100..=(100 + fed_root as u32)).collect();
            tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 77 });
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &src_state,
                        &key_root,
                        AnchorKind::Root,
                        &cancel
                    )
                    .unwrap()
            );
            assert_eq!(tel.max_vram_owned_blocks(77), None);
            assert_eq!(tel.snapshot().block_writes_total, mla_slots as u64);

            // 2. Save TurnPreThink with DeferBlocks (slot_id = 77): block 0 reused, block 1 deferred!
            let key_tip: Vec<u32> = (100..=(100 + fed_tip as u32)).collect();
            tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 77 });
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &src_state,
                        &key_tip,
                        AnchorKind::TurnPreThink,
                        &cancel,
                    )
                    .unwrap()
            );
            assert_eq!(tel.max_vram_owned_blocks(77), Some(2));
            assert_eq!(tel.snapshot().block_writes_total, mla_slots as u64);

            // 3. Simulate warm-skip rewind on src_state: mutate rows >= 256 and DeltaNet to garbage,
            // then restore with skip_blocks = 2 -> zero_loop_step_kv_from_row + tail + DeltaNet only!
            let mut mutated_ring = vec![0xEEu8; ring_bytes_total];
            let mut mutated_rec = vec![0xDDu8; rec_bytes_total];
            rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &mutated_ring)
                .unwrap();
            rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &mutated_rec)
                .unwrap();
            mutated_ring.clear();
            mutated_rec.clear();
            stream.synchronize().unwrap();

            let mut prompt_stripped = key_tip.clone();
            prompt_stripped.extend(9_000..9_016);
            tel.set_restore_skip_blocks(Some(2));
            let warm_n = store
                .restore_loop_step_anchor(
                    &ctx,
                    &stream,
                    &src_state,
                    &prompt_stripped,
                    prompt_stripped.len() - 1,
                )
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(warm_n, key_tip.len());
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, ring_buf, 0, ring_bytes_total, &cancel)
                    .unwrap()
                    .unwrap(),
                tip_ring
            );
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, rec_buf, 0, rec_bytes_total, &cancel)
                    .unwrap()
                    .unwrap(),
                tip_rec
            );
            // Verify rows [260..512) are zeroed and rows [0..260) match tip_k!
            for (slot, exp_k) in tip_k.iter().enumerate() {
                let got = rw
                    .read_device_chunked(
                        &ctx,
                        &stream,
                        src_state.key_buffer(slot).unwrap(),
                        0,
                        plane_bytes,
                        &cancel,
                    )
                    .unwrap()
                    .unwrap();
                if !q8_kv {
                    let valid_bytes = fed_tip * mla_dim * 2;
                    assert_eq!(&got[..valid_bytes], &exp_k[..valid_bytes]);
                    assert!(got[valid_bytes..].iter().all(|&b| b == 0));
                } else {
                    let bl = q8_block_layout_with_planes(1, mla_dim, capacity, 128, true).unwrap();
                    let spec = src_state.visit_spec(slot).unwrap();
                    for b in 0..2 {
                        for slice in bl.slice_ranges(b, 128).unwrap() {
                            let base = if slice.plane_idx == 0 {
                                0
                            } else {
                                spec.k_scales_offset
                            };
                            let off = base + slice.byte_offset;
                            assert_eq!(
                                &got[off..off + slice.byte_len],
                                &exp_k[off..off + slice.byte_len]
                            );
                        }
                    }
                    for slice in bl.slice_ranges(2, 4).unwrap() {
                        let base = if slice.plane_idx == 0 {
                            0
                        } else {
                            spec.k_scales_offset
                        };
                        let off = base + slice.byte_offset;
                        assert_eq!(
                            &got[off..off + slice.byte_len],
                            &exp_k[off..off + slice.byte_len]
                        );
                    }
                }
            }

            // 4. Materialize deferred block 1 from src_state -> spills to Samsung 990 PRO NVMe,
            // clearing vram_owner_slot = None!
            tel.set_save_hint(SaveHint::MaterializeBlocksOnly {
                slot_id: 77,
                max_blocks: 2,
            });
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &src_state,
                        &key_tip,
                        AnchorKind::TurnPreThink,
                        &cancel,
                    )
                    .unwrap()
            );
            assert_eq!(tel.max_vram_owned_blocks(77), None);
            assert!(tel.snapshot().parked_blocks_nvme >= 10);

            // 5. Commit Fork A leaf, then cold NVMe restore Fork B into a fresh State -> promotes
            // key_tip to AnchorKind::Fork and restores byte-exact MLA + 18-layer DeltaNet!
            let mut key_fork_a = key_tip.clone();
            key_fork_a.extend(11_000..11_032);
            assert!(
                store
                    .save_loop_step_anchor(
                        &ctx,
                        &stream,
                        &src_state,
                        &key_fork_a,
                        AnchorKind::TurnPreThink,
                        &cancel,
                    )
                    .unwrap()
            );
            let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
            let mut prompt_fork_b = key_tip.clone();
            prompt_fork_b.extend(22_000..22_032);
            let cold_n = store
                .restore_loop_step_anchor(
                    &ctx,
                    &stream,
                    &cold_state,
                    &prompt_fork_b,
                    prompt_fork_b.len() - 1,
                )
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(cold_n, key_tip.len());
            assert_eq!(tel.snapshot().anchor_hits_fork, 1);
            assert!(tel.snapshot().restore_count_nvme > 0);
            let (c_ring, c_rec) = cold_state.delta_buffers_opt().unwrap();
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, c_ring, 0, ring_bytes_total, &cancel)
                    .unwrap()
                    .unwrap(),
                tip_ring
            );
            assert_eq!(
                rw.read_device_chunked(&ctx, &stream, c_rec, 0, rec_bytes_total, &cancel)
                    .unwrap()
                    .unwrap(),
                tip_rec
            );
            // Cancelled save on ephemeral State must synchronize copy_stream before drop.
            {
                let eph = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
                let cancelled = AtomicBool::new(true);
                let eph_key: Vec<u32> = (500..=(500 + fed_tip as u32)).collect();
                assert!(
                    !store
                        .save_loop_step_anchor(
                            &ctx,
                            &stream,
                            &eph,
                            &eph_key,
                            AnchorKind::TurnPreThink,
                            &cancelled,
                        )
                        .unwrap()
                );
            }

            let _ = root_k;
            store.clear_all_anchors_for_test();
            assert!(store.chunk_refcount.is_empty());
            let _ = std::fs::remove_dir_all(&spill_dir);
        }
    }

    #[test]
    fn causal_namespace_and_session_park_isolate_tenants_and_share_mapped_namespace() {
        let (_base_ns, ident) = test_ns_and_ident();
        let base_spec = CausalNamespaceSpec {
            model_digest: [1u8; 32],
            tokenizer_digest: [2u8; 32],
            adapter_digest: [3u8; 32],
            rope_and_layout_digest: ident.cache_config,
            tenant_scope: [0u8; 32],
        };
        let ns_alpha =
            CausalChunkNamespace::from_spec(&base_spec.with_tenant_scope("tenant:alpha"));
        let ns_beta = CausalChunkNamespace::from_spec(&base_spec.with_tenant_scope("tenant:beta"));
        let ns_shared_a =
            CausalChunkNamespace::from_spec(&base_spec.with_tenant_scope("shared:team"));
        let ns_shared_c =
            CausalChunkNamespace::from_spec(&base_spec.with_tenant_scope("shared:team"));
        assert_ne!(ns_alpha, ns_beta);
        assert_eq!(ns_shared_a, ns_shared_c);

        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 8 * 1024,
            park_budget_bytes: 8 * (blk_bytes as u64 + 64),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(cfg, ns_alpha, ident, 1, 1, 2, 32, true)
            .expect("store")
            .with_namespace_spec(base_spec);
        let cancel = AtomicBool::new(false);
        let k1: Vec<u32> = (1..=129).collect();
        let followup: Vec<u32> = (1..=135).collect();

        // 1. Tenant Alpha saves an anchor + block bytes.
        store.set_tenant_scope(Some("tenant:alpha"));
        assert_eq!(store.active_namespace(), ns_alpha);
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![0x11u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0x12u8; 256]],
                        },
                    ))),
                )
                .unwrap()
        );
        assert_eq!(store.longest_match_len(&followup, followup.len()), k1.len());

        // 2. Tenant Beta must get a complete miss across longest_match_len, telemetry, and restore.
        store.set_tenant_scope(Some("tenant:beta"));
        assert_eq!(store.active_namespace(), ns_beta);
        assert_eq!(store.longest_match_len(&followup, followup.len()), 0);
        assert!(
            store
                .telemetry_arc()
                .best_anchor_meta(&followup, followup.len())
                .is_none()
        );
        assert!(
            store
                .find_and_load_longest(&followup, followup.len())
                .unwrap()
                .is_none()
        );

        // 3. Shared trusted namespace ("shared:team") isolates from Alpha/Beta while allowing two
        //    logically mapped tenants sharing "shared:team" to restore each other's anchors.
        store.set_tenant_scope(Some("shared:team"));
        assert_eq!(store.longest_match_len(&followup, followup.len()), 0);
        assert!(
            store
                .save_anchor_with_blocks(
                    &k1,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![0x33u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0x34u8; 256]],
                        },
                    ))),
                )
                .unwrap()
        );

        // Tenant C mapped to "shared:team" sees and restores the shared anchor + GDN snapshot.
        store.set_tenant_scope(Some("shared:team"));
        assert!(
            store
                .telemetry_arc()
                .best_anchor_meta(&followup, followup.len())
                .is_some()
        );
        let (_, anchor, blocks) = store
            .find_and_load_longest(&followup, followup.len())
            .unwrap()
            .expect("shared trusted namespace anchor hit");
        assert_eq!(anchor.gdn.buffers, vec![vec![0x34u8; 256]]);
        let payloads: Vec<Vec<u8>> = blocks.into_iter().map(|(_, data, _)| data).collect();
        assert_eq!(payloads, vec![vec![0x33u8; blk_bytes]]);
    }

    #[cfg(unix)]
    #[test]
    fn freelist_spill_store_sweeps_unlocked_orphans_and_preserves_locked_live_and_kv_files() {
        use std::os::unix::fs::OpenOptionsExt;

        let dir = temp_nvme_dir("orphan-sweep");
        let orphan = dir.join("fifi-session-park-999999-0.slab");
        let locked_other = dir.join("fifi-session-park-888888-0.slab");
        let kv_meta = dir.join("CACHE.json");
        let kv_lock = dir.join("LOCK");
        std::fs::write(&orphan, b"orphan-crash-data").unwrap();
        std::fs::write(&kv_meta, b"{}").unwrap();
        std::fs::write(&kv_lock, b"").unwrap();

        let held_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&locked_other)
            .unwrap();
        rustix::fs::flock(
            &held_file,
            rustix::fs::FlockOperation::NonBlockingLockExclusive,
        )
        .expect("lock simulated live sibling slab");

        let live_1 = FreelistSpillStore::open(&dir, 4_096, None).unwrap();
        assert!(
            !orphan.exists(),
            "unlocked crash orphan .slab must be swept"
        );
        assert!(
            locked_other.exists(),
            "flock-held live sibling .slab must survive"
        );
        assert!(kv_meta.exists(), "persistent CACHE.json must survive");
        assert!(kv_lock.exists(), "persistent LOCK must survive");
        assert!(live_1.path().exists());

        // A second concurrent live engine instance initializing in the same directory must not
        // unlink the first instance's live slab.
        let live_2 = FreelistSpillStore::open(&dir, 4_096, None).unwrap();
        assert!(live_1.path().exists(), "first live slab must remain");
        assert!(live_2.path().exists(), "second live slab must remain");

        // Concurrent threads racing open() in one directory must preserve every sibling's slab.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let concurrent: Vec<_> = (0..4)
            .map(|_| {
                let d = dir.clone();
                let b = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    FreelistSpillStore::open(&d, 4_096, None).unwrap()
                })
            })
            .collect();
        let stores: Vec<_> = concurrent.into_iter().map(|h| h.join().unwrap()).collect();
        for s in &stores {
            assert!(
                s.path().exists(),
                "concurrent live slab {} was deleted",
                s.path().display()
            );
        }
        drop(stores);
        drop(live_2);
        drop(live_1);
        drop(held_file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Permanent 6-condition effective-runtime regression gate for automatic Honeycomb NVMe
    /// spill activation from `--kv-cache` and shared physical disk quota coordination.
    #[test]
    fn honeycomb_nvme_autowire_six_condition_effective_runtime_regression_gate() {
        let root =
            std::env::temp_dir().join(format!("fifi-hc-autowire-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let kv_dir = root.join("kv-cache");
        std::fs::create_dir_all(&kv_dir).unwrap();

        let (ns, ident) = test_ns_and_ident();
        let make_block_payload = |seed: u8, n: usize| -> Vec<u8> {
            (0..n).map(|i| seed.wrapping_add((i % 251) as u8)).collect()
        };
        let make_store = |cfg: SessionParkConfig| {
            SessionParkStore::new_host(cfg, ns, ident.clone(), 1, 1, 2, 8, false).unwrap()
        };
        let cancel = AtomicBool::new(false);

        // 1 block payload = 1 attend slot * 2 planes (K,V) * 128 tokens * 2 heads * 8 dim * 2 B = 8192 B
        let kv_resolved = crate::family::kv_disk::Resolved {
            dir: kv_dir.clone(),
            quota_bytes: 64 * 1024, // 64 KiB total -> 32 KiB KV disk + 32 KiB Honeycomb (4 blocks)
            host_bytes: None,
        };

        // Condition 1: Clean env + qualified config (--kv-cache enabled, Honeycomb armed,
        // FIFI_HONEYCOMB_NVME_DIR unset) -> derives <kv_cache>/honeycomb-park, opens real
        // FreelistSpillStore, enforces partitioned quota, and actually spills & restores on NVMe.
        {
            let mut cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            cfg.park_budget_bytes = 10 * 1024; // holds 1 block (8192 B) in RAM -> 2nd block spills block 0 to NVMe
            let (adjusted, budget) = cfg
                .apply_kv_cache_nvme_default(None, Some(&kv_resolved), true)
                .unwrap()
                .expect("qualified clean env must auto-wire honeycomb-park + SharedDiskBudget");
            assert_eq!(cfg.nvme_dir, Some(kv_dir.join(HONEYCOMB_PARK_SUBDIR)));
            assert_eq!(adjusted.quota_bytes, 32 * 1024);
            assert_eq!(cfg.nvme_max_bytes, Some(32 * 1024));
            assert!(
                adjusted.quota_bytes + budget.honeycomb_quota_bytes() <= kv_resolved.quota_bytes
            );

            let mut store = make_store(cfg);
            store
                .telemetry
                .attach_shared_disk_budget(Arc::clone(&budget));
            let key: Vec<u32> = (1..=257).collect(); // 2 full 128-tok blocks + 1 pending -> block 0 spills to NVMe
            let block_bytes = store.full_block_bytes;
            let payload0 = make_block_payload(7, block_bytes);
            let payload1 = make_block_payload(19, block_bytes);
            assert!(
                store
                    .save_anchor_with_blocks(
                        &key,
                        AnchorKind::PostDecode,
                        &cancel,
                        |b, _| {
                            Ok(Some(if b == 0 {
                                payload0.clone()
                            } else {
                                payload1.clone()
                            }))
                        },
                        || Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![0x33; 64]]
                            }
                        ))),
                    )
                    .unwrap()
            );
            let cid0 = store.anchors()[0].block_chunks[0];
            assert_eq!(store.block_tier(&cid0), Some(BlockTier::Nvme));
            let has_slab = std::fs::read_dir(kv_dir.join(HONEYCOMB_PARK_SUBDIR))
                .unwrap()
                .filter_map(Result::ok)
                .any(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("fifi-session-park-")
                });
            assert!(
                has_slab,
                "effective runtime must initialize fifi-session-park-*.slab under derived honeycomb-park"
            );
            let prompt: Vec<u32> = (1..=280).collect();
            let mut restored_blocks = Vec::new();
            let restored = store
                .restore_longest_prefix(&prompt, prompt.len() - 1, |_, blocks| {
                    restored_blocks = blocks.to_vec();
                    Ok(blocks
                        .iter()
                        .map(|(t, b, ns)| (*t, b.len() as u64, *ns))
                        .collect())
                })
                .unwrap();
            assert_eq!(restored, key.len());
            assert_eq!(restored_blocks.len(), 2);
            assert_eq!(restored_blocks[0].0, BlockTier::Nvme);
            assert_eq!(restored_blocks[0].1, payload0);
            assert_eq!(restored_blocks[1].1, payload1);
            let snap = store.telemetry.snapshot();
            assert_eq!(snap.restore_count_nvme, 1);
            let sd = snap.shared_disk;
            assert_eq!(sd.total_quota_bytes, 64 * 1024);
            assert_eq!(sd.kv_disk_quota_bytes, 32 * 1024);
            assert_eq!(sd.honeycomb_quota_bytes, 32 * 1024);
            assert!(sd.honeycomb_used_bytes >= block_bytes as u64);
        }

        // Condition 2: Clean env + unqualified config (--kv-cache disabled OR Honeycomb disabled)
        // -> safe fallback with no automatic disk spill and full quota preserved when Honeycomb off.
        {
            let mut no_kv_cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(
                no_kv_cfg
                    .apply_kv_cache_nvme_default(None, None, true)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(no_kv_cfg.nvme_dir, None);
            let store_no_kv = make_store(no_kv_cfg);
            assert!(store_no_kv.nvme.is_none());

            let mut hc_off_cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Off, false),
                Some("off"),
                Some("0"),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            let kv_only_dir = root.join("kv-only");
            std::fs::create_dir_all(&kv_only_dir).unwrap();
            let kv_only = crate::family::kv_disk::Resolved {
                dir: kv_only_dir.clone(),
                quota_bytes: 64 * 1024,
                host_bytes: None,
            };
            assert!(
                hc_off_cfg
                    .apply_kv_cache_nvme_default(None, Some(&kv_only), true)
                    .unwrap()
                    .is_none()
            );
            assert!(!kv_only_dir.join(HONEYCOMB_PARK_SUBDIR).exists());
        }

        // Condition 3: Explicit rollback (FIFI_HONEYCOMB_NVME_DIR=off|none|0|false) -> disables
        // Honeycomb disk spill even with --kv-cache enabled, without creating literal ./off dir.
        for disabled in ["off", "none", "0", "false", " OFF "] {
            let mut cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                Some(disabled),
                None,
                None,
            )
            .unwrap();
            let rollback_kv = root.join(format!("kv-rollback-{}", disabled.trim()));
            std::fs::create_dir_all(&rollback_kv).unwrap();
            let res = crate::family::kv_disk::Resolved {
                dir: rollback_kv.clone(),
                quota_bytes: 64 * 1024,
                host_bytes: None,
            };
            assert!(
                cfg.apply_kv_cache_nvme_default(Some(disabled), Some(&res), true)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(cfg.nvme_dir, None);
            let store = make_store(cfg);
            assert!(store.nvme.is_none());
            assert!(!rollback_kv.join(HONEYCOMB_PARK_SUBDIR).exists());
        }

        // Condition 4: Explicit local path uses specified directory & coordinates shared quota when
        // on the same filesystem; nonlocal storage path is rejected safely before touching disk.
        {
            let explicit_dir = root.join("explicit-nvme");
            let mut cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                Some(explicit_dir.to_str().unwrap()),
                None,
                None,
            )
            .unwrap();
            let (adjusted, budget) = cfg
                .apply_kv_cache_nvme_default(
                    Some(explicit_dir.to_str().unwrap()),
                    Some(&kv_resolved),
                    true,
                )
                .unwrap()
                .expect(
                    "same-filesystem explicit NVMe path must still coordinate SharedDiskBudget",
                );
            assert_eq!(cfg.nvme_dir, Some(explicit_dir.clone()));
            assert!(
                adjusted.quota_bytes + budget.honeycomb_quota_bytes() <= kv_resolved.quota_bytes
            );

            // Nonlocal storage rejection via storage guard: fails closed, no spill file created.
            let mut nonlocal_cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            let err = nonlocal_cfg
                .apply_kv_cache_nvme_default_with_guard(None, Some(&kv_resolved), true, |p| {
                    Err(EngError::BadRequest(format!(
                        "refused nonlocal storage path {}",
                        p.display()
                    )))
                })
                .unwrap_err();
            assert!(err.describe().contains("nonlocal"), "{err:?}");
            assert_eq!(nonlocal_cfg.nvme_dir, None);

            // Real storage_guard::require_local also rejects an unresolvable symlink loop.
            #[cfg(unix)]
            {
                let loop_a = root.join("loop-a");
                let loop_b = root.join("loop-b");
                std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
                std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
                let mut loop_cfg = SessionParkConfig::from_raw_with_options(
                    (SessionParkMode::Auto, true),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                assert!(
                    loop_cfg
                        .apply_kv_cache_nvme_default(
                            Some(loop_a.to_str().unwrap()),
                            Some(&kv_resolved),
                            true
                        )
                        .is_err()
                );
                assert_eq!(loop_cfg.nvme_dir, None);
            }
        }

        // Condition 5: Malformed overrides fail closed cleanly.
        assert!(
            SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                Some("not-a-number"),
                None,
            )
            .is_err()
        );
        assert!(
            SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                Some("0"),
                None,
            )
            .is_err()
        );
        assert!(
            SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                Some("invalid-mode"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .is_err()
        );

        // Condition 6: Combined qualified defaults (R5 Auto + --kv-cache + shared quota
        // enforcement + contention telemetry across both tiers).
        {
            let combined_dir = root.join("combined-kv");
            std::fs::create_dir_all(&combined_dir).unwrap();
            let combined_res = crate::family::kv_disk::Resolved {
                dir: combined_dir.clone(),
                quota_bytes: 32 * 1024, // 16 KiB KV disk + 16 KiB Honeycomb (= 2 blocks of 8 KiB)
                host_bytes: None,
            };
            let mut cfg = SessionParkConfig::from_raw_with_options(
                (SessionParkMode::Auto, true),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            cfg.max_entries = 2; // caps live anchors so older spilled blocks unpin and trigger NVMe LRU eviction
            cfg.park_budget_bytes = 10 * 1024; // holds 1 block in RAM so 4 unique blocks spill 3 onto the 2-block NVMe slice
            let (adjusted, budget) = cfg
                .apply_kv_cache_nvme_default(None, Some(&combined_res), true)
                .unwrap()
                .unwrap();
            let mut store = make_store(cfg);
            store
                .telemetry
                .attach_shared_disk_budget(Arc::clone(&budget));
            let block_bytes = store.full_block_bytes;
            // Write 4 distinct PostDecode anchors -> 1 in RAM + 3 spilled to 2-block NVMe slice -> forces eviction contention.
            for idx in 0u32..4 {
                let toks: Vec<u32> = ((idx * 1000)..(idx * 1000 + 129)).collect();
                let payload = make_block_payload(idx as u8 + 10, block_bytes);
                assert!(
                    store
                        .save_anchor_with_blocks(
                            &toks,
                            AnchorKind::PostDecode,
                            &cancel,
                            |_, _| Ok(Some(payload.clone())),
                            || Ok(Some((
                                Vec::new(),
                                GdnSnapshot {
                                    buffers: vec![vec![idx as u8; 64]]
                                }
                            ))),
                        )
                        .unwrap()
                );
            }
            // Simulate concurrent standard KV disk usage & eviction on the same SharedDiskBudget.
            budget.set_kv_disk_state(12 * 1024, 2);
            let sd = store.telemetry.snapshot().shared_disk;
            assert_eq!(sd.total_quota_bytes, 32 * 1024);
            assert_eq!(sd.kv_disk_quota_bytes, adjusted.quota_bytes);
            assert_eq!(sd.kv_disk_used_bytes, 12 * 1024);
            assert!(sd.honeycomb_used_bytes <= sd.honeycomb_quota_bytes);
            assert!(
                sd.kv_disk_used_bytes + sd.honeycomb_used_bytes <= sd.total_quota_bytes,
                "combined live usage must stay within shared physical quota: {sd:?}"
            );
            assert!(
                sd.contention_events >= 3,
                "expected combined contention from KV disk (2) + Honeycomb eviction (>=1): {sd:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Separate regression test verifying safe refusal when the shared NVMe slice is legitimately
    /// full of pinned blocks (zero corruption of live anchors, physical usage strictly bounded)
    /// and crash-recovery cleanup of orphaned `fifi-session-park-<dead-pid>-*.slab` files.
    #[test]
    fn honeycomb_nvme_pinned_quota_exhaustion_and_orphan_slab_recovery() {
        let root =
            std::env::temp_dir().join(format!("fifi-hc-pinned-exhaustion-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let kv_dir = root.join("kv-cache");
        let hc_dir = kv_dir.join(HONEYCOMB_PARK_SUBDIR);
        std::fs::create_dir_all(&hc_dir).unwrap();

        // Seed an unlocked orphan slab to verify startup crash recovery reclaims it cleanly.
        #[cfg(unix)]
        let orphan_slab = hc_dir.join("fifi-session-park-4194300-999.slab");
        #[cfg(unix)]
        {
            std::fs::write(&orphan_slab, b"orphan").unwrap();
        }

        let (ns, ident) = test_ns_and_ident();
        let kv_resolved = crate::family::kv_disk::Resolved {
            dir: kv_dir.clone(),
            quota_bytes: 32 * 1024, // 16 KiB KV disk + 16 KiB Honeycomb (= 2 blocks of 8,192 B)
            host_bytes: None,
        };
        let mut cfg = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Auto, true),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        cfg.max_entries = 8; // keep all saved anchors live so every spilled block remains pinned
        cfg.park_budget_bytes = 10 * 1024; // 1 block in RAM + 2 blocks on NVMe = 3 total slots
        let (_adjusted, budget) = cfg
            .apply_kv_cache_nvme_default(None, Some(&kv_resolved), true)
            .unwrap()
            .unwrap();
        let mut store = SessionParkStore::new_host(cfg, ns, ident, 1, 1, 2, 8, false).unwrap();
        store
            .telemetry
            .attach_shared_disk_budget(Arc::clone(&budget));

        #[cfg(unix)]
        {
            assert!(
                !orphan_slab.exists(),
                "startup must reclaim unlocked orphaned slab files left by crashed processes"
            );
        }

        let cancel = AtomicBool::new(false);
        let block_bytes = store.full_block_bytes;
        let payload_for = |idx: u32| -> Vec<u8> {
            (0..block_bytes)
                .map(|i| (idx as u8).wrapping_mul(17).wrapping_add((i % 251) as u8))
                .collect()
        };

        // Anchors 0, 1, 2 fill 2 pinned NVMe blocks + 1 RAM block cleanly.
        for idx in 0u32..3 {
            let toks: Vec<u32> = ((idx * 1000)..(idx * 1000 + 129)).collect();
            let payload = payload_for(idx);
            assert!(
                store
                    .save_anchor_with_blocks(
                        &toks,
                        AnchorKind::Fork,
                        &cancel,
                        |_, _| Ok(Some(payload.clone())),
                        || Ok(Some((
                            Vec::new(),
                            GdnSnapshot {
                                buffers: vec![vec![idx as u8; 64]]
                            }
                        ))),
                    )
                    .unwrap()
            );
        }

        // Anchor 3 tries to spill a 3rd pinned block into the 2-block NVMe slice -> safe refusal.
        let toks3: Vec<u32> = (3000..3129).collect();
        let payload3 = payload_for(3);
        let err = store
            .save_anchor_with_blocks(
                &toks3,
                AnchorKind::Fork,
                &cancel,
                |_, _| Ok(Some(payload3.clone())),
                || {
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![3u8; 64]],
                        },
                    )))
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, EngError::MemoryPlan(_)),
            "expected MemoryPlan refusal under genuine pinned quota exhaustion, got {err:?}"
        );

        let sd = store.telemetry.snapshot().shared_disk;
        assert!(
            sd.honeycomb_used_bytes <= sd.honeycomb_quota_bytes,
            "physical Honeycomb usage must stay bounded on pinned exhaustion: {sd:?}"
        );

        // Every previously pinned anchor must still restore bit-for-bit intact after the refusal.
        for idx in 0u32..3 {
            let prompt: Vec<u32> = ((idx * 1000)..(idx * 1000 + 140)).collect();
            let mut got = Vec::new();
            let restored = store
                .restore_longest_prefix(&prompt, prompt.len() - 1, |_, blocks| {
                    got = blocks[0].1.clone();
                    Ok(blocks
                        .iter()
                        .map(|(t, b, ns)| (*t, b.len() as u64, *ns))
                        .collect())
                })
                .unwrap();
            assert_eq!(restored, 129);
            assert_eq!(got, payload_for(idx));
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn step_state_namespace_separates_kv_transforms() {
        use crate::family::kv_format::{
            KvBasis, KvSignPolicy, KvSinkPolicy, KvStoredRepr, KvTransformMeta,
        };
        use crate::family::step::layout::PositionEncoding;
        use crate::tokenizer::TokenizerIdentity;
        use crate::weights::GgufHeader;

        let mut hdr_bytes = [0u8; 24];
        hdr_bytes[..4].copy_from_slice(b"GGUF");
        hdr_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        let header = GgufHeader::parse(&mut &hdr_bytes[..], hdr_bytes.len() as u64, 1024)
            .expect("parse minimal GGUF header");
        let text_ident = TokenizerIdentity {
            tokenizer_json: [0x11; 32],
            tokenizer_config_json: [0x22; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x44; 32],
        };
        let pos_enc = PositionEncoding::rotary(64, 10_000.0, 1.0, 4096, [0, 0, 0], None);

        let custom_salt = KvTransformMeta {
            basis: KvBasis::SylvesterFwht256,
            sign: KvSignPolicy::SplitMix64LayerV1 { salt: 0xdead_beef },
            sink: KvSinkPolicy::None,
            repr: KvStoredRepr::Native,
        };
        let make = |tx: KvTransformMeta| {
            namespace_for_step_state(
                &header,
                &text_ident,
                &pos_enc,
                (10, 30, 2, 256),
                (true, false),
                tx,
                128,
                7,
            )
        };
        let (spec_none, ns_none, id_none) = make(KvTransformMeta::NONE);
        let (spec_rot, ns_rot, id_rot) = make(KvTransformMeta::FWHT_Q8_D256);
        let (_, ns_rot_repeat, id_rot_repeat) = make(KvTransformMeta::FWHT_Q8_D256);
        let (_, ns_salt, id_salt) = make(custom_salt);
        let (_, ns_carrier, _) = make(KvTransformMeta::RESEARCH_Q4_SYM_DH256);

        assert_eq!(ns_rot, ns_rot_repeat);
        assert_eq!(id_rot.cache_config, id_rot_repeat.cache_config);
        assert_ne!(ns_none, ns_rot);
        assert_ne!(
            spec_none.rope_and_layout_digest,
            spec_rot.rope_and_layout_digest
        );
        assert_ne!(id_none.cache_config, id_rot.cache_config);
        assert_ne!(ns_rot, ns_salt);
        assert_ne!(id_rot.cache_config, id_salt.cache_config);
        assert_ne!(ns_rot, ns_carrier);
    }
}
