//! Session-pool-independent idle-session parking, block-deduplicated KV storage, and budgeted
//! semantic GDN anchors.
//!
//! Host builds compile and test [`SessionParkConfig`], [`FreelistSpillStore`],
//! [`SessionParkStore`], [`SessionParkTelemetry`], and [`TierThroughputEstimator`]. Under
//! `native-cuda`, bounded ping-pong pinned staging transfers missing 128-token KV blocks and tail
//! KV rows between GPU device memory and the tiered host/peer/NVMe store. It also transfers exact
//! byte-for-byte DeltaNet/conv buffers.

#![cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "CUDA session parking hosts construct and drive SessionParkStore under native-cuda"
    )
)]

use std::collections::{HashMap, HashSet};
#[cfg(unix)]
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::EngError;
#[cfg(unix)]
use crate::family::expert_bank::host_tier::{
    AlignedIoBuffer, DirectIoFallbackReason, align_up_checked_usize, open_slab_direct_rw,
    query_file_footprint,
};
use crate::family::expert_bank::host_tier::{
    DirectIoEnvOverride, DirectIoProbeReport, DirectIoRequest, HONEYCOMB_NVME_DIRECT_IO_VAR,
    HoneycombDirectIoPolicyInput, SlabPhysicalAccounting, direct_io_env_override_from_env,
    resolve_direct_io_request_with_policy,
};
use crate::family::kv_disk::cost_model::{
    OverlapBackend, OverlapContext, PayloadSizeBucket, ReadDistributionTracker, RestoreAction,
    RestorePipelineMode, ShadowAuditCounters, StorageAccessPattern, StorageDeviceProfile,
    StorageWorkloadLoad, estimate_restore_cost, shadow_observe_restore,
};
use crate::family::kv_disk::{
    DiskReaderFence, DiskReservationErr, DiskWriteReservation, HONEYCOMB_PARK_SUBDIR,
    HONEYCOMB_SLAB_PREFIX, SharedDiskBudget, SharedDiskResource, SharedDiskTier,
};
use crate::family::kv_format::{KvFormat, KvRowShape};
#[cfg(feature = "native-cuda")]
use crate::family::mem::resource_cost::TransferFlightGuard;
use crate::family::mem::resource_cost::{
    ContentionState, ResourceCostEstimator, SharedResourceCost, TransferChannel,
};
#[cfg(any(feature = "native-cuda", test))]
use crate::family::parking::{PARK_FORMAT_VERSION, ParkProfile};
use crate::family::parking::{ParkIdentity, ParkKey, ParkStore, ParkedPayload};
use crate::family::step::chunk_identity::{
    CausalChunkNamespace, CausalNamespaceSpec, RollingPrefixChain, SequenceAtom,
    advance_recurrent_basis, gdn_zero_basis,
};
#[cfg(any(feature = "native-cuda", test))]
use crate::family::step::chunk_identity::{
    RopeAndLayoutSpec, opaque_model_digest, park_template_digest, step_text_digests,
};
use crate::family::step::dormant_stage::{BlockPlaneLayout, ChunkId, FreeSlotPool};
use crate::family::step::layout::RecurrentKind as StepRecurrentKind;
use crate::family::step::peer_tier::PeerTierConfig;
use crate::family::step::snapshot::SnapshotShape;

#[cfg(feature = "native-cuda")]
use crate::family::decode_step::state_layout::{KvPool, StateLayout};
#[cfg(feature = "native-cuda")]
use crate::family::session::PrefixIdentity;
#[cfg(any(feature = "native-cuda", test))]
use crate::family::step::chunk_identity::gguf_model_and_tokenizer_digests;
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
const MAX_D2H_RECYCLE_BLOCKS: usize = 64;
const MAX_D2H_RECYCLE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RECYCLED_READ_RUN_BUFS: usize = 16;
const MAX_READ_RECYCLE_BYTES: usize = 32 * 1024 * 1024;
#[cfg(unix)]
const SPILL_WRITER_QUEUE_CAP: usize = 256;

fn push_d2h_block_buf(
    pool: &mut Vec<Vec<u8>>,
    pool_bytes: &mut usize,
    buf: Vec<u8>,
) -> Option<Vec<u8>> {
    let cap = buf.capacity();
    if cap == 0 || buf.is_empty() || pool.len() >= MAX_D2H_RECYCLE_BLOCKS {
        return Some(buf);
    }
    let Some(next) = pool_bytes.checked_add(cap) else {
        return Some(buf);
    };
    if next > MAX_D2H_RECYCLE_BYTES {
        return Some(buf);
    }
    *pool_bytes = next;
    pool.push(buf);
    None
}

pub(crate) fn push_read_recycle_buf(pool: &mut Vec<Vec<u8>>, buf: Vec<u8>) -> Option<Vec<u8>> {
    if buf.is_empty() || pool.len() >= MAX_RECYCLED_READ_RUN_BUFS {
        return Some(buf);
    }
    let used: usize = pool
        .iter()
        .fold(0usize, |acc, b| acc.saturating_add(b.capacity()));
    let Some(next) = used.checked_add(buf.capacity()) else {
        return Some(buf);
    };
    if next > MAX_READ_RECYCLE_BYTES {
        return Some(buf);
    }
    pool.push(buf);
    None
}

pub(crate) fn pop_best_fit_read_buf(pool: &mut Vec<Vec<u8>>, need_len: usize) -> Option<Vec<u8>> {
    if pool.is_empty() {
        return None;
    }
    let best_fit = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.len() >= need_len)
        .min_by_key(|(_, b)| b.len())
        .map(|(i, _)| i);
    let idx = best_fit.or_else(|| {
        pool.iter()
            .enumerate()
            .max_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
    })?;
    Some(pool.swap_remove(idx))
}
const DEFAULT_PEER_BPS: f64 = 20.0e9;
const DEFAULT_HOST_RAM_BPS: f64 = 18.0e9;
const DEFAULT_NVME_BPS: f64 = 3.0e9;
const EWMA_ALPHA: f64 = 0.25;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("session_park: {}", detail.into()))
}

fn parse_bool_str(name: &str, raw: Option<&str>, default: bool) -> Result<bool, EngError> {
    crate::env_switch::parse_bool_with_default(name, raw, default, false).map_err(bad_request)
}

fn parse_env_opt(name: &str) -> Result<Option<String>, EngError> {
    crate::env_switch::read_env_opt(name, std::env::var(name)).map_err(bad_request)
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
    /// Speculative intermediate `Periodic`/`Block` checkpoint saved before reuse is proven.
    /// Evicted before sole surviving `TurnPreThink`/`PostDecode` anchors and promoted to
    /// [`Self::Fork`] on its first restore hit or diverging sibling.
    Block,
}

impl AnchorKind {
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "used by CUDA mixed-visit session park helpers")
    )]
    pub(crate) fn for_save_kind(
        kind: crate::family::session::SaveKind,
        semantic_anchors: bool,
    ) -> Self {
        use crate::family::session::SaveKind;
        match kind {
            SaveKind::Root => Self::Root,
            SaveKind::Block | SaveKind::Periodic => Self::Fork,
            SaveKind::Tip => {
                if semantic_anchors {
                    Self::TurnPreThink
                } else {
                    Self::PostDecode
                }
            }
        }
    }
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

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Eager => "eager",
        }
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
    if let Some(flag) = crate::env_switch::parse_bool_word(trimmed, false) {
        Ok(if flag {
            SessionParkMode::Eager
        } else {
            SessionParkMode::Off
        })
    } else if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("pressure") {
        Ok(SessionParkMode::Auto)
    } else if trimmed.eq_ignore_ascii_case("eager") {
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
    /// Unset or empty: eligible to auto-derive `<kv_cache_dir>/honeycomb-park` with `--kv-cache`
    /// enabled and Honeycomb armed.
    Unset,
    /// Explicitly disabled (`off`, `none`, `0`, `false`): disables Honeycomb disk spill even with
    /// `--kv-cache` enabled.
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

/// Returns `true` for `a` and `b` resolving to the same underlying filesystem device (checking the
/// nearest existing ancestor for a subdirectory not yet created). Used so an explicit
/// `FIFI_HONEYCOMB_NVME_DIR` on the same drive as `--kv-cache` shares physical quota and contention
/// accounting. That sharing avoids double-claiming the same disk capacity.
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

impl SessionParkConfig {
    /// Resolves Honeycomb NVMe spill directory and shared physical disk quota against an optional
    /// resolved `--kv-cache` configuration (`kv_cache`) and `FIFI_HONEYCOMB_NVME_DIR` override:
    ///
    /// - Honeycomb disabled (`!self.any_armed()`): no Honeycomb disk
    ///   initialization (`kv_cache` keeps 100% quota).
    /// - `FIFI_HONEYCOMB_NVME_DIR=off|none|0|false`: disables Honeycomb disk spill
    ///   (`kv_cache` keeps 100% quota).
    /// - Explicit `FIFI_HONEYCOMB_NVME_DIR=<path>`: checks local storage via
    ///   `storage_guard::require_local`. On the same physical filesystem as an
    ///   enabled `--kv-cache`, coordinates capacity limits and contention
    ///   accounting via a shared [`crate::family::kv_disk::SharedDiskBudget`].
    /// - `--kv-cache` enabled & `FIFI_HONEYCOMB_NVME_DIR` unset: checks local
    ///   storage via `storage_guard::require_local`, derives
    ///   `<kv_cache.dir>/honeycomb-park`, and partitions `kv_cache.quota_bytes`
    ///   into a non-overlapping [`crate::family::kv_disk::SharedDiskBudget`].
    /// - `--kv-cache` disabled & `FIFI_HONEYCOMB_NVME_DIR` unset: no automatic
    ///   disk spill.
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
                    if resolved.dir.exists() {
                        budget.attach_local_storage_backing_if_unset(
                            &resolved.dir,
                            crate::family::kv_disk::MIN_FREE_RESERVE,
                        )?;
                    }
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
                if resolved.dir.exists() {
                    budget.attach_local_storage_backing_if_unset(
                        &resolved.dir,
                        crate::family::kv_disk::MIN_FREE_RESERVE,
                    )?;
                }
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
    /// Serve pressure demotion of idle KV to the host tier while parking and semantic anchors
    /// are off. The store then exists only so admission pressure has somewhere to demote to.
    pub(crate) pressure_demote: bool,
    pub(crate) max_entries: usize,
    pub(crate) max_anchors_per_lineage: usize,
    pub(crate) gdn_budget_bytes: u64,
    pub(crate) park_budget_bytes: u64,
    pub(crate) nvme_dir: Option<PathBuf>,
    pub(crate) nvme_max_bytes: Option<u64>,
    pub(crate) nvme_direct_io: DirectIoRequest,
    pub(crate) spill_live_only: bool,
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
            pressure_demote: true,
            max_entries: DEFAULT_ANCHOR_MAX_ENTRIES,
            max_anchors_per_lineage: DEFAULT_MAX_ANCHORS_PER_LINEAGE,
            gdn_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_MIB * 1024 * 1024,
            park_budget_bytes: DEFAULT_PARK_BUDGET_MIB * 1024 * 1024,
            nvme_dir: None,
            nvme_max_bytes: None,
            nvme_direct_io: DirectIoRequest::DefaultOff,
            spill_live_only: false,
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
    slots: (usize, usize),
    heads: (usize, usize, usize),
) -> bool {
    let (delta_slots, attend_slots) = slots;
    let (heads_q, heads_kv, head_dim) = heads;
    delta_slots > 0 && attend_slots > 0 && heads_q == 16 && heads_kv == 2 && head_dim == 256
}

/// Environment variable that controls Honeycomb GPU Copy-on-Write physical KV8 block sharing on
/// supported paged attention pools.
///
/// Uses tri-state activation (`env_override.unwrap_or(qualified_default)`). Enabled automatically
/// on qualified compute capabilities with paged `WideAttention` active
/// (`is_honeycomb_gpu_cow_qualified_cc`). Retains `0`/`off`/`false` as an unconditional rollback
/// override and `1`/`on`/`true` as explicit opt-in on unqualified devices.
pub(crate) const GPU_COW_VAR: &str = "FIFI_HONEYCOMB_GPU_COW";

/// Compute capabilities where Honeycomb GPU CoW KV8 with compile-time paged `WideAttention` has
/// passed live qualification plus zero-env-var auto-activation and `=0` rollback verification:
/// - Ampere SM86 (`(8, 6)`): full multi-context four-arm, partial-block CoW, mid-flight cancel,
///   mixed prefill/decode stress, and live unset/`=0` rollback verification.
/// - Ada SM89 (`(8, 9)`): four-arm recovery, 0-ULP E2E, Compute Sanitizer memcheck/synccheck/
///   racecheck clean, baseline parity, and live unset/`=0` rollback verification.
///
/// Unqualified devices (such as Volta SM72 integrated fallback) remain opt-in.
pub(crate) fn is_honeycomb_gpu_cow_qualified_cc(cc: (u32, u32)) -> bool {
    matches!(cc, (8, 6) | (8, 9))
}

pub(crate) fn gpu_cow_armed_from_with_default(
    raw: Option<&str>,
    qualified_default: bool,
) -> Result<bool, EngError> {
    match raw {
        None => Ok(qualified_default),
        Some(v) => crate::env_switch::parse_bool_word(v, false).ok_or_else(|| {
            EngError::BadRequest(format!(
                "honeycomb gpu cow kv: {GPU_COW_VAR} accepts 1, true, on, 0, false or off; got {v:?}"
            ))
        }),
    }
}

pub(crate) fn gpu_cow_wanted_with_default(qualified_default: bool) -> Result<bool, EngError> {
    gpu_cow_armed_from_with_default(
        std::env::var("FIFI_HONEYCOMB_GPU_COW").ok().as_deref(),
        qualified_default,
    )
}

/// Minimum host store budget above the OS memory floor required to arm automatic Honeycomb
/// session parking without encroaching on OS headroom (`DEFAULT_GDN_ANCHOR_BUDGET_MIB` + 256 MiB).
pub(crate) const MIN_AUTO_PARK_HOST_BYTES: u64 =
    (DEFAULT_GDN_ANCHOR_BUDGET_MIB + 256) * 1024 * 1024;

/// Minimum host park budget retained after elastic host-memory clamping shrinks an unset default
/// park store on smaller-RAM discrete hosts.
const MIN_CLAMPED_PARK_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Hardware and physical-memory admission inputs for automatic Honeycomb session parking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AutoParkAdmissionInput {
    pub(crate) geometry_qualified: bool,
    pub(crate) is_ampere: bool,
    pub(crate) is_integrated: bool,
    pub(crate) pooled_funded: bool,
    /// Available host store budget above the OS floor (`None` for unreadable host memory).
    pub(crate) host_budget_bytes: Option<u64>,
}

/// Combines static store headroom (`MemTotal - os_floor - RSS`, clamped by cgroup) with live
/// [`crate::family::mem::entry_room_bytes`]. That helper uses `HostFacts::payload_spare`,
/// which also accounts for live `MemAvailable` pressure
/// and `HostLedger::others_promised_bytes()`. Thus automatic Honeycomb parking budgets respect
/// both RSS and concurrent multi-process host commitments.
pub(crate) fn combine_host_budgets(
    store_budget: Option<u64>,
    live_room: Option<u64>,
) -> Option<u64> {
    match (store_budget, live_room) {
        (Some(store), Some(room)) => Some(store.min(room)),
        (store, room) => store.or(room),
    }
}

/// Authoritative physical host-RAM budget available to Honeycomb parking above the OS floor,
/// cgroup limits, and `HostLedger` commitments of other active `fifisrv` loads.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn honeycomb_host_budget_bytes() -> Option<u64> {
    let store_budget =
        crate::family::mem::host_store_budget(crate::family::mem::process_resident_bytes());
    let live_room = crate::family::mem::entry_room_bytes("honeycomb park");
    combine_host_budgets(store_budget, live_room)
}

/// Applies the physical host-RAM headroom floor (`MIN_AUTO_PARK_HOST_BYTES`) to an automatic
/// default [`SessionParkMode`] across any `StepState` or mixed-device consumer. Explicit
/// `FIFI_HONEYCOMB_SESSION_PARK` overrides continue to be evaluated independently afterward.
pub(crate) fn admit_default_park_mode_for_host(
    default_mode: SessionParkMode,
    host_budget_bytes: Option<u64>,
) -> SessionParkMode {
    if !default_mode.is_armed() {
        return default_mode;
    }
    let host_ok = host_budget_bytes.is_none_or(|budget| budget >= MIN_AUTO_PARK_HOST_BYTES);
    if host_ok {
        default_mode
    } else {
        DEFAULT_ENV_PARK_MODE
    }
}

/// Elastically clamps an unset default host park budget (`FIFI_HONEYCOMB_PARK_BUDGET_MIB` unset)
/// against `host_budget_bytes` while leaving explicit operator MiB budgets intact.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
fn apply_elastic_host_park_budget(
    cfg: &mut SessionParkConfig,
    host_budget_bytes: Option<u64>,
) -> Result<(), EngError> {
    if parse_env_opt("FIFI_HONEYCOMB_PARK_BUDGET_MIB")?.is_none() {
        cfg.park_budget_bytes = clamp_default_park_budget_to_host(
            cfg.park_budget_bytes,
            cfg.gdn_budget_bytes,
            host_budget_bytes,
        );
    }
    Ok(())
}

/// Resolves the default `FIFI_HONEYCOMB_SESSION_PARK` mode from structural geometry, discrete
/// Ampere+ hardware, authoritative VRAM-funded multi-session concurrency, and physical host-RAM
/// headroom (without imposing another family's total-VRAM threshold).
pub(crate) fn auto_park_admitted_mode(input: AutoParkAdmissionInput) -> SessionParkMode {
    if input.geometry_qualified && input.is_ampere && !input.is_integrated && input.pooled_funded {
        admit_default_park_mode_for_host(SessionParkMode::Auto, input.host_budget_bytes)
    } else {
        DEFAULT_ENV_PARK_MODE
    }
}

impl AutoParkAdmissionInput {
    /// Emits a shared [`crate::family::plan_decision::PlanDecision`] row documenting how
    /// Honeycomb session parking (`FIFI_HONEYCOMB_SESSION_PARK`) resolved its effective mode,
    /// provenance, and elastic host-RAM budget.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn plan_decision(
        self,
        effective_mode: SessionParkMode,
        explicit_env: bool,
        park_budget_bytes: u64,
        gdn_budget_bytes: u64,
    ) -> crate::family::plan_decision::PlanDecision {
        use crate::family::plan_decision::{
            PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
        };
        let mode_label = match effective_mode {
            SessionParkMode::Off => "off",
            SessionParkMode::Auto => "auto",
            SessionParkMode::Eager => "eager",
        };
        let default_mode = auto_park_admitted_mode(self);
        let default_label = match default_mode {
            SessionParkMode::Off => "off",
            SessionParkMode::Auto => "auto",
            SessionParkMode::Eager => "eager",
        };
        let host_mib = self
            .host_budget_bytes
            .map(|b| b / (1024 * 1024))
            .map_or_else(|| "unknown".to_owned(), |m| format!("{m} MiB"));
        let mut alternatives = Vec::new();
        if explicit_env && effective_mode != default_mode {
            alternatives.push(PlanAlternative {
                option: format!("default ({default_label})"),
                verdict: "fits".to_owned(),
                reason: format!(
                    "overridden by FIFI_HONEYCOMB_SESSION_PARK (ampere={}, integrated={}, pooled_funded={}, host_budget={host_mib})",
                    self.is_ampere, self.is_integrated, self.pooled_funded
                ),
            });
        } else if !default_mode.is_armed() {
            alternatives.push(PlanAlternative {
                option: "auto".to_owned(),
                verdict: "does not fit".to_owned(),
                reason: format!(
                    "requires qualified geometry, discrete Ampere+, funded pooled concurrency, and >= {} MiB host budget (geometry={}, ampere={}, integrated={}, pooled_funded={}, host_budget={host_mib})",
                    MIN_AUTO_PARK_HOST_BYTES / (1024 * 1024),
                    self.geometry_qualified,
                    self.is_ampere,
                    self.is_integrated,
                    self.pooled_funded,
                ),
            });
        }
        PlanDecision {
            name: "honeycomb.session_park".to_owned(),
            chosen: if effective_mode.is_armed() {
                format!(
                    "{mode_label} (park={} MiB, anchors={} MiB, host_budget={host_mib})",
                    park_budget_bytes / (1024 * 1024),
                    gdn_budget_bytes / (1024 * 1024),
                )
            } else {
                format!("{mode_label} (host_budget={host_mib})")
            },
            alternatives,
            fixed_at: PlanFixity::Load,
            scope: PlanScope::Device,
            source: if explicit_env {
                PlanSource::Env
            } else {
                PlanSource::Default
            },
            env: explicit_env.then(|| "FIFI_HONEYCOMB_SESSION_PARK".to_owned()),
            numerics: PlanNumerics::BitIdentical,
            vram_bytes: Some(0),
            tuning_ms: None,
        }
    }
}

/// Elastically clamps an unset default host park budget. Thus automatic parking stays inside the
/// host's physical-memory budget above the OS floor, preserving the full default on roomy hosts.
pub(crate) fn clamp_default_park_budget_to_host(
    default_park_bytes: u64,
    gdn_budget_bytes: u64,
    host_budget_bytes: Option<u64>,
) -> u64 {
    let Some(host_budget) = host_budget_bytes else {
        return default_park_bytes;
    };
    let available = host_budget
        .saturating_sub(gdn_budget_bytes)
        .max(MIN_CLAMPED_PARK_BUDGET_BYTES);
    default_park_bytes.min(available)
}

/// Returns `true` for host RAM headroom (`host_budget_bytes`) above the OS floor, cgroup limit,
/// and peer `HostLedger` commitments constrained relative to `nvme_max_bytes`. Thus bypassing OS
/// page-cache double-buffering protects host RAM. Spacious hosts retain buffered I/O (measured
/// 2.78x faster warm restores on Qwen3.6 RTX 3090).
pub(crate) fn honeycomb_nvme_direct_io_pressured(
    host_budget_bytes: Option<u64>,
    nvme_max_bytes: Option<u64>,
) -> bool {
    let Some(host_budget) = host_budget_bytes else {
        return false;
    };
    let spill_working_set = nvme_max_bytes.unwrap_or(MIN_AUTO_PARK_HOST_BYTES);
    host_budget
        < spill_working_set
            .saturating_mul(2)
            .max(4 * 1024 * 1024 * 1024)
}

/// Resolves `FIFI_HONEYCOMB_NVME_DIRECT_IO` via [`HoneycombDirectIoPolicyInput`] using live
/// `HostFacts`/`HostLedger` headroom against NVMe spill capacity, returning the effective
/// [`DirectIoRequest`] and its [`crate::family::plan_decision::PlanDecision`].
///
/// Keeps `promotion_qualified: false` (default-off) pending shared concurrent-prefix host
/// deduplication and forced cgroup host-memory-pressure qualification.
fn current_device_is_integrated() -> bool {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    {
        crate::kernels::cuda::device_is_integrated().unwrap_or(true)
    }
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    {
        true
    }
}

pub(crate) fn resolve_honeycomb_direct_io_decision_from_override(
    override_state: DirectIoEnvOverride,
    host_budget_bytes: Option<u64>,
    nvme_dir_present: bool,
    nvme_max_bytes: Option<u64>,
    is_integrated: bool,
) -> Result<(DirectIoRequest, crate::family::plan_decision::PlanDecision), EngError> {
    use crate::family::plan_decision::{
        PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
    };
    let pressured = honeycomb_nvme_direct_io_pressured(host_budget_bytes, nvme_max_bytes);
    let policy = HoneycombDirectIoPolicyInput {
        hardware_qualified: !is_integrated && nvme_dir_present,
        host_pressure_or_nvme_spill: pressured,
        promotion_qualified: false,
    };
    let req = match override_state {
        DirectIoEnvOverride::ForceDirect => DirectIoRequest::OptIn,
        DirectIoEnvOverride::ForceBuffered => DirectIoRequest::ForceBuffered,
        DirectIoEnvOverride::Auto => resolve_direct_io_request_with_policy(None, policy)?,
    };
    let default_req = resolve_direct_io_request_with_policy(None, policy)?;
    let explicit_env = override_state != DirectIoEnvOverride::Auto;
    let host_mib = host_budget_bytes
        .map(|b| b / (1024 * 1024))
        .map_or_else(|| "unknown".to_owned(), |m| format!("{m} MiB"));
    let req_label = |r: DirectIoRequest| match r {
        DirectIoRequest::OptIn => "on (direct_io)",
        DirectIoRequest::ForceBuffered => "off (forced buffered rollback)",
        DirectIoRequest::DefaultOff => "off (buffered default)",
    };
    let mut alternatives = Vec::new();
    if explicit_env && req != default_req {
        alternatives.push(PlanAlternative {
            option: req_label(default_req).to_owned(),
            verdict: "fits".to_owned(),
            reason: format!(
                "overridden by {HONEYCOMB_NVME_DIRECT_IO_VAR} (host_budget={host_mib}, pressured={pressured}, integrated={is_integrated}, promotion_qualified={})",
                policy.promotion_qualified
            ),
        });
    } else if !policy.auto_direct_eligible() {
        alternatives.push(PlanAlternative {
            option: "on (direct_io)".to_owned(),
            verdict: "does not fit".to_owned(),
            reason: format!(
                "requires promotion qualification, discrete host pressure/cold spill, and direct-IO path (promotion_qualified={}, hardware_qualified={}, pressured={pressured}, host_budget={host_mib})",
                policy.promotion_qualified, policy.hardware_qualified
            ),
        });
    }
    let decision = PlanDecision {
        name: "honeycomb.nvme_direct_io".to_owned(),
        chosen: format!(
            "{} (host_budget={host_mib}, pressured={pressured})",
            req_label(req)
        ),
        alternatives,
        fixed_at: PlanFixity::Load,
        scope: PlanScope::Device,
        source: if explicit_env {
            PlanSource::Env
        } else {
            PlanSource::Default
        },
        env: explicit_env.then(|| HONEYCOMB_NVME_DIRECT_IO_VAR.to_owned()),
        numerics: PlanNumerics::BitIdentical,
        vram_bytes: Some(0),
        tuning_ms: None,
    };
    Ok((req, decision))
}

/// Resolves `FIFI_HONEYCOMB_NVME_DIRECT_IO` via [`HoneycombDirectIoPolicyInput`] using live
/// `HostFacts`/`HostLedger` headroom against NVMe spill capacity, returning the effective
/// [`DirectIoRequest`] and its [`crate::family::plan_decision::PlanDecision`].
///
/// Keeps `promotion_qualified: false` (default-off) pending shared concurrent-prefix host
/// deduplication and forced cgroup host-memory-pressure qualification.
pub(crate) fn resolve_honeycomb_direct_io_decision(
    host_budget_bytes: Option<u64>,
    nvme_dir_present: bool,
    nvme_max_bytes: Option<u64>,
    is_integrated: bool,
) -> Result<(DirectIoRequest, crate::family::plan_decision::PlanDecision), EngError> {
    resolve_honeycomb_direct_io_decision_from_override(
        direct_io_env_override_from_env()?,
        host_budget_bytes,
        nvme_dir_present,
        nvme_max_bytes,
        is_integrated,
    )
}

/// Default `FIFI_HONEYCOMB_SESSION_PARK` mode while unset.
///
/// Auto session parking is qualified on Ampere+ (`sm_80`+) discrete CUDA devices. Pre-Ampere
/// or unified-memory devices stay default-off so live host-budget reclamation protects the OS
/// memory floor. Explicit `FIFI_HONEYCOMB_SESSION_PARK=auto|1` remains available on all devices.
#[cfg(test)]
pub(crate) fn auto_park_default_mode(
    geometry_qualified: bool,
    is_ampere_or_newer: bool,
) -> SessionParkMode {
    auto_park_admitted_mode(AutoParkAdmissionInput {
        geometry_qualified,
        is_ampere: is_ampere_or_newer,
        is_integrated: false,
        pooled_funded: true,
        host_budget_bytes: None,
    })
}

/// Structural capability and resource-admission inputs for independent Honeycomb P1 in-flight
/// cold-prefix coalescing on shared [`crate::family::step::pooled_host::PooledStepHost`] paths.
///
/// Kept strictly independent of session parking, GPU CoW, and disk persistence eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoalesceCapabilityInput {
    pub(crate) is_ampere: bool,
    pub(crate) is_integrated: bool,
    pub(crate) pooled_multi_session: bool,
    pub(crate) resident_state_hot: bool,
    pub(crate) shape_qualified: bool,
}

/// Returns `true` iff hardware capability, authoritative pooled multi-session admission,
/// resident state availability, and qualified snapshot structure independently authorize automatic
/// P1 cold-prefix coalescing.
pub(crate) const fn scoped_auto_coalesce_admitted(input: CoalesceCapabilityInput) -> bool {
    input.is_ampere
        && !input.is_integrated
        && input.pooled_multi_session
        && input.resident_state_hot
        && input.shape_qualified
}

impl CoalesceCapabilityInput {
    /// Emits a shared [`crate::family::plan_decision::PlanDecision`] row documenting how
    /// Honeycomb P1 cold-prefix coalescing (`FIFI_HONEYCOMB_COALESCE`) resolved independently of
    /// physical GPU KV deduplication (`vram_bytes = Some(0)`).
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn plan_decision(
        self,
        env_override: Option<bool>,
        min_tokens: usize,
    ) -> crate::family::plan_decision::PlanDecision {
        use crate::family::plan_decision::{
            PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
        };
        let default_on = scoped_auto_coalesce_admitted(self);
        let effective = env_override.unwrap_or(default_on);
        let mut alternatives = Vec::new();
        if let Some(explicit) = env_override
            && explicit != default_on
        {
            alternatives.push(PlanAlternative {
                option: if default_on { "on" } else { "off" }.to_owned(),
                verdict: "fits".to_owned(),
                reason: "overridden by FIFI_HONEYCOMB_COALESCE".to_owned(),
            });
        } else if !default_on {
            alternatives.push(PlanAlternative {
                option: "on".to_owned(),
                verdict: "does not fit".to_owned(),
                reason: format!(
                    "requires discrete Ampere+, pooled multi-session, hot resident state, and qualified step shape (ampere={}, integrated={}, pooled={}, hot={}, shape={})",
                    self.is_ampere,
                    self.is_integrated,
                    self.pooled_multi_session,
                    self.resident_state_hot,
                    self.shape_qualified,
                ),
            });
        }
        PlanDecision {
            name: "honeycomb.coalesce".to_owned(),
            chosen: if effective {
                format!("on (min_tokens={min_tokens}, compute reuse only)")
            } else {
                "off".to_owned()
            },
            alternatives,
            fixed_at: PlanFixity::Load,
            scope: PlanScope::ShapeClass,
            source: if env_override.is_some() {
                PlanSource::Env
            } else {
                PlanSource::Default
            },
            env: env_override.map(|_| crate::sched::coalesce::COALESCE_VAR.to_owned()),
            numerics: PlanNumerics::TokenIdentical,
            vram_bytes: Some(0),
            tuning_ms: None,
        }
    }
}

/// Emits a shared [`crate::family::plan_decision::PlanDecision`] row documenting Honeycomb GPU CoW
/// KV block pool resolution (`FIFI_HONEYCOMB_GPU_COW`) separately from P1 compute coalescing.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn gpu_cow_plan_decision(
    cc: (u32, u32),
    env_override: Option<bool>,
    qualified_default: bool,
    vram_bytes: Option<u64>,
) -> crate::family::plan_decision::PlanDecision {
    use crate::family::plan_decision::{
        PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
    };
    let effective = env_override.unwrap_or(qualified_default);
    let mut alternatives = Vec::new();
    if let Some(explicit) = env_override
        && explicit != qualified_default
    {
        alternatives.push(PlanAlternative {
            option: if qualified_default { "on" } else { "off" }.to_owned(),
            verdict: "fits".to_owned(),
            reason: format!("overridden by {GPU_COW_VAR}"),
        });
    } else if !qualified_default {
        alternatives.push(PlanAlternative {
            option: "on".to_owned(),
            verdict: "does not fit".to_owned(),
            reason: format!(
                "compute capability sm_{}{} requires independent GPU CoW qualification",
                cc.0, cc.1
            ),
        });
    }
    PlanDecision {
        name: "honeycomb.gpu_cow".to_owned(),
        chosen: if effective {
            format!("on (sm_{}{}, physical KV block dedup)", cc.0, cc.1)
        } else {
            format!("off (sm_{}{})", cc.0, cc.1)
        },
        alternatives,
        fixed_at: PlanFixity::Load,
        scope: PlanScope::Device,
        source: if env_override.is_some() {
            PlanSource::Env
        } else {
            PlanSource::Default
        },
        env: env_override.map(|_| GPU_COW_VAR.to_owned()),
        numerics: PlanNumerics::BitIdentical,
        vram_bytes,
        tuning_ms: None,
    }
}

/// Returns `true` iff `shape` matches a structurally qualified, single-pass, non-sliding, dense
/// hybrid DeltaNet snapshot geometry verified for automatic P1 cold-prefix coalescing:
/// - Two-plane symmetric GQA `(heads_kv=2, head_dim=256)` in `F16` or `Int8G32` (30/10-style
///   hybrid DeltaNet + full attention).
/// - Single-plane latent MLA `(heads_kv=1, head_dim=576)` in `F16` (18/7-style hybrid DeltaNet
///   + MLA).
///
/// Unqualified layouts (including looped recurrence, QSA/PLE auxiliary rings, sliding windows,
/// pure-attention layouts, and wider unverified GQA shapes such as `heads_kv=4`) stay `false`.
pub(crate) fn auto_coalesce_qualified_step_shape(shape: &SnapshotShape) -> bool {
    if !shape.recurrence.is_stock()
        || shape.extra_fixed.is_some()
        || shape.recurrent_kind != Some(StepRecurrentKind::DeltaNet)
        || shape.ring.is_none()
        || shape.record.is_none()
        || shape.visits.is_empty()
        || !shape.visit_transforms.iter().all(|t| {
            matches!(
                *t,
                crate::family::kv_format::KvTransformMeta::NONE
                    | crate::family::kv_format::KvTransformMeta::FWHT_Q8_D256
            )
        })
    {
        return false;
    }
    let first = shape.visits[0];
    if !shape.visits.iter().all(|v| {
        v.window.is_none()
            && v.indexer.is_none()
            && v.row_shape == first.row_shape
            && v.k_format == first.k_format
            && v.v_format == first.v_format
    }) {
        return false;
    }
    let two_plane_gqa2_d256 = first.row_shape
        == KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        }
        && first.v_format == Some(first.k_format)
        && matches!(
            first.k_format,
            KvFormat::F16
                | KvFormat::Int8 {
                    group: 32,
                    scale_bytes: 2
                }
        );
    let single_plane_mla576 = first.row_shape
        == KvRowShape {
            heads_kv: 1,
            head_dim: 576,
        }
        && first.v_format.is_none()
        && first.k_format == KvFormat::F16;
    two_plane_gqa2_d256 || single_plane_mla576
}

/// Evaluates [`scoped_auto_coalesce_admitted`] directly from a CUDA context, step snapshot shape,
/// authoritative pooled multi-session admission, and resident hot-state availability.
#[cfg(feature = "native-cuda")]
pub(crate) fn eval_cuda_scoped_auto_coalesce(
    ctx: &CudaContext,
    shape: &SnapshotShape,
    pooled_multi_session: bool,
    resident_state_hot: bool,
) -> bool {
    let input = CoalesceCapabilityInput {
        is_ampere: ctx.is_ampere().unwrap_or(false),
        is_integrated: crate::kernels::cuda::device_is_integrated().unwrap_or(true),
        pooled_multi_session,
        resident_state_hot,
        shape_qualified: auto_coalesce_qualified_step_shape(shape),
    };
    let admitted = scoped_auto_coalesce_admitted(input);
    let decision = input.plan_decision(None, crate::sched::coalesce::DEFAULT_MIN_COALESCE_TOKENS);
    eprintln!(
        "fifi: {} = {} (source={:?}, vram_bytes={:?})",
        decision.name, decision.chosen, decision.source, decision.vram_bytes
    );
    admitted
}

/// Capability-driven default [`SessionParkMode`] for direct mixed-state CUDA Honeycomb parking
/// (e.g., Inkling-2 resident attention) with `prefix_reuse` active.
///
/// Discrete Ampere+ (`sm_80+`, `!integrated`) CUDA devices above the temporary conservative
/// `>= 20 GiB` qualification boundary (`SCOPED_AUTO_POOLED_MIN_TOTAL_VRAM_BYTES`) enable
/// `SessionParkMode::Auto` automatically. The exception is an operator explicitly forcing legacy
/// `FIFI_INKLING_KV_DISK=1` without overriding `FIFI_HONEYCOMB_SESSION_PARK`.
///
/// The `>= 20 GiB` check is a temporary qualification boundary, not a permanent architectural VRAM
/// requirement. After constrained-VRAM RAM/NVMe streaming is qualified, eligibility should derive
/// from structural capabilities, `TierPlan`, and live resource admission. Pre-Ampere
/// and integrated/unified-memory devices remain `Off`.
pub(crate) const fn direct_mixed_park_default_mode(
    is_discrete_ampere_or_newer: bool,
    total_vram_bytes: u64,
    kv_disk_forced: bool,
) -> SessionParkMode {
    if is_discrete_ampere_or_newer
        && total_vram_bytes >= SCOPED_AUTO_POOLED_MIN_TOTAL_VRAM_BYTES
        && !kv_disk_forced
    {
        SessionParkMode::Auto
    } else {
        DEFAULT_ENV_PARK_MODE
    }
}

/// Host-memory admission demand resolved from [`SessionParkConfig`] prior to weight load.
///
/// Shared across families so context planning (`DualKvShape`), prefill admission
/// (`admit_host_state`), and host expert RAM tiering (`RamExperts::plan`) reserve Honeycomb's exact
/// RAM footprint (`park_budget_bytes + gdn_budget_bytes + double-buffered staging`). They also drop
/// redundant legacy host-F32 `PrefixStore` copies superseded by Honeycomb.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionParkHostDemand {
    pub(crate) mode: SessionParkMode,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) park_budget_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) gdn_budget_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) staging_bytes: u64,
    pub(crate) total_host_bytes: u64,
    pub(crate) replaces_legacy_prefix_store: bool,
    pub(crate) explicit_env_override: bool,
}

impl SessionParkHostDemand {
    pub(crate) const fn disabled() -> Self {
        Self {
            mode: SessionParkMode::Off,
            park_budget_bytes: 0,
            gdn_budget_bytes: 0,
            staging_bytes: 0,
            total_host_bytes: 0,
            replaces_legacy_prefix_store: false,
            explicit_env_override: false,
        }
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) const fn activation_label(&self) -> &'static str {
        if self.explicit_env_override {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Whether tight host RAM may fall back cleanly to legacy `PrefixStore` without failing load.
    pub(crate) const fn auto_fallback_eligible(&self) -> bool {
        self.replaces_legacy_prefix_store && !self.explicit_env_override
    }

    /// Resolves host RAM demand from process environment settings and a capability-driven default.
    pub(crate) fn from_env_with_default(
        default_mode: SessionParkMode,
        include_gdn_budget: bool,
    ) -> Result<Self, EngError> {
        let explicit_env_override = parse_env_opt("FIFI_HONEYCOMB_SESSION_PARK")?
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let cfg = SessionParkConfig::from_env_with_default(default_mode)?;
        Ok(cfg.host_demand(include_gdn_budget, explicit_env_override))
    }

    /// Resolves host RAM demand for direct mixed-state CUDA Honeycomb parking (e.g., Inkling-2
    /// resident attention) using capability-driven `>= 20 GiB` discrete Ampere+ automatic
    /// enablement. This excludes constrained 6 GiB cards and integrated/pre-Ampere devices
    /// until independently qualified.
    pub(crate) fn resolve_direct_mixed_cuda(
        eligible: bool,
        kv_disk_env_var: &str,
    ) -> Result<Self, EngError> {
        if !eligible {
            return Ok(Self::disabled());
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let (discrete_ampere, total_vram_bytes) = {
            let da = crate::kernels::cuda::device_is_discrete_ampere_or_newer().unwrap_or(false);
            let total = if da {
                crate::kernels::cuda::CudaContext::with_admission(
                    &crate::family::project::cuda::served_admission(),
                )
                .ok()
                .and_then(|ctx| ctx.memory_info().ok())
                .map_or(0, |info| info.total as u64)
            } else {
                0
            };
            (da, total)
        };
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let (discrete_ampere, total_vram_bytes) = (false, 0u64);
        let kv_disk_forced = std::env::var(kv_disk_env_var).as_deref() == Ok("1");
        let default_mode =
            direct_mixed_park_default_mode(discrete_ampere, total_vram_bytes, kv_disk_forced);
        let demand = Self::from_env_with_default(default_mode, false)?;
        if demand.mode == SessionParkMode::Off {
            return Ok(Self {
                explicit_env_override: demand.explicit_env_override,
                ..Self::disabled()
            });
        }
        Ok(demand)
    }

    /// Emits structured startup telemetry for Honeycomb host RAM admission.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn emit_admission_log(&self, family: &str, armed: bool) {
        eprintln!(
            "{family}: honeycomb_host_admission {}",
            serde_json::json!({
                "armed": armed,
                "activation": self.activation_label(),
                "mode": self.mode.as_str(),
                "park_budget_bytes": self.park_budget_bytes,
                "staging_bytes": self.staging_bytes,
                "total_host_bytes": self.total_host_bytes,
                "replaces_legacy_prefix_store": self.replaces_legacy_prefix_store,
            })
        );
    }
}

impl SessionParkConfig {
    /// Computes the host-memory admission demand corresponding to this [`SessionParkConfig`].
    pub(crate) fn host_demand(
        &self,
        include_gdn_budget: bool,
        explicit_env_override: bool,
    ) -> SessionParkHostDemand {
        let mode = self.effective_mode();
        let gdn_active = include_gdn_budget && self.semantic_anchors;
        if mode == SessionParkMode::Off && !gdn_active {
            return SessionParkHostDemand {
                explicit_env_override,
                ..SessionParkHostDemand::disabled()
            };
        }
        let park_budget_bytes = if mode != SessionParkMode::Off {
            self.park_budget_bytes
        } else {
            0
        };
        let gdn_budget_bytes = if gdn_active { self.gdn_budget_bytes } else { 0 };
        // Double-buffered pinned host staging ring (`2 * staging_slot_bytes`).
        let staging_bytes = (self.staging_slot_bytes as u64).saturating_mul(2);
        let total_host_bytes = park_budget_bytes
            .saturating_add(gdn_budget_bytes)
            .saturating_add(staging_bytes);
        SessionParkHostDemand {
            mode,
            park_budget_bytes,
            gdn_budget_bytes,
            staging_bytes,
            total_host_bytes,
            replaces_legacy_prefix_store: mode != SessionParkMode::Off,
            explicit_env_override,
        }
    }
}

/// Minimum CUDA-allocatable total device VRAM required for scoped automatic pooled + Honeycomb
/// `Auto` activation (`20 GiB`, matching qualified 24 GiB discrete Ampere+ cards). This excludes
/// constrained cards such as 6 GiB RTX 4050 until independently qualified.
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
    /// Scoped automatic policy: enable pooled + Honeycomb `Auto` only with hardware qualification
    /// and actual post-weight VRAM admission preserving the full single-session context ceiling.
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
                    "{max_seqs_var}={n} must be in 1..={}",
                    crate::family::seq_plan::format_session_target(max_limit, "unbounded")
                )));
            }
            n
        }
    };
    match crate::env_switch::parse_auto_or_bool(flag_var, raw_flag).map_err(EngError::BadRequest)? {
        None => Ok(PoolPreference::Auto(max_seqs)),
        Some(false) => Ok(PoolPreference::ForceSerial),
        Some(true) => Ok(PoolPreference::ForcePooled(max_seqs)),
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
    /// Applies live host-budget and hardware capability policy to `nvme_direct_io` after
    /// resolving any `nvme_dir`/`nvme_max_bytes` overrides and logs the resulting
    /// `honeycomb.nvme_direct_io` [`crate::family::plan_decision::PlanDecision`].
    pub(crate) fn apply_env_direct_io_policy(
        &mut self,
        host_budget_bytes: Option<u64>,
        is_integrated: bool,
        family: &str,
    ) -> Result<(), EngError> {
        let (req, decision) = resolve_honeycomb_direct_io_decision(
            host_budget_bytes,
            self.nvme_dir.is_some(),
            self.nvme_max_bytes,
            is_integrated,
        )?;
        self.nvme_direct_io = req;
        if self.nvme_dir.is_some() {
            eprintln!(
                "{family} cuda: {} = {} (source={:?})",
                decision.name, decision.chosen, decision.source
            );
        }
        Ok(())
    }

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
        let demote_raw = parse_env_opt("FIFI_HONEYCOMB_PRESSURE_DEMOTE")?;
        cfg.pressure_demote = parse_bool_str(
            "FIFI_HONEYCOMB_PRESSURE_DEMOTE",
            demote_raw.as_deref(),
            true,
        )?;
        let (nvme_direct_io, _) = resolve_honeycomb_direct_io_decision(
            honeycomb_host_budget_bytes(),
            cfg.nvme_dir.is_some(),
            cfg.nvme_max_bytes,
            current_device_is_integrated(),
        )?;
        cfg.nvme_direct_io = nvme_direct_io;
        const SPILL_LIVE_ONLY: &str = "FIFI_HONEYCOMB_SPILL_LIVE_ONLY";
        cfg.spill_live_only = crate::env_switch::parse_tri_state_bool(
            SPILL_LIVE_ONLY,
            parse_env_opt(SPILL_LIVE_ONLY)?.as_deref(),
            false,
        )
        .map_err(bad_request)?
        .unwrap_or(false);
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
            // TODO(park-raw-constructor-switch): read the switch here once a caller builds a
            // store without the environment constructor.
            pressure_demote: true,
            max_entries,
            max_anchors_per_lineage: DEFAULT_MAX_ANCHORS_PER_LINEAGE,
            gdn_budget_bytes,
            park_budget_bytes,
            nvme_dir,
            nvme_max_bytes,
            nvme_direct_io: DirectIoRequest::DefaultOff,
            spill_live_only: false,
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

    /// True for a store that must exist and serve `PostDecode` anchors: parking, semantic
    /// anchors, or pressure demotion.
    pub(crate) fn active(&self) -> bool {
        self.any_armed() || self.pressure_demote
    }

    pub(crate) fn accepts_anchor_kind(&self, kind: AnchorKind) -> bool {
        match kind {
            AnchorKind::PostDecode => self.active(),
            AnchorKind::Root | AnchorKind::TurnPreThink | AnchorKind::Fork | AnchorKind::Block => {
                self.semantic_anchors
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        self.validate_with(self.any_armed())
    }

    /// Checks a store that exists only for pressure demotion, so its budgets must hold.
    pub(crate) fn validate_demotion_only(&self) -> Result<(), EngError> {
        self.validate_with(true)
    }

    fn validate_with(&self, budgets_required: bool) -> Result<(), EngError> {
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
        if !budgets_required {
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
    pub(crate) storage_io_ns: u64,
    pub(crate) sha256_verify_ns: u64,
    pub(crate) gdn_h2d_ns: u64,
    pub(crate) kv_h2d_ns: u64,
    pub(crate) drain_ns: u64,
    pub(crate) total_ns: u64,
    pub(crate) waves: u64,
    pub(crate) coalesced_reads: u64,
    pub(crate) blocks_restored: u64,
    pub(crate) ram_bytes_restored: u64,
    pub(crate) direct_nvme_read_bytes: u64,
    pub(crate) page_cache_read_bytes: u64,
    pub(crate) read_amplification_bytes: u64,
}

/// Atomic counters and gauges for idle-session parking and semantic GDN anchors.
#[derive(Default)]
struct AnchorMetaTable {
    items: Vec<AnchorSlotMeta>,
    by_ns: HashMap<CausalChunkNamespace, crate::family::prefix_index::TokenPrefixIndex<usize>>,
}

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
    nvme_physical_bytes: AtomicU64,
    nvme_evicted_entries: AtomicU64,
    shared_disk_autowire_failures: AtomicU64,
    cell_pool: OnceLock<Arc<crate::family::cell_pool::CellPool>>,
    shared_disk_budget: OnceLock<Arc<crate::family::kv_disk::SharedDiskBudget>>,
    standalone_ledger_source_id: AtomicU64,
    resource_ledger: Mutex<Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>>>,
    nvme_slab_fallback: Mutex<Option<SlabPhysicalAccounting>>,
    policy: Mutex<SessionParkPolicy>,
    save_hint: Mutex<SaveHint>,
    restore_skip_blocks: Mutex<Option<usize>>,
    anchor_meta: Mutex<AnchorMetaTable>,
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
        let mut by_ns: HashMap<
            CausalChunkNamespace,
            crate::family::prefix_index::TokenPrefixIndex<usize>,
        > = HashMap::new();
        for (idx, item) in meta.iter().enumerate() {
            by_ns
                .entry(item.namespace)
                .or_default()
                .insert(Arc::clone(&item.key), idx);
        }
        *self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner()) =
            AnchorMetaTable { items: meta, by_ns };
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
        self.best_anchor_meta_with_exact(prompt, limit, false)
    }

    pub(crate) fn best_anchor_meta_exact(
        &self,
        prompt: &[u32],
        limit: usize,
    ) -> Option<AnchorSlotMeta> {
        self.best_anchor_meta_with_exact(prompt, limit, true)
    }

    fn best_anchor_meta_with_exact(
        &self,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Option<AnchorSlotMeta> {
        if prompt.len() < 2 {
            return None;
        }
        let max_len = if allow_exact {
            limit.min(prompt.len())
        } else {
            limit.min(prompt.len() - 1)
        };
        let active_ns = *self
            .active_namespace
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let guard = self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner());
        let best_idx = match active_ns {
            Some(ns) => guard
                .by_ns
                .get(&ns)
                .and_then(|trie| trie.longest_prefix(prompt, max_len))
                .map(|(_, &idx)| idx),
            None => guard
                .by_ns
                .values()
                .filter_map(|trie| trie.longest_prefix(prompt, max_len))
                .max_by_key(|&(len, _)| len)
                .map(|(_, &idx)| idx),
        };
        best_idx.map(|idx| guard.items[idx].clone())
    }

    pub(crate) fn max_vram_owned_blocks(&self, slot_id: u64) -> Option<usize> {
        let guard = self.anchor_meta.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .items
            .iter()
            .filter(|a| a.vram_owner_slot == Some(slot_id))
            .map(|a| a.full_blocks)
            .max()
    }

    pub(crate) fn record_warm_device_hit(&self, kind: AnchorKind) {
        let hit = match kind {
            AnchorKind::Root => crate::sched::job::PrefixHit::Root,
            AnchorKind::Fork | AnchorKind::Block => crate::sched::job::PrefixHit::Block,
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
        nvme_physical_bytes: u64,
        nvme_evicted_entries: u32,
    ) {
        self.ram_used_bytes.store(ram_bytes, Ordering::Relaxed);
        self.nvme_written_entries
            .store(u64::from(nvme_written_entries), Ordering::Relaxed);
        self.nvme_written_bytes
            .store(nvme_written_bytes, Ordering::Relaxed);
        self.nvme_physical_bytes
            .store(nvme_physical_bytes, Ordering::Relaxed);
        self.nvme_evicted_entries
            .store(u64::from(nvme_evicted_entries), Ordering::Relaxed);
        self.sync_resource_ledger();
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
            AnchorKind::Fork | AnchorKind::Block => &self.anchor_hits_fork,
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
        self.sync_resource_ledger();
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
            nvme_physical_bytes: r(&self.nvme_physical_bytes),
            shared_disk: self
                .shared_disk_budget
                .get()
                .map(|b| b.snapshot())
                .unwrap_or_default(),
        }
    }

    pub(crate) fn shared_disk_budget(
        &self,
    ) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        self.shared_disk_budget.get().map(Arc::clone)
    }

    fn get_or_init_standalone_source_id(&self) -> u64 {
        crate::family::mem::resource_ledger::ResourceLedger::get_or_init_local_nvme_source_id(
            &self.standalone_ledger_source_id,
        )
    }

    pub(crate) fn attach_shared_disk_budget(
        &self,
        budget: Arc<crate::family::kv_disk::SharedDiskBudget>,
    ) {
        let _ = self.shared_disk_budget.set(Arc::clone(&budget));
        let active_budget = self.shared_disk_budget.get().unwrap_or(&budget);
        let prev_standalone = self.standalone_ledger_source_id.swap(0, Ordering::AcqRel);
        let ledger = self
            .resource_ledger
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ledger) = ledger {
            if prev_standalone != 0 {
                ledger.clear_local_nvme_budget_for(prev_standalone);
            }
            active_budget.attach_resource_ledger(&ledger);
        } else {
            self.sync_resource_ledger();
        }
    }

    pub(crate) fn attach_resource_ledger(
        &self,
        ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        let prev = self
            .resource_ledger
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(Arc::clone(&ledger));
        crate::family::mem::resource_ledger::ResourceLedger::clear_local_nvme_source_on_rebind(
            &self.standalone_ledger_source_id,
            prev.as_ref(),
            &ledger,
        );
        if let Some(budget) = self.shared_disk_budget.get() {
            budget.attach_resource_ledger(&ledger);
        } else {
            self.sync_resource_ledger();
        }
    }

    pub(crate) fn set_nvme_slab_fallback(&self, slab: Option<SlabPhysicalAccounting>) {
        *self
            .nvme_slab_fallback
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = slab;
    }

    pub(crate) fn sync_resource_ledger(&self) {
        if let Some(budget) = self.shared_disk_budget.get() {
            budget.sync_resource_ledger();
            return;
        }
        let ledger = self
            .resource_ledger
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some(ledger) = ledger else {
            return;
        };
        let written = self.nvme_written_bytes.load(Ordering::Relaxed);
        let physical = self.nvme_physical_bytes.load(Ordering::Relaxed);
        let physical_bytes = physical.max(written);
        let fallback_slab = *self
            .nvme_slab_fallback
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if fallback_slab.is_none() && physical_bytes == 0 {
            let prev_standalone = self.standalone_ledger_source_id.swap(0, Ordering::AcqRel);
            if prev_standalone != 0 {
                ledger.clear_local_nvme_budget_for(prev_standalone);
            }
            return;
        }
        let source_id = self.get_or_init_standalone_source_id();
        if let Some(slab) = fallback_slab {
            ledger.record_local_nvme_budget_for(
                source_id,
                crate::family::mem::resource_ledger::LocalNvmeBudgetInput {
                    honeycomb_physical_bytes: Some(
                        slab.physical_allocated_bytes.max(physical_bytes),
                    ),
                    honeycomb_committed_bytes: slab.aligned_extent_bytes,
                    honeycomb_used_bytes: slab.aligned_extent_bytes,
                    honeycomb_padding_bytes: slab.padding_overhead_bytes,
                    honeycomb_in_flight_bytes: slab.in_flight_reservation_bytes,
                    honeycomb_trailing_reclaimable_bytes: Some(slab.reclaimable_bytes),
                    ..Default::default()
                },
            );
        } else {
            ledger.record_local_nvme_budget_for(
                source_id,
                crate::family::mem::resource_ledger::LocalNvmeBudgetInput {
                    honeycomb_physical_bytes: Some(physical_bytes),
                    honeycomb_committed_bytes: physical_bytes,
                    honeycomb_used_bytes: written,
                    ..Default::default()
                },
            );
        }
    }

    pub(crate) fn set_shared_disk_honeycomb_state(&self, used_bytes: u64, evictions: u64) {
        if let Some(budget) = self.shared_disk_budget.get() {
            budget.set_honeycomb_state(used_bytes, evictions);
        }
        self.sync_resource_ledger();
    }

    pub(crate) fn sync_shared_disk_honeycomb_evictions(&self, evictions: u64) {
        if let Some(budget) = self.shared_disk_budget.get() {
            // Reconcile floor of committed eviction events without mutating reserved/committed byte
            // credits managed authoritatively by `FreelistSpillStore`.
            let snap = budget.snapshot();
            let used = snap.honeycomb_used_bytes;
            budget.set_honeycomb_state(used, evictions);
        }
    }
}

impl Drop for SessionParkTelemetry {
    fn drop(&mut self) {
        let id = self.standalone_ledger_source_id.load(Ordering::Acquire);
        if id != 0
            && let Some(ledger) = self
                .resource_ledger
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        {
            ledger.clear_local_nvme_budget_for(id);
        }
    }
}

/// Shadow-mode recommendation emitted by
/// [`crate::family::mem::kv_expert_arbitrage::VramBoundaryArbitrator`] with both warm-idle KV
/// reclamation and physical MoE expert eviction available.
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
    pub(crate) nvme_physical_bytes: u64,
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
            | self.nvme_physical_bytes
            | self.shared_disk.total_quota_bytes
            != 0
    }
}

/// Compact per-request report carried in `JobUsage` / `reqlog` with parking or semantic
/// anchors active.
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
/// latencies and wave-overlapped NVMe+H2D stage overlap into the shared [`ResourceCostEstimator`]
/// and [`ReadDistributionTracker`]. It leaves live parking, eviction, and restoration decisions
/// untouched (`FIFI_COST_MODEL_SHADOW=1`, default OFF).
#[derive(Clone, Debug)]
pub(crate) struct HoneycombCostShadow {
    estimator: ResourceCostEstimator,
    shared_cost: Option<Arc<SharedResourceCost>>,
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
        let hardware = SharedResourceCost::default_hardware_class();
        Self {
            estimator: ResourceCostEstimator::new(hardware),
            shared_cost: None,
            read_dist: ReadDistributionTracker::default(),
            audit: ShadowAuditCounters::default(),
            ewma_nvme_bps: None,
            ewma_nvme_dev_bps: None,
            nvme_samples: 0,
            started_at: Instant::now(),
            skip_next_commit_shadow: false,
        }
    }

    pub(crate) fn attach_shared_cost(&mut self, shared: Arc<SharedResourceCost>) {
        self.shared_cost = Some(shared);
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn shared_cost_arc(&self) -> Option<Arc<SharedResourceCost>> {
        self.shared_cost.as_ref().map(Arc::clone)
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
        let degraded = self
            .shared_cost
            .as_ref()
            .is_some_and(|s| s.is_storage_degraded());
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
            degraded,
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

    fn record_nvme_read_ewma(&mut self, nvme_bytes: u64, io_ms: f64) {
        let sample_bps = (nvme_bytes as f64) / (io_ms / 1_000.0);
        if !(sample_bps.is_finite() && sample_bps > 0.0) {
            return;
        }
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

    fn record_pipeline_overlap_sample(
        &mut self,
        nvme_bytes: u64,
        io_verify_ms: f64,
        h2d_ms: f64,
        wall_body_ms: f64,
    ) {
        let serial_sum_ms = io_verify_ms + h2d_ms;
        let bottleneck_ms = io_verify_ms.max(h2d_ms);
        let ctx = OverlapContext {
            backend: Self::overlap_backend(),
            size_bucket: PayloadSizeBucket::of_bytes(nvme_bytes),
            contended: false,
        };
        self.read_dist
            .record_pipeline_overlap(ctx, serial_sum_ms, bottleneck_ms, wall_body_ms);
        let max_savings = serial_sum_ms - bottleneck_ms;
        if !(max_savings.is_finite() && max_savings > 1.0 && serial_sum_ms > 0.0) {
            return;
        }
        // Convert inter-stage overlap into exposed-latency reduction fraction so
        // `ResourceCostEstimator::estimate_kv_restore` (`nv_exp * (1 - overlap)`)
        // never double-discounts the non-overlapped bottleneck stage.
        let hidden_frac = ((serial_sum_ms - wall_body_ms) / serial_sum_ms).clamp(0.0, 0.95);
        self.estimator
            .record_transfer_overlap(TransferChannel::NvmeRead, nvme_bytes, hidden_frac);
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.record_transfer_overlap(TransferChannel::NvmeRead, nvme_bytes, hidden_frac);
        }
    }

    fn record_transfer_sample(
        &mut self,
        channel: TransferChannel,
        bytes: u64,
        elapsed_ms: f64,
        now_secs: f64,
    ) {
        let contention = self
            .shared_cost
            .as_ref()
            .map_or(ContentionState::Idle, |s| {
                s.live_contention(channel, 0, false)
            });
        self.estimator
            .record_transfer(channel, bytes, elapsed_ms, contention, now_secs);
        if let Some(shared) = self.shared_cost.as_ref() {
            // Publish only Honeycomb's measured transfer into shared calibration; never call
            // `ingest_authoritative_storage_profile` from a consumer shadow so authoritative F3d
            // degradation and measured H2D/D2H/NvmeWrite buckets cannot be overwritten by
            // unmeasured placeholder defaults.
            shared.record_transfer(channel, bytes, elapsed_ms, Some(contention));
        }
    }

    /// Records one completed Honeycomb restoration (either serialized or wave-overlapped) in
    /// read-only shadow mode. Audits out-of-sample predicted vs. actual latency and updates the
    /// shared [`ResourceCostEstimator`]. Also learns empirical NVMe+H2D stage overlap for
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
            self.record_nvme_read_ewma(nvme_bytes, io_ms);

            if waves > 1 && io_verify_ms.is_finite() && io_verify_ms > 0.0 && include_h2d {
                self.record_pipeline_overlap_sample(nvme_bytes, io_verify_ms, h2d_ms, wall_body_ms);
            }

            self.record_transfer_sample(TransferChannel::NvmeRead, nvme_bytes, io_ms, now_secs);
            let post_profile = self.storage_profile_for(nvme_bytes, fallback_nvme_bps);
            let mut post_input = post_profile.to_resource_calibration_input(nvme_bytes);
            // Overlap for `ResourceCostEstimator` is recorded directly as exposed-latency
            // reduction above rather than overwritten with the inter-stage ratio.
            post_input.learned_overlap = None;
            self.estimator.ingest_storage_profile(post_input, now_secs);
        }

        if include_h2d {
            self.record_transfer_sample(
                TransferChannel::HostToDevicePcie,
                h2d_bytes,
                h2d_ms,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotBudgetState {
    None,
    InFlight,
    Committed,
}

#[derive(Clone, Copy, Debug)]
struct SpillSlotMeta {
    slot_idx: usize,
    len: usize,
    op_seq: u64,
    digest: Option<[u8; 32]>,
    budget_bytes: u64,
    budget_state: SlotBudgetState,
}

#[cfg(unix)]
struct SpillJob {
    op_seq: u64,
    slot_idx: usize,
    offset: u64,
    bytes: Arc<ParkedPayload>,
    reservation_bytes: u64,
    pool_gen: u64,
}

#[cfg(unix)]
enum SpillMsg {
    Write(SpillJob),
    Flush(mpsc::SyncSender<()>),
}

#[cfg(all(test, unix))]
type WritePauseHook = Arc<(Mutex<(bool, bool)>, std::sync::Condvar)>;

#[derive(Default)]
struct SpillShared {
    #[cfg(unix)]
    inflight: HashMap<u64, Arc<ParkedPayload>>,
    #[cfg(unix)]
    completed_digests: HashMap<u64, [u8; 32]>,
    #[cfg(unix)]
    failed_ops: HashMap<u64, String>,
    #[cfg(unix)]
    write_err: Option<String>,
    #[cfg(unix)]
    cancelled_ops: HashSet<u64>,
    #[cfg(unix)]
    failed_op_seqs: Vec<u64>,
    pending_reservations: HashMap<u64, DiskWriteReservation>,
    committed_ops: HashSet<u64>,
    active_readers: HashMap<ChunkId, usize>,
    fenced_slots: HashMap<usize, usize>,
    writer_active_slots: HashMap<usize, usize>,
    deferred_slot_reclaims: Vec<usize>,
    deferred_chunk_removals: HashSet<ChunkId>,
    tracked_committed_bytes: u64,
    #[cfg(unix)]
    d2h_block_buf_pool: Vec<Vec<u8>>,
    #[cfg(unix)]
    d2h_block_buf_bytes: usize,
    #[cfg(unix)]
    d2h_pool_gen: u64,
    #[cfg(unix)]
    d2h_pool_disabled: bool,
    #[cfg(all(test, unix))]
    write_pause_hook: Option<WritePauseHook>,
    #[cfg(all(test, unix))]
    inject_partial_write_error: bool,
}

/// RAII reader eviction fence protecting active Honeycomb NVMe blocks and physical slots while
/// verified reads stream or check digests.
pub(crate) struct SpillReaderFences {
    shared: Arc<Mutex<SpillShared>>,
    held: Vec<(ChunkId, Option<usize>)>,
    _budget_fences: Vec<DiskReaderFence>,
}

impl Drop for SpillReaderFences {
    fn drop(&mut self) {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        for &(cid, slot_opt) in &self.held {
            if let Some(cnt) = guard.active_readers.get_mut(&cid) {
                if *cnt <= 1 {
                    guard.active_readers.remove(&cid);
                } else {
                    *cnt -= 1;
                }
            }
            if let Some(slot_idx) = slot_opt
                && let Some(scnt) = guard.fenced_slots.get_mut(&slot_idx)
            {
                if *scnt <= 1 {
                    guard.fenced_slots.remove(&slot_idx);
                } else {
                    *scnt -= 1;
                }
            }
        }
    }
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
fn recycle_writer_job_buf(
    guard: &mut SpillShared,
    job_pool_gen: u64,
    bytes: Arc<ParkedPayload>,
) -> Option<Vec<u8>> {
    let buf = Arc::try_unwrap(bytes).ok()?.kv_rows;
    if guard.d2h_pool_disabled || guard.d2h_pool_gen != job_pool_gen {
        return Some(buf);
    }
    push_d2h_block_buf(
        &mut guard.d2h_block_buf_pool,
        &mut guard.d2h_block_buf_bytes,
        buf,
    )
}

#[cfg(unix)]
fn write_exact_at(file: &File, offset: u64, bytes: &[u8]) -> std::io::Result<()> {
    crate::family::expert_bank::host_tier::write_all_at_retry(file, offset, bytes)
}

#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
    crate::family::expert_bank::host_tier::read_at_least_retry(file, offset, bytes, bytes.len())
        .map(|_| ())
}

#[cfg(unix)]
fn release_writer_slot(guard: &mut SpillShared, slot_idx: usize) {
    if let Some(count) = guard.writer_active_slots.get_mut(&slot_idx) {
        *count -= 1;
        if *count == 0 {
            guard.writer_active_slots.remove(&slot_idx);
        }
    }
}

#[cfg(unix)]
fn promote_reservation_to_committed(
    guard: &mut SpillShared,
    pending_res: Option<DiskWriteReservation>,
    bytes: u64,
) -> bool {
    if let Some(res) = pending_res {
        guard.tracked_committed_bytes = guard.tracked_committed_bytes.saturating_add(bytes);
        res.commit(bytes);
        true
    } else {
        false
    }
}

#[cfg(unix)]
fn write_spill_direct_or_buffered(
    worker_file: &File,
    direct_worker_file: Option<&File>,
    aligned_buf: &mut AlignedIoBuffer,
    direct_report: &DirectIoProbeReport,
    offset: u64,
    payload: &[u8],
) -> std::io::Result<()> {
    if let Some(df) = direct_worker_file
        && direct_report.active
    {
        // Pad direct writes to `stride_align_bytes` (LCM of read & write alignment) so any
        // subsequent aligned direct read on this slot stays strictly within EOF.
        let salign = direct_report
            .alignment
            .stride_align_bytes()
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "session_park: direct-I/O stride alignment overflow",
                )
            })?;
        let aligned_len = align_up_checked_usize(payload.len(), salign).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "session_park: direct-I/O aligned write length overflow",
            )
        })?;
        let window = aligned_buf.window_mut(aligned_len);
        window[..payload.len()].copy_from_slice(payload);
        window[payload.len()..aligned_len].fill(0);
        return write_exact_at(df, offset, window);
    }
    write_exact_at(worker_file, offset, payload)
}

#[cfg(unix)]
fn run_spill_writer(
    worker_file: File,
    direct_worker_file: Option<File>,
    direct_report: DirectIoProbeReport,
    rx: mpsc::Receiver<SpillMsg>,
    shared: Arc<Mutex<SpillShared>>,
) {
    let mut aligned_buf = AlignedIoBuffer::with_alignment(direct_report.alignment.mem_align_bytes);
    while let Ok(msg) = rx.recv() {
        match msg {
            SpillMsg::Write(job) => {
                #[cfg(test)]
                let (pause_hook, partial_fail) = {
                    let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.cancelled_ops.remove(&job.op_seq) {
                        let pending_res = guard.pending_reservations.remove(&job.op_seq);
                        promote_reservation_to_committed(
                            &mut guard,
                            pending_res,
                            job.reservation_bytes,
                        );
                        guard.inflight.remove(&job.op_seq);
                        release_writer_slot(&mut guard, job.slot_idx);
                        let drop_after_lock =
                            recycle_writer_job_buf(&mut guard, job.pool_gen, job.bytes);
                        drop(guard);
                        drop(drop_after_lock);
                        continue;
                    }
                    (
                        guard.write_pause_hook.clone(),
                        guard.inject_partial_write_error,
                    )
                };
                #[cfg(not(test))]
                {
                    let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.cancelled_ops.remove(&job.op_seq) {
                        let pending_res = guard.pending_reservations.remove(&job.op_seq);
                        promote_reservation_to_committed(
                            &mut guard,
                            pending_res,
                            job.reservation_bytes,
                        );
                        guard.inflight.remove(&job.op_seq);
                        release_writer_slot(&mut guard, job.slot_idx);
                        let drop_after_lock =
                            recycle_writer_job_buf(&mut guard, job.pool_gen, job.bytes);
                        drop(guard);
                        drop(drop_after_lock);
                        continue;
                    }
                }
                #[cfg(test)]
                if let Some(hook) = pause_hook {
                    let (lock, cvar) = &*hook;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.0 = true;
                    cvar.notify_all();
                    while !st.1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
                let digest: [u8; 32] = crate::digest::sha256_bytes(job.bytes.kv_rows.as_slice());
                #[cfg(test)]
                let res = if partial_fail {
                    // Simulate partial write that extended the slab before returning I/O error.
                    let prefix_len = job.bytes.kv_rows.len().clamp(1, 16);
                    let _ = write_spill_direct_or_buffered(
                        &worker_file,
                        direct_worker_file.as_ref(),
                        &mut aligned_buf,
                        &direct_report,
                        job.offset,
                        &job.bytes.kv_rows.as_slice()[..prefix_len],
                    );
                    Err(std::io::Error::other("injected partial NVMe write failure"))
                } else {
                    write_spill_direct_or_buffered(
                        &worker_file,
                        direct_worker_file.as_ref(),
                        &mut aligned_buf,
                        &direct_report,
                        job.offset,
                        job.bytes.kv_rows.as_slice(),
                    )
                };
                #[cfg(not(test))]
                let res = write_spill_direct_or_buffered(
                    &worker_file,
                    direct_worker_file.as_ref(),
                    &mut aligned_buf,
                    &direct_report,
                    job.offset,
                    job.bytes.kv_rows.as_slice(),
                );

                let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&job.op_seq);
                release_writer_slot(&mut guard, job.slot_idx);
                let pending_res = guard.pending_reservations.remove(&job.op_seq);
                // Keep any allocated physical extent charged as committed until the main thread
                // truncates `.slab` cleanly via `shrink_trailing_free_slots`.
                let had_res = promote_reservation_to_committed(
                    &mut guard,
                    pending_res,
                    job.reservation_bytes,
                );
                let was_cancelled = guard.cancelled_ops.remove(&job.op_seq);
                let drop_after_lock = recycle_writer_job_buf(&mut guard, job.pool_gen, job.bytes);
                if was_cancelled {
                    drop(guard);
                    drop(drop_after_lock);
                    continue;
                }
                match res {
                    Ok(()) => {
                        if had_res {
                            guard.committed_ops.insert(job.op_seq);
                        }
                        guard.completed_digests.insert(job.op_seq, digest);
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        guard.failed_ops.insert(job.op_seq, msg.clone());
                        guard.failed_op_seqs.push(job.op_seq);
                        if guard.write_err.is_none() {
                            guard.write_err = Some(msg);
                        }
                    }
                }
                drop(guard);
                drop(drop_after_lock);
            }
            SpillMsg::Flush(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

type DiskReadErr = (Vec<ChunkId>, EngError);
type PreparedDiskReads = (Vec<(usize, VerifiedBlockBytes)>, Vec<DiskReadItem>);
type VerifiedBatch = (Vec<(usize, VerifiedBlockBytes)>, usize);

/// Shared pre-faulted coalesced NVMe run buffer that returns itself to a bounded recycle pool on
/// drop of the last [`VerifiedBlockBytes::SlabSlice`] referencing it.
pub(crate) struct SlabRunBuffer {
    buf: Option<Vec<u8>>,
    recycle: Option<Arc<Mutex<Vec<Vec<u8>>>>>,
    disabled: Option<Arc<AtomicBool>>,
}

impl SlabRunBuffer {
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn new(buf: Vec<u8>, recycle: Option<Arc<Mutex<Vec<Vec<u8>>>>>) -> Self {
        Self::new_with_disable(buf, recycle, None)
    }

    pub(crate) fn new_with_disable(
        buf: Vec<u8>,
        recycle: Option<Arc<Mutex<Vec<Vec<u8>>>>>,
        disabled: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            buf: Some(buf),
            recycle,
            disabled,
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        self.buf.as_deref().unwrap_or(&[])
    }
}

impl std::fmt::Debug for SlabRunBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlabRunBuffer")
            .field("len", &self.as_slice().len())
            .finish()
    }
}

impl Drop for SlabRunBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && let Some(pool) = &self.recycle
        {
            let dropped = {
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                if self
                    .disabled
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    Some(buf)
                } else {
                    push_read_recycle_buf(&mut guard, buf)
                }
            };
            drop(dropped);
        }
    }
}

/// Verified block payload returned from host memory, in-flight write queues, or coalesced NVMe
/// run buffers without per-block heap allocation or payload copying.
#[derive(Clone, Debug, Default)]
pub(crate) enum VerifiedBlockBytes {
    #[default]
    Empty,
    Owned(Vec<u8>),
    Ram(Arc<ParkedPayload>),
    SlabSlice {
        run: Arc<SlabRunBuffer>,
        off: usize,
        len: usize,
    },
}

impl VerifiedBlockBytes {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Owned(v) => v.as_slice(),
            Self::Ram(p) => p.kv_rows.as_slice(),
            Self::SlabSlice { run, off, len } => &run.as_slice()[*off..*off + *len],
        }
    }
}

impl std::ops::Deref for VerifiedBlockBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for VerifiedBlockBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Vec<u8>> for VerifiedBlockBytes {
    fn from(v: Vec<u8>) -> Self {
        if v.is_empty() {
            Self::Empty
        } else {
            Self::Owned(v)
        }
    }
}

impl PartialEq for VerifiedBlockBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for VerifiedBlockBytes {}

impl PartialEq<[u8]> for VerifiedBlockBytes {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<Vec<u8>> for VerifiedBlockBytes {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Immutable descriptor for one verified on-disk NVMe spill read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiskReadItem {
    pub(crate) out_idx: usize,
    pub(crate) chunk_id: ChunkId,
    pub(crate) slot_idx: usize,
    pub(crate) len: usize,
    pub(crate) expected_digest: [u8; 32],
    /// Route through the buffered descriptor so shared (`chunk_refcount >= 2`) blocks overflowed
    /// past `park_budget_mib` hit the OS page cache instead of amplifying `O_DIRECT` NVMe reads.
    pub(crate) prefer_buffered: bool,
}

/// Coalesced slab read buffer plus verified `(out_idx, byte_offset, byte_len)` slices inside `buf`.
pub(crate) struct VerifiedDiskRun {
    pub(crate) items: Vec<(usize, usize, usize)>,
    pub(crate) buf: Vec<u8>,
}

/// Cumulative or single-batch read metrics distinguishing logical payload, extent alignment/padding
/// amplification, buffered OS page-cache transfers, and physical `O_DIRECT` NVMe transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlabBatchMetrics {
    pub(crate) coalesced_requests: usize,
    pub(crate) logical_read_bytes: u64,
    pub(crate) read_amplification_bytes: u64,
    pub(crate) direct_nvme_read_bytes: u64,
    pub(crate) page_cache_read_bytes: u64,
    pub(crate) io_ns: u64,
    pub(crate) verify_ns: u64,
    pub(crate) wall_ns: u64,
}

impl SlabBatchMetrics {
    pub(crate) fn add_assign(&mut self, rhs: &Self) {
        self.coalesced_requests = self
            .coalesced_requests
            .saturating_add(rhs.coalesced_requests);
        self.logical_read_bytes = self
            .logical_read_bytes
            .saturating_add(rhs.logical_read_bytes);
        self.read_amplification_bytes = self
            .read_amplification_bytes
            .saturating_add(rhs.read_amplification_bytes);
        self.direct_nvme_read_bytes = self
            .direct_nvme_read_bytes
            .saturating_add(rhs.direct_nvme_read_bytes);
        self.page_cache_read_bytes = self
            .page_cache_read_bytes
            .saturating_add(rhs.page_cache_read_bytes);
        self.io_ns = self.io_ns.saturating_add(rhs.io_ns);
        self.verify_ns = self.verify_ns.saturating_add(rhs.verify_ns);
        self.wall_ns = self.wall_ns.saturating_add(rhs.wall_ns);
    }
}

/// Summary of one coalesced slab batch read executed by [`execute_coalesced_slab_reads`].
#[derive(Default)]
pub(crate) struct CoalescedSlabReadSummary {
    pub(crate) runs: Vec<VerifiedDiskRun>,
    pub(crate) coalesced_requests: usize,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) logical_read_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) read_amplification_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) direct_nvme_read_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) page_cache_read_bytes: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) io_ns: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) verify_ns: u64,
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) wall_ns: u64,
}

impl CoalescedSlabReadSummary {
    pub(crate) fn metrics(&self) -> SlabBatchMetrics {
        SlabBatchMetrics {
            coalesced_requests: self.coalesced_requests,
            logical_read_bytes: self.logical_read_bytes,
            read_amplification_bytes: self.read_amplification_bytes,
            direct_nvme_read_bytes: self.direct_nvme_read_bytes,
            page_cache_read_bytes: self.page_cache_read_bytes,
            io_ns: self.io_ns,
            verify_ns: self.verify_ns,
            wall_ns: self.wall_ns,
        }
    }
}

#[cfg(unix)]
fn verify_run_digests(
    buf: &[u8],
    head: usize,
    first_slot: usize,
    stride: usize,
    slice: &[DiskReadItem],
    max_verify_workers: usize,
) -> (Vec<(usize, usize, usize)>, Vec<ChunkId>) {
    if max_verify_workers < 2 || slice.len() < 4 {
        let mut bad_cids = Vec::new();
        let mut locs = Vec::with_capacity(slice.len());
        let mut prev: Option<(usize, usize, [u8; 32])> = None;
        for item in slice {
            let off = head + (item.slot_idx - first_slot).saturating_mul(stride);
            let actual = match prev {
                Some((s, l, d)) if s == item.slot_idx && l == item.len => d,
                _ => {
                    let d = crate::digest::sha256_bytes(&buf[off..off + item.len]);
                    prev = Some((item.slot_idx, item.len, d));
                    d
                }
            };
            if actual != item.expected_digest {
                bad_cids.push(item.chunk_id);
            } else {
                locs.push((item.out_idx, off, item.len));
            }
        }
        return (locs, bad_cids);
    }
    let workers = (slice.len() / 2).min(max_verify_workers).clamp(2, 8);
    let chunk_size = slice.len().div_ceil(workers);
    let mut all_locs = Vec::with_capacity(slice.len());
    let mut all_bad = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in slice.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut locs = Vec::with_capacity(chunk.len());
                let mut bad = Vec::new();
                let mut prev: Option<(usize, usize, [u8; 32])> = None;
                for item in chunk {
                    let off = head + (item.slot_idx - first_slot).saturating_mul(stride);
                    let actual = match prev {
                        Some((s, l, d)) if s == item.slot_idx && l == item.len => d,
                        _ => {
                            let d = crate::digest::sha256_bytes(&buf[off..off + item.len]);
                            prev = Some((item.slot_idx, item.len, d));
                            d
                        }
                    };
                    if actual != item.expected_digest {
                        bad.push(item.chunk_id);
                    } else {
                        locs.push((item.out_idx, off, item.len));
                    }
                }
                (locs, bad)
            }));
        }
        for h in handles {
            let (locs, bad) = h.join().expect("digest worker thread panicked");
            all_locs.extend(locs);
            all_bad.extend(bad);
        }
    });
    (all_locs, all_bad)
}

/// Shared bounded-coalesced NVMe slab reader with aligned `O_DIRECT`/buffered I/O, reusable
/// pre-faulted buffers, and parallel SHA-256 verification.
///
/// Consumed by both [`FreelistSpillStore`] (`session_park`) and `dormant_stage::NvmeSpillFile`
/// so all 128-token block slab retrieval shares one authoritative coalescing & verification path.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_coalesced_slab_reads(
    file: &File,
    direct_file: Option<&File>,
    direct_io_report: &DirectIoProbeReport,
    aligned_slot_stride_bytes: usize,
    disk_items: &[DiskReadItem],
    recycle_pool: Option<&Mutex<Vec<Vec<u8>>>>,
    label: &'static str,
) -> Result<CoalescedSlabReadSummary, DiskReadErr> {
    if disk_items.is_empty() {
        return Ok(CoalescedSlabReadSummary::default());
    }
    let wall_t0 = Instant::now();
    const MAX_COALESCED_RUN_BYTES: usize = 4 * 1024 * 1024;
    let stride = aligned_slot_stride_bytes.max(1);
    let max_run_slots = (MAX_COALESCED_RUN_BYTES / stride).max(1);

    let mut sorted: Vec<DiskReadItem> = disk_items.to_vec();
    sorted.sort_unstable_by_key(|item| (item.slot_idx, !item.prefer_buffered));
    for i in 1..sorted.len() {
        if sorted[i].slot_idx == sorted[i - 1].slot_idx {
            sorted[i].prefer_buffered |= sorted[i - 1].prefer_buffered;
        }
    }

    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = 0usize;
    for i in 1..sorted.len() {
        let prev = sorted[i - 1].slot_idx;
        let cur = sorted[i].slot_idx;
        let same_mode = sorted[i].prefer_buffered == sorted[i - 1].prefer_buffered;
        let contiguous = cur == prev || cur == prev.saturating_add(1);
        let span_slots = cur.saturating_sub(sorted[run_start].slot_idx) + 1;
        if !same_mode || !contiguous || span_slots > max_run_slots {
            runs.push((run_start, i));
            run_start = i;
        }
    }
    runs.push((run_start, sorted.len()));
    let coalesced_requests = runs.len();
    let avail = std::thread::available_parallelism().map_or(8, |n| n.get());
    // Share the 12-thread verification budget across runs instead of disabling intra-run
    // parallelism as soon as `runs.len() == 2` (which serialized skewed multi-run waves onto
    // one core).
    let max_verify_workers = (avail.min(12) / runs.len().max(1)).clamp(1, 8);

    // (run, logical, amp, direct_bytes, page_cache_bytes, io_ns, verify_ns)
    type DetailedRunResult = Result<(VerifiedDiskRun, u64, u64, u64, u64, u64, u64), DiskReadErr>;
    let run_one = |start: usize, end: usize| -> DetailedRunResult {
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
        let logical_bytes: u64 = slice.iter().map(|it| it.len as u64).sum();
        // Sum `max(it.len)` once per distinct physical `slot_idx` so duplicate requests for the
        // same slot cannot mask real physical read amplification (padding or O_DIRECT alignment).
        let mut unique_logical_bytes = 0u64;
        let mut prev_slot: Option<(usize, usize)> = None;
        for it in slice {
            match prev_slot {
                Some((s, max_len)) if s == it.slot_idx => {
                    prev_slot = Some((s, max_len.max(it.len)));
                }
                Some((_, max_len)) => {
                    unique_logical_bytes = unique_logical_bytes.saturating_add(max_len as u64);
                    prev_slot = Some((it.slot_idx, it.len));
                }
                None => {
                    prev_slot = Some((it.slot_idx, it.len));
                }
            }
        }
        if let Some((_, max_len)) = prev_slot {
            unique_logical_bytes = unique_logical_bytes.saturating_add(max_len as u64);
        }
        let use_direct =
            direct_file.is_some() && direct_io_report.active && !slice[0].prefer_buffered;
        let (read_bytes, mem_align) = if use_direct {
            let ralign = direct_io_report.alignment.read_offset_align_bytes.max(1);
            let aligned = align_up_checked_usize(run_bytes, ralign).ok_or_else(|| {
                let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                (
                    bad,
                    EngError::Checkpoint(format!("{label}: NVMe direct run length overflow")),
                )
            })?;
            (aligned, direct_io_report.alignment.mem_align_bytes.max(1))
        } else {
            (run_bytes, 1usize)
        };
        let need_buf_len = if use_direct && mem_align > 1 {
            read_bytes
                .checked_add(mem_align.saturating_sub(1))
                .ok_or_else(|| {
                    let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                    (
                        bad,
                        EngError::Checkpoint(format!(
                            "{label}: NVMe direct buffer length overflow"
                        )),
                    )
                })?
        } else {
            read_bytes
        };
        let mut buf = recycle_pool
            .and_then(|pool| {
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                pop_best_fit_read_buf(&mut guard, need_buf_len)
            })
            .unwrap_or_default();
        if buf.len() < need_buf_len {
            if buf.is_empty() {
                buf = host_zeroed(need_buf_len).map_err(|err| {
                    let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                    (bad, err)
                })?;
            } else {
                buf.try_reserve_exact(need_buf_len - buf.len())
                    .map_err(|err| {
                        let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                        (
                            bad,
                            EngError::MemoryPlan(format!(
                                "session_park: {need_buf_len} host bytes: {err}"
                            )),
                        )
                    })?;
                buf.resize(need_buf_len, 0);
            }
        }
        let head = if use_direct && mem_align > 1 {
            let addr = buf.as_ptr() as usize;
            (mem_align - (addr % mem_align)) % mem_align
        } else {
            0usize
        };
        let target_file = if use_direct {
            direct_file.unwrap_or(file)
        } else {
            file
        };
        let file_off = (first_slot as u64).saturating_mul(stride as u64);
        let io_t0 = Instant::now();
        let actual_read_bytes = if use_direct {
            crate::family::expert_bank::host_tier::read_at_least_retry(
                target_file,
                file_off,
                &mut buf[head..head + read_bytes],
                run_bytes,
            )
            .map_err(|e| {
                let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                (
                    bad,
                    EngError::Checkpoint(format!("{label}: NVMe spill read failed: {e}")),
                )
            })? as u64
        } else {
            read_exact_at(target_file, file_off, &mut buf[head..head + read_bytes]).map_err(
                |e| {
                    let bad: Vec<ChunkId> = slice.iter().map(|it| it.chunk_id).collect();
                    (
                        bad,
                        EngError::Checkpoint(format!("{label}: NVMe spill read failed: {e}")),
                    )
                },
            )?;
            read_bytes as u64
        };
        let run_io_ns = u64::try_from(io_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let amp_bytes = actual_read_bytes.saturating_sub(unique_logical_bytes);
        let (direct_bytes, cache_bytes) = if use_direct {
            (actual_read_bytes, 0)
        } else {
            (0, actual_read_bytes)
        };
        let verify_t0 = Instant::now();
        let (locs, bad_cids) =
            verify_run_digests(&buf, head, first_slot, stride, slice, max_verify_workers);
        let run_verify_ns = u64::try_from(verify_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if !bad_cids.is_empty() {
            return Err((
                bad_cids,
                EngError::Checkpoint(format!(
                    "{label}: NVMe spill block failed digest verification"
                )),
            ));
        }
        Ok((
            VerifiedDiskRun { items: locs, buf },
            logical_bytes,
            amp_bytes,
            direct_bytes,
            cache_bytes,
            run_io_ns,
            run_verify_ns,
        ))
    };

    let results: Vec<DetailedRunResult> = if runs.len() <= 1 {
        runs.iter().map(|&(s, e)| run_one(s, e)).collect()
    } else {
        let workers = runs.len().min(avail).min(12);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let collected: Mutex<Vec<DetailedRunResult>> = Mutex::new(Vec::with_capacity(runs.len()));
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
    let mut logical_read_bytes = 0u64;
    let mut read_amplification_bytes = 0u64;
    let mut direct_nvme_read_bytes = 0u64;
    let mut page_cache_read_bytes = 0u64;
    let mut io_ns = 0u64;
    let mut verify_ns = 0u64;
    let mut all_bad = Vec::new();
    let mut first_err: Option<EngError> = None;
    for r in results {
        match r {
            Ok((run, logical, amp, direct_b, cache_b, r_io_ns, r_verify_ns)) => {
                verified.push(run);
                logical_read_bytes = logical_read_bytes.saturating_add(logical);
                read_amplification_bytes = read_amplification_bytes.saturating_add(amp);
                direct_nvme_read_bytes = direct_nvme_read_bytes.saturating_add(direct_b);
                page_cache_read_bytes = page_cache_read_bytes.saturating_add(cache_b);
                io_ns = io_ns.saturating_add(r_io_ns);
                verify_ns = verify_ns.saturating_add(r_verify_ns);
            }
            Err((bad, err)) => {
                all_bad.extend(bad);
                first_err.get_or_insert(err);
            }
        }
    }
    if !all_bad.is_empty() || first_err.is_some() {
        return Err((
            all_bad,
            first_err.unwrap_or_else(|| {
                EngError::Checkpoint(format!(
                    "{label}: NVMe spill block failed digest verification"
                ))
            }),
        ));
    }
    let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok(CoalescedSlabReadSummary {
        runs: verified,
        coalesced_requests,
        logical_read_bytes,
        read_amplification_bytes,
        direct_nvme_read_bytes,
        page_cache_read_bytes,
        io_ns,
        verify_ns,
        wall_ns,
    })
}

struct ChunkLruNode {
    id: ChunkId,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Intrusive doubly-linked LRU keyed by `ChunkId` (`O(1)` push/touch/remove, `O(M)` batch touch,
/// zero `VecDeque` scans or `memmove` shifts).
#[derive(Default)]
struct ChunkLru {
    nodes: Vec<Option<ChunkLruNode>>,
    free: Vec<usize>,
    by_id: HashMap<ChunkId, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl std::fmt::Debug for ChunkLru {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for ChunkLru {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

struct ChunkLruIter<'a> {
    nodes: &'a [Option<ChunkLruNode>],
    cur: Option<usize>,
}

impl<'a> Iterator for ChunkLruIter<'a> {
    type Item = &'a ChunkId;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.cur?;
        let node = self.nodes[idx].as_ref().expect("live ChunkLru node");
        self.cur = node.next;
        Some(&node.id)
    }
}

impl ChunkLru {
    fn new() -> Self {
        Self::default()
    }

    fn len(&self) -> usize {
        self.by_id.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[cfg(test)]
    fn front(&self) -> Option<&ChunkId> {
        self.head
            .and_then(|idx| self.nodes[idx].as_ref())
            .map(|n| &n.id)
    }

    #[cfg(test)]
    fn back(&self) -> Option<&ChunkId> {
        self.tail
            .and_then(|idx| self.nodes[idx].as_ref())
            .map(|n| &n.id)
    }

    fn unlink(&mut self, idx: usize) {
        let (prev, next) = {
            let node = self.nodes[idx].as_mut().expect("live ChunkLru node");
            (node.prev.take(), node.next.take())
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev ChunkLru node").next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].as_mut().expect("next ChunkLru node").prev = prev,
            None => self.tail = prev,
        }
    }

    fn link_tail(&mut self, idx: usize) {
        let old_tail = self.tail;
        {
            let node = self.nodes[idx].as_mut().expect("live ChunkLru node");
            node.prev = old_tail;
            node.next = None;
        }
        match old_tail {
            Some(t) => self.nodes[t].as_mut().expect("tail ChunkLru node").next = Some(idx),
            None => self.head = Some(idx),
        }
        self.tail = Some(idx);
    }

    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.link_tail(idx);
    }

    fn touch_if_present(&mut self, id: &ChunkId) -> bool {
        let Some(&idx) = self.by_id.get(id) else {
            return false;
        };
        self.move_to_tail(idx);
        true
    }

    fn push_back(&mut self, id: ChunkId) {
        if let Some(&idx) = self.by_id.get(&id) {
            self.move_to_tail(idx);
            return;
        }
        let node = ChunkLruNode {
            id,
            prev: None,
            next: None,
        };
        let idx = match self.free.pop() {
            Some(slot) => {
                self.nodes[slot] = Some(node);
                slot
            }
            None => {
                let slot = self.nodes.len();
                self.nodes.push(Some(node));
                slot
            }
        };
        self.by_id.insert(id, idx);
        self.link_tail(idx);
    }

    fn remove(&mut self, id: &ChunkId) -> bool {
        let Some(idx) = self.by_id.remove(id) else {
            return false;
        };
        self.unlink(idx);
        self.nodes[idx] = None;
        self.free.push(idx);
        true
    }

    fn iter(&self) -> ChunkLruIter<'_> {
        ChunkLruIter {
            nodes: &self.nodes,
            cur: self.head,
        }
    }
}

/// Bounded reusable freelist NVMe spill file for cold 128-token KV blocks with digest verification
/// and optional direct-I/O aligned extents.
pub(crate) struct FreelistSpillStore {
    #[cfg(unix)]
    file: Option<File>,
    #[cfg(unix)]
    direct_file: Option<File>,
    #[cfg(unix)]
    path: PathBuf,
    /// `(st_dev, st_ino)` captured from the open slab handle.
    #[cfg(unix)]
    identity: (u64, u64),
    #[cfg(unix)]
    writer_tx: Option<mpsc::SyncSender<SpillMsg>>,
    #[cfg(unix)]
    writer_join: Option<std::thread::JoinHandle<()>>,
    direct_io_report: DirectIoProbeReport,
    shared: Arc<Mutex<SpillShared>>,
    #[cfg(not(unix))]
    mem_slots: Vec<Vec<u8>>,
    budget: Option<Arc<SharedDiskBudget>>,
    slab_source_id: u64,
    unresolved_orphans_on_open: bool,
    slot_stride_bytes: usize,
    aligned_slot_stride_bytes: usize,
    max_slots: Option<usize>,
    free_slots: FreeSlotPool,
    high_water_slots: usize,
    next_op_seq: u64,
    slots: HashMap<ChunkId, SpillSlotMeta>,
    lru: ChunkLru,
    written_entries: u32,
    written_bytes: u64,
    evicted_entries: u32,
    read_bytes: u64,
    read_requests: u64,
    read_amplification_bytes: u64,
    direct_nvme_read_bytes: u64,
    page_cache_read_bytes: u64,
    read_io_ns: u64,
    read_verify_ns: u64,
    last_read_metrics: SlabBatchMetrics,
    read_recycle_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    read_pool_disabled: Arc<AtomicBool>,
    #[cfg(unix)]
    d2h_pool_gen: u64,
    #[cfg(test)]
    inject_write_failure: bool,
    #[cfg(test)]
    inject_truncate_failure: bool,
    #[cfg(test)]
    inject_unlink_failure: bool,
    #[cfg(test)]
    reclaim_sync_count: usize,
}

impl FreelistSpillStore {
    #[cfg(test)]
    pub(crate) fn open(
        dir: &Path,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
    ) -> Result<Self, EngError> {
        Self::open_with_direct_io(
            dir,
            slot_stride_bytes,
            max_bytes,
            DirectIoRequest::DefaultOff,
        )
    }

    pub(crate) fn open_with_direct_io(
        dir: &Path,
        slot_stride_bytes: usize,
        max_bytes: Option<u64>,
        direct_io_req: DirectIoRequest,
    ) -> Result<Self, EngError> {
        if slot_stride_bytes == 0 {
            return Err(bad_request("NVMe spill slot_stride_bytes must be nonzero"));
        }
        let max_bytes = Some(crate::family::kv_disk::bounded_slab_max_bytes(
            dir, max_bytes,
        )?);
        #[cfg(unix)]
        let (
            file,
            direct_file,
            path,
            direct_io_report,
            aligned_slot_stride_bytes,
            identity,
            unresolved_orphans_on_open,
        ) = {
            let pid = std::process::id();
            let (file, path, unresolved_orphans) =
                crate::family::step::dormant_stage::open_locked_slab_checked(
                    dir,
                    &[HONEYCOMB_SLAB_PREFIX],
                    || {
                        let seq = PARK_SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
                        format!("{HONEYCOMB_SLAB_PREFIX}{pid}-{seq}.slab")
                    },
                    "session park NVMe spill directory",
                )?;
            let identity = {
                use std::os::unix::fs::MetadataExt;
                file.metadata()
                    .map(|meta| (meta.dev(), meta.ino()))
                    .unwrap_or((0, 0))
            };
            #[cfg(target_os = "linux")]
            try_set_nocow(&path);
            let (mut direct_file, mut report) = open_slab_direct_rw(&path, &file, direct_io_req);
            let aligned_stride = if direct_file.is_some() && report.active {
                match report
                    .alignment
                    .stride_align_bytes()
                    .and_then(|salign| align_up_checked_usize(slot_stride_bytes, salign))
                {
                    Some(aligned) => aligned,
                    None => {
                        direct_file = None;
                        report = DirectIoProbeReport::buffered(
                            report.alignment.fs_block_size_bytes,
                            report.filesystem.clone(),
                            DirectIoFallbackReason::UnalignedGeometry,
                        );
                        slot_stride_bytes
                    }
                }
            } else {
                slot_stride_bytes
            };
            (
                file,
                direct_file,
                path,
                report,
                aligned_stride,
                identity,
                unresolved_orphans,
            )
        };
        #[cfg(not(unix))]
        let (direct_io_report, aligned_slot_stride_bytes, unresolved_orphans_on_open) = {
            let _ = dir;
            let reason = match direct_io_req {
                DirectIoRequest::DefaultOff => {
                    crate::family::expert_bank::host_tier::DirectIoFallbackReason::ExperimentalDefaultOff
                }
                DirectIoRequest::ForceBuffered => {
                    crate::family::expert_bank::host_tier::DirectIoFallbackReason::DisabledByOperator
                }
                DirectIoRequest::OptIn => {
                    crate::family::expert_bank::host_tier::DirectIoFallbackReason::UnsupportedPlatform
                }
            };
            (
                DirectIoProbeReport::buffered(4096, None, reason),
                slot_stride_bytes,
                false,
            )
        };
        let max_slots = match max_bytes {
            None => None,
            Some(0) => {
                #[cfg(unix)]
                {
                    drop(direct_file);
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                }
                return Err(bad_request("NVMe spill max_bytes must be nonzero"));
            }
            Some(b) => {
                let stride_u64 = aligned_slot_stride_bytes as u64;
                if b < stride_u64 {
                    #[cfg(unix)]
                    {
                        drop(direct_file);
                        drop(file);
                        let _ = std::fs::remove_file(&path);
                    }
                    return Err(EngError::MemoryPlan(format!(
                        "session_park: NVMe max_bytes ({b}) is below one block stride ({aligned_slot_stride_bytes} B)"
                    )));
                }
                Some(usize::try_from(b / stride_u64).unwrap_or(usize::MAX))
            }
        };
        #[cfg(unix)]
        let (file, direct_file, writer_tx, writer_join, shared) = {
            let worker_file = file.try_clone().map_err(|e| {
                let _ = std::fs::remove_file(&path);
                EngError::Checkpoint(format!(
                    "session_park: failed to clone NVMe spill fd {}: {e}",
                    path.display()
                ))
            })?;
            let direct_worker_file = direct_file
                .as_ref()
                .map(|df| {
                    df.try_clone().map_err(|e| {
                        let _ = std::fs::remove_file(&path);
                        EngError::Checkpoint(format!(
                            "session_park: failed to clone direct NVMe spill fd {}: {e}",
                            path.display()
                        ))
                    })
                })
                .transpose()?;
            let (tx, rx) = mpsc::sync_channel::<SpillMsg>(SPILL_WRITER_QUEUE_CAP);
            let shared = Arc::new(Mutex::new(SpillShared::default()));
            let shared_bg = Arc::clone(&shared);
            let report_bg = direct_io_report.clone();
            let handle = std::thread::Builder::new()
                .name("fifi-spill-wr".to_owned())
                .spawn(move || {
                    run_spill_writer(worker_file, direct_worker_file, report_bg, rx, shared_bg)
                })
                .map_err(|e| {
                    let _ = std::fs::remove_file(&path);
                    EngError::Checkpoint(format!(
                        "session_park: failed to spawn NVMe spill writer: {e}"
                    ))
                })?;
            (Some(file), direct_file, Some(tx), Some(handle), shared)
        };
        #[cfg(not(unix))]
        let shared = Arc::new(Mutex::new(SpillShared::default()));
        direct_io_report.emit_open_trace(
            "session_park_nvme",
            direct_io_req,
            slot_stride_bytes,
            aligned_slot_stride_bytes,
        );
        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(unix)]
            direct_file,
            #[cfg(unix)]
            path,
            #[cfg(unix)]
            identity,
            #[cfg(unix)]
            writer_tx,
            #[cfg(unix)]
            writer_join,
            direct_io_report,
            shared,
            #[cfg(not(unix))]
            mem_slots: Vec::new(),
            budget: None,
            slab_source_id: SharedDiskBudget::next_honeycomb_slab_source_id(),
            unresolved_orphans_on_open,
            slot_stride_bytes,
            aligned_slot_stride_bytes,
            max_slots,
            free_slots: FreeSlotPool::new(),
            high_water_slots: 0,
            next_op_seq: 1,
            slots: HashMap::new(),
            lru: ChunkLru::new(),
            written_entries: 0,
            written_bytes: 0,
            evicted_entries: 0,
            read_bytes: 0,
            read_requests: 0,
            read_amplification_bytes: 0,
            direct_nvme_read_bytes: 0,
            page_cache_read_bytes: 0,
            read_io_ns: 0,
            read_verify_ns: 0,
            last_read_metrics: SlabBatchMetrics::default(),
            read_recycle_pool: Arc::new(Mutex::new(Vec::new())),
            read_pool_disabled: Arc::new(AtomicBool::new(false)),
            #[cfg(unix)]
            d2h_pool_gen: 0,
            #[cfg(test)]
            inject_write_failure: false,
            #[cfg(test)]
            inject_truncate_failure: false,
            #[cfg(test)]
            inject_unlink_failure: false,
            #[cfg(test)]
            reclaim_sync_count: 0,
        })
    }

    pub(crate) fn direct_io_report(&self) -> &DirectIoProbeReport {
        &self.direct_io_report
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn aligned_slot_stride_bytes(&self) -> usize {
        self.aligned_slot_stride_bytes
    }

    /// Mutually distinct physical storage accounting for this spill slab.
    /// Excludes entries that are still strictly in-flight (not yet written/committed on disk)
    /// from live `logical_payload_bytes` and `aligned_extent_bytes`, reporting them exclusively
    /// in `in_flight_reservation_bytes` to prevent double counting before write commit.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn physical_accounting(&self) -> SlabPhysicalAccounting {
        let stride = self.aligned_slot_stride_bytes as u64;
        let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let is_live_committed = |m: &&SpillSlotMeta| -> bool {
            match m.budget_state {
                SlotBudgetState::None | SlotBudgetState::Committed => true,
                SlotBudgetState::InFlight => {
                    #[cfg(unix)]
                    {
                        guard.committed_ops.contains(&m.op_seq)
                            || guard.completed_digests.contains_key(&m.op_seq)
                    }
                    #[cfg(not(unix))]
                    {
                        false
                    }
                }
            }
        };
        let mut live_slots = 0u64;
        let mut logical_payload_bytes = 0u64;
        for m in self.slots.values().filter(is_live_committed) {
            live_slots = live_slots.saturating_add(1);
            logical_payload_bytes = logical_payload_bytes.saturating_add(m.len as u64);
        }
        let aligned_extent_bytes = live_slots.saturating_mul(stride);
        let padding_overhead_bytes = aligned_extent_bytes.saturating_sub(logical_payload_bytes);
        let fallback_apparent = self.physical_bytes();
        #[cfg(unix)]
        let (apparent_file_bytes, physical_allocated_bytes) = self
            .file
            .as_ref()
            .map_or((fallback_apparent, fallback_apparent), |f| {
                query_file_footprint(f, fallback_apparent)
            });
        #[cfg(not(unix))]
        let (apparent_file_bytes, physical_allocated_bytes) =
            (fallback_apparent, fallback_apparent);
        let in_flight_reservation_bytes =
            (guard.pending_reservations.len() as u64).saturating_mul(stride);
        let reclaim_high = self
            .free_slots
            .trailing_high_water(self.high_water_slots, |top| {
                !guard.fenced_slots.contains_key(&top)
                    && !guard.writer_active_slots.contains_key(&top)
            });
        drop(guard);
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
            in_flight_reservation_bytes,
            reclaimable_bytes,
        }
    }

    fn sync_budget_slab(&self) {
        if let Some(ref budget) = self.budget {
            budget.set_honeycomb_slab_accounting(self.slab_source_id, self.physical_accounting());
        }
    }

    pub(crate) fn has_shared_budget(&self) -> bool {
        self.budget.is_some()
    }

    /// Attaches the authoritative [`SharedDiskBudget`] and accounts the current physical slab
    /// footprint without double-counting already tracked slots or holes.
    pub(crate) fn attach_shared_budget(&mut self, budget: Arc<SharedDiskBudget>) {
        if self
            .budget
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &budget))
        {
            self.sync_budget_slab();
            return;
        }
        self.flush();
        let phys = self.physical_bytes();
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let prev_committed = guard.tracked_committed_bytes;
        for meta in self.slots.values_mut() {
            meta.budget_bytes = self.aligned_slot_stride_bytes as u64;
            meta.budget_state = SlotBudgetState::Committed;
            guard.committed_ops.remove(&meta.op_seq);
        }
        guard.tracked_committed_bytes = phys;
        drop(guard);
        if let Some(old_budget) = self.budget.take() {
            old_budget.remove_honeycomb_slab_accounting(self.slab_source_id);
            if prev_committed > 0 {
                old_budget.release_committed(SharedDiskTier::Honeycomb, prev_committed);
            }
        }
        budget.seed_tier(
            SharedDiskTier::Honeycomb,
            phys,
            u64::from(self.evicted_entries),
        );
        if let Some(parent) = self.path.parent()
            && parent.exists()
        {
            let _ = budget.attach_local_storage_backing_if_unset(
                parent,
                crate::family::kv_disk::MIN_FREE_RESERVE,
            );
            if !self.unresolved_orphans_on_open {
                let _ = budget.reconcile_ledger_orphans();
            }
        }
        self.budget = Some(budget);
        self.sync_budget_slab();
    }

    /// Acquires RAII active-reader eviction fences covering `chunk_ids` across both this store
    /// and any attached [`SharedDiskBudget`].
    pub(crate) fn acquire_reader_fences(&self, chunk_ids: &[ChunkId]) -> SpillReaderFences {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = Vec::with_capacity(chunk_ids.len());
        let mut budget_fences = Vec::new();
        for &cid in chunk_ids {
            *guard.active_readers.entry(cid).or_insert(0) += 1;
            let slot_opt = self.slots.get(&cid).map(|m| m.slot_idx);
            if let Some(slot_idx) = slot_opt {
                *guard.fenced_slots.entry(slot_idx).or_insert(0) += 1;
            }
            held.push((cid, slot_opt));
            if let Some(ref budget) = self.budget {
                budget_fences.push(budget.acquire_reader_fence_bytes(
                    SharedDiskResource::HoneycombChunk(cid),
                    self.aligned_slot_stride_bytes as u64,
                ));
            }
        }
        SpillReaderFences {
            shared: Arc::clone(&self.shared),
            held,
            _budget_fences: budget_fences,
        }
    }

    pub(crate) fn is_reader_fenced(&self, chunk_id: &ChunkId) -> bool {
        let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_readers.contains_key(chunk_id) {
            return true;
        }
        if let Some(meta) = self.slots.get(chunk_id)
            && guard.fenced_slots.contains_key(&meta.slot_idx)
        {
            return true;
        }
        drop(guard);
        self.budget
            .as_ref()
            .is_some_and(|b| b.is_reader_fenced(&SharedDiskResource::HoneycombChunk(*chunk_id)))
    }

    #[cfg(test)]
    pub(crate) fn active_reader_count(&self, chunk_id: &ChunkId) -> usize {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_readers
            .get(chunk_id)
            .copied()
            .unwrap_or(0)
    }

    fn return_or_defer_slot(
        free_slots: &mut FreeSlotPool,
        guard: &mut SpillShared,
        slot_idx: usize,
    ) {
        if guard.fenced_slots.contains_key(&slot_idx)
            || guard.writer_active_slots.contains_key(&slot_idx)
        {
            if !guard.deferred_slot_reclaims.contains(&slot_idx) {
                guard.deferred_slot_reclaims.push(slot_idx);
            }
        } else {
            free_slots.insert(slot_idx);
        }
    }

    fn release_or_defer_old_slot(
        free_slots: &mut FreeSlotPool,
        guard: &mut SpillShared,
        old: &SpillSlotMeta,
    ) {
        // If the background writer is currently servicing this op or holding the slot, keep its
        // reservation live until the worker exits `write_exact_at` and commits/retires the job.
        if guard.writer_active_slots.contains_key(&old.slot_idx)
            && guard.pending_reservations.contains_key(&old.op_seq)
        {
            #[cfg(unix)]
            guard.cancelled_ops.insert(old.op_seq);
        } else {
            guard.committed_ops.remove(&old.op_seq);
            if let Some(pending_res) = guard.pending_reservations.remove(&old.op_seq) {
                #[cfg(unix)]
                guard.cancelled_ops.insert(old.op_seq);
                drop(pending_res);
            }
            #[cfg(unix)]
            {
                guard.inflight.remove(&old.op_seq);
                guard.completed_digests.remove(&old.op_seq);
                guard.failed_ops.remove(&old.op_seq);
            }
        }
        Self::return_or_defer_slot(free_slots, guard, old.slot_idx);
    }

    fn finish_slot_reclaim(&mut self, eviction_delta: u64) {
        #[cfg(test)]
        {
            self.reclaim_sync_count += 1;
        }
        self.shrink_trailing_free_slots();
        self.compact_if_empty();
        if let Some(ref budget) = self.budget {
            budget.remove_honeycomb_slab_accounting(self.slab_source_id);
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            let phys = self.physical_bytes();
            let stride = self.aligned_slot_stride_bytes as u64;
            let in_flight = (guard.pending_reservations.len() as u64).saturating_mul(stride);
            let expected_committed = phys.saturating_sub(in_flight);
            let prev = guard.tracked_committed_bytes;
            if expected_committed != prev || eviction_delta > 0 {
                budget.reconcile_tier(
                    SharedDiskTier::Honeycomb,
                    prev,
                    expected_committed,
                    0,
                    eviction_delta,
                );
                guard.tracked_committed_bytes = expected_committed;
            }
        }
        self.sync_budget_slab();
    }

    fn reclaim_deferred_state(&mut self) {
        let (reclaimed_slots, ready_removals, failed_seqs) = {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            let mut freed = Vec::new();
            let mut idx = guard.deferred_slot_reclaims.len();
            while idx > 0 {
                idx -= 1;
                let s = guard.deferred_slot_reclaims[idx];
                if !guard.fenced_slots.contains_key(&s)
                    && !guard.writer_active_slots.contains_key(&s)
                {
                    guard.deferred_slot_reclaims.swap_remove(idx);
                    freed.push(s);
                }
            }
            let ready_rem: Vec<ChunkId> = guard
                .deferred_chunk_removals
                .iter()
                .copied()
                .filter(|cid| !guard.active_readers.contains_key(cid))
                .collect();
            for cid in &ready_rem {
                guard.deferred_chunk_removals.remove(cid);
            }
            #[cfg(unix)]
            let failed_seqs = std::mem::take(&mut guard.failed_op_seqs);
            #[cfg(not(unix))]
            let failed_seqs: Vec<u64> = Vec::new();
            (freed, ready_rem, failed_seqs)
        };
        for slot_idx in reclaimed_slots {
            self.free_slots.insert(slot_idx);
        }
        let mut removed_cids = Vec::new();
        if !failed_seqs.is_empty() {
            let failed_cids: Vec<ChunkId> = self
                .slots
                .iter()
                .filter(|(_, m)| failed_seqs.contains(&m.op_seq))
                .map(|(cid, _)| *cid)
                .collect();
            for cid in failed_cids {
                if self.remove_without_reclaim(&cid) {
                    removed_cids.push(cid);
                }
            }
        }
        for cid in ready_removals {
            if self.remove_without_reclaim(&cid) {
                removed_cids.push(cid);
            }
        }
        for cid in &removed_cids {
            self.lru.remove(cid);
        }
        self.finish_slot_reclaim(0);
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
        self.reclaim_deferred_state();
    }

    fn sync_completed_budget_states(&mut self) {
        #[cfg(unix)]
        {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            let completed: Vec<(u64, [u8; 32])> = guard.completed_digests.drain().collect();
            for (seq, d) in completed {
                guard.committed_ops.remove(&seq);
                for meta in self.slots.values_mut() {
                    if meta.op_seq == seq {
                        meta.digest = Some(d);
                        if matches!(meta.budget_state, SlotBudgetState::InFlight) {
                            meta.budget_state = SlotBudgetState::Committed;
                        }
                    }
                }
            }
            let committed_only: Vec<u64> = guard.committed_ops.iter().copied().collect();
            for seq in committed_only {
                for meta in self.slots.values_mut() {
                    if meta.op_seq == seq && matches!(meta.budget_state, SlotBudgetState::InFlight)
                    {
                        meta.budget_state = SlotBudgetState::Committed;
                        guard.committed_ops.remove(&seq);
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    fn drain_completed_digests(&mut self) {
        self.sync_completed_budget_states();
        self.sync_budget_slab();
    }

    pub(crate) fn contains(&self, chunk_id: &ChunkId) -> bool {
        self.slots.contains_key(chunk_id)
    }

    /// Returns `true` only for a `chunk_id` with a finished, checked NVMe digest that is neither
    /// pending deferred removal nor marked failed by the background writer.
    pub(crate) fn has_committed_slot(&self, chunk_id: &ChunkId) -> bool {
        let Some(meta) = self.slots.get(chunk_id) else {
            return false;
        };
        if meta.digest.is_none() {
            return false;
        }
        #[cfg(unix)]
        {
            let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            if guard.deferred_chunk_removals.contains(chunk_id)
                || guard.failed_op_seqs.contains(&meta.op_seq)
            {
                return false;
            }
        }
        true
    }

    pub(crate) fn touch(&mut self, chunk_id: &ChunkId) -> bool {
        if self.lru.touch_if_present(chunk_id) {
            return true;
        }
        if !self.slots.contains_key(chunk_id) {
            return false;
        }
        self.lru.push_back(*chunk_id);
        true
    }

    /// Moves all present `cids` to the MRU tail in `O(cids.len())`, preserving exact sequential
    /// `touch()` eviction ordering (including repeated touches and duplicate block identities).
    pub(crate) fn touch_batch(&mut self, cids: &[ChunkId]) {
        if cids.is_empty() || self.slots.is_empty() {
            return;
        }
        for cid in cids {
            if !self.lru.touch_if_present(cid) && self.slots.contains_key(cid) {
                self.lru.push_back(*cid);
            }
        }
    }

    fn alloc_slot(&mut self) -> Result<(usize, bool), EngError> {
        if let Some(slot_idx) = self.free_slots.pop_lowest() {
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
            self.free_slots.insert(slot_idx);
        } else if self.high_water_slots == slot_idx + 1 {
            self.high_water_slots -= 1;
        } else {
            self.free_slots.insert(slot_idx);
        }
    }

    /// Reclaims trailing free slots above the highest allocated/fenced slot only on successful
    /// `.slab` truncation. A failed truncation keeps physical charges in place.
    fn shrink_trailing_free_slots(&mut self) {
        let target_high = self
            .free_slots
            .trailing_high_water(self.high_water_slots, |_| true);
        if target_high < self.high_water_slots {
            let target_bytes =
                (target_high as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
            #[cfg(unix)]
            let truncated_ok = {
                if let Some(tx) = &self.writer_tx {
                    let (ack_tx, ack_rx) = mpsc::sync_channel(1);
                    if tx.send(SpillMsg::Flush(ack_tx)).is_ok() {
                        let _ = ack_rx.recv();
                    }
                }
                #[cfg(test)]
                let forced_fail = self.inject_truncate_failure;
                #[cfg(not(test))]
                let forced_fail = false;
                !forced_fail
                    && self
                        .file
                        .as_ref()
                        .is_some_and(|f| f.set_len(target_bytes).is_ok())
            };
            #[cfg(not(unix))]
            let truncated_ok = {
                #[cfg(test)]
                let forced_fail = self.inject_truncate_failure;
                #[cfg(not(test))]
                let forced_fail = false;
                if !forced_fail {
                    self.mem_slots.truncate(target_high);
                    true
                } else {
                    false
                }
            };
            if truncated_ok {
                self.high_water_slots = target_high;
                self.free_slots.truncate_to(target_high);
            }
        }
    }

    fn compact_if_empty(&mut self) {
        if self.slots.is_empty() {
            let empty_fences = {
                let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.fenced_slots.is_empty()
                    && guard.deferred_slot_reclaims.is_empty()
                    && guard.writer_active_slots.is_empty()
            };
            if !empty_fences {
                return;
            }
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
            #[cfg(unix)]
            let truncated_ok = {
                #[cfg(test)]
                let forced_fail = self.inject_truncate_failure;
                #[cfg(not(test))]
                let forced_fail = false;
                !forced_fail && self.file.as_ref().is_some_and(|f| f.set_len(0).is_ok())
            };
            #[cfg(not(unix))]
            let truncated_ok = {
                #[cfg(test)]
                let forced_fail = self.inject_truncate_failure;
                #[cfg(not(test))]
                let forced_fail = false;
                if !forced_fail {
                    self.mem_slots.clear();
                    true
                } else {
                    false
                }
            };
            if truncated_ok {
                self.high_water_slots = 0;
                self.free_slots.clear();
            }
        }
    }

    pub(crate) fn disable_d2h_block_buf_pool(&mut self) {
        self.read_pool_disabled.store(true, Ordering::Release);
        let dropped_read = {
            let mut guard = self
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(dropped_read);
        #[cfg(unix)]
        {
            self.d2h_pool_gen = self.d2h_pool_gen.wrapping_add(1);
            let dropped = {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.d2h_pool_disabled = true;
                guard.d2h_pool_gen = self.d2h_pool_gen;
                guard.d2h_block_buf_bytes = 0;
                std::mem::take(&mut guard.d2h_block_buf_pool)
            };
            drop(dropped);
        }
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn take_d2h_block_bufs(&self, out: &mut Vec<Vec<u8>>, out_bytes: &mut usize) {
        #[cfg(unix)]
        {
            let drained = {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                if guard.d2h_pool_disabled {
                    Vec::new()
                } else {
                    guard.d2h_block_buf_bytes = 0;
                    std::mem::take(&mut guard.d2h_block_buf_pool)
                }
            };
            for buf in drained {
                drop(push_d2h_block_buf(out, out_bytes, buf));
            }
        }
        #[cfg(not(unix))]
        let _ = (out, out_bytes);
    }

    #[cfg(test)]
    pub(crate) fn d2h_block_buf_pool_len(&self) -> usize {
        #[cfg(unix)]
        {
            self.shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .d2h_block_buf_pool
                .len()
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    #[cfg(test)]
    pub(crate) fn d2h_block_buf_pool_bytes(&self) -> usize {
        #[cfg(unix)]
        {
            self.shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .d2h_block_buf_bytes
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    #[cfg(test)]
    pub(crate) fn enqueue_spill(
        &mut self,
        chunk_id: ChunkId,
        bytes: Vec<u8>,
    ) -> Result<(), EngError> {
        self.enqueue_spill_parked(
            chunk_id,
            Arc::new(ParkedPayload {
                state: Vec::new(),
                kv_rows: bytes,
            }),
        )
    }

    pub(crate) fn enqueue_spill_parked(
        &mut self,
        chunk_id: ChunkId,
        bytes: Arc<ParkedPayload>,
    ) -> Result<(), EngError> {
        let byte_len = bytes.kv_rows.len();
        if byte_len > self.slot_stride_bytes {
            return Err(bad_request(format!(
                "NVMe spill block ({byte_len} B) exceeds slot_stride_bytes ({})",
                self.slot_stride_bytes
            )));
        }
        self.reclaim_deferred_state();
        self.sync_completed_budget_states();
        let pending_removal = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deferred_chunk_removals
            .contains(&chunk_id);
        if !pending_removal
            && let Some(existing) = self.slots.get(&chunk_id)
            && existing.len == byte_len
        {
            self.touch(&chunk_id);
            return Ok(());
        }
        let slot_budget_bytes = self.aligned_slot_stride_bytes as u64;
        // Reusing an unfenced hole in `free_slots` keeps `high_water_slots` unchanged, so its
        // physical slab bytes are already committed in `SharedDiskBudget` and need no new reserve.
        let need_new_slot_budget = self.free_slots.is_empty();
        let write_reservation = if need_new_slot_budget {
            match self.budget.as_ref() {
                Some(budget) => {
                    match budget.try_reserve_write(SharedDiskTier::Honeycomb, slot_budget_bytes) {
                        Ok(res) => Some(res),
                        Err(DiskReservationErr::ExceedsQuota {
                            requested_bytes,
                            quota_bytes,
                        }) => {
                            return Err(EngError::MemoryPlan(format!(
                                "session_park: NVMe spill block ({requested_bytes} B) exceeds shared Honeycomb quota ({quota_bytes} B)"
                            )));
                        }
                        Err(DiskReservationErr::InsufficientHeadroom {
                            requested_bytes,
                            available_bytes,
                        }) => {
                            return Err(EngError::MemoryPlan(format!(
                                "session_park: NVMe spill budget exhausted ({requested_bytes} B needed, {available_bytes} B available)"
                            )));
                        }
                    }
                }
                None => None,
            }
        } else {
            None
        };
        let (slot_idx, from_free) = self.alloc_slot()?;
        #[cfg(test)]
        if self.inject_write_failure {
            drop(write_reservation);
            self.release_slot_alloc(slot_idx, from_free);
            return Err(EngError::Checkpoint(
                "session_park: injected NVMe spill write failure".to_owned(),
            ));
        }
        let op_seq = self.next_op_seq;
        self.next_op_seq = self.next_op_seq.wrapping_add(1);
        #[cfg(unix)]
        let (digest_opt, initial_budget_state) = {
            let prev_err = self
                .shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .write_err
                .take();
            if let Some(err) = prev_err {
                drop(write_reservation);
                self.release_slot_alloc(slot_idx, from_free);
                return Err(EngError::Checkpoint(format!(
                    "session_park: NVMe spill write failed: {err}"
                )));
            }
            let offset = (slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
            let state_tag = if write_reservation.is_some() {
                SlotBudgetState::InFlight
            } else if self.budget.is_some() {
                SlotBudgetState::Committed
            } else {
                SlotBudgetState::None
            };
            {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.insert(op_seq, bytes.clone());
                *guard.writer_active_slots.entry(slot_idx).or_insert(0) += 1;
                if let Some(res) = write_reservation {
                    guard.pending_reservations.insert(op_seq, res);
                }
            }
            let sent = self.writer_tx.as_ref().is_some_and(|tx| {
                tx.send(SpillMsg::Write(SpillJob {
                    op_seq,
                    slot_idx,
                    offset,
                    bytes,
                    reservation_bytes: slot_budget_bytes,
                    pool_gen: self.d2h_pool_gen,
                }))
                .is_ok()
            });
            if !sent {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.inflight.remove(&op_seq);
                release_writer_slot(&mut guard, slot_idx);
                drop(guard.pending_reservations.remove(&op_seq));
                drop(guard);
                self.release_slot_alloc(slot_idx, from_free);
                return Err(EngError::Checkpoint(
                    "session_park: NVMe spill writer channel closed".to_owned(),
                ));
            }
            (None, state_tag)
        };
        #[cfg(not(unix))]
        let (digest_opt, initial_budget_state) = {
            let d: [u8; 32] = crate::digest::sha256_bytes(bytes.kv_rows.as_slice());
            if slot_idx >= self.mem_slots.len() {
                self.mem_slots
                    .resize_with(slot_idx + 1, || vec![0u8; self.slot_stride_bytes]);
            }
            self.mem_slots[slot_idx][..byte_len].copy_from_slice(bytes.kv_rows.as_slice());
            let tag = if let Some(res) = write_reservation {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.tracked_committed_bytes = guard
                    .tracked_committed_bytes
                    .saturating_add(slot_budget_bytes);
                res.commit(slot_budget_bytes);
                SlotBudgetState::Committed
            } else if self.budget.is_some() {
                SlotBudgetState::Committed
            } else {
                SlotBudgetState::None
            };
            (Some(d), tag)
        };
        let meta = SpillSlotMeta {
            slot_idx,
            len: byte_len,
            op_seq,
            digest: digest_opt,
            budget_bytes: slot_budget_bytes,
            budget_state: initial_budget_state,
        };
        if let Some(old) = self.slots.insert(chunk_id, meta) {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.deferred_chunk_removals.remove(&chunk_id);
            Self::release_or_defer_old_slot(&mut self.free_slots, &mut guard, &old);
            drop(guard);
            self.finish_slot_reclaim(0);
        }
        self.written_entries = self.written_entries.saturating_add(1);
        self.written_bytes = self.written_bytes.saturating_add(byte_len as u64);
        self.touch(&chunk_id);
        self.sync_budget_slab();
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn cancel_inflight(&mut self, chunk_id: &ChunkId) -> bool {
        let Some(meta) = self.slots.get(chunk_id).copied() else {
            return false;
        };
        {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            let still_inflight = guard.pending_reservations.contains_key(&meta.op_seq)
                || guard.writer_active_slots.contains_key(&meta.slot_idx);
            if !still_inflight {
                return false;
            }
            #[cfg(unix)]
            guard.cancelled_ops.insert(meta.op_seq);
            self.slots.remove(chunk_id);
            Self::return_or_defer_slot(&mut self.free_slots, &mut guard, meta.slot_idx);
        }
        self.lru.remove(chunk_id);
        // Wait until the worker stops referencing `meta.slot_idx` and reclaims/truncates cleanly.
        self.flush();
        self.finish_slot_reclaim(0);
        true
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
                return Ok(Some(arc_bytes.kv_rows.clone()));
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
        let _reader_fence = self.acquire_reader_fences(&[*chunk_id]);
        #[cfg(unix)]
        {
            let offset =
                (meta.slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
            if let Some(df) = self.direct_file.as_ref()
                && self.direct_io_report.active
            {
                let ralign = self
                    .direct_io_report
                    .alignment
                    .read_offset_align_bytes
                    .max(1);
                let aligned_len = align_up_checked_usize(meta.len, ralign).ok_or_else(|| {
                    EngError::Checkpoint("session_park: direct read length overflow".to_owned())
                })?;
                let mut abuf = AlignedIoBuffer::with_alignment(
                    self.direct_io_report.alignment.mem_align_bytes,
                );
                let window = abuf.window_mut(aligned_len);
                crate::family::expert_bank::host_tier::read_at_least_retry(
                    df, offset, window, meta.len,
                )
                .map_err(|e| {
                    EngError::Checkpoint(format!(
                        "session_park: NVMe direct spill read failed: {e}"
                    ))
                })?;
                buf.copy_from_slice(&window[..meta.len]);
            } else {
                let file = self.file.as_ref().ok_or_else(|| {
                    EngError::Checkpoint("session_park: NVMe spill file closed".to_owned())
                })?;
                read_exact_at(file, offset, &mut buf).map_err(|e| {
                    EngError::Checkpoint(format!("session_park: NVMe spill read failed: {e}"))
                })?;
            }
        }
        #[cfg(not(unix))]
        {
            buf.copy_from_slice(&self.mem_slots[meta.slot_idx][..meta.len]);
        }
        let actual: [u8; 32] = crate::digest::sha256_bytes(&buf);
        if actual != expected_digest {
            drop(_reader_fence);
            self.remove(chunk_id);
            return Err(EngError::Checkpoint(
                "session_park: NVMe spill block failed sha256 verification".to_owned(),
            ));
        }
        drop(_reader_fence);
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
                        ready.push((out_idx, VerifiedBlockBytes::Ram(arc_bytes)));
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
                prefer_buffered: false,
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
    /// using an immutable borrow of the underlying slab store. Optionally reuses pre-faulted run
    /// buffers from `recycle_pool` and returns full storage/verification telemetry.
    pub(crate) fn execute_disk_read_items_summary_with_pool(
        &self,
        disk_items: &[DiskReadItem],
        recycle_pool: Option<&Mutex<Vec<Vec<u8>>>>,
    ) -> Result<CoalescedSlabReadSummary, DiskReadErr> {
        if disk_items.is_empty() {
            return Ok(CoalescedSlabReadSummary::default());
        }
        let disk_cids: Vec<ChunkId> = disk_items.iter().map(|it| it.chunk_id).collect();
        let _reader_fences = self.acquire_reader_fences(&disk_cids);
        #[cfg(unix)]
        {
            let file = self.file.as_ref().ok_or_else(|| {
                (
                    disk_cids.clone(),
                    EngError::Checkpoint("session_park: NVMe spill file closed".to_owned()),
                )
            })?;
            execute_coalesced_slab_reads(
                file,
                self.direct_file.as_ref(),
                &self.direct_io_report,
                self.aligned_slot_stride_bytes,
                disk_items,
                recycle_pool,
                "session_park",
            )
        }
        #[cfg(not(unix))]
        {
            let _ = recycle_pool;
            let wall_t0 = Instant::now();
            const MAX_COALESCED_RUN_BYTES: usize = 4 * 1024 * 1024;
            let stride = self.aligned_slot_stride_bytes;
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
            let coalesced_requests = runs.len();
            let mut verified = Vec::with_capacity(runs.len());
            let mut all_bad = Vec::new();
            let mut logical_read_bytes = 0u64;
            let mut verify_ns = 0u64;
            for &(start, end) in &runs {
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
                let mut buf = vec![0u8; run_bytes];
                let span_slots = last_slot.saturating_sub(first_slot) + 1;
                for s in 0..span_slots {
                    let dst_off = s * stride;
                    let src = &self.mem_slots[first_slot + s];
                    let copy_len = src.len().min(run_bytes.saturating_sub(s * stride));
                    buf[dst_off..dst_off + copy_len].copy_from_slice(&src[..copy_len]);
                }
                let verify_t0 = Instant::now();
                let mut locs = Vec::with_capacity(slice.len());
                for item in slice {
                    let off = (item.slot_idx - first_slot).saturating_mul(stride);
                    let payload = &buf[off..off + item.len];
                    logical_read_bytes = logical_read_bytes.saturating_add(item.len as u64);
                    let actual: [u8; 32] = crate::digest::sha256_bytes(payload);
                    if actual != item.expected_digest {
                        all_bad.push(item.chunk_id);
                    } else {
                        locs.push((item.out_idx, off, item.len));
                    }
                }
                verify_ns = verify_ns.saturating_add(
                    u64::try_from(verify_t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                verified.push(VerifiedDiskRun { items: locs, buf });
            }
            if !all_bad.is_empty() {
                return Err((
                    all_bad,
                    EngError::Checkpoint(
                        "session_park: NVMe spill block failed digest verification".to_owned(),
                    ),
                ));
            }
            let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            Ok(CoalescedSlabReadSummary {
                runs: verified,
                coalesced_requests,
                logical_read_bytes,
                read_amplification_bytes: 0,
                direct_nvme_read_bytes: 0,
                page_cache_read_bytes: logical_read_bytes,
                io_ns: 0,
                verify_ns,
                wall_ns,
            })
        }
    }

    pub(crate) fn record_read_metrics(&mut self, metrics: SlabBatchMetrics) {
        self.read_bytes = self.read_bytes.saturating_add(metrics.logical_read_bytes);
        self.read_requests = self
            .read_requests
            .saturating_add(metrics.coalesced_requests as u64);
        self.read_amplification_bytes = self
            .read_amplification_bytes
            .saturating_add(metrics.read_amplification_bytes);
        self.direct_nvme_read_bytes = self
            .direct_nvme_read_bytes
            .saturating_add(metrics.direct_nvme_read_bytes);
        self.page_cache_read_bytes = self
            .page_cache_read_bytes
            .saturating_add(metrics.page_cache_read_bytes);
        self.read_io_ns = self.read_io_ns.saturating_add(metrics.io_ns);
        self.read_verify_ns = self.read_verify_ns.saturating_add(metrics.verify_ns);
        self.last_read_metrics = metrics;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn read_metrics_totals(&self) -> SlabBatchMetrics {
        SlabBatchMetrics {
            coalesced_requests: usize::try_from(self.read_requests).unwrap_or(usize::MAX),
            logical_read_bytes: self.read_bytes,
            read_amplification_bytes: self.read_amplification_bytes,
            direct_nvme_read_bytes: self.direct_nvme_read_bytes,
            page_cache_read_bytes: self.page_cache_read_bytes,
            io_ns: self.read_io_ns,
            verify_ns: self.read_verify_ns,
            wall_ns: 0,
        }
    }

    pub(crate) fn last_read_metrics(&self) -> SlabBatchMetrics {
        self.last_read_metrics
    }

    /// Like [`Self::prepare_disk_read_items`], but marks items where `is_shared(&cid)` is true to
    /// prefer the buffered descriptor under `O_DIRECT`. Thus shared prefix blocks overflowing
    /// `park_budget_mib` hit the OS page cache instead of re-reading physical NVMe per client.
    pub(crate) fn prepare_disk_read_items_with_shared(
        &mut self,
        requests: &[(usize, ChunkId)],
        is_shared: impl Fn(&ChunkId) -> bool,
    ) -> Result<PreparedDiskReads, DiskReadErr> {
        let (ready, mut disk_items) = self.prepare_disk_read_items(requests)?;
        for item in &mut disk_items {
            item.prefer_buffered = is_shared(&item.chunk_id);
        }
        Ok((ready, disk_items))
    }

    #[cfg(test)]
    pub(crate) fn read_verified_batch(
        &mut self,
        requests: &[(usize, ChunkId)],
    ) -> Result<VerifiedBatch, DiskReadErr> {
        self.read_verified_batch_with_shared(requests, |_| false)
    }

    /// Like `Self::read_verified_batch`, but routes shared items (`is_shared(&cid)`) through the
    /// buffered descriptor under active `O_DIRECT`.
    pub(crate) fn read_verified_batch_with_shared(
        &mut self,
        requests: &[(usize, ChunkId)],
        is_shared: impl Fn(&ChunkId) -> bool,
    ) -> Result<VerifiedBatch, DiskReadErr> {
        let (mut ready, disk_items) =
            self.prepare_disk_read_items_with_shared(requests, is_shared)?;
        let summary = match self.execute_disk_read_items_summary_with_pool(
            &disk_items,
            (!self.read_pool_disabled.load(Ordering::Acquire))
                .then_some(self.read_recycle_pool.as_ref()),
        ) {
            Ok(ok) => ok,
            Err((bad, err)) => {
                for cid in &bad {
                    self.remove(cid);
                }
                return Err((bad, err));
            }
        };
        let metrics = summary.metrics();
        self.record_read_metrics(metrics);
        let coalesced = summary.coalesced_requests;
        let cids: Vec<ChunkId> = requests.iter().map(|&(_, cid)| cid).collect();
        self.touch_batch(&cids);
        for run in summary.runs {
            let shared_run = Arc::new(SlabRunBuffer::new_with_disable(
                run.buf,
                (!self.read_pool_disabled.load(Ordering::Acquire))
                    .then(|| Arc::clone(&self.read_recycle_pool)),
                Some(Arc::clone(&self.read_pool_disabled)),
            ));
            for (out_idx, off, len) in run.items {
                ready.push((
                    out_idx,
                    VerifiedBlockBytes::SlabSlice {
                        run: Arc::clone(&shared_run),
                        off,
                        len,
                    },
                ));
            }
        }
        Ok((ready, coalesced))
    }

    fn remove_without_reclaim(&mut self, chunk_id: &ChunkId) -> bool {
        if self.is_reader_fenced(chunk_id) {
            self.shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .deferred_chunk_removals
                .insert(*chunk_id);
            return false;
        }
        let Some(meta) = self.slots.remove(chunk_id) else {
            return false;
        };
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.deferred_chunk_removals.remove(chunk_id);
        Self::release_or_defer_old_slot(&mut self.free_slots, &mut guard, &meta);
        true
    }

    pub(crate) fn remove(&mut self, chunk_id: &ChunkId) -> bool {
        if !self.remove_without_reclaim(chunk_id) {
            return false;
        }
        self.lru.remove(chunk_id);
        self.finish_slot_reclaim(0);
        true
    }

    pub(crate) fn pop_lru_unpinned(
        &mut self,
        is_pinned: impl Fn(&ChunkId) -> bool,
    ) -> Option<ChunkId> {
        self.reclaim_deferred_state();
        self.sync_completed_budget_states();
        let victim = {
            let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            self.lru
                .iter()
                .find(|&id| {
                    if is_pinned(id) || guard.active_readers.contains_key(id) {
                        return false;
                    }
                    if let Some(meta) = self.slots.get(id)
                        && guard.fenced_slots.contains_key(&meta.slot_idx)
                    {
                        return false;
                    }
                    !self.budget.as_ref().is_some_and(|b| {
                        b.is_reader_fenced(&SharedDiskResource::HoneycombChunk(*id))
                    })
                })
                .copied()?
        };
        self.lru.remove(&victim);
        if let Some(meta) = self.slots.remove(&victim) {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            Self::release_or_defer_old_slot(&mut self.free_slots, &mut guard, &meta);
            drop(guard);
            self.evicted_entries = self.evicted_entries.saturating_add(1);
            self.finish_slot_reclaim(1);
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
            let offset =
                (meta.slot_idx as u64).saturating_mul(self.aligned_slot_stride_bytes as u64);
            if let Some(df) = self.direct_file.as_ref()
                && self.direct_io_report.active
            {
                let Some(salign) = self.direct_io_report.alignment.stride_align_bytes() else {
                    return false;
                };
                let Some(aligned_len) = align_up_checked_usize(meta.len.max(1), salign) else {
                    return false;
                };
                let mut abuf = AlignedIoBuffer::with_alignment(
                    self.direct_io_report.alignment.mem_align_bytes,
                );
                let window = abuf.window_mut(aligned_len);
                if crate::family::expert_bank::host_tier::read_at_least_retry(
                    df,
                    offset,
                    window,
                    meta.len.max(1),
                )
                .is_err()
                {
                    return false;
                }
                window[0] ^= 0xFF;
                return write_exact_at(df, offset, window).is_ok();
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
        #[cfg(not(unix))]
        {
            self.mem_slots[meta.slot_idx][0] ^= 0xFF;
            true
        }
    }

    /// Physical byte footprint currently allocated by this reusable freelist slab on disk
    /// (`high_water_slots * aligned_slot_stride_bytes`), bounded by the shared Honeycomb disk quota.
    pub(crate) fn physical_bytes(&self) -> u64 {
        (self.high_water_slots as u64).saturating_mul(self.aligned_slot_stride_bytes as u64)
    }

    /// Tightens the slot cap to `max_bytes` (rounded down to whole aligned block strides)
    /// while sharing physical storage quota with `--kv-cache`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn cap_max_bytes(&mut self, max_bytes: u64) -> Result<(), EngError> {
        let stride_u64 = self.aligned_slot_stride_bytes as u64;
        if max_bytes < stride_u64 {
            return Err(EngError::MemoryPlan(format!(
                "session_park: NVMe max_bytes ({max_bytes}) is below one block stride ({} B)",
                self.aligned_slot_stride_bytes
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

    #[cfg(test)]
    pub(crate) fn set_inject_truncate_failure(&mut self, fail: bool) {
        self.inject_truncate_failure = fail;
    }

    #[cfg(test)]
    pub(crate) fn set_inject_unlink_failure(&mut self, fail: bool) {
        self.inject_unlink_failure = fail;
    }

    #[cfg(all(test, unix))]
    pub(crate) fn set_write_pause_hook(&self, hook: Option<WritePauseHook>) {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_pause_hook = hook;
    }

    #[cfg(all(test, unix))]
    pub(crate) fn set_inject_partial_write_error(&self, fail: bool) {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inject_partial_write_error = fail;
    }

    #[cfg(all(test, unix))]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FreelistSpillStore {
    fn drop(&mut self) {
        #[cfg(unix)]
        let file_bytes = self
            .file
            .as_ref()
            .and_then(|file| file.metadata().ok())
            .map_or(0, |meta| meta.len());
        #[cfg(unix)]
        {
            drop(self.writer_tx.take());
            if let Some(handle) = self.writer_join.take() {
                let _ = handle.join();
            }
        }
        #[cfg(unix)]
        let unlinked = {
            #[cfg(test)]
            let forced_fail = self.inject_unlink_failure;
            #[cfg(not(test))]
            let forced_fail = false;
            let unlinked = if forced_fail {
                false
            } else {
                crate::family::step::dormant_stage::remove_file_if_identity_with_handle(
                    &self.path,
                    self.file.as_ref(),
                    self.identity,
                )
            };
            // Close our last slab file descriptors before releasing budget credits so kernel
            // blocks held by this unlinked inode are actually freed prior to returning headroom.
            drop(self.direct_file.take());
            drop(self.file.take());
            unlinked
        };
        #[cfg(not(unix))]
        let unlinked = {
            #[cfg(test)]
            let forced_fail = self.inject_unlink_failure;
            #[cfg(not(test))]
            let forced_fail = false;
            !forced_fail
        };
        if let Some(ref budget) = self.budget {
            budget.remove_honeycomb_slab_accounting(self.slab_source_id);
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_reservations.clear();
            guard.committed_ops.clear();
            let committed_to_release = if unlinked {
                let c = guard.tracked_committed_bytes;
                guard.tracked_committed_bytes = 0;
                c
            } else {
                0
            };
            let failed_bytes = if unlinked {
                0
            } else {
                guard.tracked_committed_bytes
            };
            drop(guard);
            if committed_to_release > 0 {
                budget.release_committed(SharedDiskTier::Honeycomb, committed_to_release);
            } else if failed_bytes > 0 {
                budget.record_failed_deletion(failed_bytes);
            }
        }
        #[cfg(unix)]
        if let Some(dir) = self.path.parent() {
            if unlinked {
                let _ = crate::family::step::dormant_stage::clear_unlink_obligation(
                    dir,
                    &self.path,
                    self.identity,
                );
            } else {
                if let Some(ref budget) = self.budget {
                    let charge = self
                        .shared
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .tracked_committed_bytes;
                    if charge > 0 {
                        budget.record_failed_unlink(&self.path, charge, self.identity);
                    }
                }
                let _ = crate::family::step::dormant_stage::record_unlink_obligation_with_identity(
                    dir,
                    &self.path,
                    file_bytes,
                    self.identity,
                );
            }
        }
    }
}

/// Storage layout of one attention visit slot in [`SessionParkStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionVisitKind {
    /// Linear full-context two-plane `(K, V)` cache (`0..fed`, e.g., Bolt, Qwen3.6, Inkling,
    /// Mellum), persisted as 128-token content-addressed blocks plus `< 128` tail rows.
    Global,
    /// Linear full-context single-plane compressed MLA latent cache (`0..fed`, e.g., Raon),
    /// persisted as 128-token content-addressed blocks plus `< 128` tail rows with
    /// `v_plane` absent.
    MlaLatent,
    /// Bounded sliding-window modular ring (`physical_row = logical_row % window_rows`, e.g., Bolt,
    /// Inkling, Mellum), where only the trailing `min(fed, window_rows)` logical rows are live.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by mixed global and sliding-window Honeycomb integration"
        )
    )]
    LocalWindow { window_rows: usize },
}

/// Per-slot attention metadata describing one visit in a model's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttentionVisitMeta {
    pub(crate) kind: AttentionVisitKind,
    /// Byte length of ONE logical `K` (or `V`, or single-plane MLA latent) plane row for this slot.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by mixed global and sliding-window Honeycomb integration"
        )
    )]
    pub(crate) row_bytes: usize,
}

impl AttentionVisitMeta {
    pub(crate) fn block_bytes(&self, block_tokens: usize) -> Result<usize, EngError> {
        let planes = match self.kind {
            AttentionVisitKind::Global => 2usize,
            AttentionVisitKind::MlaLatent => 1usize,
            AttentionVisitKind::LocalWindow { .. } => return Ok(0),
        };
        block_tokens
            .checked_mul(self.row_bytes)
            .and_then(|n| n.checked_mul(planes))
            .ok_or_else(|| bad_request("mixed-visit block byte size overflows"))
    }
}

/// Recurrent state flavor carried alongside attention visits in [`GdnSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecurrentKind {
    /// No recurrent state (`buffers` empty).
    None,
    /// Gated DeltaNet (`ring` + `record` buffers per recurrent slot, e.g., Qwen3.6, Raon).
    DeltaNet,
    /// Gated DeltaProduct (`ring` + `record` buffers per recurrent slot, e.g. NemoChonk GDP). The
    /// record holds the per-head Householder state matrix. The buffer shape is the DeltaNet shape
    /// and the namespace is its own, so the two records never restore into each other. A park round
    /// trip with a NemoChonk session is pending (#752).
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by Householder GDP step-state Honeycomb integration"
        )
    )]
    DeltaProduct,
    /// 1D causal convolution ring only (`record_bytes == 0`, e.g., Inkling).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by mixed global and sliding-window Honeycomb integration"
        )
    )]
    ConvOnly,
    /// Mamba-2/SSM mixer (conv ring and SSM state buffers per recurrent slot). Served qualification remains pending.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "used by Mamba-2 step-state Honeycomb integration")
    )]
    Mamba,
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
    /// Raw little-endian f32 buffers (for `LoopStep`: `[ring, record]`, for `ResidentState`:
    /// `[layer0_rec, layer0_conv, ...]`, for `RecurrentKind::ConvOnly`: `[conv0, ...]`).
    pub(crate) buffers: Vec<Vec<u8>>,
}

impl GdnSnapshot {
    pub(crate) fn byte_len(&self) -> u64 {
        self.buffers.iter().map(|b| b.len() as u64).sum()
    }
}

/// Anchored prefix checkpoint holding references to deduplicated 128-token KV blocks (Global
/// visits) and tail KV rows (`< 128`, Global visits). It also holds trailing modular-ring rows
/// (LocalWindow visits) and exact byte-for-byte recurrent/conv state.
#[derive(Clone, Debug)]
pub(crate) struct SemanticGdnAnchor {
    pub(crate) namespace: CausalChunkNamespace,
    pub(crate) key: Arc<[u32]>,
    pub(crate) kind: AnchorKind,
    pub(crate) full_blocks: usize,
    pub(crate) block_chunks: Arc<[ChunkId]>,
    pub(crate) tail_rows: usize,
    pub(crate) tail_kv: Arc<[Vec<u8>]>,
    pub(crate) local_window_kv: Arc<[Vec<u8>]>,
    pub(crate) gdn: Arc<GdnSnapshot>,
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
    crate::family::kv_disk::alloc_zeroed_bytes("session_park", len)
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

fn write_chunk_id_to_tokens(dst: &mut [u32], id: &ChunkId) {
    debug_assert_eq!(dst.len(), 8);
    for (slot, chunk) in dst.iter_mut().zip(id.as_chunks::<4>().0) {
        *slot = u32::from_le_bytes(*chunk);
    }
}

fn chunk_id_to_tokens(id: &ChunkId) -> Vec<u32> {
    let mut out = vec![0u32; 8];
    write_chunk_id_to_tokens(&mut out, id);
    out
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
pub(crate) struct ContiguousD2hSpan<'a> {
    pub(crate) buf: &'a DeviceBuffer,
    pub(crate) start_offset: usize,
    pub(crate) block_bytes: usize,
    pub(crate) slice_off: usize,
}

#[cfg(feature = "native-cuda")]
pub(crate) struct PingPongStaging {
    slots: [PinnedBuf; 2],
    events: [DeviceEvent; 2],
    slot_bytes: usize,
    next: usize,
}

// (slice_off, block_bytes, start_blk, count, pin_off)
#[cfg(feature = "native-cuda")]
type PendingSpanChunk = (usize, usize, usize, usize, usize);
#[cfg(feature = "native-cuda")]
type PendingSpanSlot = (
    Vec<PendingSpanChunk>,
    Vec<crate::kernels::vmm_core::VmmBackingLease>,
);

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

    pub(crate) fn drain_all(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        for i in 0..2 {
            if self.slots[i].pending_stream().is_some() {
                self.slots[i].synchronize(stream)?;
            }
        }
        Ok(())
    }

    /// Reads `bytes` starting at `offset` from `buf` into a newly allocated host `Vec<u8>` via the
    /// bounded `<= 4 MiB` ping-pong pinned staging pair. Returns `Ok(None)` on a fired `cancel`.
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
        let vmm_lease = if let Some(vmm) = buf.vmm() {
            let end = offset
                .checked_add(total)
                .ok_or_else(|| bad_request("ping-pong VMM read offset + length overflows usize"))?;
            Some(vmm.acquire_lease(offset..end, vmm.backing_generation())?)
        } else {
            None
        };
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
                let range = buf.range_or_leased(vmm_lease.as_ref(), offset + cursor, chunk_len)?;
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
        drop(vmm_lease);
        Ok(true)
    }

    /// Reads multiple small device slices into host destinations by packing consecutive slices
    /// into each `<= 2 MiB` ping-pong pinned slot with a single event record/wait per slot.
    /// Slices larger than `slot_bytes` fall back cleanly to [`Self::read_into_chunked`].
    pub(crate) fn read_slices_batched(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slices: &mut [(&DeviceBuffer, usize, &mut [u8])],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if slices.is_empty() {
            return Ok(true);
        }
        type PendingBatchedSlot = (
            Vec<(usize, usize, usize)>,
            Vec<crate::kernels::vmm_core::VmmBackingLease>,
        );
        let mut pending: [Option<PendingBatchedSlot>; 2] = [None, None];
        let drain_slot = |staging: &mut Self,
                          slot_idx: usize,
                          slices: &mut [(&DeviceBuffer, usize, &mut [u8])],
                          pending: &mut [Option<PendingBatchedSlot>; 2]|
         -> Result<(), EngError> {
            if let Some((entries, leases)) = pending[slot_idx].take() {
                if let Err(e) = staging.slots[slot_idx].wait(&staging.events[slot_idx]) {
                    let _ = staging.drain_all(stream);
                    drop(leases);
                    return Err(e);
                }
                for (slice_idx, pin_off, len) in entries {
                    if let Err(e) = staging.slots[slot_idx].read(pin_off, slices[slice_idx].2) {
                        let _ = staging.drain_all(stream);
                        drop(leases);
                        return Err(e);
                    }
                    debug_assert_eq!(slices[slice_idx].2.len(), len);
                }
                drop(leases);
            }
            Ok(())
        };

        let mut idx = 0usize;
        while idx < slices.len() {
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                drop(pending);
                return Ok(false);
            }
            let len = slices[idx].2.len();
            if len == 0 {
                idx += 1;
                continue;
            }
            if len > self.slot_bytes {
                drain_slot(self, 0, slices, &mut pending)?;
                drain_slot(self, 1, slices, &mut pending)?;
                let (buf, off, ref mut dst) = slices[idx];
                if !self.read_into_chunked(ctx, stream, buf, off, dst, cancel)? {
                    return Ok(false);
                }
                idx += 1;
                continue;
            }

            let slot_idx = self.next;
            self.next = 1 - self.next;
            drain_slot(self, slot_idx, slices, &mut pending)?;
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                drop(pending);
                return Ok(false);
            }

            let mut pin_off = 0usize;
            let mut entries = Vec::new();
            let mut leases = Vec::new();
            while idx < slices.len() {
                let slen = slices[idx].2.len();
                if slen == 0 {
                    idx += 1;
                    continue;
                }
                if pin_off
                    .checked_add(slen)
                    .is_none_or(|end| end > self.slot_bytes)
                {
                    break;
                }
                let (buf, off, _) = &slices[idx];
                let lease = if let Some(vmm) = buf.vmm() {
                    let end = match off.checked_add(slen) {
                        Some(e) => e,
                        None => {
                            let _ = self.drain_all(stream);
                            drop(leases);
                            drop(pending);
                            return Err(bad_request(
                                "ping-pong VMM batched read offset + length overflows usize",
                            ));
                        }
                    };
                    match vmm.acquire_lease(*off..end, vmm.backing_generation()) {
                        Ok(l) => Some(l),
                        Err(e) => {
                            let _ = self.drain_all(stream);
                            drop(leases);
                            drop(pending);
                            return Err(e);
                        }
                    }
                } else {
                    None
                };
                let range = match buf.range_or_leased(lease.as_ref(), *off, slen) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = self.drain_all(stream);
                        drop(lease);
                        drop(leases);
                        drop(pending);
                        return Err(e);
                    }
                };
                if let Err(e) =
                    ctx.copy_to_pinned(stream, range, &mut self.slots[slot_idx], pin_off)
                {
                    let _ = self.drain_all(stream);
                    drop(lease);
                    drop(leases);
                    drop(pending);
                    return Err(e);
                }
                if let Some(l) = lease {
                    leases.push(l);
                }
                entries.push((idx, pin_off, slen));
                pin_off += slen;
                idx += 1;
            }
            if !entries.is_empty() {
                if let Err(e) = stream.record(&self.events[slot_idx]) {
                    let _ = self.drain_all(stream);
                    drop(leases);
                    drop(pending);
                    return Err(e);
                }
                pending[slot_idx] = Some((entries, leases));
            }
        }
        drain_slot(self, self.next, slices, &mut pending)?;
        drain_slot(self, 1 - self.next, slices, &mut pending)?;
        Ok(true)
    }

    /// Reads consecutive equal-sized blocks from a contiguous device span by issuing one large
    /// D2H copy per `<= 2 MiB` ping-pong pinned slot. Overlaps PCIe transfer with CPU scatter
    /// into `blocks`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_contiguous_blocks(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        buf: &DeviceBuffer,
        start_offset: usize,
        block_bytes: usize,
        blocks: &mut [&mut [u8]],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if blocks.is_empty() || block_bytes == 0 {
            return Ok(true);
        }
        for blk in blocks.iter() {
            if blk.len() != block_bytes {
                return Err(bad_request(
                    "contiguous D2H block destination length mismatch",
                ));
            }
        }
        if block_bytes > self.slot_bytes {
            for (i, blk) in blocks.iter_mut().enumerate() {
                let off = i
                    .checked_mul(block_bytes)
                    .and_then(|delta| start_offset.checked_add(delta))
                    .ok_or_else(|| {
                        bad_request("ping-pong contiguous D2H block offset overflows usize")
                    })?;
                if !self.read_into_chunked(ctx, stream, buf, off, blk, cancel)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let total = blocks.len().checked_mul(block_bytes).ok_or_else(|| {
            bad_request("ping-pong VMM contiguous D2H byte length overflows usize")
        })?;
        let end = start_offset.checked_add(total).ok_or_else(|| {
            bad_request("ping-pong VMM contiguous D2H offset + length overflows usize")
        })?;
        let vmm_lease = if let Some(vmm) = buf.vmm() {
            Some(vmm.acquire_lease(start_offset..end, vmm.backing_generation())?)
        } else {
            None
        };
        let max_per_slot = (self.slot_bytes / block_bytes).max(1);
        let mut blk_idx = 0usize;
        let mut pending: [Option<(usize, usize)>; 2] = [None, None];
        while blk_idx < blocks.len() || pending[0].is_some() || pending[1].is_some() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if let Some((start_b, count)) = pending[slot_idx].take() {
                if let Err(e) = self.slots[slot_idx].wait(&self.events[slot_idx]) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                for i in 0..count {
                    if let Err(e) = self.slots[slot_idx].read(i * block_bytes, blocks[start_b + i])
                    {
                        let _ = self.drain_all(stream);
                        return Err(e);
                    }
                }
            }
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                return Ok(false);
            }
            if blk_idx < blocks.len() {
                let batch_count = max_per_slot.min(blocks.len() - blk_idx);
                let byte_len = batch_count * block_bytes;
                let dev_off = start_offset + blk_idx * block_bytes;
                let range = match buf.range_or_leased(vmm_lease.as_ref(), dev_off, byte_len) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = self.drain_all(stream);
                        return Err(e);
                    }
                };
                if let Err(e) = ctx.copy_to_pinned(stream, range, &mut self.slots[slot_idx], 0) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                if let Err(e) = stream.record(&self.events[slot_idx]) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                pending[slot_idx] = Some((blk_idx, batch_count));
                blk_idx += batch_count;
            }
        }
        drop(vmm_lease);
        Ok(true)
    }

    fn validate_contiguous_spans(
        spans: &[ContiguousD2hSpan<'_>],
        block_count: usize,
        blocks: &[Vec<u8>],
    ) -> Result<(), EngError> {
        if blocks.len() != block_count {
            return Err(bad_request("pipelined contiguous D2H block count mismatch"));
        }
        let mut max_slice_end = 0usize;
        for span in spans {
            if span.block_bytes == 0 {
                continue;
            }
            let span_bytes = block_count.checked_mul(span.block_bytes).ok_or_else(|| {
                bad_request("pipelined contiguous D2H span byte length overflows usize")
            })?;
            span.start_offset.checked_add(span_bytes).ok_or_else(|| {
                bad_request("pipelined contiguous D2H span offset + length overflows usize")
            })?;
            let slice_end = span
                .slice_off
                .checked_add(span.block_bytes)
                .ok_or_else(|| {
                    bad_request("pipelined contiguous D2H destination slice overflows usize")
                })?;
            max_slice_end = max_slice_end.max(slice_end);
        }
        if max_slice_end > 0 && blocks.iter().any(|blk| blk.len() < max_slice_end) {
            return Err(bad_request(
                "pipelined contiguous D2H destination block too short",
            ));
        }
        Ok(())
    }

    fn drain_pending_span_slot(
        &mut self,
        stream: &DeviceStream,
        slot_idx: usize,
        blocks: &mut [Vec<u8>],
        pending: &mut [Option<PendingSpanSlot>; 2],
    ) -> Result<(), EngError> {
        let Some((entries, leases)) = pending[slot_idx].take() else {
            return Ok(());
        };
        if let Err(e) = self.slots[slot_idx].wait(&self.events[slot_idx]) {
            let _ = self.drain_all(stream);
            drop(leases);
            return Err(e);
        }
        for (slice_off, block_bytes, start_blk, count, pin_off) in entries {
            for i in 0..count {
                let dst = &mut blocks[start_blk + i][slice_off..slice_off + block_bytes];
                if let Err(e) = self.slots[slot_idx].read(pin_off + i * block_bytes, dst) {
                    let _ = self.drain_all(stream);
                    drop(leases);
                    return Err(e);
                }
            }
        }
        drop(leases);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_contiguous_span_slot(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        spans: &[ContiguousD2hSpan<'_>],
        block_count: usize,
        slot_idx: usize,
        span_idx: &mut usize,
        blk_idx: &mut usize,
    ) -> Result<Option<PendingSpanSlot>, EngError> {
        let mut pin_off = 0usize;
        let mut entries = Vec::new();
        let mut leases = Vec::new();
        let mut slot_err: Option<EngError> = None;
        while *span_idx < spans.len() {
            let span = &spans[*span_idx];
            if span.block_bytes == 0 {
                *span_idx += 1;
                *blk_idx = 0;
                continue;
            }
            if span.block_bytes > self.slot_bytes {
                break;
            }
            let max_fit = (self.slot_bytes - pin_off) / span.block_bytes;
            if max_fit == 0 {
                break;
            }
            let batch_count = max_fit.min(block_count - *blk_idx);
            let byte_len = batch_count * span.block_bytes;
            let dev_off = span.start_offset + *blk_idx * span.block_bytes;
            let lease = if let Some(vmm) = span.buf.vmm() {
                match vmm.acquire_lease(dev_off..dev_off + byte_len, vmm.backing_generation()) {
                    Ok(l) => Some(l),
                    Err(e) => {
                        slot_err = Some(e);
                        break;
                    }
                }
            } else {
                None
            };
            let range = match span.buf.range_or_leased(lease.as_ref(), dev_off, byte_len) {
                Ok(r) => r,
                Err(e) => {
                    drop(lease);
                    slot_err = Some(e);
                    break;
                }
            };
            if let Err(e) = ctx.copy_to_pinned(stream, range, &mut self.slots[slot_idx], pin_off) {
                drop(lease);
                slot_err = Some(e);
                break;
            }
            if let Some(l) = lease {
                leases.push(l);
            }
            entries.push((
                span.slice_off,
                span.block_bytes,
                *blk_idx,
                batch_count,
                pin_off,
            ));
            pin_off += byte_len;
            *blk_idx += batch_count;
            if *blk_idx == block_count {
                *span_idx += 1;
                *blk_idx = 0;
            }
        }
        if slot_err.is_none() && !entries.is_empty() {
            if let Err(e) = stream.record(&self.events[slot_idx]) {
                slot_err = Some(e);
            } else {
                return Ok(Some((entries, leases)));
            }
        }
        if let Some(e) = slot_err {
            // Drain before dropping already-submitted VMM leases so backing stays mapped
            // throughout in-flight D2H transfers.
            let _ = self.drain_all(stream);
            drop(leases);
            return Err(e);
        }
        Ok(None)
    }

    /// Reads multiple contiguous multi-block device spans into
    /// `blocks[b][span.slice_off..span.slice_off + span.block_bytes]` using one continuous
    /// ping-pong DMA pipeline across all spans with sub-slot packing and no per-slice drains.
    ///
    /// Spans whose `block_bytes > slot_bytes` fall back cleanly to [`Self::read_into_chunked`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_contiguous_spans_pipelined(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        spans: &[ContiguousD2hSpan<'_>],
        block_count: usize,
        blocks: &mut [Vec<u8>],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if block_count == 0 || spans.is_empty() {
            return Ok(true);
        }
        Self::validate_contiguous_spans(spans, block_count, blocks)?;

        let mut pending: [Option<PendingSpanSlot>; 2] = [None, None];
        let mut span_idx = 0usize;
        let mut blk_idx = 0usize;
        while span_idx < spans.len() {
            if spans[span_idx].block_bytes == 0 {
                span_idx += 1;
                blk_idx = 0;
                continue;
            }
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                drop(pending);
                return Ok(false);
            }
            if spans[span_idx].block_bytes > self.slot_bytes {
                self.drain_pending_span_slot(stream, self.next, blocks, &mut pending)?;
                self.drain_pending_span_slot(stream, 1 - self.next, blocks, &mut pending)?;
                let span = &spans[span_idx];
                for (i, blk) in blocks
                    .iter_mut()
                    .enumerate()
                    .take(block_count)
                    .skip(blk_idx)
                {
                    let dst = &mut blk[span.slice_off..span.slice_off + span.block_bytes];
                    if !self.read_into_chunked(
                        ctx,
                        stream,
                        span.buf,
                        span.start_offset + i * span.block_bytes,
                        dst,
                        cancel,
                    )? {
                        return Ok(false);
                    }
                }
                span_idx += 1;
                blk_idx = 0;
                continue;
            }

            let slot_idx = self.next;
            self.next = 1 - self.next;
            self.drain_pending_span_slot(stream, slot_idx, blocks, &mut pending)?;
            if cancel.load(Ordering::SeqCst) {
                let _ = self.drain_all(stream);
                drop(pending);
                return Ok(false);
            }

            match self.fill_contiguous_span_slot(
                ctx,
                stream,
                spans,
                block_count,
                slot_idx,
                &mut span_idx,
                &mut blk_idx,
            ) {
                Ok(Some(slot)) => pending[slot_idx] = Some(slot),
                Ok(None) => {}
                Err(e) => {
                    // `fill_contiguous_span_slot` already drained the stream before dropping
                    // its local VMM leases; drop `pending` after drain as well.
                    drop(pending);
                    return Err(e);
                }
            }
        }
        self.drain_pending_span_slot(stream, self.next, blocks, &mut pending)?;
        self.drain_pending_span_slot(stream, 1 - self.next, blocks, &mut pending)?;
        Ok(true)
    }

    /// Writes `src` into `buf` at `offset` via the bounded `<= 4 MiB` ping-pong pinned staging pair
    /// WITHOUT synchronizing at the end. Callers must invoke [`Self::drain_all`] before relying on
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
        let vmm_lease = if let Some(vmm) = buf.vmm() {
            let end = offset.checked_add(src.len()).ok_or_else(|| {
                bad_request("ping-pong VMM write offset + length overflows usize")
            })?;
            Some(vmm.acquire_lease(offset..end, vmm.backing_generation())?)
        } else {
            None
        };
        let mut cursor = 0usize;
        while cursor < src.len() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if self.slots[slot_idx].pending_stream().is_some()
                && let Err(e) = self.slots[slot_idx].wait(&self.events[slot_idx])
            {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            let chunk_len = self.slot_bytes.min(src.len() - cursor);
            if let Err(e) = self.slots[slot_idx].write(0, &src[cursor..cursor + chunk_len]) {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            let range = match buf.range_or_leased(vmm_lease.as_ref(), offset + cursor, chunk_len) {
                Ok(r) => r,
                Err(e) => {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
            };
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
        if let (Some(vmm), Some(lease)) = (buf.vmm(), vmm_lease.as_ref())
            && let Err(e) = vmm.record_lease_fence(ctx, lease, stream)
        {
            let _ = self.drain_all(stream);
            return Err(e);
        }
        drop(vmm_lease);
        Ok(())
    }

    /// Packs multiple small host-to-device slices into each `<= 2 MiB` ping-pong pinned slot with
    /// a single event record/wait per slot. Slices larger than `slot_bytes` fall back cleanly to
    /// [`Self::write_device_chunked_async`]. Callers must invoke [`Self::drain_all`] before
    /// relying on completion or reusing staging across streams.
    pub(crate) fn write_slices_batched_async(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slices: &[(&DeviceBuffer, usize, &[u8])],
    ) -> Result<(), EngError> {
        let mut idx = 0usize;
        while idx < slices.len() {
            let (buf, off, src) = slices[idx];
            let len = src.len();
            if len == 0 {
                idx += 1;
                continue;
            }
            if len > self.slot_bytes {
                self.write_device_chunked_async(ctx, stream, buf, off, src)?;
                idx += 1;
                continue;
            }
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if self.slots[slot_idx].pending_stream().is_some()
                && let Err(e) = self.slots[slot_idx].wait(&self.events[slot_idx])
            {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            let mut pin_off = 0usize;
            let mut entries: Vec<(
                &DeviceBuffer,
                usize,
                usize,
                usize,
                Option<crate::kernels::vmm_core::VmmBackingLease>,
            )> = Vec::new();
            while idx < slices.len() {
                let (sbuf, soff, ssrc) = slices[idx];
                let slen = ssrc.len();
                if slen == 0 {
                    idx += 1;
                    continue;
                }
                if pin_off
                    .checked_add(slen)
                    .is_none_or(|end| end > self.slot_bytes)
                {
                    break;
                }
                let lease = if let Some(vmm) = sbuf.vmm() {
                    let end = match soff.checked_add(slen) {
                        Some(e) => e,
                        None => {
                            let _ = self.drain_all(stream);
                            return Err(bad_request(
                                "batched ping-pong VMM write offset + length overflows usize",
                            ));
                        }
                    };
                    match vmm.acquire_lease(soff..end, vmm.backing_generation()) {
                        Ok(l) => Some(l),
                        Err(e) => {
                            let _ = self.drain_all(stream);
                            return Err(e);
                        }
                    }
                } else {
                    None
                };
                if let Err(e) = self.slots[slot_idx].write(pin_off, ssrc) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                entries.push((sbuf, soff, slen, pin_off, lease));
                pin_off += slen;
                idx += 1;
            }
            if !entries.is_empty() {
                for &(sbuf, soff, slen, entry_pin_off, ref lease) in &entries {
                    let range = match sbuf.range_or_leased(lease.as_ref(), soff, slen) {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = self.drain_all(stream);
                            return Err(e);
                        }
                    };
                    if let Err(e) = ctx.copy_from_pinned(
                        stream,
                        &mut self.slots[slot_idx],
                        entry_pin_off,
                        range,
                    ) {
                        let _ = self.drain_all(stream);
                        return Err(e);
                    }
                }
                if let Err(e) = stream.record(&self.events[slot_idx]) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                for (sbuf, _, _, _, lease) in &entries {
                    if let (Some(vmm), Some(l)) = (sbuf.vmm(), lease.as_ref())
                        && let Err(e) = vmm.record_lease_fence(ctx, l, stream)
                    {
                        let _ = self.drain_all(stream);
                        return Err(e);
                    }
                }
            }
            drop(entries);
        }
        Ok(())
    }

    /// Packs consecutive equal-sized slices into up to `slot_bytes` of a ping-pong pinned slot.
    /// Issues one large async H2D copy per slot instead of one copy per block.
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
        let vmm_lease = if let Some(vmm) = buf.vmm() {
            let total = blocks.len().checked_mul(block_bytes).ok_or_else(|| {
                bad_request("ping-pong VMM contiguous blocks byte length overflows usize")
            })?;
            let end = start_offset.checked_add(total).ok_or_else(|| {
                bad_request("ping-pong VMM contiguous blocks offset + length overflows usize")
            })?;
            Some(vmm.acquire_lease(start_offset..end, vmm.backing_generation())?)
        } else {
            None
        };
        let max_per_slot = (self.slot_bytes / block_bytes).max(1);
        let mut blk_idx = 0usize;
        while blk_idx < blocks.len() {
            let slot_idx = self.next;
            self.next = 1 - self.next;
            if self.slots[slot_idx].pending_stream().is_some()
                && let Err(e) = self.slots[slot_idx].wait(&self.events[slot_idx])
            {
                let _ = self.drain_all(stream);
                return Err(e);
            }
            let batch_count = max_per_slot.min(blocks.len() - blk_idx);
            let mut pin_off = 0usize;
            for blk in &blocks[blk_idx..blk_idx + batch_count] {
                if blk.len() != block_bytes {
                    let _ = self.drain_all(stream);
                    return Err(bad_request("contiguous block payload length mismatch"));
                }
                if let Err(e) = self.slots[slot_idx].write(pin_off, blk) {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
                pin_off += block_bytes;
            }
            let dev_off = start_offset + blk_idx * block_bytes;
            let range = match buf.range_or_leased(vmm_lease.as_ref(), dev_off, pin_off) {
                Ok(r) => r,
                Err(e) => {
                    let _ = self.drain_all(stream);
                    return Err(e);
                }
            };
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
        if let (Some(vmm), Some(lease)) = (buf.vmm(), vmm_lease.as_ref())
            && let Err(e) = vmm.record_lease_fence(ctx, lease, stream)
        {
            let _ = self.drain_all(stream);
            return Err(e);
        }
        drop(vmm_lease);
        Ok(())
    }

    /// Writes `src` into `buf` at `offset` via the bounded `<= 4 MiB` ping-pong pinned staging pair.
    #[cfg(test)]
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
    ram_undo: crate::family::parking::ParkUndoLog,
    tier_undo: Vec<(ChunkId, Option<BlockTier>)>,
    refcount_undo: Vec<(ChunkId, Option<usize>)>,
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

fn recycle_gdn_snapshot_arc(pool: &mut Vec<Vec<u8>>, gdn: Arc<GdnSnapshot>) {
    if let Some(owned) = Arc::into_inner(gdn) {
        recycle_gdn_snapshot(pool, owned);
    }
}

/// Stages checked `refcount >= 2` NVMe blocks for zero-write-amp promotion into `ParkStore`.
/// Computes checked victim headroom lazily once in `O(victims)` before copying payload bytes.
/// Thus un-backed victims trigger zero wasted allocations and multi-block restores avoid
/// `O(k^2)` rescans.
struct SharedPromotionStager {
    active: bool,
    verified_budget_left: Option<u64>,
    seen: std::collections::HashSet<ChunkId>,
    items: Vec<(ChunkId, Vec<u8>)>,
}

impl SharedPromotionStager {
    fn new(direct_active: bool, ram: &ParkStore) -> Self {
        Self {
            active: direct_active && ram.evictable_non_shared_plus_free_bytes() > 0,
            verified_budget_left: None,
            seen: std::collections::HashSet::new(),
            items: Vec::new(),
        }
    }

    fn has_budget(&self) -> bool {
        self.active && self.verified_budget_left != Some(0)
    }

    fn maybe_stage(
        &mut self,
        ram: &ParkStore,
        chunk_refcount: &HashMap<ChunkId, usize>,
        lookup_key: &mut ParkKey,
        cid: ChunkId,
        slice: &[u8],
        mut is_nvme_backed: impl FnMut(&ChunkId) -> bool,
    ) {
        if !self.has_budget()
            || chunk_refcount.get(&cid).copied().unwrap_or(0) < 2
            || !self.seen.insert(cid)
        {
            return;
        }
        write_chunk_id_to_tokens(&mut lookup_key.tokens, &cid);
        let charge = lookup_key.byte_len().saturating_add(slice.len() as u64);
        if self.verified_budget_left.is_none()
            && charge > ram.evictable_non_shared_plus_free_bytes()
        {
            return;
        }
        let budget_left = self.verified_budget_left.get_or_insert_with(|| {
            ram.evictable_matching_prefix_bytes(false, |ev_key| {
                let Some(ev_cid) = tokens_to_chunk_id(&ev_key.tokens) else {
                    return true;
                };
                is_nvme_backed(&ev_cid)
            })
        });
        if charge > *budget_left {
            return;
        }
        *budget_left -= charge;
        self.items.push((cid, slice.to_vec()));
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
    /// Pre-allocated lookup key mutated in-place per `ChunkId` so hot `ParkStore` lookups avoid
    /// cloning `park_identity` or allocating an 8-token `Vec<u32>` on every block operation.
    lookup_key: ParkKey,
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
    tier_counts: [u64; 3],
    chunk_refcount: HashMap<ChunkId, usize>,
    nvme: Option<FreelistSpillStore>,
    #[cfg(feature = "native-cuda")]
    staging: Option<PingPongStaging>,
    #[cfg(feature = "native-cuda")]
    copy_stream: Option<DeviceStream>,
    #[cfg(feature = "native-cuda")]
    copy_fence: Option<DeviceEvent>,
    gdn_buf_pool: Vec<Vec<u8>>,
    d2h_block_buf_pool: Vec<Vec<u8>>,
    d2h_block_buf_bytes: usize,
    d2h_pool_namespace: Option<CausalChunkNamespace>,
    d2h_pool_cross_tenant: bool,
    anchors: Vec<SemanticGdnAnchor>,
    anchor_ids: Vec<u64>,
    next_anchor_id: u64,
    anchor_index_by_ns:
        HashMap<CausalChunkNamespace, crate::family::prefix_index::TokenPrefixIndex<u64>>,
    anchor_meta_dirty: AtomicBool,
    anchor_seq: u64,
    throughput: TierThroughputEstimator,
    last_loaded_nvme_metrics: SlabBatchMetrics,
    cost_shadow: HoneycombCostShadow,
    telemetry: Arc<SessionParkTelemetry>,
    #[cfg(test)]
    on_wave_nvme_read_for_test: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    on_wave_h2d_active_for_test: Option<Arc<dyn Fn() + Send + Sync>>,
}

static NEXT_STORE_INSTANCE: AtomicU64 = AtomicU64::new(1);

pub(crate) type LoadedBlock = (BlockTier, VerifiedBlockBytes, u64);
#[cfg(feature = "native-cuda")]
/// Device buffers and stream targeted by a Qwen3.6 anchor save or restore call.
pub(crate) struct Qwen36AnchorTarget<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) kv_buf: &'a DeviceBuffer,
    pub(crate) delta_buf: &'a DeviceBuffer,
    pub(crate) layout: &'a StateLayout,
}

#[cfg(feature = "native-cuda")]
impl<'a> Qwen36AnchorTarget<'a> {
    pub(crate) fn new(
        ctx: &'a CudaContext,
        stream: &'a DeviceStream,
        kv_buf: &'a DeviceBuffer,
        delta_buf: &'a DeviceBuffer,
        layout: &'a StateLayout,
    ) -> Self {
        Self {
            ctx,
            stream,
            kv_buf,
            delta_buf,
            layout,
        }
    }
}

pub(crate) type AnchorRestorePlan = (usize, SemanticGdnAnchor, Vec<LoadedBlock>);

enum WaveExportOutcome {
    Done {
        tx: SaveTransaction,
        reused: u64,
        reused_cids: Vec<ChunkId>,
        written: u64,
        deferred_owner: Option<u64>,
    },
    Cancelled,
    RetryAfterEvict,
}

enum RunInsertOutcome {
    Inserted(u64),
    Failed(EngError),
}

/// The convenience constructors of [`SessionParkStore`] insist on one pairing of slot count and
/// kind. `park_recurrent_kind_from_step` yields the same pairing for a step spec. No recurrent
/// slots means no recurrent kind. Recurrent slots need a kind. The constructors do not read the
/// kind from the slot count.
fn check_slot_kind_pairing(
    delta_slots: usize,
    recurrent_kind: RecurrentKind,
) -> Result<(), EngError> {
    let has_kind = recurrent_kind != RecurrentKind::None;
    if has_kind == (delta_slots > 0) {
        return Ok(());
    }
    let refusal = if has_kind {
        format!("{recurrent_kind:?} needs delta_slots > 0 (got delta_slots={delta_slots})")
    } else {
        format!(
            "RecurrentKind::None needs delta_slots == 0 (got delta_slots={delta_slots}). \
             Pass the kind of the state in those slots."
        )
    };
    Err(bad_request(format!("session_park: {refusal}")))
}

impl SessionParkStore {
    /// A host store with one Global attention visit and the given recurrent slots. The caller
    /// passes the recurrent kind. The constructor does not read it from the slot count. See
    /// [`Self::new_host_with_planes`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_host(
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        recurrent_kind: RecurrentKind,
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
            recurrent_kind,
            heads_kv,
            head_dim,
            q8_kv,
            false,
        )
    }

    /// A host store with one attention visit and the given recurrent slots. `single_plane`
    /// selects the MlaLatent visit. Otherwise the visit is Global. `recurrent_kind` names the
    /// state in those slots. The constructor checks the kind against the slot count and does not
    /// infer it. A model with recurrent state that is not DeltaNet states its kind here or through
    /// [`Self::new_host_mixed`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_host_with_planes(
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        recurrent_kind: RecurrentKind,
        heads_kv: usize,
        head_dim: usize,
        q8_kv: bool,
        single_plane: bool,
    ) -> Result<Self, EngError> {
        config.validate()?;
        check_slot_kind_pairing(delta_slots, recurrent_kind)?;
        let full_block_bytes = Self::compute_block_bytes(
            config.block_tokens,
            heads_kv,
            head_dim,
            q8_kv,
            single_plane,
        )?;
        let row_bytes = if q8_kv {
            (full_block_bytes / config.block_tokens.max(1))
                / if single_plane { 1usize } else { 2usize }
        } else {
            heads_kv.saturating_mul(head_dim).saturating_mul(2)
        };
        let visit_meta = vec![
            AttentionVisitMeta {
                kind: if single_plane {
                    AttentionVisitKind::MlaLatent
                } else {
                    AttentionVisitKind::Global
                },
                row_bytes,
            };
            attend_slots
        ];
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
                AttentionVisitKind::Global | AttentionVisitKind::MlaLatent => {
                    global_slot_indices.push(idx);
                }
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
            Some(dir) if config.active() => Some(FreelistSpillStore::open_with_direct_io(
                dir,
                full_block_bytes.max(1),
                config.nvme_max_bytes,
                config.nvme_direct_io,
            )?),
            _ => None,
        };
        let telemetry = Arc::new(SessionParkTelemetry::default());
        telemetry.set_armed(config.any_armed());
        telemetry.set_policy(config.policy());
        telemetry.set_active_namespace(Some(namespace));
        let ram_budget = if config.active() {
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
            lookup_key: ParkKey {
                identity: park_identity.clone(),
                tokens: vec![0u32; 8],
            },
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
            tier_counts: [0; 3],
            chunk_refcount: HashMap::new(),
            nvme,
            #[cfg(feature = "native-cuda")]
            staging: None,
            #[cfg(feature = "native-cuda")]
            copy_stream: None,
            #[cfg(feature = "native-cuda")]
            copy_fence: None,
            gdn_buf_pool: Vec::new(),
            d2h_block_buf_pool: Vec::new(),
            d2h_block_buf_bytes: 0,
            d2h_pool_namespace: None,
            d2h_pool_cross_tenant: false,
            anchors: Vec::new(),
            anchor_ids: Vec::new(),
            next_anchor_id: 1,
            anchor_index_by_ns: HashMap::new(),
            anchor_meta_dirty: AtomicBool::new(true),
            anchor_seq: 0,
            throughput: TierThroughputEstimator::default(),
            last_loaded_nvme_metrics: SlabBatchMetrics::default(),
            cost_shadow: HoneycombCostShadow::new(),
            telemetry,
            #[cfg(test)]
            on_wave_nvme_read_for_test: None,
            #[cfg(test)]
            on_wave_h2d_active_for_test: None,
        })
    }

    pub(crate) fn global_slots(&self) -> usize {
        self.global_slot_indices.len()
    }

    pub(crate) fn nvme_direct_io_report(&self) -> Option<&DirectIoProbeReport> {
        self.nvme.as_ref().map(FreelistSpillStore::direct_io_report)
    }

    pub(crate) fn nvme_direct_io_active(&self) -> bool {
        self.nvme_direct_io_report().is_some_and(|r| r.active)
    }

    pub(crate) fn nvme_direct_io_fallback_reason(&self) -> Option<&'static str> {
        self.nvme_direct_io_report()
            .and_then(|r| r.fallback_reason)
            .map(|r| r.as_str())
    }

    #[allow(dead_code)]
    pub(crate) fn nvme_physical_accounting(&self) -> Option<SlabPhysicalAccounting> {
        self.nvme
            .as_ref()
            .map(FreelistSpillStore::physical_accounting)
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
    /// A CUDA store with one Global attention visit and the given recurrent slots. See
    /// [`Self::new_host`] for the kind rule.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda(
        ctx: &CudaContext,
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        recurrent_kind: RecurrentKind,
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
            recurrent_kind,
            heads_kv,
            head_dim,
            q8_kv,
            false,
        )
    }

    #[cfg(feature = "native-cuda")]
    /// A CUDA store with one attention visit and the given recurrent slots. See
    /// [`Self::new_host_with_planes`] for the visit and the kind rule.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda_with_planes(
        ctx: &CudaContext,
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        attend_slots: usize,
        delta_slots: usize,
        recurrent_kind: RecurrentKind,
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
                recurrent_kind,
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
                recurrent_kind,
                heads_kv,
                head_dim,
                q8_kv,
            )?
        };
        if store.config.active() {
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

    pub(crate) fn accepts_anchor_kind(&self, kind: AnchorKind) -> bool {
        self.config.accepts_anchor_kind(kind)
    }

    /// True for a store that exists only to demote idle KV under admission pressure.
    pub(crate) fn pressure_demote_armed(&self) -> bool {
        self.config.pressure_demote
    }

    pub(crate) fn telemetry_arc(&self) -> &Arc<SessionParkTelemetry> {
        &self.telemetry
    }

    pub(crate) fn set_identity(&mut self, namespace: CausalChunkNamespace, identity: ParkIdentity) {
        self.base_namespace = namespace;
        self.namespace = namespace;
        self.lookup_key.identity = identity.clone();
        self.park_identity = identity;
        self.sync_d2h_pool_namespace();
        self.telemetry.set_active_namespace(Some(self.namespace));
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn with_namespace_spec(mut self, spec: CausalNamespaceSpec) -> Self {
        let ns = CausalChunkNamespace::from_spec(&spec);
        self.base_spec = Some(spec);
        self.base_namespace = ns;
        self.namespace = ns;
        self.sync_d2h_pool_namespace();
        self.telemetry.set_active_namespace(Some(ns));
        self
    }

    /// Binds active authenticated tenant/namespace scope into this store's `CausalChunkNamespace`
    /// (rebuilding `CausalNamespaceSpec.tenant_scope` cleanly where known).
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
        self.sync_d2h_pool_namespace();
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
        self.longest_match_len_with_exact(prompt, limit, false)
    }

    pub(crate) fn longest_match_len_exact(&self, prompt: &[u32], limit: usize) -> usize {
        self.longest_match_len_with_exact(prompt, limit, true)
    }

    fn longest_match_len_with_exact(
        &self,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> usize {
        if !self.config.active() || prompt.len() < 2 {
            return 0;
        }
        let max_len = if allow_exact {
            limit.min(prompt.len())
        } else {
            limit.min(prompt.len() - 1)
        };
        self.anchor_index_by_ns
            .get(&self.namespace)
            .and_then(|trie| trie.longest_prefix(prompt, max_len))
            .map_or(0, |(len, _)| len)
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

    /// Evicts every parked anchor and refreshes tier gauges.
    pub(crate) fn clear_all_anchors(&mut self) {
        while !self.anchors.is_empty() {
            self.evict_anchor_at(0);
        }
        self.sync_tier_gauges();
    }

    #[cfg(test)]
    pub(crate) fn clear_all_anchors_for_test(&mut self) {
        self.clear_all_anchors();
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

    fn fill_lookup_key(&mut self, chunk_id: &ChunkId) {
        write_chunk_id_to_tokens(&mut self.lookup_key.tokens, chunk_id);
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

    fn tier_idx(tier: BlockTier) -> usize {
        match tier {
            BlockTier::Peer => 0,
            BlockTier::HostRam => 1,
            BlockTier::Nvme => 2,
        }
    }

    fn set_block_tier(&mut self, cid: ChunkId, tier: BlockTier) -> Option<BlockTier> {
        let prev = self.block_tier.insert(cid, tier);
        if prev != Some(tier) {
            if let Some(old) = prev {
                self.tier_counts[Self::tier_idx(old)] -= 1;
            }
            self.tier_counts[Self::tier_idx(tier)] += 1;
        }
        prev
    }

    fn remove_block_tier(&mut self, cid: &ChunkId) -> Option<BlockTier> {
        let prev = self.block_tier.remove(cid)?;
        self.tier_counts[Self::tier_idx(prev)] -= 1;
        Some(prev)
    }

    fn sync_tier_gauges(&self) {
        let [peer, ram, nvme] = self.tier_counts;
        debug_assert_eq!(
            peer + ram + nvme,
            self.block_tier.len() as u64,
            "incremental tier_counts diverged from block_tier"
        );
        self.telemetry.set_tier_counts(peer, ram, nvme);
        self.telemetry
            .set_anchor_gauges(self.anchors.len() as u64, self.total_gdn_bytes());
        let slab_acct = self.nvme_physical_accounting();
        self.telemetry.set_nvme_slab_fallback(slab_acct);
        let (we, wb, ev, phys, managed) = self.nvme.as_ref().map_or((0, 0, 0, 0, false), |nv| {
            (
                nv.written_entries,
                nv.written_bytes,
                nv.evicted_entries,
                nv.physical_bytes(),
                nv.has_shared_budget(),
            )
        });
        self.telemetry
            .set_storage_gauges(self.ram.used_bytes(), we, wb, phys, ev);
        if managed {
            self.telemetry
                .sync_shared_disk_honeycomb_evictions(u64::from(ev));
        } else {
            self.telemetry
                .set_shared_disk_honeycomb_state(phys, u64::from(ev));
        }
        if self.anchor_meta_dirty.swap(false, Ordering::Relaxed) {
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
    }

    fn touch_blocks_batch(&mut self, cids: &[ChunkId]) {
        self.touch_blocks_batch_logged(cids, None);
    }

    fn touch_blocks_batch_logged(
        &mut self,
        cids: &[ChunkId],
        mut tx: Option<&mut SaveTransaction>,
    ) {
        if cids.is_empty() {
            return;
        }
        let mut nvme_cids = Vec::new();
        for &cid in cids {
            match self.block_tier.get(&cid).copied() {
                Some(BlockTier::HostRam) => {
                    self.fill_lookup_key(&cid);
                    let undo = tx.as_deref_mut().map(|t| &mut t.ram_undo);
                    let _ = self.ram.touch_exact_logged(&self.lookup_key, undo);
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

    fn tx_set_block_tier(&mut self, tx: &mut SaveTransaction, cid: ChunkId, tier: BlockTier) {
        let prev = self.set_block_tier(cid, tier);
        if prev != Some(tier) {
            tx.tier_undo.push((cid, prev));
        }
    }

    fn tx_remove_block_tier(&mut self, tx: &mut SaveTransaction, cid: &ChunkId) {
        if let Some(prev) = self.remove_block_tier(cid) {
            tx.tier_undo.push((*cid, Some(prev)));
        }
    }

    fn begin_tx(&self) -> SaveTransaction {
        SaveTransaction {
            ram_undo: crate::family::parking::ParkUndoLog::new(),
            tier_undo: Vec::new(),
            refcount_undo: Vec::new(),
            spilled_to_nvme: Vec::new(),
            nvme_evicted: Vec::new(),
            temp_pinned: Vec::new(),
        }
    }

    fn temp_pin(&mut self, tx: &mut SaveTransaction, chunk_id: ChunkId) {
        tx.temp_pinned.push(chunk_id);
        self.pin_anchor_chunks_logged(&[chunk_id], Some(tx));
    }

    // An early miss can evict a later hit whose device copy is no longer readable.
    fn pin_existing_blocks(&mut self, tx: &mut SaveTransaction, chunks: &[ChunkId]) {
        for &cid in chunks {
            if self.has_block(&cid) {
                self.temp_pin(tx, cid);
            }
        }
    }

    fn pin_anchor_chunks_logged(
        &mut self,
        block_chunks: &[ChunkId],
        mut tx: Option<&mut SaveTransaction>,
    ) {
        let has_nvme = self.nvme.is_some();
        for &cid in block_chunks {
            let prev_count = self.chunk_refcount.get(&cid).copied();
            let count = {
                let entry = self.chunk_refcount.entry(cid).or_insert(0);
                *entry += 1;
                *entry
            };
            if let Some(t) = tx.as_deref_mut() {
                t.refcount_undo.push((cid, prev_count));
            }
            self.fill_lookup_key(&cid);
            self.ram.set_flags_logged(
                &self.lookup_key,
                |_, shared, pinned| {
                    if has_nvme {
                        // Keep shared prefix blocks (refcount >= 2) above single-anchor live
                        // blocks while leaving dead unreferenced shadows (`clean_shadow == true`)
                        // lowest.
                        (false, count >= 2, pinned)
                    } else {
                        (false, shared, true)
                    }
                },
                tx.as_deref_mut().map(|t| &mut t.ram_undo),
            );
        }
    }

    fn release_anchor_chunks(&mut self, block_chunks: &[ChunkId]) {
        self.release_anchor_chunks_logged(block_chunks, None);
    }

    fn release_anchor_chunks_logged(
        &mut self,
        block_chunks: &[ChunkId],
        mut tx: Option<&mut SaveTransaction>,
    ) {
        let has_nvme = self.nvme.is_some();
        for &cid in block_chunks {
            let prev_count = self.chunk_refcount.get(&cid).copied();
            let next = if let Some(count) = self.chunk_refcount.get_mut(&cid) {
                *count = count.saturating_sub(1);
                Some(*count)
            } else {
                None
            };
            if let Some(count) = next {
                if let Some(t) = tx.as_deref_mut() {
                    t.refcount_undo.push((cid, prev_count));
                }
                self.fill_lookup_key(&cid);
                if count == 0 {
                    self.chunk_refcount.remove(&cid);
                    self.ram.set_flags_logged(
                        &self.lookup_key,
                        |_, _, _| (true, false, false),
                        tx.as_deref_mut().map(|t| &mut t.ram_undo),
                    );
                } else if has_nvme {
                    self.ram.set_flags_logged(
                        &self.lookup_key,
                        |clean, _, _| (clean, count >= 2, false),
                        tx.as_deref_mut().map(|t| &mut t.ram_undo),
                    );
                }
            }
        }
    }

    /// Promotes already-checked shared (`refcount >= 2`) NVMe blocks into `self.ram` under
    /// `O_DIRECT`, given free room or already-NVMe-backed non-shared victims. Issues no new NVMe
    /// writes (zero write amplification) and evicts no other shared prefix blocks.
    fn promote_shared_nvme_blocks_to_ram(&mut self, items: Vec<(ChunkId, Vec<u8>)>) {
        if items.is_empty()
            || !self
                .nvme
                .as_ref()
                .is_some_and(|n| n.direct_io_report().active)
        {
            return;
        }
        let _ = self.latch_d2h_pool_namespace();
        let mut any_tier_change = false;
        for (cid, bytes) in items {
            if self.block_tier.get(&cid).copied() != Some(BlockTier::Nvme)
                || self.chunk_refcount.get(&cid).copied().unwrap_or(0) < 2
            {
                continue;
            }
            self.fill_lookup_key(&cid);
            let charge = self
                .lookup_key
                .byte_len()
                .saturating_add(bytes.len() as u64);
            if charge > self.ram.evictable_non_shared_plus_free_bytes() {
                continue;
            }
            let nvme_ref = self.nvme.as_ref();
            if !self
                .ram
                .can_evict_to_fit_matching(&self.lookup_key, charge, false, |ev_key| {
                    let Some(ev_cid) = tokens_to_chunk_id(&ev_key.tokens) else {
                        return true;
                    };
                    nvme_ref.is_some_and(|n| n.has_committed_slot(&ev_cid))
                })
            {
                break;
            }
            let key = self.lookup_key.clone();
            let payload = ParkedPayload {
                state: Vec::new(),
                kv_rows: bytes,
            };
            let Ok(evicted) =
                self.ram
                    .park_with_evictions_shadow_arc_logged(key.clone(), payload, false, None)
            else {
                continue;
            };
            self.ram.set_shared_hot(&key, true);
            for (ev_key, _ev_payload, _was_clean) in evicted {
                if let Some(ev_cid) = tokens_to_chunk_id(&ev_key.tokens) {
                    self.set_block_tier(ev_cid, BlockTier::Nvme);
                }
            }
            self.set_block_tier(cid, BlockTier::HostRam);
            any_tier_change = true;
        }
        if any_tier_change {
            self.sync_tier_gauges();
        }
    }

    fn disable_d2h_buf_pool(&mut self) {
        self.d2h_pool_cross_tenant = true;
        self.d2h_block_buf_pool.clear();
        self.d2h_block_buf_bytes = 0;
        if let Some(nv) = &mut self.nvme {
            nv.disable_d2h_block_buf_pool();
        }
    }

    fn sync_d2h_pool_namespace(&mut self) {
        if self
            .d2h_pool_namespace
            .is_some_and(|ns| ns != self.namespace)
        {
            self.disable_d2h_buf_pool();
        }
    }

    fn latch_d2h_pool_namespace(&mut self) -> bool {
        if self.d2h_pool_cross_tenant {
            return false;
        }
        match self.d2h_pool_namespace {
            None => {
                self.d2h_pool_namespace = Some(self.namespace);
                true
            }
            Some(ns) if ns == self.namespace => true,
            Some(_) => {
                self.disable_d2h_buf_pool();
                false
            }
        }
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    fn prepare_d2h_buf_pool(&mut self) -> Option<Vec<Vec<u8>>> {
        if !self.latch_d2h_pool_namespace() {
            return None;
        }
        let mut pool = std::mem::take(&mut self.d2h_block_buf_pool);
        let mut pool_bytes = self.d2h_block_buf_bytes;
        self.d2h_block_buf_bytes = 0;
        if let Some(nv) = &self.nvme {
            nv.take_d2h_block_bufs(&mut pool, &mut pool_bytes);
        }
        Some(pool)
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    fn return_d2h_buf_pool(&mut self, bufs: Vec<Vec<u8>>) {
        if self.d2h_pool_cross_tenant || self.d2h_pool_namespace != Some(self.namespace) {
            return;
        }
        for buf in bufs {
            drop(push_d2h_block_buf(
                &mut self.d2h_block_buf_pool,
                &mut self.d2h_block_buf_bytes,
                buf,
            ));
        }
    }

    fn recycle_evicted_ram_payload(&mut self, ev_payload: Arc<ParkedPayload>) {
        if !self.d2h_pool_cross_tenant
            && self.d2h_pool_namespace == Some(self.namespace)
            && let Ok(payload) = Arc::try_unwrap(ev_payload)
        {
            drop(push_d2h_block_buf(
                &mut self.d2h_block_buf_pool,
                &mut self.d2h_block_buf_bytes,
                payload.kv_rows,
            ));
        }
    }

    fn spill_evicted_block_to_nvme(
        nvme: &mut FreelistSpillStore,
        chunk_refcount: &HashMap<ChunkId, usize>,
        ev_cid: ChunkId,
        ev_payload: &Arc<ParkedPayload>,
        nvme_dropped: &mut Vec<ChunkId>,
    ) -> Result<(), EngError> {
        match nvme.enqueue_spill_parked(ev_cid, Arc::clone(ev_payload)) {
            Err(EngError::MemoryPlan(_)) => {
                while let Some(dropped_nvme) =
                    nvme.pop_lru_unpinned(|id| chunk_refcount.get(id).copied().unwrap_or(0) > 0)
                {
                    nvme_dropped.push(dropped_nvme);
                    if nvme
                        .enqueue_spill_parked(ev_cid, Arc::clone(ev_payload))
                        .is_ok()
                    {
                        break;
                    }
                    // If the evicted victim's async spill write was still in-flight, its
                    // slot was deferred until the writer clears `writer_active_slots`.
                    nvme.flush();
                    if nvme
                        .enqueue_spill_parked(ev_cid, Arc::clone(ev_payload))
                        .is_ok()
                    {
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
        }
    }

    fn insert_ram_block_in_tx(
        &mut self,
        tx: &mut SaveTransaction,
        chunk_id: ChunkId,
        bytes: Vec<u8>,
    ) -> Result<(), EngError> {
        let _ = self.latch_d2h_pool_namespace();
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
        let evicted = match self.ram.park_with_evictions_shadow_arc_logged(
            key.clone(),
            payload,
            clean_shadow,
            Some(&mut tx.ram_undo),
        ) {
            Ok(ev) => ev,
            Err(_) => {
                return Err(EngError::MemoryPlan(
                    "session_park: Host RAM park store full of pinned blocks".to_owned(),
                ));
            }
        };
        if self.nvme.is_none() && self.is_chunk_pinned(&chunk_id) {
            self.ram
                .set_pinned_logged(&key, true, Some(&mut tx.ram_undo));
        } else if self.nvme.is_some()
            && self.chunk_refcount.get(&chunk_id).copied().unwrap_or(0) >= 2
        {
            self.ram
                .set_shared_hot_logged(&key, true, Some(&mut tx.ram_undo));
        }

        let mut spilled_to_nvme = Vec::new();
        let mut nvme_dropped = Vec::new();
        let mut ram_dropped = Vec::new();
        for (ev_key, ev_payload, was_clean) in evicted {
            let Some(ev_cid) = tokens_to_chunk_id(&ev_key.tokens) else {
                continue;
            };
            let ev_pinned = self.is_chunk_pinned(&ev_cid);
            if let Some(nvme) = &mut self.nvme {
                if self.config.spill_live_only {
                    if nvme.has_committed_slot(&ev_cid)
                        && nvme.slots[&ev_cid].len == ev_payload.kv_rows.len()
                    {
                        // The slot predates this transaction: rollback must not remove it.
                        nvme.touch(&ev_cid);
                        self.tx_set_block_tier(tx, ev_cid, BlockTier::Nvme);
                        self.recycle_evicted_ram_payload(ev_payload);
                        continue;
                    }
                    if was_clean && !ev_pinned {
                        ram_dropped.push(ev_cid);
                        self.recycle_evicted_ram_payload(ev_payload);
                        continue;
                    }
                }
                let res = Self::spill_evicted_block_to_nvme(
                    nvme,
                    &self.chunk_refcount,
                    ev_cid,
                    &ev_payload,
                    &mut nvme_dropped,
                );
                if let Err(err) = res {
                    if ev_pinned {
                        tx.spilled_to_nvme.extend(spilled_to_nvme);
                        tx.nvme_evicted.extend(nvme_dropped);
                        return Err(err);
                    }
                    self.recycle_evicted_ram_payload(ev_payload);
                    ram_dropped.push(ev_cid);
                } else {
                    spilled_to_nvme.push(ev_cid);
                }
            } else {
                if ev_pinned {
                    return Err(EngError::MemoryPlan(
                        "session_park: cannot evict pinned block without NVMe spill".to_owned(),
                    ));
                }
                self.recycle_evicted_ram_payload(ev_payload);
                ram_dropped.push(ev_cid);
            }
        }
        for ev_cid in &spilled_to_nvme {
            self.tx_set_block_tier(tx, *ev_cid, BlockTier::Nvme);
        }
        for dropped in &nvme_dropped {
            if self.block_tier.get(dropped) == Some(&BlockTier::Nvme) {
                self.tx_remove_block_tier(tx, dropped);
            }
        }
        for dropped in &ram_dropped {
            self.tx_remove_block_tier(tx, dropped);
        }
        tx.spilled_to_nvme.extend(spilled_to_nvme);
        tx.nvme_evicted.extend(nvme_dropped);
        self.tx_set_block_tier(tx, chunk_id, BlockTier::HostRam);
        Ok(())
    }

    fn evict_anchor_at(&mut self, index: usize) {
        self.evict_anchor_at_logged(index, None);
    }

    fn index_anchor(&mut self, ns: CausalChunkNamespace, key: Arc<[u32]>, id: u64) {
        self.anchor_index_by_ns
            .entry(ns)
            .or_default()
            .insert(key, id);
    }

    fn push_anchor(&mut self, anchor: SemanticGdnAnchor) {
        let id = self.next_anchor_id;
        self.next_anchor_id = self.next_anchor_id.wrapping_add(1);
        let ns = anchor.namespace;
        let key = Arc::clone(&anchor.key);
        self.anchors.push(anchor);
        self.anchor_ids.push(id);
        self.index_anchor(ns, key, id);
    }

    fn unindex_anchor(&mut self, ns: CausalChunkNamespace, key: &[u32], id: u64) {
        if let Some(trie) = self.anchor_index_by_ns.get_mut(&ns) {
            let removed = trie.remove_matching(key, |&v| v == id);
            debug_assert_eq!(removed, Some(id));
            if trie.is_empty() {
                self.anchor_index_by_ns.remove(&ns);
            }
        }
    }

    fn evict_anchor_at_logged(&mut self, index: usize, tx: Option<&mut SaveTransaction>) {
        let evicted = self.anchors.remove(index);
        let evicted_id = self.anchor_ids.remove(index);
        self.unindex_anchor(evicted.namespace, &evicted.key, evicted_id);
        self.anchor_meta_dirty.store(true, Ordering::Relaxed);
        self.telemetry.inc_anchors_evicted(1);
        self.release_anchor_chunks_logged(&evicted.block_chunks, tx);
        recycle_gdn_snapshot_arc(&mut self.gdn_buf_pool, evicted.gdn);
    }

    fn non_root_chain_count(
        &self,
        candidate_ns: CausalChunkNamespace,
        key: &[u32],
        incoming_key: Option<&[u32]>,
    ) -> usize {
        let existing = self
            .anchors
            .iter()
            .filter(|a| {
                a.namespace == candidate_ns
                    && matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode)
                    && same_conversation_chain(&a.key, key)
            })
            .count();
        let extra = usize::from(
            candidate_ns == self.namespace
                && incoming_key.is_some_and(|inc| same_conversation_chain(inc, key)),
        );
        existing + extra
    }

    /// Promotes the deepest stored [`AnchorKind::TurnPreThink`] or [`AnchorKind::Block`] ancestor
    /// shared by two mutually diverging non-`PostDecode` keys (`incoming_key` and an existing
    /// `TurnPreThink`/`Fork`/`Block` anchor) to [`AnchorKind::Fork`]. Sequential `<think>`-stripped
    /// turns never false-trigger promotion because their `TurnPreThink` anchors remain on a single
    /// prefix chain.
    fn promote_fork_ancestor_for_key(&mut self, incoming_key: &[u32]) -> bool {
        // A fork needs both a stored ancestor and a distinct, diverging anchor.
        if self.anchors.len() < 2 {
            return false;
        }
        let Some(trie) = self.anchor_index_by_ns.get(&self.namespace) else {
            return false;
        };
        let matches = trie.collect_prefixes_descending(incoming_key, incoming_key.len());
        if matches.is_empty() || matches.len() == trie.len() {
            return false;
        }
        let mut prefixes: Vec<(usize, usize)> = matches
            .into_iter()
            .filter_map(|(len, &id)| {
                let idx = self.anchor_ids.iter().position(|&aid| aid == id)?;
                Some((len, idx))
            })
            .collect();
        // Keep all kinds: a deeper non-promotable ancestor still shadows a shorter one.
        let mut remaining = prefixes
            .iter()
            .filter(|&&(_, idx)| {
                matches!(
                    self.anchors[idx].kind,
                    AnchorKind::TurnPreThink | AnchorKind::Block
                )
            })
            .count();
        if remaining == 0 {
            return false;
        }
        prefixes.sort_unstable();
        let mut promoted = false;
        for idx in 0..self.anchors.len() {
            let other = &self.anchors[idx];
            if other.namespace != self.namespace
                || !matches!(
                    other.kind,
                    AnchorKind::TurnPreThink | AnchorKind::Fork | AnchorKind::Block
                )
                || prefixes.binary_search(&(other.key.len(), idx)).is_ok()
            {
                continue;
            }
            let lcp = common_prefix_len(&other.key, incoming_key);
            if lcp < 2 || lcp == other.key.len() || lcp == incoming_key.len() {
                continue;
            }
            let pos = prefixes.partition_point(|&(len, _)| len <= lcp);
            if pos > 0 {
                let ancestor_idx = prefixes[pos - 1].1;
                if matches!(
                    self.anchors[ancestor_idx].kind,
                    AnchorKind::TurnPreThink | AnchorKind::Block
                ) {
                    // These kinds witness divergence, so promotion cannot affect later matches.
                    self.anchors[ancestor_idx].kind = AnchorKind::Fork;
                    promoted = true;
                    remaining -= 1;
                    if remaining == 0 {
                        break;
                    }
                }
            }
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
            a.kind == AnchorKind::PostDecode
                && self.non_root_chain_count(a.namespace, &a.key, incoming_key) > 1
        })
        .or_else(|| {
            // 2. Evict leaf TurnPreThink anchors from chains exceeding `max_anchors_per_lineage`.
            oldest_of(&|a| {
                a.kind == AnchorKind::TurnPreThink
                    && self.non_root_chain_count(a.namespace, &a.key, incoming_key) > lineage_cap
            })
        })
        .or_else(|| {
            // 3. Evict from chains holding multiple leaf anchors so sibling users keep at least
            //    one anchor under multi-client contention.
            oldest_of(&|a| {
                matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode)
                    && self.non_root_chain_count(a.namespace, &a.key, incoming_key) > 1
            })
        })
        .or_else(|| {
            // 4. Evict unshared speculative Block anchors before dropping any active user's sole
            //    surviving TurnPreThink/PostDecode anchor; reused/diverged Blocks promote to Fork.
            oldest_of(&|a| a.kind == AnchorKind::Block)
        })
        .or_else(|| {
            // 5. Once every remaining chain holds a single leaf anchor, evict pure LRU across
            //    TurnPreThink and PostDecode so a freshly parked PostDecode is not evicted behind
            //    a stale TurnPreThink belonging to another user.
            oldest_of(&|a| matches!(a.kind, AnchorKind::TurnPreThink | AnchorKind::PostDecode))
        })
        .or_else(|| oldest_of(&|a| a.kind == AnchorKind::Fork))
        .or_else(|| oldest_of(&|a| a.kind == AnchorKind::Root))
    }

    // A full commit can satisfy any slot; materialization only releases its own slot.
    fn clear_satisfied_vram_owners(&mut self, only_slot: Option<u64>) {
        let block_tier = &self.block_tier;
        for anchor in &mut self.anchors {
            if let Some(owner) = anchor.vram_owner_slot
                && only_slot.is_none_or(|slot| slot == owner)
                && anchor
                    .block_chunks
                    .iter()
                    .all(|cid| block_tier.contains_key(cid))
            {
                anchor.vram_owner_slot = None;
                self.anchor_meta_dirty.store(true, Ordering::Relaxed);
            }
        }
    }

    fn commit_anchor(
        &mut self,
        mut anchor: SemanticGdnAnchor,
        mut tx: Option<&mut SaveTransaction>,
    ) -> Result<bool, EngError> {
        let new_bytes = anchor.gdn_plus_tail_bytes();
        if new_bytes > self.config.gdn_budget_bytes {
            recycle_gdn_snapshot_arc(&mut self.gdn_buf_pool, anchor.gdn);
            return Ok(false);
        }
        self.anchor_seq = self.anchor_seq.wrapping_add(1);
        anchor.last_used_seq = self.anchor_seq;

        if let Some(pos) = self
            .anchor_index_by_ns
            .get(&anchor.namespace)
            .and_then(|trie| trie.get(anchor.key.as_ref()))
            .and_then(|&id| self.anchor_ids.iter().position(|&aid| aid == id))
        {
            if self.anchors[pos].kind == AnchorKind::Root {
                anchor.kind = AnchorKind::Root;
            } else if self.anchors[pos].kind == AnchorKind::Fork
                && matches!(anchor.kind, AnchorKind::TurnPreThink | AnchorKind::Block)
            {
                anchor.kind = AnchorKind::Fork;
            } else if self.anchors[pos].kind == AnchorKind::TurnPreThink
                && anchor.kind == AnchorKind::Block
            {
                anchor.kind = AnchorKind::TurnPreThink;
            } else if self.anchors[pos].kind == AnchorKind::PostDecode
                && anchor.kind == AnchorKind::Block
            {
                anchor.kind = AnchorKind::PostDecode;
            }
            let old = self.anchors.remove(pos);
            let old_id = self.anchor_ids.remove(pos);
            self.unindex_anchor(old.namespace, &old.key, old_id);
            self.anchor_meta_dirty.store(true, Ordering::Relaxed);
            self.release_anchor_chunks_logged(&old.block_chunks, tx.as_deref_mut());
            recycle_gdn_snapshot_arc(&mut self.gdn_buf_pool, old.gdn);
        }

        if matches!(
            anchor.kind,
            AnchorKind::TurnPreThink | AnchorKind::Fork | AnchorKind::Block
        ) {
            self.promote_fork_ancestor_for_key(&anchor.key);
        }

        if anchor.kind == AnchorKind::PostDecode {
            let victim_ids: Vec<u64> = self
                .anchor_index_by_ns
                .get(&anchor.namespace)
                .map(|trie| {
                    trie.collect_prefixes_descending(&anchor.key, anchor.key.len())
                        .into_iter()
                        .map(|(_, &id)| id)
                        .collect()
                })
                .unwrap_or_default();
            if !victim_ids.is_empty() {
                let mut idx = 0;
                while idx < self.anchors.len() {
                    if self.anchors[idx].namespace == anchor.namespace
                        && self.anchors[idx].kind == AnchorKind::PostDecode
                        && victim_ids.contains(&self.anchor_ids[idx])
                    {
                        self.evict_anchor_at_logged(idx, tx.as_deref_mut());
                    } else {
                        idx += 1;
                    }
                }
            }
        }

        let inc_non_root = (!matches!(anchor.kind, AnchorKind::Root | AnchorKind::Block))
            .then_some(anchor.key.as_ref());
        while self.anchors.len() >= self.config.max_entries
            || self.total_gdn_bytes().saturating_add(new_bytes) > self.config.gdn_budget_bytes
        {
            let Some(victim) = self.pick_anchor_victim(inc_non_root) else {
                recycle_gdn_snapshot_arc(&mut self.gdn_buf_pool, anchor.gdn);
                return Ok(false);
            };
            self.evict_anchor_at_logged(victim, tx.as_deref_mut());
        }

        self.pin_anchor_chunks_logged(&anchor.block_chunks, tx);
        self.push_anchor(anchor);
        self.anchor_meta_dirty.store(true, Ordering::Relaxed);
        self.clear_satisfied_vram_owners(None);
        Ok(true)
    }

    /// Maximum consecutive missing blocks coalesced into one D2H run per attention slot during
    /// anchor parking. Bounds transient host allocation while turning 32 per-block transfers per
    /// plane/head into one contiguous DMA.
    #[cfg(feature = "native-cuda")]
    const PARK_RUN_MAX_BLOCKS: usize = 32;

    /// Saves a [`SemanticGdnAnchor`] with strict 128-token block deduplication across Global
    /// visits (existing uniform-Global helper).
    #[cfg(test)]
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

    #[cfg(feature = "native-cuda")]
    pub(crate) fn save_anchor_with_block_runs(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        read_block_run: impl FnMut(usize, usize, usize) -> Result<Option<Vec<Vec<u8>>>, EngError>,
        mut read_tail_and_gdn: impl FnMut() -> Result<Option<(Vec<Vec<u8>>, GdnSnapshot)>, EngError>,
    ) -> Result<bool, EngError> {
        let hint = self.telemetry.take_save_hint();
        self.save_mixed_anchor_with_runs_hint(
            key,
            kind,
            cancel,
            hint,
            Self::PARK_RUN_MAX_BLOCKS,
            read_block_run,
            move || Ok(read_tail_and_gdn()?.map(|(tail, gdn)| (tail, Vec::new(), gdn))),
        )
    }

    #[cfg(test)]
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
    /// selectable recurrent state (`DeltaNet`, `DeltaProduct`, `Mamba`, `ConvOnly`, or `None`).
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

    #[cfg(feature = "native-cuda")]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged for Inkling2 mixed global and local-window Honeycomb integration"
        )
    )]
    pub(crate) fn save_mixed_anchor_with_block_runs(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        read_block_run: impl FnMut(usize, usize, usize) -> Result<Option<Vec<Vec<u8>>>, EngError>,
        read_tail_local_and_recurrent: impl FnMut() -> Result<
            Option<(Vec<Vec<u8>>, Vec<Vec<u8>>, GdnSnapshot)>,
            EngError,
        >,
    ) -> Result<bool, EngError> {
        let hint = self.telemetry.take_save_hint();
        self.save_mixed_anchor_with_runs_hint(
            key,
            kind,
            cancel,
            hint,
            Self::PARK_RUN_MAX_BLOCKS,
            read_block_run,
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
        read_tail_local_and_recurrent: impl FnMut() -> Result<
            Option<(Vec<Vec<u8>>, Vec<Vec<u8>>, GdnSnapshot)>,
            EngError,
        >,
    ) -> Result<bool, EngError> {
        self.save_mixed_anchor_with_runs_hint(
            key,
            kind,
            cancel,
            hint,
            1,
            move |start_b, len, visit_slot| {
                let mut out = Vec::with_capacity(len);
                for b in start_b..start_b + len {
                    let Some(bytes) = read_block(b, visit_slot)? else {
                        return Ok(None);
                    };
                    out.push(bytes);
                }
                Ok(Some(out))
            },
            read_tail_local_and_recurrent,
        )
    }

    fn resolve_save_export_plan(
        &self,
        kind: AnchorKind,
        hint: SaveHint,
        key: &[u32],
        full_blocks: usize,
    ) -> Result<(SaveHint, usize, Vec<ChunkId>), EngError> {
        // Shared Root and Fork anchors, as well as R4 physical parking when mid-prompt semantic
        // anchors are unarmed, always export missing blocks immediately so complete recurrent and
        // attention state is preserved without deferred partial-block state.
        let effective_hint = match (hint, kind, self.config.semantic_anchors) {
            (SaveHint::DeferBlocks { .. }, _, false)
            | (
                SaveHint::DeferBlocks { .. },
                AnchorKind::Root | AnchorKind::Fork | AnchorKind::Block,
                _,
            ) => SaveHint::Full,
            (h, _, _) => h,
        };
        let export_blocks = match effective_hint {
            SaveHint::MaterializeBlocksOnly { max_blocks, .. } => max_blocks.min(full_blocks),
            SaveHint::Full | SaveHint::DeferBlocks { .. } => full_blocks,
        };
        let global_slots = self.global_slot_indices.len();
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
        Ok((effective_hint, export_blocks, block_chunks))
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_exported_block_run(
        &mut self,
        block_chunks: &[ChunkId],
        global_slots: usize,
        global_ord: usize,
        run_start: usize,
        payloads: Vec<Vec<u8>>,
        tx: &mut SaveTransaction,
    ) -> RunInsertOutcome {
        let mut written = 0u64;
        for (offset, bytes) in payloads.into_iter().enumerate() {
            let blk_cid = block_chunks[(run_start + offset) * global_slots + global_ord];
            if let Err(err) = self.insert_ram_block_in_tx(tx, blk_cid, bytes) {
                return RunInsertOutcome::Failed(err);
            }
            self.temp_pin(tx, blk_cid);
            written += 1;
        }
        RunInsertOutcome::Inserted(written)
    }

    #[allow(clippy::too_many_arguments)]
    fn export_anchor_block_waves(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        effective_hint: SaveHint,
        export_blocks: usize,
        block_chunks: &[ChunkId],
        max_run_blocks: usize,
        mut tx: SaveTransaction,
        read_block_run: &mut impl FnMut(usize, usize, usize) -> Result<Option<Vec<Vec<u8>>>, EngError>,
    ) -> Result<WaveExportOutcome, EngError> {
        let global_slots = self.global_slot_indices.len();
        let mut reused = 0u64;
        let mut reused_cids: Vec<ChunkId> = Vec::new();
        let mut written = 0u64;
        let mut deferred_owner: Option<u64> = None;
        let wave_blocks = max_run_blocks.max(1);

        let pin_reuse_first = self.config.spill_live_only && self.nvme.is_some();
        if pin_reuse_first {
            self.pin_existing_blocks(&mut tx, block_chunks);
        }

        let mut wave_start = 0usize;
        while wave_start < export_blocks {
            let wave_end = (wave_start + wave_blocks).min(export_blocks);
            for global_ord in 0..global_slots {
                let visit_slot = self.global_slot_indices[global_ord];
                let mut b = wave_start;
                while b < wave_end {
                    if cancel.load(Ordering::SeqCst) {
                        self.rollback_save(tx);
                        return Ok(WaveExportOutcome::Cancelled);
                    }
                    let cid = block_chunks[b * global_slots + global_ord];
                    if self.has_block(&cid) {
                        reused_cids.push(cid);
                        if !pin_reuse_first {
                            self.temp_pin(&mut tx, cid);
                        }
                        reused += 1;
                        b += 1;
                        continue;
                    }
                    if let SaveHint::DeferBlocks { slot_id } = effective_hint {
                        deferred_owner = Some(slot_id);
                        b += 1;
                        continue;
                    }
                    let run_start = b;
                    let mut run_end = b + 1;
                    while run_end < wave_end {
                        let next_cid = block_chunks[run_end * global_slots + global_ord];
                        if self.has_block(&next_cid) {
                            break;
                        }
                        run_end += 1;
                    }
                    let run_len = run_end - run_start;
                    let payloads = match read_block_run(run_start, run_len, visit_slot) {
                        Ok(Some(v)) if v.len() == run_len => v,
                        Ok(Some(_)) => {
                            self.rollback_save(tx);
                            return Err(bad_request(
                                "coalesced block run reader returned mismatched block count",
                            ));
                        }
                        Ok(None) => {
                            self.rollback_save(tx);
                            return Ok(WaveExportOutcome::Cancelled);
                        }
                        Err(err) => {
                            self.rollback_save(tx);
                            return Err(err);
                        }
                    };
                    match self.insert_exported_block_run(
                        block_chunks,
                        global_slots,
                        global_ord,
                        run_start,
                        payloads,
                        &mut tx,
                    ) {
                        RunInsertOutcome::Inserted(run_written) => written += run_written,
                        RunInsertOutcome::Failed(err) => {
                            self.rollback_save(tx);
                            let inc_non_root =
                                (!matches!(kind, AnchorKind::Root | AnchorKind::Block))
                                    .then_some(key);
                            // Preserve NVMe-pinned anchors under genuine NVMe quota exhaustion (pinned by
                            // `honeycomb_nvme_pinned_quota_exhaustion_and_orphan_slab_recovery`); only
                            // RAM-only stores evict existing anchors to admit new RAM blocks.
                            if self.nvme.is_none()
                                && matches!(err, EngError::MemoryPlan(_))
                                && !self.anchors.is_empty()
                                && let Some(victim) = self.pick_anchor_victim(inc_non_root)
                            {
                                self.evict_anchor_at(victim);
                                return Ok(WaveExportOutcome::RetryAfterEvict);
                            }
                            return Err(err);
                        }
                    }
                    b = run_end;
                }
            }
            wave_start = wave_end;
        }
        Ok(WaveExportOutcome::Done {
            tx,
            reused,
            reused_cids,
            written,
            deferred_owner,
        })
    }

    fn finish_materialize_blocks_only(
        &mut self,
        slot_id: u64,
        tx: SaveTransaction,
        reused: u64,
        written: u64,
    ) {
        self.clear_satisfied_vram_owners(Some(slot_id));
        self.release_anchor_chunks(&tx.temp_pinned);
        self.telemetry.record_dedup_reused(reused);
        self.telemetry.record_block_writes(written);
        self.sync_tier_gauges();
    }

    #[allow(clippy::too_many_arguments)]
    fn save_mixed_anchor_with_runs_hint(
        &mut self,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        hint: SaveHint,
        max_run_blocks: usize,
        mut read_block_run: impl FnMut(usize, usize, usize) -> Result<Option<Vec<Vec<u8>>>, EngError>,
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
        let (effective_hint, export_blocks, block_chunks) =
            self.resolve_save_export_plan(kind, hint, key, full_blocks)?;

        let tx = self.begin_tx();
        let (mut tx, reused, reused_cids, written, deferred_owner) = match self
            .export_anchor_block_waves(
                key,
                kind,
                cancel,
                effective_hint,
                export_blocks,
                &block_chunks,
                max_run_blocks,
                tx,
                &mut read_block_run,
            )? {
            WaveExportOutcome::Done {
                tx,
                reused,
                reused_cids,
                written,
                deferred_owner,
            } => (tx, reused, reused_cids, written, deferred_owner),
            WaveExportOutcome::Cancelled => return Ok(false),
            WaveExportOutcome::RetryAfterEvict => {
                return self.save_mixed_anchor_with_runs_hint(
                    key,
                    kind,
                    cancel,
                    effective_hint,
                    max_run_blocks,
                    read_block_run,
                    read_tail_local_and_recurrent,
                );
            }
        };

        self.touch_blocks_batch_logged(&reused_cids, Some(&mut tx));
        if let SaveHint::MaterializeBlocksOnly { slot_id, .. } = effective_hint {
            self.finish_materialize_blocks_only(slot_id, tx, reused, written);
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
            block_chunks: Arc::from(block_chunks),
            tail_rows,
            tail_kv: Arc::from(tail_kv),
            local_window_kv: Arc::from(local_window_kv),
            gdn: Arc::new(gdn),
            last_used_seq: 0,
            vram_owner_slot: deferred_owner,
        };
        match self.commit_anchor(anchor, Some(&mut tx)) {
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
        self.ram.rollback_undo(tx.ram_undo);
        if let Some(nvme) = &mut self.nvme {
            for cid in &tx.spilled_to_nvme {
                nvme.remove(cid);
            }
        }
        for (cid, prev) in tx.tier_undo.into_iter().rev() {
            match prev {
                Some(tier) => {
                    self.set_block_tier(cid, tier);
                }
                None => {
                    self.remove_block_tier(&cid);
                }
            }
        }
        for (cid, prev) in tx.refcount_undo.into_iter().rev() {
            match prev {
                Some(count) => {
                    self.chunk_refcount.insert(cid, count);
                }
                None => {
                    self.chunk_refcount.remove(&cid);
                }
            }
        }
        for dropped in &tx.nvme_evicted {
            if self.block_tier.get(dropped) == Some(&BlockTier::Nvme) {
                self.remove_block_tier(dropped);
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
            .map(|_| (BlockTier::Peer, VerifiedBlockBytes::Empty, 0))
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
                    self.fill_lookup_key(&cid);
                    let Some(payload) = self.ram.restore_exact(&self.lookup_key) else {
                        self.remove_block_tier(&cid);
                        return Err(EngError::Checkpoint(
                            "session_park: HostRam block missing".into(),
                        ));
                    };
                    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    out[idx] = (BlockTier::HostRam, VerifiedBlockBytes::Ram(payload), ns);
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

        self.last_loaded_nvme_metrics = SlabBatchMetrics::default();
        if !nvme_reqs.is_empty() {
            let began = Instant::now();
            let direct_active = self
                .nvme
                .as_ref()
                .is_some_and(|n| n.direct_io_report().active);
            let mut promo = SharedPromotionStager::new(direct_active, &self.ram);
            let Some(nvme) = self.nvme.as_mut() else {
                for &(_, cid) in &nvme_reqs {
                    self.remove_block_tier(&cid);
                }
                return Err(EngError::Checkpoint(
                    "session_park: NVMe store absent".into(),
                ));
            };
            let (loaded, _coalesced) = match nvme
                .read_verified_batch_with_shared(&nvme_reqs, |cid| {
                    self.chunk_refcount.get(cid).copied().unwrap_or(0) >= 2
                }) {
                Ok(ok) => ok,
                Err((bad_cids, err)) => {
                    for cid in &bad_cids {
                        self.remove_block_tier(cid);
                    }
                    return Err(err);
                }
            };
            self.last_loaded_nvme_metrics = nvme.last_read_metrics();
            let elapsed_ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let per_block_ns = (elapsed_ns / (loaded.len().max(1) as u64)).max(1);
            let nvme_ref = self.nvme.as_ref();
            for (idx, bytes) in loaded {
                promo.maybe_stage(
                    &self.ram,
                    &self.chunk_refcount,
                    &mut self.lookup_key,
                    anchor.block_chunks[idx],
                    bytes.as_slice(),
                    |ev_cid| nvme_ref.is_some_and(|n| n.has_committed_slot(ev_cid)),
                );
                out[idx] = (BlockTier::Nvme, bytes, per_block_ns);
            }
            self.promote_shared_nvme_blocks_to_ram(promo.items);
        }

        Ok(out)
    }

    fn find_best_matching_anchor_idx(&self, prompt: &[u32], max_len: usize) -> Option<usize> {
        let &id = self
            .anchor_index_by_ns
            .get(&self.namespace)?
            .longest_prefix(prompt, max_len)?
            .1;
        self.anchor_ids.iter().position(|&aid| aid == id)
    }

    pub(crate) fn find_and_load_longest(
        &mut self,
        prompt: &[u32],
        limit: usize,
    ) -> Result<Option<AnchorRestorePlan>, EngError> {
        self.find_and_load_longest_with_exact(prompt, limit, false)
    }

    fn find_and_load_longest_with_exact(
        &mut self,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Result<Option<AnchorRestorePlan>, EngError> {
        let skip_blocks = self.telemetry.take_restore_skip_blocks().unwrap_or(0);
        if !self.config.active() || prompt.len() < 2 {
            self.record_restore_miss();
            return Ok(None);
        }
        let max_len = if allow_exact {
            limit.min(prompt.len())
        } else {
            limit.min(prompt.len() - 1)
        };
        let mut allow_skip = skip_blocks;
        loop {
            let Some(idx) = self.find_best_matching_anchor_idx(prompt, max_len) else {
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

    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "used by CUDA direct-park steppers")
    )]
    pub(crate) fn prefix_report(&self) -> crate::sched::job::PrefixReport {
        self.telemetry.prefix_report()
    }

    /// Attaches the device's shared [`SharedResourceCost`] handle so Honeycomb NVMe/H2D
    /// restoration timings and live transport contention coordinate with expert staging and
    /// `HostStoreDisk`.
    pub(crate) fn attach_shared_cost(&mut self, shared: Arc<SharedResourceCost>) {
        self.cost_shadow.attach_shared_cost(shared);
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

    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "used by CUDA direct-park steppers")
    )]
    pub(crate) fn has_nvme(&self) -> bool {
        self.nvme.is_some()
    }

    /// Returns the `key.len()` (covering `fed = key.len() - 1` tokens) of the longest stored
    /// anchor matching a strict prefix of `prompt` within `limit`, without loading or mutating
    /// any blocks. Callers with progressive global KV rings use this to grow capacity before
    /// invoking [`Self::restore_mixed_device_anchor`].
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "used by CUDA mixed-visit direct-park steppers")
    )]
    pub(crate) fn longest_mixed_anchor_len(&self, prompt: &[u32], limit: usize) -> Option<usize> {
        if !self.config.any_armed() || prompt.len() < 2 {
            return None;
        }
        let max_len = limit.min(prompt.len() - 1);
        self.anchor_index_by_ns
            .get(&self.namespace)
            .and_then(|trie| trie.longest_prefix(prompt, max_len))
            .map(|(len, _)| len)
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
            if slot.kind == AnchorKind::Block {
                slot.kind = AnchorKind::Fork;
            }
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
            AnchorKind::Fork | AnchorKind::Block => crate::sched::job::PrefixHit::Block,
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
    /// (`key.len() <= limit && key.len() < prompt.len()`). Checks every block before calling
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

    fn chunk_bytes_at(&self, chunk_pos: usize) -> u64 {
        if !self.global_slot_indices.is_empty() && !self.visit_meta.is_empty() {
            let visit_idx = self.global_slot_indices[chunk_pos % self.global_slot_indices.len()];
            if let Some(meta) = self.visit_meta.get(visit_idx)
                && let Ok(b) = meta.block_bytes(self.config.block_tokens)
                && b > 0
            {
                return b as u64;
            }
        }
        self.full_block_bytes as u64
    }

    /// Estimates restoration latency in milliseconds for `anchor` using rolling tier throughput.
    pub(crate) fn estimate_restore_ms(&self, anchor: &SemanticGdnAnchor) -> f64 {
        let mut peer_bytes = 0u64;
        let mut ram_bytes = anchor.gdn_plus_tail_bytes();
        let mut nvme_bytes = 0u64;
        for (idx, cid) in anchor.block_chunks.iter().enumerate() {
            let blk = self.chunk_bytes_at(idx);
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
        let block_bytes: u64 = (0..anchor.block_chunks.len())
            .map(|idx| self.chunk_bytes_at(idx))
            .fold(0u64, u64::saturating_add);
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

/// Binds a shared [`crate::family::mem::resource_ledger::ResourceLedger`] across an optional
/// [`crate::family::kv_disk::HostStoreDisk`] and optional [`SessionParkStore`].
pub(crate) fn rebind_disk_and_park_ledger(
    disk: Option<&mut crate::family::kv_disk::HostStoreDisk>,
    park: Option<&SessionParkStore>,
    ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
) {
    if let Some(disk) = disk {
        disk.attach_resource_ledger(ledger);
    }
    if let Some(park) = park {
        park.telemetry_arc()
            .attach_resource_ledger(Arc::clone(ledger));
    }
}

/// Resolves the active [`crate::family::kv_disk::SharedDiskBudget`] across an optional
/// [`crate::family::kv_disk::HostStoreDisk`] and optional [`SessionParkStore`].
pub(crate) fn shared_disk_and_park_budget(
    disk: Option<&mut crate::family::kv_disk::HostStoreDisk>,
    park: Option<&SessionParkStore>,
) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
    disk.map(crate::family::kv_disk::HostStoreDisk::ensure_shared_budget)
        .or_else(|| park.and_then(SessionParkStore::shared_disk_budget))
}

impl SessionParkStore {
    /// Attaches an authoritative [`SharedDiskBudget`] across both this store's NVMe spill tier
    /// and its Prometheus telemetry counters.
    pub(crate) fn shared_disk_budget(&self) -> Option<Arc<SharedDiskBudget>> {
        self.telemetry.shared_disk_budget()
    }

    pub(crate) fn attach_shared_disk_budget(&mut self, budget: Arc<SharedDiskBudget>) {
        if let Some(nv) = self.nvme.as_mut() {
            nv.attach_shared_budget(Arc::clone(&budget));
        }
        self.telemetry.attach_shared_disk_budget(budget);
        self.sync_tier_gauges();
    }

    /// Late-binds a resolved `--kv-cache` directory onto an already-constructed
    /// [`SessionParkStore`]. Auto-derives `<kv_cache.dir>/honeycomb-park` with
    /// `FIFI_HONEYCOMB_NVME_DIR` unset. Coordinates a non-overlapping
    /// [`crate::family::kv_disk::SharedDiskBudget`] for both tiers sharing the same
    /// physical filesystem.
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
        let prev_nvme_dir_none = self.config.nvme_dir.is_none();
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared =
            self.config
                .apply_kv_cache_nvme_default(nvme_raw.as_deref(), Some(kv_cache), true)?;
        if prev_nvme_dir_none
            && self.config.nvme_dir.is_some()
            && self.config.nvme_direct_io == DirectIoRequest::DefaultOff
        {
            self.config.apply_env_direct_io_policy(
                honeycomb_host_budget_bytes(),
                current_device_is_integrated(),
                "honeycomb",
            )?;
        }
        if let Some((_, ref budget)) = shared {
            if let Some(nvme) = self.nvme.as_mut() {
                nvme.cap_max_bytes(budget.honeycomb_quota_bytes())?;
            } else if let Some(dir) = &self.config.nvme_dir {
                let mut opened = FreelistSpillStore::open_with_direct_io(
                    dir,
                    self.full_block_bytes.max(1),
                    self.config.nvme_max_bytes,
                    self.config.nvme_direct_io,
                )?;
                if self.d2h_pool_cross_tenant {
                    opened.disable_d2h_block_buf_pool();
                }
                self.nvme = Some(opened);
            }
            self.attach_shared_disk_budget(Arc::clone(budget));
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
fn read_q8_cow_slices_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    shape: crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlabShape,
    planes: [&DeviceBuffer; 4],
    phys_block: usize,
    valid_tokens: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<u8>>, EngError> {
    let slices = layout.slice_ranges(phys_block, valid_tokens)?;
    let total = layout.block_payload_bytes(valid_tokens)?;
    let mut out = host_zeroed(total)?;
    let mut rest = out.as_mut_slice();
    let mut batch: Vec<(&DeviceBuffer, usize, &mut [u8])> = Vec::with_capacity(slices.len());
    for slice in &slices {
        let buf = planes[slice.plane_idx];
        let is_scale = slice.plane_idx == 1 || slice.plane_idx == 3;
        let off = shape.plane_block_byte_offset(is_scale, slice.head_idx, phys_block);
        let (dst, tail) = rest.split_at_mut(slice.byte_len);
        rest = tail;
        batch.push((buf, off, dst));
    }
    if !staging.read_slices_batched(ctx, stream, &mut batch, cancel)? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_q8_cow_block_run_coalesced(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    shape: crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlabShape,
    planes: [&DeviceBuffer; 4],
    phys_blocks: &[usize],
    block_tokens: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    if phys_blocks.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if phys_blocks.len() == 1 {
        let Some(blk) = read_q8_cow_slices_chunked(
            ctx,
            stream,
            staging,
            layout,
            shape,
            planes,
            phys_blocks[0],
            block_tokens,
            cancel,
        )?
        else {
            return Ok(None);
        };
        return Ok(Some(vec![blk]));
    }
    for &phys in phys_blocks {
        if phys >= shape.total_blocks {
            return Err(bad_request(format!(
                "loop step cow physical block {phys} out of bounds for slab total_blocks {}",
                shape.total_blocks
            )));
        }
        let _ = layout.slice_ranges(phys, block_tokens)?;
    }
    let total = layout.block_payload_bytes(block_tokens)?;
    let mut out_blocks = Vec::with_capacity(phys_blocks.len());
    for _ in 0..phys_blocks.len() {
        out_blocks.push(host_zeroed(total)?);
    }
    let first_slices = layout.slice_ranges(phys_blocks[0], block_tokens)?;
    // Verify whether consecutive physical block indices map to contiguous byte spans in this slab
    // layout (true for HeadMajor; false for BlockMajor, which batches cleanly via read_slices_batched).
    let head_major_contiguous = |s_idx: usize, p0: usize| -> bool {
        let Some(p1) = p0.checked_add(1) else {
            return false;
        };
        if p1 >= shape.total_blocks {
            return false;
        }
        let s = &first_slices[s_idx];
        let is_scale = s.plane_idx == 1 || s.plane_idx == 3;
        let off0 = shape.plane_block_byte_offset(is_scale, s.head_idx, p0);
        let off1 = shape.plane_block_byte_offset(is_scale, s.head_idx, p1);
        off0.checked_add(s.byte_len) == Some(off1)
    };

    let mut run_pos = 0usize;
    while run_pos < phys_blocks.len() {
        // Group consecutive physical blocks p, p+1, ... into one contiguous DMA run when layout allows.
        let p0 = phys_blocks[run_pos];
        let mut run_end = run_pos + 1;
        while run_end < phys_blocks.len()
            && phys_blocks[run_end - 1].checked_add(1) == Some(phys_blocks[run_end])
        {
            run_end += 1;
        }
        let sub_len = run_end - run_pos;
        if sub_len >= 2 && (0..first_slices.len()).all(|si| head_major_contiguous(si, p0)) {
            let mut slice_off = 0usize;
            let mut spans = Vec::with_capacity(first_slices.len());
            for slice in &first_slices {
                let buf = planes[slice.plane_idx];
                let is_scale = slice.plane_idx == 1 || slice.plane_idx == 3;
                let base_off = shape.plane_block_byte_offset(is_scale, slice.head_idx, p0);
                spans.push(ContiguousD2hSpan {
                    buf,
                    start_offset: base_off,
                    block_bytes: slice.byte_len,
                    slice_off,
                });
                slice_off = slice_off
                    .checked_add(slice.byte_len)
                    .ok_or_else(|| bad_request("q8 cow coalesced D2H slice offset overflows"))?;
            }
            if slice_off != total {
                return Err(bad_request(format!(
                    "q8 cow coalesced D2H slice span {slice_off} != block payload {total}"
                )));
            }
            if !staging.read_contiguous_spans_pipelined(
                ctx,
                stream,
                &spans,
                sub_len,
                &mut out_blocks[run_pos..run_end],
                cancel,
            )? {
                return Ok(None);
            }
            run_pos = run_end;
        } else {
            // Fragmented physical blocks or BlockMajor layout: batch all discontiguous slices across
            // the remaining non-contiguous segment into shared <=2 MiB ping-pong staging slots.
            let mut frag_end = run_pos + 1;
            while frag_end < phys_blocks.len() {
                if frag_end + 1 < phys_blocks.len()
                    && phys_blocks[frag_end].checked_add(1) == Some(phys_blocks[frag_end + 1])
                    && (0..first_slices.len())
                        .all(|si| head_major_contiguous(si, phys_blocks[frag_end]))
                {
                    break;
                }
                frag_end += 1;
            }
            let mut batch: Vec<(&DeviceBuffer, usize, &mut [u8])> =
                Vec::with_capacity((frag_end - run_pos) * first_slices.len());
            for (blk, &phys) in out_blocks[run_pos..frag_end]
                .iter_mut()
                .zip(&phys_blocks[run_pos..frag_end])
            {
                let mut rest = blk.as_mut_slice();
                for slice in &first_slices {
                    let buf = planes[slice.plane_idx];
                    let is_scale = slice.plane_idx == 1 || slice.plane_idx == 3;
                    let off = shape.plane_block_byte_offset(is_scale, slice.head_idx, phys);
                    let (dst, tail) = rest.split_at_mut(slice.byte_len);
                    rest = tail;
                    batch.push((buf, off, dst));
                }
            }
            if !staging.read_slices_batched(ctx, stream, &mut batch, cancel)? {
                return Ok(None);
            }
            run_pos = frag_end;
        }
    }
    Ok(Some(out_blocks))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_q8_cow_slices_batched_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    shape: crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlabShape,
    planes: [&DeviceBuffer; 4],
    phys_block: usize,
    valid_tokens: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    let slices = layout.slice_ranges(phys_block, valid_tokens)?;
    let unpacked = layout.unpack_block_slices(valid_tokens, payload)?;
    let mut batch: Vec<(&DeviceBuffer, usize, &[u8])> = Vec::with_capacity(slices.len());
    for (slice, (_, _, src)) in slices.into_iter().zip(unpacked) {
        let buf = planes[slice.plane_idx];
        let is_scale = slice.plane_idx == 1 || slice.plane_idx == 3;
        let off = shape.plane_block_byte_offset(is_scale, slice.head_idx, phys_block);
        batch.push((buf, off, src));
    }
    staging.write_slices_batched_async(ctx, stream, &batch)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_q8_cow_slices_sync(
    stream: &DeviceStream,
    layout: &BlockPlaneLayout,
    shape: crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlabShape,
    planes: [&DeviceBuffer; 4],
    phys_block: usize,
    valid_tokens: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    let slices = layout.slice_ranges(phys_block, valid_tokens)?;
    let unpacked = layout.unpack_block_slices(valid_tokens, payload)?;
    for (slice, (_, _, src)) in slices.into_iter().zip(unpacked) {
        let buf = planes[slice.plane_idx];
        let is_scale = slice.plane_idx == 1 || slice.plane_idx == 3;
        let off = shape.plane_block_byte_offset(is_scale, slice.head_idx, phys_block);
        buf.write_at(stream, off, src)?;
    }
    Ok(())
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
    let mut rest = out.as_mut_slice();
    let mut batch: Vec<(&DeviceBuffer, usize, &mut [u8])> = Vec::with_capacity(slices.len());
    for slice in &slices {
        let (buf, base) = planes[slice.plane_idx];
        let (dst, tail) = rest.split_at_mut(slice.byte_len);
        rest = tail;
        batch.push((buf, base + slice.byte_offset, dst));
    }
    if !staging.read_slices_batched(ctx, stream, &mut batch, cancel)? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(all(test, feature = "native-cuda"))]
#[allow(clippy::too_many_arguments)]
fn read_q8_block_run_coalesced(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    start_block: usize,
    run_len: usize,
    block_tokens: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    read_q8_block_run_coalesced_into(
        ctx,
        stream,
        staging,
        layout,
        planes,
        start_block,
        run_len,
        block_tokens,
        cancel,
        None,
    )
}

/// Reads a contiguous Q8 block run, optionally reusing single-tenant pre-faulted buffers from
/// `recycle`.
///
/// The pool owner must scope `recycle` to one tenant (or zeroize buffers before cross-tenant
/// reuse). The reason is that spare capacity past `total` and buffers dropped on cancel/error are
/// not zeroized here.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_q8_block_run_coalesced_into(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    start_block: usize,
    run_len: usize,
    block_tokens: usize,
    cancel: &AtomicBool,
    recycle: Option<&mut Vec<Vec<u8>>>,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    if run_len == 0 {
        return Ok(Some(Vec::new()));
    }
    if run_len == 1 {
        let Some(blk) = read_q8_slices_chunked(
            ctx,
            stream,
            staging,
            layout,
            planes,
            start_block,
            block_tokens,
            cancel,
        )?
        else {
            return Ok(None);
        };
        return Ok(Some(vec![blk]));
    }
    let s0 = layout.slice_ranges(start_block, block_tokens)?;
    let s_last = layout.slice_ranges(start_block + run_len - 1, block_tokens)?;
    let contiguous = s0.len() == s_last.len()
        && s0.iter().zip(&s_last).all(|(a, b)| {
            a.plane_idx == b.plane_idx
                && a.head_idx == b.head_idx
                && a.byte_len == b.byte_len
                && b.byte_offset == a.byte_offset.saturating_add((run_len - 1) * a.byte_len)
        });
    if !contiguous {
        let mut out = Vec::with_capacity(run_len);
        for b in start_block..start_block + run_len {
            let Some(blk) = read_q8_slices_chunked(
                ctx,
                stream,
                staging,
                layout,
                planes,
                b,
                block_tokens,
                cancel,
            )?
            else {
                return Ok(None);
            };
            out.push(blk);
        }
        return Ok(Some(out));
    }
    let total = layout.block_payload_bytes(block_tokens)?;
    let mut slice_off = 0usize;
    let mut spans = Vec::with_capacity(s0.len());
    for slice in &s0 {
        let (buf, base) = planes[slice.plane_idx];
        let start_offset = base
            .checked_add(slice.byte_offset)
            .ok_or_else(|| bad_request("q8 coalesced D2H plane offset overflows"))?;
        spans.push(ContiguousD2hSpan {
            buf,
            start_offset,
            block_bytes: slice.byte_len,
            slice_off,
        });
        slice_off = slice_off
            .checked_add(slice.byte_len)
            .ok_or_else(|| bad_request("q8 coalesced D2H slice offset overflows"))?;
    }
    if slice_off != total {
        return Err(bad_request(format!(
            "q8 coalesced D2H slice span {slice_off} != block payload {total}"
        )));
    }
    let mut out_blocks = take_or_alloc_block_bufs(run_len, total, recycle)?;
    if !staging.read_contiguous_spans_pipelined(
        ctx,
        stream,
        &spans,
        run_len,
        &mut out_blocks,
        cancel,
    )? {
        return Ok(None);
    }
    Ok(Some(out_blocks))
}

#[cfg(feature = "native-cuda")]
fn take_or_alloc_block_bufs(
    run_len: usize,
    total: usize,
    recycle: Option<&mut Vec<Vec<u8>>>,
) -> Result<Vec<Vec<u8>>, EngError> {
    let mut out = Vec::with_capacity(run_len);
    if let Some(pool) = recycle {
        while out.len() < run_len {
            let Some(mut buf) = pool.pop() else { break };
            if buf.capacity() >= total {
                if buf.len() != total {
                    buf.resize(total, 0);
                }
                out.push(buf);
            }
        }
    }
    while out.len() < run_len {
        out.push(host_zeroed(total)?);
    }
    Ok(out)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_q8_block_run_coalesced_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    layout: &BlockPlaneLayout,
    planes: &[(&DeviceBuffer, usize)],
    start_block: usize,
    block_tokens: usize,
    payloads: &[&[u8]],
) -> Result<(), EngError> {
    if payloads.is_empty() {
        return Ok(());
    }
    let total = layout.block_payload_bytes(block_tokens)?;
    let mut pos = 0usize;
    while pos < payloads.len() {
        if payloads[pos].is_empty() && total > 0 {
            pos += 1;
            continue;
        }
        let run_start = pos;
        let mut run_end = pos + 1;
        while run_end < payloads.len() && !(payloads[run_end].is_empty() && total > 0) {
            run_end += 1;
        }
        let sub = &payloads[run_start..run_end];
        let b0 = start_block + run_start;
        if sub.len() == 1 {
            write_q8_slices_chunked_async(
                ctx,
                stream,
                staging,
                layout,
                planes,
                b0,
                block_tokens,
                sub[0],
            )?;
            pos = run_end;
            continue;
        }
        for p in sub {
            if p.len() != total {
                return Err(bad_request("Q8 coalesced block payload length mismatch"));
            }
        }
        let s0 = layout.slice_ranges(b0, block_tokens)?;
        let s_last = layout.slice_ranges(b0 + sub.len() - 1, block_tokens)?;
        let contiguous = s0.len() == s_last.len()
            && s0.iter().zip(&s_last).all(|(a, b)| {
                a.plane_idx == b.plane_idx
                    && a.head_idx == b.head_idx
                    && a.byte_len == b.byte_len
                    && b.byte_offset == a.byte_offset.saturating_add((sub.len() - 1) * a.byte_len)
            });
        if !contiguous {
            for (i, p) in sub.iter().enumerate() {
                write_q8_slices_chunked_async(
                    ctx,
                    stream,
                    staging,
                    layout,
                    planes,
                    b0 + i,
                    block_tokens,
                    p,
                )?;
            }
            pos = run_end;
            continue;
        }
        let mut slice_off = 0usize;
        let mut blk_slices: Vec<&[u8]> = Vec::with_capacity(sub.len());
        for slice in &s0 {
            let (buf, base) = planes[slice.plane_idx];
            blk_slices.clear();
            for p in sub {
                blk_slices.push(&p[slice_off..slice_off + slice.byte_len]);
            }
            staging.write_contiguous_blocks_async(
                ctx,
                stream,
                buf,
                base + slice.byte_offset,
                slice.byte_len,
                &blk_slices,
            )?;
            slice_off += slice.byte_len;
        }
        pos = run_end;
    }
    Ok(())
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
    let (k_dst, v_dst) = out.split_at_mut(plane_len);
    let mut batch = [
        (k_buf.0, k_buf.1 + off, k_dst),
        (v_buf.0, v_buf.1 + off, v_dst),
    ];
    if !staging.read_slices_batched(ctx, stream, &mut batch, cancel)? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_f16_block_run_coalesced(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_block: usize,
    run_len: usize,
    block_tokens: usize,
    row_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    if run_len == 0 {
        return Ok(Some(Vec::new()));
    }
    let plane_len = block_tokens
        .checked_mul(row_bytes)
        .ok_or_else(|| bad_request("f16 coalesced D2H plane length overflows"))?;
    let block_bytes = plane_len
        .checked_mul(2)
        .ok_or_else(|| bad_request("f16 coalesced D2H block payload overflows"))?;
    let mut out_blocks = Vec::with_capacity(run_len);
    for _ in 0..run_len {
        out_blocks.push(host_zeroed(block_bytes)?);
    }
    let off = start_block
        .checked_mul(plane_len)
        .ok_or_else(|| bad_request("f16 coalesced D2H block offset overflows"))?;
    let k_off = k_buf
        .1
        .checked_add(off)
        .ok_or_else(|| bad_request("f16 coalesced D2H K offset overflows"))?;
    let v_off = v_buf
        .1
        .checked_add(off)
        .ok_or_else(|| bad_request("f16 coalesced D2H V offset overflows"))?;
    let spans = [
        ContiguousD2hSpan {
            buf: k_buf.0,
            start_offset: k_off,
            block_bytes: plane_len,
            slice_off: 0,
        },
        ContiguousD2hSpan {
            buf: v_buf.0,
            start_offset: v_off,
            block_bytes: plane_len,
            slice_off: plane_len,
        },
    ];
    if !staging.read_contiguous_spans_pipelined(
        ctx,
        stream,
        &spans,
        run_len,
        &mut out_blocks,
        cancel,
    )? {
        return Ok(None);
    }
    Ok(Some(out_blocks))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_f16_single_block_run_coalesced(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    start_block: usize,
    run_len: usize,
    block_tokens: usize,
    row_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    if run_len == 0 {
        return Ok(Some(Vec::new()));
    }
    let plane_len = block_tokens * row_bytes;
    let mut out_blocks = Vec::with_capacity(run_len);
    for _ in 0..run_len {
        out_blocks.push(host_zeroed(plane_len)?);
    }
    let off = start_block * plane_len;
    let mut k_dsts: Vec<&mut [u8]> = out_blocks.iter_mut().map(|b| b.as_mut_slice()).collect();
    if !staging.read_contiguous_blocks(
        ctx,
        stream,
        k_buf.0,
        k_buf.1 + off,
        plane_len,
        &mut k_dsts,
        cancel,
    )? {
        return Ok(None);
    }
    Ok(Some(out_blocks))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_block_run_coalesced_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k_buf: (&DeviceBuffer, usize),
    v_buf: (&DeviceBuffer, usize),
    start_block: usize,
    block_tokens: usize,
    row_bytes: usize,
    payloads: &[&[u8]],
) -> Result<(), EngError> {
    if payloads.is_empty() {
        return Ok(());
    }
    let plane_len = block_tokens * row_bytes;
    let full_len = plane_len * 2;
    let mut pos = 0usize;
    while pos < payloads.len() {
        if payloads[pos].is_empty() && full_len > 0 {
            pos += 1;
            continue;
        }
        let run_start = pos;
        let mut run_end = pos + 1;
        while run_end < payloads.len() && !(payloads[run_end].is_empty() && full_len > 0) {
            run_end += 1;
        }
        let sub = &payloads[run_start..run_end];
        for p in sub {
            if p.len() != full_len {
                return Err(bad_request("F16 coalesced span payload length mismatch"));
            }
        }
        let off = (start_block + run_start) * plane_len;
        let k_slices: Vec<&[u8]> = sub.iter().map(|p| &p[..plane_len]).collect();
        let v_slices: Vec<&[u8]> = sub.iter().map(|p| &p[plane_len..]).collect();
        staging.write_contiguous_blocks_async(
            ctx,
            stream,
            k_buf.0,
            k_buf.1 + off,
            plane_len,
            &k_slices,
        )?;
        staging.write_contiguous_blocks_async(
            ctx,
            stream,
            v_buf.0,
            v_buf.1 + off,
            plane_len,
            &v_slices,
        )?;
        pos = run_end;
    }
    Ok(())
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
        (q8_kv, funded_sessions): (bool, Option<usize>),
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
    ) -> Result<OpenedSessionPark, EngError> {
        let host_budget = honeycomb_host_budget_bytes();
        let admission = AutoParkAdmissionInput {
            geometry_qualified: auto_park_qualified_geometry(
                (spec.delta_slots, spec.attend_slots),
                (spec.heads_q, spec.heads_kv, spec.head_dim),
            ),
            is_ampere: ctx.is_ampere().unwrap_or(false),
            is_integrated: crate::kernels::cuda::device_is_integrated().unwrap_or(true),
            pooled_funded: funded_sessions.is_none_or(|f| f > 1),
            host_budget_bytes: host_budget,
        };
        let default_mode = auto_park_admitted_mode(admission);
        let explicit_env = parse_env_opt("FIFI_HONEYCOMB_SESSION_PARK")?.is_some();
        let mut cfg = SessionParkConfig::from_env_with_default(default_mode)?;
        if !cfg.any_armed() {
            if cfg.pressure_demote {
                return Self::demotion_only_loop_step_store(
                    ctx,
                    spec,
                    q8_kv,
                    cfg,
                    host_budget,
                    admission.is_integrated,
                );
            }
            let decision = admission.plan_decision(
                cfg.effective_mode(),
                explicit_env,
                cfg.park_budget_bytes,
                cfg.gdn_budget_bytes,
            );
            eprintln!(
                "{} cuda: {} = {} (source={:?})",
                spec.family, decision.name, decision.chosen, decision.source
            );
            return Ok((None, None));
        }
        Self::refuse_packed_kv_for_spec(spec)?;
        apply_elastic_host_park_budget(&mut cfg, host_budget)?;
        let decision = admission.plan_decision(
            cfg.effective_mode(),
            explicit_env,
            cfg.park_budget_bytes,
            cfg.gdn_budget_bytes,
        );
        eprintln!(
            "{} cuda: {} = {} (source={:?})",
            spec.family, decision.name, decision.chosen, decision.source
        );
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared = cfg.apply_kv_cache_nvme_default(nvme_raw.as_deref(), kv_cache, true)?;
        cfg.apply_env_direct_io_policy(host_budget, admission.is_integrated, spec.family)?;
        let mut store = Self::from_loop_step_config(ctx, spec, q8_kv, cfg)?;
        if let Some((_, ref budget)) = shared {
            store.attach_shared_disk_budget(Arc::clone(budget));
        }
        Ok((Some(store), shared))
    }

    fn demotion_only_loop_step_store(
        ctx: &CudaContext,
        spec: &StepPlanSpec,
        q8_kv: bool,
        mut cfg: SessionParkConfig,
        host_budget: Option<u64>,
        is_integrated: bool,
    ) -> Result<OpenedSessionPark, EngError> {
        let prepared = (|| -> Result<(), EngError> {
            Self::refuse_packed_kv_for_spec(spec)?;
            apply_elastic_host_park_budget(&mut cfg, host_budget)?;
            let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
            if let NvmeDirOverride::Explicit(path) = parse_nvme_dir_override(nvme_raw.as_deref()) {
                cfg.nvme_dir = Some(path);
            }
            cfg.validate_demotion_only()?;
            cfg.apply_env_direct_io_policy(host_budget, is_integrated, spec.family)
        })();
        if let Err(err) = prepared {
            eprintln!(
                "session park: pressure demotion disabled: {}",
                err.describe()
            );
            return Ok((None, None));
        }
        match Self::from_loop_step_config(ctx, spec, q8_kv, cfg) {
            Ok(store) => Ok((Some(store), None)),
            Err(err) => {
                eprintln!(
                    "session park: pressure demotion disabled: {}",
                    err.describe()
                );
                Ok((None, None))
            }
        }
    }

    pub(crate) fn from_loop_step_config(
        ctx: &CudaContext,
        spec: &StepPlanSpec,
        q8_kv: bool,
        cfg: SessionParkConfig,
    ) -> Result<Self, EngError> {
        let recurrent_kind =
            park_recurrent_kind_from_step(spec.delta_slots, Some(spec.recurrent_kind))?;
        let (ns_spec, ns, ident) =
            namespace_for_loop_step_with_kind(spec, q8_kv, cfg.block_tokens, recurrent_kind);
        let mut store = Self::new_cuda(
            ctx,
            cfg,
            ns,
            ident,
            spec.attend_slots,
            spec.delta_slots,
            recurrent_kind,
            spec.heads_kv,
            spec.head_dim,
            q8_kv,
        )?
        .with_namespace_spec(ns_spec);
        store.kv_transform = spec.kv_transform;
        Ok(store)
    }

    /// Opens a [`SessionParkStore`] from a GGUF-backed [`State`] on explicit environment-variable
    /// opt-in (strictly default-off: [`DEFAULT_ENV_PARK_MODE`] = `Off`). With session parking opted
    /// in (`FIFI_HONEYCOMB_SESSION_PARK=auto|eager`), R5 semantic anchors arm together with R4
    /// parking. Explicit rollback via `FIFI_SEMANTIC_GDN_ANCHORS=0` disables them.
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

    /// Refuses a store for a KV format its block layout cannot hold. The layout serves F16 and
    /// Int8G32 only. A packed format is therefore refused at load, with a diagnostic that names
    /// the conflict, instead of a refusal at pressure time.
    fn refuse_packed_kv(state: &State) -> Result<(), EngError> {
        for slot in 0..state.attention_slots() {
            let spec = state.visit_spec(slot)?;
            Self::refuse_packed_kv_formats(
                [Some(spec.k_format), spec.v_format].into_iter().flatten(),
            )?;
        }
        Ok(())
    }

    fn refuse_packed_kv_for_spec(spec: &StepPlanSpec) -> Result<(), EngError> {
        Self::refuse_packed_kv_formats(
            spec.kv_pair
                .into_iter()
                .chain(
                    spec.visit_kv_pairs
                        .iter()
                        .flat_map(|pairs| pairs.iter().copied()),
                )
                .flat_map(|pair| [pair.k, pair.v]),
        )
    }

    /// Refuses the first format in `formats` that is neither floating point nor `Int8G32`.
    fn refuse_packed_kv_formats(
        mut formats: impl Iterator<Item = crate::family::kv_format::KvFormat>,
    ) -> Result<(), EngError> {
        let packed =
            formats.find(|fmt| !fmt.is_float() && *fmt != crate::family::step::layout::KV_INT8_G32);
        match packed {
            Some(fmt) => Err(bad_request(format!(
                "session parking does not support the packed KV format {fmt:?}; set FIFI_HONEYCOMB_SESSION_PARK=0 and FIFI_HONEYCOMB_PRESSURE_DEMOTE=0"
            ))),
            None => Ok(()),
        }
    }

    /// Opens a [`SessionParkStore`] from a GGUF-backed [`State`] using `default_mode` with
    /// `FIFI_HONEYCOMB_SESSION_PARK` unset. With `--kv-cache` enabled and `FIFI_HONEYCOMB_NVME_DIR`
    /// unset, auto-derives `<kv_cache.dir>/honeycomb-park` with a shared physical disk budget.
    /// Explicit `FIFI_HONEYCOMB_SESSION_PARK=off`, `FIFI_SEMANTIC_GDN_ANCHORS=0`,
    /// and `FIFI_HONEYCOMB_NVME_DIR=off|none` always override unconditionally.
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
        let host_budget = honeycomb_host_budget_bytes();
        let admitted_default = admit_default_park_mode_for_host(default_mode, host_budget);
        let mut cfg = SessionParkConfig::from_env_with_options(admitted_default, true)?;
        if !cfg.any_armed() {
            if !cfg.pressure_demote {
                return Ok((None, None));
            }
            return Self::demotion_only_step_state_store(
                ctx,
                state,
                header,
                text_identity,
                position_encoding,
                cfg,
                host_budget,
            );
        }
        // A store is about to be built, so a format its blocks cannot hold fails startup here.
        Self::refuse_packed_kv(state)?;
        apply_elastic_host_park_budget(&mut cfg, host_budget)?;
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared = cfg.apply_kv_cache_nvme_default(nvme_raw.as_deref(), kv_cache, true)?;
        cfg.apply_env_direct_io_policy(
            host_budget,
            crate::kernels::cuda::device_is_integrated().unwrap_or(true),
            "step_state",
        )?;
        let mut store = Self::from_step_state_config(
            ctx,
            state,
            header,
            text_identity,
            position_encoding,
            cfg,
        )?;
        if let Some((_, ref budget)) = shared {
            store.attach_shared_disk_budget(Arc::clone(budget));
        }
        Ok((Some(store), shared))
    }

    /// Builds the store that exists only for pressure demotion, with parking and semantic
    /// anchors off. It is an admission aid: every failure disables demotion and leaves
    /// admission as it was, instead of failing startup.
    fn demotion_only_step_state_store(
        ctx: &CudaContext,
        state: &State,
        header: &GgufHeader,
        text_identity: &TokenizerIdentity,
        position_encoding: &PositionEncoding,
        mut cfg: SessionParkConfig,
        host_budget: Option<u64>,
    ) -> Result<OpenedSessionPark, EngError> {
        let prepared = (|| -> Result<(), EngError> {
            // This store is an admission aid, so a format its blocks cannot hold disables
            // demotion and leaves admission as it was.
            Self::refuse_packed_kv(state)?;
            apply_elastic_host_park_budget(&mut cfg, host_budget)?;
            // Only an explicit directory opens the disk tier. An unset one would derive a spill
            // directory from the KV disk cache and create it at startup for every server.
            let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
            if let NvmeDirOverride::Explicit(path) = parse_nvme_dir_override(nvme_raw.as_deref()) {
                cfg.nvme_dir = Some(path);
            }
            cfg.validate_demotion_only()?;
            cfg.apply_env_direct_io_policy(
                host_budget,
                crate::kernels::cuda::device_is_integrated().unwrap_or(true),
                "step_state",
            )
        })();
        if let Err(err) = prepared {
            eprintln!(
                "session park: pressure demotion disabled: {}",
                err.describe()
            );
            return Ok((None, None));
        }
        match Self::from_step_state_config(
            ctx,
            state,
            header,
            text_identity,
            position_encoding,
            cfg,
        ) {
            Ok(store) => Ok((Some(store), None)),
            Err(err) => {
                eprintln!(
                    "session park: pressure demotion disabled: {}",
                    err.describe()
                );
                Ok((None, None))
            }
        }
    }

    /// Constructs a [`SessionParkStore`] checked against `state`'s uniform single-plane MLA
    /// or symmetric two-plane attention visits and recurrent slot count.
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
        let recurrent_kind = park_recurrent_kind_from_step(delta_slots, state.recurrent_kind())?;
        let instance_id = NEXT_STORE_INSTANCE.fetch_add(1, Ordering::Relaxed);
        let (ns_spec, ns, ident) = namespace_for_step_state(
            header,
            text_identity,
            position_encoding,
            (attend_slots, delta_slots, heads_kv, head_dim),
            (q8_kv, single_plane),
            kv_transform,
            recurrent_kind,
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
            recurrent_kind,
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
        let host_budget = honeycomb_host_budget_bytes();
        let default_mode = auto_park_admitted_mode(AutoParkAdmissionInput {
            geometry_qualified: true,
            is_ampere: ctx.is_ampere().unwrap_or(false),
            is_integrated: crate::kernels::cuda::device_is_integrated().unwrap_or(true),
            pooled_funded: true,
            host_budget_bytes: host_budget,
        });
        let mut cfg = SessionParkConfig::from_env_with_default(default_mode)?;
        if !cfg.any_armed() {
            return Ok(None);
        }
        apply_elastic_host_park_budget(&mut cfg, host_budget)?;
        cfg.apply_env_direct_io_policy(
            host_budget,
            crate::kernels::cuda::device_is_integrated().unwrap_or(true),
            "qwen36",
        )?;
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
        let recurrent_kind =
            park_recurrent_kind_from_step(layout.delta.layers, Some(StepRecurrentKind::DeltaNet))?;
        let mut store = Self::new_cuda(
            ctx,
            cfg,
            ns,
            ident,
            layout.kv.layers,
            layout.delta.layers,
            recurrent_kind,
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

    /// Checks every attention slot's KV transform, stored format, and recurrent mixer kind against
    /// the store's identity. The format arm closes U-12. The park identity derives its format from
    /// a `q8_kv` bool (`namespace_for_loop_step_with_kind`/`namespace_for_step_state`). Thus a
    /// state whose actual `k_format`/`v_format` diverges from that bool must fail closed rather
    /// than restore wrong-format KV. For `delta_slots > 0`, `state.recurrent_kind()` must also
    /// match `self.recurrent_kind`. Production construction already restricts park formats to
    /// F16/Int8G32 (see `docs/reviews/2026-12-16-u12-park-format-check.md`). This makes the
    /// invariant machine-enforced.
    fn ensure_loop_step_kv_compatible(&self, state: &State) -> Result<(), EngError> {
        let expected = if self.q8_kv {
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            }
        } else {
            KvFormat::F16
        };
        let expected_v = if self.single_plane {
            None
        } else {
            Some(expected)
        };
        for slot in 0..self.attend_slots {
            let spec = state.visit_spec(slot)?;
            if spec.transform != self.kv_transform {
                return Err(bad_request(format!(
                    "loop step anchor KV transform mismatch at slot {slot}: state has {}, store expects {}",
                    spec.transform.tag(),
                    self.kv_transform.tag()
                )));
            }
            if spec.k_format != expected || spec.v_format != expected_v {
                return Err(bad_request(format!(
                    "loop step anchor KV format mismatch at slot {slot}: state has {:?}/{:?}, store expects {expected:?}/{expected_v:?}",
                    spec.k_format, spec.v_format
                )));
            }
        }
        if self.delta_slots > 0 {
            let state_kind =
                park_recurrent_kind_from_step(self.delta_slots, state.recurrent_kind())?;
            if state_kind != self.recurrent_kind {
                return Err(bad_request(format!(
                    "loop step anchor recurrent kind mismatch: state has {state_kind:?}, store expects {:?}",
                    self.recurrent_kind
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
        if let Err(err) = self.ensure_loop_step_kv_compatible(state) {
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
        let d2h_pool = std::cell::RefCell::new(self.prepare_d2h_buf_pool());
        let row_bytes = hkv * hd * 2;
        let tail_start_block = full_blocks;

        let res = self.save_anchor_with_block_runs(
            key,
            kind,
            cancel,
            |b_start, run_len, slot| {
                let spec = state.visit_spec(slot)?;
                let k = state.key_buffer(slot)?;
                let v_opt = state.value_buffer(slot)?;
                let mut stg = staging.borrow_mut();
                match (single_plane, v_opt) {
                    (true, None) => {
                        if let Some(layout) = &layout {
                            let planes = [(k, 0), (k, spec.k_scales_offset)];
                            let mut d2h_guard = d2h_pool.borrow_mut();
                            read_q8_block_run_coalesced_into(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                layout,
                                &planes,
                                b_start,
                                run_len,
                                block_tokens,
                                cancel,
                                d2h_guard.as_mut(),
                            )
                        } else {
                            read_f16_single_block_run_coalesced(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                (k, 0),
                                b_start,
                                run_len,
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
                            let mut d2h_guard = d2h_pool.borrow_mut();
                            read_q8_block_run_coalesced_into(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                layout,
                                &planes,
                                b_start,
                                run_len,
                                block_tokens,
                                cancel,
                                d2h_guard.as_mut(),
                            )
                        } else {
                            read_f16_block_run_coalesced(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                (k, 0),
                                (v, 0),
                                b_start,
                                run_len,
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
        if let Some(rem) = d2h_pool.into_inner() {
            self.return_d2h_buf_pool(rem);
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
    /// wave-overlapped pipeline. Coalesced parallel NVMe `pread` + parallel digest verification for
    /// wave `w + 1` runs concurrently with layer-contiguous async ping-pong H2D for wave `w`. The
    /// pipeline ends with a single stream drain/synchronize.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_loop_step_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.restore_loop_step_anchor_with_exact(ctx, stream, state, prompt, limit, false)
    }

    /// Restores the longest valid [`SemanticGdnAnchor`] into a [`LoopStep`] [`State`], allowing
    /// an exact-length match (`anchor.key.len() == prompt.len()`) for a mid-decode `PostDecode`
    /// preemption swap resume.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_loop_step_anchor_exact(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.restore_loop_step_anchor_with_exact(ctx, stream, state, prompt, limit, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_loop_step_anchor_with_exact(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Result<usize, EngError> {
        const RESTORE_WAVE_BLOCKS: usize = 32;
        let total_t0 = Instant::now();
        if !self.config.active() || prompt.len() < 2 {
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
        if let Err(err) = self.ensure_loop_step_kv_compatible(state) {
            let _ = self.telemetry.take_restore_skip_blocks();
            return Err(err);
        }
        let capacity = state.rows();
        let cap_len = if allow_exact {
            capacity.saturating_add(1)
        } else {
            capacity
        };
        let prompt_cap = if allow_exact {
            prompt.len()
        } else {
            prompt.len().saturating_sub(1)
        };
        let max_len = limit.min(cap_len).min(prompt_cap);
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
        let geom = LoopStepRestoreGeometry {
            attend_slots,
            block_tokens,
            single_plane,
            row_bytes: hkv * hd * 2,
            full_block_bytes: self.full_block_bytes,
            layout: layout.as_ref(),
        };
        let Some(mut staging) = self.staging.take() else {
            return self.restore_loop_step_anchor_sync_with_exact(
                stream,
                state,
                prompt,
                limit,
                layout.as_ref(),
                allow_exact,
            );
        };
        let mut allow_skip = self.telemetry.take_restore_skip_blocks().unwrap_or(0);

        let res: Result<usize, EngError> = loop {
            let plan_t0 = Instant::now();
            let Some(idx) = self.find_best_matching_anchor_idx(prompt, max_len) else {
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
            if let Err(e) = validate_loop_step_anchor_buffers(
                state,
                &anchor,
                attend_slots,
                Some(single_plane),
                "LoopStep tail_kv slot count mismatch",
                "LoopStep GDN snapshot buffer length mismatch",
            ) {
                break Err(e);
            }

            let skip_blocks = allow_skip.min(anchor.full_blocks);
            let Some(prepared) = self.plan_loop_step_restore_waves(
                &anchor,
                skip_blocks,
                attend_slots,
                RESTORE_WAVE_BLOCKS,
            ) else {
                allow_skip = 0;
                self.evict_anchor_at(idx);
                self.sync_tier_gauges();
                continue;
            };
            let plan_ns = u64::try_from(plan_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

            let shared_cost = self.cost_shadow.shared_cost_arc();
            let mut h2d_guard = None;
            let gdn_h2d_ns = match reset_and_kickoff_loop_step_gdn(
                ctx,
                stream,
                state,
                &mut staging,
                &geom,
                &anchor.gdn.buffers,
                skip_blocks,
                capacity,
                &shared_cost,
                &mut h2d_guard,
            ) {
                Ok(ns) => ns,
                Err(e) => break Err(e),
            };

            let num_waves = prepared.waves.len() as u64;
            let stats = match self.run_loop_step_wave_loop(
                ctx,
                stream,
                state,
                &mut staging,
                &geom,
                &anchor,
                prepared.waves,
                &shared_cost,
                &mut h2d_guard,
            ) {
                WaveLoopOutcome::Completed(stats) => stats,
                WaveLoopOutcome::IoCorruption(bad_cids) => {
                    let _ = staging.drain_all(stream);
                    let _ = stream.synchronize();
                    drop(h2d_guard);
                    let _ = state.reset(stream);
                    for cid in &bad_cids {
                        if let Some(nvme) = self.nvme.as_mut() {
                            nvme.remove(cid);
                        }
                        self.remove_block_tier(cid);
                    }
                    allow_skip = 0;
                    self.evict_anchor_at(idx);
                    self.sync_tier_gauges();
                    continue;
                }
                WaveLoopOutcome::GpuError(e) => {
                    let _ = staging.drain_all(stream);
                    let _ = stream.synchronize();
                    drop(h2d_guard);
                    let _ = state.reset(stream);
                    break Err(e);
                }
            };

            let drain_ns = match drain_loop_step_tail_and_sync(
                ctx,
                stream,
                state,
                &mut staging,
                &geom,
                &anchor,
                &shared_cost,
                &mut h2d_guard,
            ) {
                Ok(ns) => ns,
                Err(e) => break Err(e),
            };

            self.finalize_loop_step_restore(
                idx,
                &anchor,
                &prepared.restored_cids,
                &geom,
                RESTORE_WAVE_BLOCKS,
                num_waves,
                plan_ns,
                gdn_h2d_ns,
                drain_ns,
                total_t0,
                stats,
            );
            break Ok(anchor.key.len());
        };
        self.staging = Some(staging);
        match res {
            Ok(n) => Ok(n),
            Err(e @ EngError::BadRequest(_)) => Err(e),
            Err(_) => self.restore_loop_step_anchor_sync_with_exact(
                stream,
                state,
                prompt,
                limit,
                layout.as_ref(),
                allow_exact,
            ),
        }
    }

    fn plan_loop_step_restore_waves(
        &mut self,
        anchor: &SemanticGdnAnchor,
        skip_blocks: usize,
        attend_slots: usize,
        wave_blocks: usize,
    ) -> Option<PreparedWaveRestore> {
        let mut waves = Vec::new();
        let mut restored_cids = Vec::new();
        let mut wave_start = skip_blocks;
        while wave_start < anchor.full_blocks {
            let wave_end = (wave_start + wave_blocks).min(anchor.full_blocks);
            let wave = self.plan_single_restore_wave(
                anchor,
                wave_start,
                wave_end,
                attend_slots,
                &mut restored_cids,
            )?;
            waves.push(wave);
            wave_start = wave_end;
        }
        Some(PreparedWaveRestore {
            waves,
            restored_cids,
        })
    }

    fn plan_single_restore_wave(
        &mut self,
        anchor: &SemanticGdnAnchor,
        wave_start: usize,
        wave_end: usize,
        attend_slots: usize,
        restored_cids: &mut Vec<ChunkId>,
    ) -> Option<RestoreWavePlan> {
        let w_blocks = wave_end - wave_start;
        let mut ram_blocks = Vec::new();
        let mut nvme_reqs = Vec::new();
        for b in wave_start..wave_end {
            let local_b = b - wave_start;
            for slot in 0..attend_slots {
                let global_idx = b * attend_slots + slot;
                let local_idx = local_b * attend_slots + slot;
                let cid = anchor.block_chunks[global_idx];
                let tier = self.block_tier.get(&cid).copied()?;
                match tier {
                    BlockTier::HostRam => {
                        self.fill_lookup_key(&cid);
                        let Some(payload) = self.ram.restore_exact(&self.lookup_key) else {
                            self.remove_block_tier(&cid);
                            return None;
                        };
                        ram_blocks.push((local_idx, VerifiedBlockBytes::Ram(payload)));
                        restored_cids.push(cid);
                    }
                    BlockTier::Nvme => {
                        nvme_reqs.push((local_idx, cid));
                        restored_cids.push(cid);
                    }
                    BlockTier::Peer => {
                        return None;
                    }
                }
            }
        }
        let (ready_nvme, disk_items) = if nvme_reqs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let Some(nvme) = self.nvme.as_mut() else {
                for &(_, cid) in &nvme_reqs {
                    self.remove_block_tier(&cid);
                }
                return None;
            };
            match nvme.prepare_disk_read_items_with_shared(&nvme_reqs, |cid| {
                self.chunk_refcount.get(cid).copied().unwrap_or(0) >= 2
            }) {
                Ok(pair) => pair,
                Err((bad_cids, _)) => {
                    for cid in &bad_cids {
                        self.remove_block_tier(cid);
                    }
                    return None;
                }
            }
        };
        Some(RestoreWavePlan {
            start_b: wave_start,
            w_blocks,
            ram_blocks,
            ready_nvme,
            disk_items,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_loop_step_wave_loop<'a>(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        staging: &mut PingPongStaging,
        geom: &LoopStepRestoreGeometry<'_>,
        anchor: &SemanticGdnAnchor,
        waves: Vec<RestoreWavePlan>,
        shared_cost: &'a Option<Arc<SharedResourceCost>>,
        h2d_guard: &mut Option<TransferFlightGuard<'a>>,
    ) -> WaveLoopOutcome {
        let mut stats = WaveRestoreStats {
            timings: Vec::with_capacity(anchor.block_chunks.len()),
            ..Default::default()
        };
        if waves.is_empty() {
            return WaveLoopOutcome::Completed(stats);
        }
        let direct_active = self
            .nvme
            .as_ref()
            .is_some_and(|n| n.direct_io_report().active);
        let mut promo = SharedPromotionStager::new(direct_active, &self.ram);
        let mut io_corruption: Option<Vec<ChunkId>> = None;
        let mut gpu_err: Option<EngError> = None;

        let wave_loop_t0 = Instant::now();
        let nvme_ref = self.nvme.as_ref();
        let pool_ref = nvme_ref
            .filter(|nv| !nv.read_pool_disabled.load(Ordering::Acquire))
            .map(|nv| nv.read_recycle_pool.as_ref());
        std::thread::scope(|scope| {
            let (tx, rx) =
                mpsc::sync_channel::<Result<RestoreWavePayload, (Vec<ChunkId>, EngError)>>(1);
            let shared_for_io = shared_cost.as_ref().map(Arc::clone);
            #[cfg(test)]
            let on_nvme_hook = self.on_wave_nvme_read_for_test.clone();
            scope.spawn(move || {
                run_wave_nvme_reader(
                    waves,
                    nvme_ref,
                    pool_ref,
                    shared_for_io,
                    tx,
                    #[cfg(test)]
                    on_nvme_hook,
                );
            });

            loop {
                let recv_t0 = Instant::now();
                let msg = rx.recv();
                stats.io_wait_ns = stats.io_wait_ns.saturating_add(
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
                let batch_m = wave.summary.metrics();
                stats.wave_metrics.add_assign(&batch_m);
                stats.total_coalesced = stats
                    .total_coalesced
                    .saturating_add(batch_m.coalesced_requests as u64);
                stats.total_wave_io_ns = stats.total_wave_io_ns.saturating_add(wave.io_ns);
                // Begin the PCIe H2D flight guard only once wave 0 arrives from NVMe/RAM and
                // actual H2D DMA submission starts (avoiding phantom PCIe contention during pure
                // NVMe read/verify), and keep it active through final drain.
                if h2d_guard.is_none() {
                    *h2d_guard = shared_cost
                        .as_deref()
                        .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
                }
                #[cfg(test)]
                if let Some(ref hook) = self.on_wave_h2d_active_for_test {
                    hook();
                }

                let wave_chunks = wave.w_blocks * geom.attend_slots;
                let slice_map = build_wave_slice_map(&wave, wave_chunks);
                let h2d_t0 = Instant::now();
                let wave_h2d_res = write_loop_step_wave_h2d(
                    ctx,
                    stream,
                    state,
                    staging,
                    geom,
                    wave.start_b,
                    wave.w_blocks,
                    &slice_map,
                );
                let h2d_ns = u64::try_from(h2d_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                stats.kv_h2d_ns = stats.kv_h2d_ns.saturating_add(h2d_ns);

                if let Err(e) = wave_h2d_res {
                    gpu_err = Some(e);
                    break;
                }
                record_wave_slice_timings(
                    &slice_map,
                    wave_chunks,
                    wave.io_ns,
                    h2d_ns,
                    geom.full_block_bytes,
                    &mut stats,
                );
                // Copy eligible shared NVMe blocks off the H2D enqueue critical path before
                // releasing `slice_map` and returning run buffers to the recycle pool.
                drop(slice_map);
                stage_promo_and_recycle_wave_runs(
                    &mut promo,
                    &self.ram,
                    &self.chunk_refcount,
                    &mut self.lookup_key,
                    nvme_ref,
                    pool_ref,
                    &anchor.block_chunks,
                    wave.start_b,
                    geom.attend_slots,
                    wave.summary.runs,
                );
            }
            drop(rx);
        });
        stats.wave_wall_ns = u64::try_from(wave_loop_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(bad_cids) = io_corruption {
            return WaveLoopOutcome::IoCorruption(bad_cids);
        }
        if let Some(e) = gpu_err {
            return WaveLoopOutcome::GpuError(e);
        }
        stats.promo_items = promo.items;
        WaveLoopOutcome::Completed(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_loop_step_restore(
        &mut self,
        idx: usize,
        anchor: &SemanticGdnAnchor,
        restored_cids: &[ChunkId],
        geom: &LoopStepRestoreGeometry<'_>,
        wave_blocks: usize,
        num_waves: u64,
        plan_ns: u64,
        gdn_h2d_ns: u64,
        drain_ns: u64,
        total_t0: Instant,
        stats: WaveRestoreStats,
    ) {
        self.touch_blocks_batch(restored_cids);
        self.promote_shared_nvme_blocks_to_ram(stats.promo_items);
        if let Some(nvme) = self.nvme.as_mut() {
            nvme.record_read_metrics(stats.wave_metrics);
        }
        let total_ns = u64::try_from(total_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.telemetry
            .set_last_restore_stages(RestoreStageBreakdown {
                plan_ns,
                io_verify_ns: stats.io_wait_ns,
                storage_io_ns: stats.wave_metrics.io_ns,
                sha256_verify_ns: stats.wave_metrics.verify_ns,
                gdn_h2d_ns,
                kv_h2d_ns: stats.kv_h2d_ns,
                drain_ns,
                total_ns,
                waves: num_waves,
                coalesced_reads: stats.total_coalesced,
                blocks_restored: stats.total_blocks,
                ram_bytes_restored: stats.total_ram_bytes,
                direct_nvme_read_bytes: stats.wave_metrics.direct_nvme_read_bytes,
                page_cache_read_bytes: stats.wave_metrics.page_cache_read_bytes,
                read_amplification_bytes: stats.wave_metrics.read_amplification_bytes,
            });
        if stats.total_nvme_bytes > 0 || stats.total_h2d_bytes > 0 {
            let wave_chunk_bytes =
                (wave_blocks.max(1) * geom.attend_slots.max(1) * geom.full_block_bytes) as u64;
            self.cost_shadow.record_restore_shadow(
                stats.total_nvme_bytes,
                (stats.total_wave_io_ns as f64) / 1.0e6,
                stats.total_h2d_bytes,
                (stats.kv_h2d_ns as f64) / 1.0e6,
                (stats.wave_wall_ns as f64) / 1.0e6,
                anchor.key.len(),
                num_waves,
                wave_chunk_bytes,
                self.throughput.rate_bps(BlockTier::Nvme),
            );
            self.cost_shadow.skip_next_commit_shadow = true;
        }
        self.commit_loaded_restore(idx, anchor, stats.timings);
    }

    /// Synchronous recovery path for `LoopStep` anchor restoration on unavailable async ping-pong
    /// pinned staging or failed admission/transfer. Uses stream-ordered `DeviceBuffer::write_at`
    /// without pinned staging or background wave threads.
    fn restore_loop_step_anchor_sync_with_exact(
        &mut self,
        stream: &DeviceStream,
        state: &State,
        prompt: &[u32],
        limit: usize,
        layout: Option<&BlockPlaneLayout>,
        allow_exact: bool,
    ) -> Result<usize, EngError> {
        let total_t0 = Instant::now();
        let capacity = state.rows();
        let cap_len = if allow_exact {
            capacity.saturating_add(1)
        } else {
            capacity
        };
        let prompt_cap = if allow_exact {
            prompt.len()
        } else {
            prompt.len().saturating_sub(1)
        };
        let max_len = limit.min(cap_len).min(prompt_cap);
        self.ensure_loop_step_kv_compatible(state)?;
        let Some((idx, anchor, loaded)) =
            self.find_and_load_longest_with_exact(prompt, max_len, allow_exact)?
        else {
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

        let shared_cost = self.cost_shadow.shared_cost_arc();
        let sync_h2d_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));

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
        drop(sync_h2d_guard);
        let kv_h2d_ns = u64::try_from(kv_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let total_ns = u64::try_from(total_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let ram_bytes_restored: u64 = loaded
            .iter()
            .filter(|(tier, bytes, _)| *tier == BlockTier::HostRam && !bytes.is_empty())
            .map(|(_, bytes, _)| bytes.len() as u64)
            .sum();
        let nv_m = self.last_loaded_nvme_metrics;
        self.telemetry
            .set_last_restore_stages(RestoreStageBreakdown {
                plan_ns: 0,
                io_verify_ns: nv_m.wall_ns,
                storage_io_ns: nv_m.io_ns,
                sha256_verify_ns: nv_m.verify_ns,
                gdn_h2d_ns,
                kv_h2d_ns,
                drain_ns: 0,
                total_ns,
                waves: 0,
                coalesced_reads: nv_m.coalesced_requests as u64,
                blocks_restored,
                ram_bytes_restored,
                direct_nvme_read_bytes: nv_m.direct_nvme_read_bytes,
                page_cache_read_bytes: nv_m.page_cache_read_bytes,
                read_amplification_bytes: nv_m.read_amplification_bytes,
            });
        let restored_len = anchor.key.len();
        self.commit_loaded_restore(idx, &anchor, timings);
        Ok(restored_len)
    }

    /// Saves a semantic GDN anchor from a GPU-CoW-backed [`LoopStep`]. Publishes all full 128-token
    /// prefix blocks directly into `GpuKvBlockPool`'s radix trie for zero-copy VRAM sharing across
    /// concurrent sessions. Backs up blocks + DeltaNet state into host/NVMe `SessionParkStore`
    /// using the exact same canonical `BlockPlaneLayout` format.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_loop_step_cow_anchor_with_cold(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        cow_pool: &mut crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool,
        cow_handle: &crate::kernels::cuda::resident::gpu_kv_pool::GpuKvSequenceHandle,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
        read_cold_block: impl FnMut(usize, usize) -> Result<Vec<u8>, EngError>,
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
                "loop step cow anchor fed {fed} exceeds state capacity {}",
                state.rows()
            )));
        }
        if state.attention_slots() != self.attend_slots
            || cow_pool.num_layers() != self.attend_slots
        {
            let _ = self.telemetry.take_save_hint();
            return Err(bad_request("loop step cow anchor attention slot mismatch"));
        }
        if !self.q8_kv || self.single_plane {
            let _ = self.telemetry.take_save_hint();
            return Err(bad_request(
                "loop step cow anchor requires symmetric Int8G32 park store",
            ));
        }
        if let Err(err) = self.ensure_loop_step_kv_compatible(state) {
            let _ = self.telemetry.take_save_hint();
            return Err(err);
        }
        let block_tokens = self.config.block_tokens;
        let full_blocks = fed / block_tokens;
        let tail_rows = fed % block_tokens;
        if full_blocks > 0 && cow_handle.token_len() >= full_blocks * block_tokens {
            let _ = cow_pool.publish_full_blocks(cow_handle, &key[..full_blocks * block_tokens]);
        }
        let slab_shape = cow_pool.shape();
        let slab_cells = slab_shape.cells();
        let slab_layout = q8_block_layout_with_planes(
            self.heads_kv,
            self.head_dim,
            slab_cells,
            block_tokens,
            false,
        )
        .inspect_err(|_| {
            let _ = self.telemetry.take_save_hint();
        })?;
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
        let read_cold_block = std::cell::RefCell::new(read_cold_block);
        let attend_slots = self.attend_slots;
        let host_blocks = cow_handle.host_blocks();
        let res = self.save_anchor_with_block_runs(
            key,
            kind,
            cancel,
            |b_start, run_len, slot| {
                let phys_slice = host_blocks
                    .get(b_start..b_start + run_len)
                    .ok_or_else(|| bad_request("loop step cow anchor block out of range"))?;
                if phys_slice
                    .iter()
                    .all(|&p| p != crate::sched::paged_pool::NULL_BLOCK)
                {
                    let phys_blocks: Vec<usize> = phys_slice.iter().map(|&p| p as usize).collect();
                    let planes = cow_pool.layer_plane_buffers(slot)?;
                    let mut stg = staging.borrow_mut();
                    read_q8_cow_block_run_coalesced(
                        ctx,
                        d2h_stream,
                        &mut stg,
                        &slab_layout,
                        slab_shape,
                        planes,
                        &phys_blocks,
                        block_tokens,
                        cancel,
                    )
                } else {
                    let mut out = Vec::with_capacity(run_len);
                    for (offset, &phys) in phys_slice.iter().enumerate() {
                        if cancel.load(Ordering::SeqCst) {
                            return Ok(None);
                        }
                        if phys == crate::sched::paged_pool::NULL_BLOCK {
                            out.push((*read_cold_block.borrow_mut())(slot, b_start + offset)?);
                        } else {
                            let planes = cow_pool.layer_plane_buffers(slot)?;
                            let mut stg = staging.borrow_mut();
                            let Some(bytes) = read_q8_cow_slices_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                &slab_layout,
                                slab_shape,
                                planes,
                                phys as usize,
                                block_tokens,
                                cancel,
                            )?
                            else {
                                return Ok(None);
                            };
                            out.push(bytes);
                        }
                    }
                    Ok(Some(out))
                }
            },
            || {
                let mut stg = staging.borrow_mut();
                let mut tail_kv = Vec::with_capacity(attend_slots);
                if tail_rows > 0 {
                    let phys_u32 = *host_blocks
                        .get(full_blocks)
                        .ok_or_else(|| bad_request("loop step cow tail block out of range"))?;
                    for slot in 0..attend_slots {
                        if phys_u32 == crate::sched::paged_pool::NULL_BLOCK {
                            let full_bytes = (*read_cold_block.borrow_mut())(slot, full_blocks)?;
                            let expected_full = slab_layout.block_payload_bytes(block_tokens)?;
                            if full_bytes.len() != expected_full {
                                return Err(EngError::Checkpoint(format!(
                                    "loop step cow cold tail block {full_blocks} slot {slot} byte length {} != expected {expected_full}",
                                    full_bytes.len()
                                )));
                            }
                            let mut sliced =
                                Vec::with_capacity(slab_layout.block_payload_bytes(tail_rows)?);
                            let mut plane_off = 0usize;
                            for p in slab_layout.planes() {
                                let head_full = block_tokens * p.cell_bytes;
                                let head_tail = tail_rows * p.cell_bytes;
                                for h in 0..slab_layout.n_kv_head() {
                                    let start = plane_off + h * head_full;
                                    sliced.extend_from_slice(&full_bytes[start..start + head_tail]);
                                }
                                plane_off += slab_layout.n_kv_head() * head_full;
                            }
                            tail_kv.push(sliced);
                        } else {
                            let planes = cow_pool.layer_plane_buffers(slot)?;
                            let Some(bytes) = read_q8_cow_slices_chunked(
                                ctx,
                                d2h_stream,
                                &mut stg,
                                &slab_layout,
                                slab_shape,
                                planes,
                                phys_u32 as usize,
                                tail_rows,
                                cancel,
                            )?
                            else {
                                return Ok(None);
                            };
                            tail_kv.push(bytes);
                        }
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

    /// Restores the longest valid [`SemanticGdnAnchor`] into a GPU-CoW-backed [`LoopStep`]. Pins
    /// matching full 128-token prefix blocks directly in `GpuKvBlockPool` (zero H2D transfer
    /// and zero duplicate physical VRAM). Uploads ONLY DeltaNet recurrent state plus any uncached
    /// full/tail KV blocks. Publishes newly restored full blocks for subsequent followers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_loop_step_cow_anchor_with_cold(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        cow_pool: &mut crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool,
        cow_handle: &mut crate::kernels::cuda::resident::gpu_kv_pool::GpuKvSequenceHandle,
        active_ns: [u8; 32],
        prompt: &[u32],
        limit: usize,
        allow_cold_split: bool,
        mut on_restored: impl FnMut(&[u32], usize) -> Result<(), EngError>,
        mut park_cold_block: impl FnMut(usize, usize, usize, &[u8]) -> Result<(), EngError>,
    ) -> Result<usize, EngError> {
        let total_t0 = Instant::now();
        let _ = self.telemetry.take_restore_skip_blocks();
        if !self.config.any_armed() || prompt.len() < 2 {
            self.record_restore_miss();
            return Ok(0);
        }
        if state.attention_slots() != self.attend_slots
            || cow_pool.num_layers() != self.attend_slots
        {
            return Err(bad_request("loop step cow restore attention slot mismatch"));
        }
        self.ensure_loop_step_kv_compatible(state)?;
        let capacity = state.rows();
        let max_len = limit.min(capacity).min(prompt.len().saturating_sub(1));
        let Some((idx, anchor, loaded)) = self.find_and_load_longest(prompt, max_len)? else {
            return Ok(0);
        };
        let fed = anchor.key.len() - 1;
        if fed > capacity {
            return Err(bad_request("anchor exceeds session capacity"));
        }
        let attend_slots = self.attend_slots;
        let block_tokens = self.config.block_tokens;
        validate_loop_step_anchor_buffers(
            state,
            &anchor,
            attend_slots,
            None,
            "LoopStep cow tail_kv slot count mismatch",
            "LoopStep cow GDN buffer byte length mismatch",
        )?;
        let gpu_matched_blocks = prepare_cow_restore_handle(
            stream,
            cow_pool,
            cow_handle,
            active_ns,
            prompt,
            fed,
            anchor.full_blocks,
            block_tokens,
            allow_cold_split,
        )?;

        state.reset(stream)?;
        on_restored(&anchor.key[..fed], fed)?;
        let mut staging = self.staging.take();
        let mut drained = false;
        let upload_res = upload_cow_restore_state(
            ctx,
            stream,
            state,
            cow_pool,
            cow_handle,
            staging.as_mut(),
            &mut drained,
            self.heads_kv,
            self.head_dim,
            attend_slots,
            block_tokens,
            gpu_matched_blocks,
            &anchor,
            &loaded,
            &mut park_cold_block,
        );
        if upload_res.is_err()
            && !drained
            && let Some(s) = staging.as_mut()
        {
            let _ = s.drain_all(stream);
        }
        self.staging = staging;
        let stats = upload_res?;
        if gpu_matched_blocks < anchor.full_blocks && anchor.full_blocks > 0 {
            let _ = cow_pool
                .publish_full_blocks(cow_handle, &anchor.key[..anchor.full_blocks * block_tokens]);
        }
        let total_ns = u64::try_from(total_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let ram_bytes_restored: u64 = loaded
            .iter()
            .filter(|(tier, bytes, _)| *tier == BlockTier::HostRam && !bytes.is_empty())
            .map(|(_, bytes, _)| bytes.len() as u64)
            .sum();
        let nv_m = self.last_loaded_nvme_metrics;
        self.telemetry
            .set_last_restore_stages(RestoreStageBreakdown {
                plan_ns: 0,
                io_verify_ns: nv_m.wall_ns,
                storage_io_ns: nv_m.io_ns,
                sha256_verify_ns: nv_m.verify_ns,
                gdn_h2d_ns: stats.gdn_h2d_ns,
                kv_h2d_ns: stats.kv_h2d_ns,
                drain_ns: stats.drain_ns,
                total_ns,
                waves: 0,
                coalesced_reads: nv_m.coalesced_requests as u64,
                blocks_restored: stats.blocks_restored,
                ram_bytes_restored,
                direct_nvme_read_bytes: nv_m.direct_nvme_read_bytes,
                page_cache_read_bytes: nv_m.page_cache_read_bytes,
                read_amplification_bytes: nv_m.read_amplification_bytes,
            });
        let restored_len = anchor.key.len();
        self.commit_loaded_restore(idx, &anchor, stats.timings);
        Ok(restored_len)
    }

    /// Saves a semantic GDN anchor from a [`QwenResidentStep`] `ResidentState`.
    pub(crate) fn save_qwen36_anchor(
        &mut self,
        target: Qwen36AnchorTarget<'_>,
        fed: usize,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        let Qwen36AnchorTarget {
            ctx,
            stream,
            kv_buf,
            delta_buf,
            layout,
        } = target;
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
        let d2h_pool = std::cell::RefCell::new(self.prepare_d2h_buf_pool());
        let row_bytes = self.heads_kv * self.head_dim * 2;
        let attend_slots = layout.kv.layers;
        let pool = layout.delta;

        let res = self.save_anchor_with_block_runs(
            key,
            kind,
            cancel,
            |b_start, run_len, ordinal| {
                let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                let mut stg = staging.borrow_mut();
                if let Some(bl) = &blk_layout {
                    let refs = [
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        (kv_buf, planes[2]),
                        (kv_buf, planes[3]),
                    ];
                    let mut d2h_guard = d2h_pool.borrow_mut();
                    read_q8_block_run_coalesced_into(
                        ctx,
                        d2h_stream,
                        &mut stg,
                        bl,
                        &refs,
                        b_start,
                        run_len,
                        block_tokens,
                        cancel,
                        d2h_guard.as_mut(),
                    )
                } else {
                    read_f16_block_run_coalesced(
                        ctx,
                        d2h_stream,
                        &mut stg,
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        b_start,
                        run_len,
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
        if let Some(rem) = d2h_pool.into_inner() {
            self.return_d2h_buf_pool(rem);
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

    /// Restores a matching Qwen3.6 anchor up to `limit`, optionally permitting exact length.
    pub(crate) fn restore_qwen36_anchor_with_exact(
        &mut self,
        cap: usize,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
        apply_fn: impl FnOnce(
            &mut Self,
            &SemanticGdnAnchor,
            &[LoadedBlock],
        ) -> Result<Vec<(BlockTier, u64, u64)>, EngError>,
    ) -> Result<usize, EngError> {
        let max_len = limit.min(if allow_exact {
            cap.saturating_add(1)
        } else {
            cap
        });
        let Some((idx, anchor, loaded)) =
            self.find_and_load_longest_with_exact(prompt, max_len, allow_exact)?
        else {
            return Ok(0);
        };
        if anchor.key.len().saturating_sub(1) > cap {
            return Err(bad_request("anchor exceeds session capacity"));
        }
        let timings = apply_fn(self, &anchor, &loaded)?;
        self.commit_loaded_restore(idx, &anchor, timings);
        Ok(anchor.key.len())
    }

    /// Applies an already-verified [`SemanticGdnAnchor`] into a [`QwenResidentStep`] `ResidentState`
    /// after `begin_import`.
    pub(crate) fn apply_qwen36_anchor(
        &mut self,
        target: Qwen36AnchorTarget<'_>,
        anchor: &SemanticGdnAnchor,
        loaded: &[LoadedBlock],
    ) -> Result<Vec<(BlockTier, u64, u64)>, EngError> {
        let Qwen36AnchorTarget {
            ctx,
            stream,
            kv_buf,
            delta_buf,
            layout,
        } = target;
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
                staging.write_device_chunked_async(
                    ctx,
                    stream,
                    delta_buf,
                    pool.rec_offset(0, ordinal)?,
                    &anchor.gdn.buffers[ordinal * 2],
                )?;
                staging.write_device_chunked_async(
                    ctx,
                    stream,
                    delta_buf,
                    pool.conv_offset(0, ordinal)?,
                    &anchor.gdn.buffers[ordinal * 2 + 1],
                )?;
            }
            let mut timings = Vec::with_capacity(loaded.len());
            let full_blocks = loaded.len().checked_div(attend_slots).unwrap_or(0);
            let mut layer_slices: Vec<&[u8]> = Vec::with_capacity(full_blocks);
            for ordinal in 0..attend_slots {
                let planes = qwen36_plane_offsets(&layout.kv, ordinal)?;
                layer_slices.clear();
                for b in 0..full_blocks {
                    layer_slices.push(loaded[b * attend_slots + ordinal].1.as_slice());
                }
                let copy_began = Instant::now();
                if let Some(bl) = &blk_layout {
                    let refs = [
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        (kv_buf, planes[2]),
                        (kv_buf, planes[3]),
                    ];
                    write_q8_block_run_coalesced_async(
                        ctx,
                        stream,
                        &mut staging,
                        bl,
                        &refs,
                        0,
                        block_tokens,
                        &layer_slices,
                    )?;
                } else {
                    write_f16_block_run_coalesced_async(
                        ctx,
                        stream,
                        &mut staging,
                        (kv_buf, planes[0]),
                        (kv_buf, planes[1]),
                        0,
                        block_tokens,
                        row_bytes,
                        &layer_slices,
                    )?;
                }
                let copy_ns = u64::try_from(copy_began.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let non_empty = layer_slices
                    .iter()
                    .filter(|s| !(s.is_empty() && self.full_block_bytes > 0))
                    .count()
                    .max(1) as u64;
                let per_blk_copy_ns = copy_ns / non_empty;
                for b in 0..full_blocks {
                    let (tier, ref bytes, read_ns) = loaded[b * attend_slots + ordinal];
                    if bytes.is_empty() && self.full_block_bytes > 0 {
                        continue;
                    }
                    timings.push((
                        tier,
                        bytes.len() as u64,
                        read_ns.saturating_add(per_blk_copy_ns),
                    ));
                }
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
                        write_q8_slices_chunked_async(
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
                        write_f16_span_chunked_async(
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
            staging.drain_all(stream)?;
            stream.synchronize()?;
            Ok(timings)
        })();
        if apply_res.is_err() {
            let _ = staging.drain_all(stream);
        }
        self.staging = Some(staging);
        apply_res
    }
}

#[cfg(feature = "native-cuda")]
struct RestoreWavePlan {
    start_b: usize,
    w_blocks: usize,
    ram_blocks: Vec<(usize, VerifiedBlockBytes)>,
    ready_nvme: Vec<(usize, VerifiedBlockBytes)>,
    disk_items: Vec<DiskReadItem>,
}

#[cfg(feature = "native-cuda")]
struct RestoreWavePayload {
    start_b: usize,
    w_blocks: usize,
    ram_blocks: Vec<(usize, VerifiedBlockBytes)>,
    ready_nvme: Vec<(usize, VerifiedBlockBytes)>,
    summary: CoalescedSlabReadSummary,
    io_ns: u64,
}

#[cfg(feature = "native-cuda")]
struct PreparedWaveRestore {
    waves: Vec<RestoreWavePlan>,
    restored_cids: Vec<ChunkId>,
}

#[cfg(feature = "native-cuda")]
struct LoopStepRestoreGeometry<'a> {
    attend_slots: usize,
    block_tokens: usize,
    single_plane: bool,
    row_bytes: usize,
    full_block_bytes: usize,
    layout: Option<&'a BlockPlaneLayout>,
}

#[cfg(feature = "native-cuda")]
#[derive(Default)]
struct WaveRestoreStats {
    timings: Vec<(BlockTier, u64, u64)>,
    io_wait_ns: u64,
    total_wave_io_ns: u64,
    kv_h2d_ns: u64,
    total_nvme_bytes: u64,
    total_h2d_bytes: u64,
    wave_wall_ns: u64,
    total_coalesced: u64,
    total_blocks: u64,
    total_ram_bytes: u64,
    wave_metrics: SlabBatchMetrics,
    promo_items: Vec<(ChunkId, Vec<u8>)>,
}

#[cfg(feature = "native-cuda")]
enum WaveLoopOutcome {
    Completed(WaveRestoreStats),
    IoCorruption(Vec<ChunkId>),
    GpuError(EngError),
}

#[cfg(feature = "native-cuda")]
struct CowRestoreUploadStats {
    gdn_h2d_ns: u64,
    kv_h2d_ns: u64,
    drain_ns: u64,
    timings: Vec<(BlockTier, u64, u64)>,
    blocks_restored: u64,
}

#[cfg(feature = "native-cuda")]
fn validate_loop_step_anchor_buffers(
    state: &State,
    anchor: &SemanticGdnAnchor,
    attend_slots: usize,
    single_plane: Option<bool>,
    tail_err: &'static str,
    gdn_err: &'static str,
) -> Result<(), EngError> {
    if anchor.tail_rows > 0 && anchor.tail_kv.len() != attend_slots {
        return Err(EngError::Checkpoint(tail_err.into()));
    }
    if let Some(expect_single_plane) = single_plane {
        for slot in 0..attend_slots {
            match (expect_single_plane, state.value_buffer(slot)?) {
                (true, None) | (false, Some(_)) => {}
                (true, Some(_)) => {
                    return Err(bad_request(
                        "unexpected attention value plane on single-plane park store",
                    ));
                }
                (false, None) => {
                    return Err(bad_request("missing attention value plane"));
                }
            }
        }
    }
    if let Some((ring, record)) = state.delta_buffers_opt()
        && (anchor.gdn.buffers.len() != 2
            || anchor.gdn.buffers[0].len() != ring.bytes()
            || anchor.gdn.buffers[1].len() != record.bytes())
    {
        return Err(EngError::Checkpoint(gdn_err.into()));
    }
    Ok(())
}

/// Resets or rewinds KV rows and enqueues async GDN transfers before Wave 0 NVMe read.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn reset_and_kickoff_loop_step_gdn<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &State,
    staging: &mut PingPongStaging,
    geom: &LoopStepRestoreGeometry<'_>,
    gdn_buffers: &[Vec<u8>],
    skip_blocks: usize,
    capacity: usize,
    shared_cost: &'a Option<Arc<SharedResourceCost>>,
    h2d_guard: &mut Option<TransferFlightGuard<'a>>,
) -> Result<u64, EngError> {
    // Reset or rewind KV rows, then enqueue async GDN transfer immediately so GPU DMA overlaps
    // with Wave 0 NVMe read + digest verification.
    if skip_blocks == 0 {
        state.reset(stream)?;
    } else {
        zero_loop_step_kv_from_row(
            stream,
            state,
            geom.layout,
            geom.single_plane,
            geom.row_bytes,
            skip_blocks * geom.block_tokens,
            capacity,
        )?;
    }
    let gdn_t0 = Instant::now();
    if let Some((ring, record)) = state.delta_buffers_opt() {
        // Arm the shared H2D guard before the first actual H2D submission so concurrent transfers
        // observe live PCIe contention during Wave 0.
        if !gdn_buffers[0].is_empty() || !gdn_buffers[1].is_empty() {
            *h2d_guard = shared_cost
                .as_deref()
                .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
        }
        if let Err(e) = staging
            .write_device_chunked_async(ctx, stream, ring, 0, &gdn_buffers[0])
            .and_then(|()| {
                staging.write_device_chunked_async(ctx, stream, record, 0, &gdn_buffers[1])
            })
        {
            let _ = staging.drain_all(stream);
            *h2d_guard = None;
            let _ = state.reset(stream);
            return Err(e);
        }
    }
    Ok(u64::try_from(gdn_t0.elapsed().as_nanos()).unwrap_or(u64::MAX))
}

#[cfg(feature = "native-cuda")]
fn run_wave_nvme_reader(
    waves: Vec<RestoreWavePlan>,
    nvme_ref: Option<&FreelistSpillStore>,
    pool_ref: Option<&Mutex<Vec<Vec<u8>>>>,
    shared_for_io: Option<Arc<SharedResourceCost>>,
    tx: mpsc::SyncSender<Result<RestoreWavePayload, (Vec<ChunkId>, EngError)>>,
    #[cfg(test)] on_nvme_hook: Option<Arc<dyn Fn() + Send + Sync>>,
) {
    for wp in waves {
        let w_t0 = Instant::now();
        let summary = if wp.disk_items.is_empty() {
            CoalescedSlabReadSummary::default()
        } else {
            let _nvme_guard = shared_for_io
                .as_deref()
                .map(|s| s.begin_transfer(TransferChannel::NvmeRead));
            #[cfg(test)]
            if let Some(ref hook) = on_nvme_hook {
                hook();
            }
            let Some(nv) = nvme_ref else {
                let bad: Vec<ChunkId> = wp.disk_items.iter().map(|d| d.chunk_id).collect();
                let _ = tx.send(Err((
                    bad,
                    EngError::Checkpoint("session_park: NVMe absent".into()),
                )));
                return;
            };
            match nv.execute_disk_read_items_summary_with_pool(&wp.disk_items, pool_ref) {
                Ok(ok) => ok,
                Err(err_pair) => {
                    let _ = tx.send(Err(err_pair));
                    return;
                }
            }
        };
        let io_ns = u64::try_from(w_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if tx
            .send(Ok(RestoreWavePayload {
                start_b: wp.start_b,
                w_blocks: wp.w_blocks,
                ram_blocks: wp.ram_blocks,
                ready_nvme: wp.ready_nvme,
                summary,
                io_ns,
            }))
            .is_err()
        {
            return;
        }
    }
}

#[cfg(feature = "native-cuda")]
fn build_wave_slice_map<'a>(
    wave: &'a RestoreWavePayload,
    wave_chunks: usize,
) -> Vec<(&'a [u8], BlockTier)> {
    let mut slice_map: Vec<(&'a [u8], BlockTier)> = vec![(&[], BlockTier::Peer); wave_chunks];
    for (loc, bytes) in &wave.ram_blocks {
        slice_map[*loc] = (bytes.as_slice(), BlockTier::HostRam);
    }
    for (loc, bytes) in &wave.ready_nvme {
        slice_map[*loc] = (bytes.as_slice(), BlockTier::Nvme);
    }
    for run in &wave.summary.runs {
        for &(loc, off, len) in &run.items {
            slice_map[loc] = (&run.buf[off..off + len], BlockTier::Nvme);
        }
    }
    slice_map
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_f16_single_plane_runs_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    k: &DeviceBuffer,
    start_b: usize,
    block_tokens: usize,
    row_bytes: usize,
    full_block_bytes: usize,
    layer_slices: &[&[u8]],
) -> Result<(), EngError> {
    let mut pos = 0usize;
    while pos < layer_slices.len() {
        if layer_slices[pos].is_empty() && full_block_bytes > 0 {
            pos += 1;
            continue;
        }
        let run_start = pos;
        let mut run_end = pos + 1;
        while run_end < layer_slices.len()
            && !(layer_slices[run_end].is_empty() && full_block_bytes > 0)
        {
            run_end += 1;
        }
        staging.write_contiguous_blocks_async(
            ctx,
            stream,
            k,
            (start_b + run_start) * block_tokens * row_bytes,
            full_block_bytes,
            &layer_slices[run_start..run_end],
        )?;
        pos = run_end;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_loop_step_wave_h2d(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &State,
    staging: &mut PingPongStaging,
    geom: &LoopStepRestoreGeometry<'_>,
    start_b: usize,
    w_blocks: usize,
    slice_map: &[(&[u8], BlockTier)],
) -> Result<(), EngError> {
    let mut layer_slices: Vec<&[u8]> = Vec::with_capacity(w_blocks);
    for slot in 0..geom.attend_slots {
        let spec = state.visit_spec(slot)?;
        let k = state.key_buffer(slot)?;
        layer_slices.clear();
        for local_b in 0..w_blocks {
            let (bytes, _) = slice_map[local_b * geom.attend_slots + slot];
            layer_slices.push(bytes);
        }
        if geom.single_plane {
            if let Some(layout) = geom.layout {
                write_q8_block_run_coalesced_async(
                    ctx,
                    stream,
                    staging,
                    layout,
                    &[(k, 0), (k, spec.k_scales_offset)],
                    start_b,
                    geom.block_tokens,
                    &layer_slices,
                )?;
            } else {
                write_f16_single_plane_runs_async(
                    ctx,
                    stream,
                    staging,
                    k,
                    start_b,
                    geom.block_tokens,
                    geom.row_bytes,
                    geom.full_block_bytes,
                    &layer_slices,
                )?;
            }
        } else {
            let v = state
                .value_buffer(slot)?
                .ok_or_else(|| bad_request("missing attention value plane"))?;
            if let Some(layout) = geom.layout {
                write_q8_block_run_coalesced_async(
                    ctx,
                    stream,
                    staging,
                    layout,
                    &[
                        (k, 0),
                        (k, spec.k_scales_offset),
                        (v, 0),
                        (v, spec.v_scales_offset),
                    ],
                    start_b,
                    geom.block_tokens,
                    &layer_slices,
                )?;
            } else {
                write_f16_block_run_coalesced_async(
                    ctx,
                    stream,
                    staging,
                    (k, 0),
                    (v, 0),
                    start_b,
                    geom.block_tokens,
                    geom.row_bytes,
                    &layer_slices,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn record_wave_slice_timings(
    slice_map: &[(&[u8], BlockTier)],
    wave_chunks: usize,
    wave_io_ns: u64,
    h2d_ns: u64,
    full_block_bytes: usize,
    stats: &mut WaveRestoreStats,
) {
    let per_chunk_ns = (wave_io_ns.saturating_add(h2d_ns) / (wave_chunks.max(1) as u64)).max(1);
    for &(bytes, tier) in slice_map {
        if bytes.is_empty() && full_block_bytes > 0 {
            continue;
        }
        let blen = bytes.len() as u64;
        if tier == BlockTier::Nvme {
            stats.total_nvme_bytes = stats.total_nvme_bytes.saturating_add(blen);
        } else if tier == BlockTier::HostRam {
            stats.total_ram_bytes = stats.total_ram_bytes.saturating_add(blen);
        }
        stats.total_h2d_bytes = stats.total_h2d_bytes.saturating_add(blen);
        stats.total_blocks = stats.total_blocks.saturating_add(1);
        stats.timings.push((tier, blen, per_chunk_ns));
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn stage_promo_and_recycle_wave_runs(
    promo: &mut SharedPromotionStager,
    ram: &ParkStore,
    chunk_refcount: &HashMap<ChunkId, usize>,
    lookup_key: &mut ParkKey,
    nvme_ref: Option<&FreelistSpillStore>,
    pool_ref: Option<&Mutex<Vec<Vec<u8>>>>,
    anchor_chunks: &[ChunkId],
    start_b: usize,
    attend_slots: usize,
    runs: Vec<VerifiedDiskRun>,
) {
    if promo.has_budget() {
        for run in &runs {
            for &(loc, off, len) in &run.items {
                let cid = anchor_chunks
                    [(start_b + loc / attend_slots) * attend_slots + (loc % attend_slots)];
                promo.maybe_stage(
                    ram,
                    chunk_refcount,
                    lookup_key,
                    cid,
                    &run.buf[off..off + len],
                    |ev_cid| nvme_ref.is_some_and(|n| n.has_committed_slot(ev_cid)),
                );
            }
        }
    }
    // Return pre-faulted run buffers to `nv.read_recycle_pool` (bounded by
    // `MAX_RECYCLED_READ_RUN_BUFS = 16` and `MAX_READ_RECYCLE_BYTES = 32 MiB`,
    // retained across restores to avoid cold mmap/zero-fill overhead).
    if !runs.is_empty()
        && let Some(pool) = pool_ref
    {
        let mut dropped = Vec::new();
        {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            for run in runs {
                if let Some(rej) = push_read_recycle_buf(&mut guard, run.buf) {
                    dropped.push(rej);
                }
            }
        }
        drop(dropped);
    }
}

#[cfg(feature = "native-cuda")]
fn write_loop_step_tail_kv_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &State,
    staging: &mut PingPongStaging,
    geom: &LoopStepRestoreGeometry<'_>,
    anchor: &SemanticGdnAnchor,
) -> Result<(), EngError> {
    if anchor.tail_rows == 0 {
        return Ok(());
    }
    for (slot, tail_bytes) in anchor.tail_kv.iter().enumerate() {
        let spec = state.visit_spec(slot)?;
        let k = state.key_buffer(slot)?;
        if geom.single_plane {
            if let Some(layout) = geom.layout {
                write_q8_slices_chunked_async(
                    ctx,
                    stream,
                    staging,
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
                    staging,
                    (k, 0),
                    anchor.full_blocks * geom.block_tokens,
                    anchor.tail_rows,
                    geom.row_bytes,
                    tail_bytes,
                )?;
            }
        } else {
            let v = state
                .value_buffer(slot)?
                .ok_or_else(|| bad_request("missing attention value plane"))?;
            if let Some(layout) = geom.layout {
                write_q8_slices_chunked_async(
                    ctx,
                    stream,
                    staging,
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
                    staging,
                    (k, 0),
                    (v, 0),
                    anchor.full_blocks * geom.block_tokens,
                    anchor.tail_rows,
                    geom.row_bytes,
                    tail_bytes,
                )?;
            }
        }
    }
    Ok(())
}

/// Uploads tail KV rows, drains staging, synchronizes the stream, and releases the H2D guard.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn drain_loop_step_tail_and_sync<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &State,
    staging: &mut PingPongStaging,
    geom: &LoopStepRestoreGeometry<'_>,
    anchor: &SemanticGdnAnchor,
    shared_cost: &'a Option<Arc<SharedResourceCost>>,
    h2d_guard: &mut Option<TransferFlightGuard<'a>>,
) -> Result<u64, EngError> {
    let drain_t0 = Instant::now();
    if anchor.tail_rows > 0 && h2d_guard.is_none() {
        *h2d_guard = shared_cost
            .as_deref()
            .map(|s| s.begin_transfer(TransferChannel::HostToDevicePcie));
    }
    let tail_res = write_loop_step_tail_kv_async(ctx, stream, state, staging, geom, anchor)
        .and_then(|()| staging.drain_all(stream))
        .and_then(|()| stream.synchronize());
    if let Err(e) = tail_res {
        let _ = staging.drain_all(stream);
        let _ = stream.synchronize();
        *h2d_guard = None;
        let _ = state.reset(stream);
        return Err(e);
    }
    // All wave + tail async H2D copies have drained and synchronized. Release the PCIe flight
    // guard before recording completion telemetry so solo restores are never counted as
    // contending with themselves.
    *h2d_guard = None;
    Ok(u64::try_from(drain_t0.elapsed().as_nanos()).unwrap_or(u64::MAX))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn prepare_cow_restore_handle(
    stream: &DeviceStream,
    cow_pool: &mut crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool,
    cow_handle: &mut crate::kernels::cuda::resident::gpu_kv_pool::GpuKvSequenceHandle,
    active_ns: [u8; 32],
    prompt: &[u32],
    fed: usize,
    full_blocks: usize,
    block_tokens: usize,
    allow_cold_split: bool,
) -> Result<usize, EngError> {
    if !cow_handle.host_blocks().is_empty() && *cow_handle.namespace() != active_ns {
        cow_pool.release_handle_blocks(cow_handle)?;
    }
    if cow_handle.host_blocks().is_empty() {
        cow_handle.set_namespace(active_ns)?;
    }
    let need_blocks = fed.div_ceil(block_tokens);
    let max_pool_usable = cow_pool.max_blocks().saturating_sub(1);
    if allow_cold_split && need_blocks > max_pool_usable {
        let _ = cow_pool.try_ensure_available_blocks(max_pool_usable)?;
    }
    let mut other_in_use = cow_pool
        .in_use_blocks()
        .saturating_sub(cow_handle.hot_block_count());
    let mut hot_cap = max_pool_usable.saturating_sub(other_in_use);
    if allow_cold_split && need_blocks > hot_cap && hot_cap < max_pool_usable {
        let _ = cow_pool.try_ensure_available_blocks(need_blocks.min(max_pool_usable))?;
        other_in_use = cow_pool
            .in_use_blocks()
            .saturating_sub(cow_handle.hot_block_count());
        hot_cap = max_pool_usable.saturating_sub(other_in_use);
    }
    let split_cold = allow_cold_split && need_blocks > hot_cap && hot_cap >= 2;
    let gpu_matched = if split_cold {
        let sink_keep = 2.min(full_blocks).min(hot_cap.saturating_sub(1));
        let tail_keep = hot_cap.saturating_sub(sink_keep).max(1);
        let hot_tail_start = need_blocks
            .saturating_sub(tail_keep)
            .clamp(sink_keep, full_blocks);
        cow_pool.prepare_tiered_restore_handle(
            stream,
            cow_handle,
            fed,
            sink_keep..hot_tail_start,
        )?;
        0
    } else {
        cow_pool.attach_prefix_in_place(stream, cow_handle, prompt, fed)?
    };
    Ok(gpu_matched / block_tokens)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn upload_cow_restore_state(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &State,
    cow_pool: &crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool,
    cow_handle: &crate::kernels::cuda::resident::gpu_kv_pool::GpuKvSequenceHandle,
    mut staging: Option<&mut PingPongStaging>,
    drained: &mut bool,
    heads_kv: usize,
    head_dim: usize,
    attend_slots: usize,
    block_tokens: usize,
    gpu_matched_blocks: usize,
    anchor: &SemanticGdnAnchor,
    loaded: &[LoadedBlock],
    park_cold_block: &mut impl FnMut(usize, usize, usize, &[u8]) -> Result<(), EngError>,
) -> Result<CowRestoreUploadStats, EngError> {
    let mut timings: Vec<(BlockTier, u64, u64)> = Vec::with_capacity(loaded.len());
    let mut blocks_restored = 0u64;

    let gdn_t0 = Instant::now();
    if let Some((ring, record)) = state.delta_buffers_opt() {
        if let Some(s) = staging.as_deref_mut() {
            s.write_device_chunked_async(ctx, stream, ring, 0, &anchor.gdn.buffers[0])?;
            s.write_device_chunked_async(ctx, stream, record, 0, &anchor.gdn.buffers[1])?;
        } else {
            ring.write_at(stream, 0, &anchor.gdn.buffers[0])?;
            record.write_at(stream, 0, &anchor.gdn.buffers[1])?;
        }
    }
    let gdn_h2d_ns = u64::try_from(gdn_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let kv_t0 = Instant::now();
    let slab_shape = cow_pool.shape();
    let slab_layout =
        q8_block_layout_with_planes(heads_kv, head_dim, slab_shape.cells(), block_tokens, false)?;
    for (chunk_idx, (tier, bytes, ns)) in loaded.iter().enumerate() {
        let b = chunk_idx / attend_slots;
        let slot = chunk_idx % attend_slots;
        if b < gpu_matched_blocks {
            continue;
        }
        if !bytes.is_empty() {
            let phys_u32 = *cow_handle
                .host_blocks()
                .get(b)
                .ok_or_else(|| bad_request("loop step cow restore block out of range"))?;
            if phys_u32 == crate::sched::paged_pool::NULL_BLOCK {
                park_cold_block(slot, b, block_tokens, bytes.as_slice())?;
            } else {
                let planes = cow_pool.layer_plane_buffers(slot)?;
                if let Some(s) = staging.as_deref_mut() {
                    write_q8_cow_slices_batched_async(
                        ctx,
                        stream,
                        s,
                        &slab_layout,
                        slab_shape,
                        planes,
                        phys_u32 as usize,
                        block_tokens,
                        bytes,
                    )?;
                } else {
                    write_q8_cow_slices_sync(
                        stream,
                        &slab_layout,
                        slab_shape,
                        planes,
                        phys_u32 as usize,
                        block_tokens,
                        bytes,
                    )?;
                }
            }
            blocks_restored = blocks_restored.saturating_add(1);
            timings.push((*tier, bytes.len() as u64, *ns));
        }
    }
    if anchor.tail_rows > 0 {
        let phys = *cow_handle
            .host_blocks()
            .get(anchor.full_blocks)
            .ok_or_else(|| bad_request("loop step cow restore tail block out of range"))?
            as usize;
        for (slot, tail_bytes) in anchor.tail_kv.iter().enumerate() {
            let planes = cow_pool.layer_plane_buffers(slot)?;
            if let Some(s) = staging.as_deref_mut() {
                write_q8_cow_slices_batched_async(
                    ctx,
                    stream,
                    s,
                    &slab_layout,
                    slab_shape,
                    planes,
                    phys,
                    anchor.tail_rows,
                    tail_bytes,
                )?;
            } else {
                write_q8_cow_slices_sync(
                    stream,
                    &slab_layout,
                    slab_shape,
                    planes,
                    phys,
                    anchor.tail_rows,
                    tail_bytes,
                )?;
            }
        }
    }
    let kv_h2d_ns = u64::try_from(kv_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let drain_t0 = Instant::now();
    let mut needs_sync = true;
    if let Some(s) = staging {
        needs_sync = !s.slots.iter().any(|slot| slot.pending_stream().is_some());
        *drained = true;
        s.drain_all(stream)?;
    }
    if needs_sync {
        stream.synchronize()?;
    }
    let drain_ns = u64::try_from(drain_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok(CowRestoreUploadStats {
        gdn_h2d_ns,
        kv_h2d_ns,
        drain_ns,
        timings,
        blocks_restored,
    })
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
fn park_recurrent_kind_from_step(
    delta_slots: usize,
    kind: Option<StepRecurrentKind>,
) -> Result<RecurrentKind, EngError> {
    if delta_slots == 0 {
        return Ok(RecurrentKind::None);
    }
    match kind {
        Some(StepRecurrentKind::DeltaNet) => Ok(RecurrentKind::DeltaNet),
        Some(StepRecurrentKind::DeltaProduct) => Ok(RecurrentKind::DeltaProduct),
        Some(StepRecurrentKind::Conv) => Ok(RecurrentKind::ConvOnly),
        Some(StepRecurrentKind::Mamba) => Ok(RecurrentKind::Mamba),
        None => Err(bad_request(
            "SessionParkStore requires a recurrent kind when delta_slots > 0",
        )),
    }
}

#[cfg(any(test, feature = "native-cuda"))]
fn mix_step_state_recurrent_digest(base: [u8; 32], kind: RecurrentKind) -> [u8; 32] {
    let tag: &[u8] = match kind {
        RecurrentKind::None | RecurrentKind::DeltaNet => return base,
        RecurrentKind::DeltaProduct => b"fifi-step-state-recurrent-deltaproduct-v1:",
        RecurrentKind::ConvOnly => b"fifi-step-state-recurrent-conv-v1:",
        RecurrentKind::Mamba => b"fifi-step-state-recurrent-mamba-v1:",
    };
    let mut h = crate::digest::FastSha256::new();
    h.update(tag);
    h.update(&base);
    h.finalize()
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
    recurrent_kind: RecurrentKind,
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
    let layout_digest = mix_step_state_recurrent_digest(
        rope_spec.digest_with_transform(!single_plane, kv_transform),
        recurrent_kind,
    );
    let (model_digest, gguf_tok_digest) = gguf_model_and_tokenizer_digests(header);
    let (tokenizer_digest, adapter_digest) = step_text_digests(gguf_tok_digest, text_identity);

    let mut scope_h = crate::digest::FastSha256::new();
    scope_h.update(b"fifi-step-state-tenant-v1");
    scope_h.update(&instance_id.to_le_bytes());
    let tenant_scope = scope_h.finalize();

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
fn namespace_for_loop_step_with_kind(
    spec: &StepPlanSpec,
    q8_kv: bool,
    block_tokens: usize,
    recurrent_kind: RecurrentKind,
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
    let layout_digest = mix_step_state_recurrent_digest(
        RopeAndLayoutSpec {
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
        .digest_with_transform(true, spec.kv_transform),
        recurrent_kind,
    );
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
        let mut scope_hasher = crate::digest::FastSha256::new();
        scope_hasher.update(b"fifi-qwen36-tenant-v1");
        scope_hasher.update(&instance_id.to_le_bytes());
        scope_hasher.finalize()
    } else {
        crate::family::step::chunk_identity::tenant_scope_digest(&identity.tenant)
    };
    let hash_str = |s: &str| -> [u8; 32] { crate::digest::sha256_bytes(s.as_bytes()) };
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

const CONV_HISTORIES_MAGIC: &[u8; 4] = b"FCNV";
const CONV_HISTORIES_VERSION: u32 = 1;

/// Packs per-visit causal convolution histories (`4` planes `[k, v, attn, mlp]` per visit, each
/// holding up to `past` F32 rows) into a compact self-describing byte payload for
/// [`RecurrentKind::ConvOnly`] Honeycomb anchors.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "used by Inkling2 CUDA Honeycomb direct-park")
)]
pub(crate) fn encode_conv_histories(
    visits: &[[&std::collections::VecDeque<Vec<f32>>; 4]],
) -> Result<Vec<u8>, EngError> {
    let mut out = Vec::with_capacity(12 + visits.len() * 64);
    out.extend_from_slice(CONV_HISTORIES_MAGIC);
    out.extend_from_slice(&CONV_HISTORIES_VERSION.to_le_bytes());
    let n_visits = u32::try_from(visits.len())
        .map_err(|_| bad_request("conv history visit count overflows u32"))?;
    out.extend_from_slice(&n_visits.to_le_bytes());
    for planes in visits {
        for plane in planes {
            let n_rows = u32::try_from(plane.len())
                .map_err(|_| bad_request("conv history row count overflows u32"))?;
            out.extend_from_slice(&n_rows.to_le_bytes());
            for row in *plane {
                let width = u32::try_from(row.len())
                    .map_err(|_| bad_request("conv history row width overflows u32"))?;
                out.extend_from_slice(&width.to_le_bytes());
                for &v in row {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Decodes a byte payload produced by [`encode_conv_histories`] and checks exact visit count
/// and trailing byte exhaustion.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "used by Inkling2 CUDA Honeycomb direct-park")
)]
pub(crate) fn decode_conv_histories(
    bytes: &[u8],
    expected_visits: usize,
) -> Result<Vec<[std::collections::VecDeque<Vec<f32>>; 4]>, EngError> {
    let mut cursor = 0usize;
    let take = |cursor: &mut usize, n: usize| -> Result<&[u8], EngError> {
        let end = cursor
            .checked_add(n)
            .ok_or_else(|| EngError::Checkpoint("conv history payload offset overflow".into()))?;
        let slice = bytes
            .get(*cursor..end)
            .ok_or_else(|| EngError::Checkpoint("truncated conv history payload".into()))?;
        *cursor = end;
        Ok(slice)
    };
    let take_u32 = |cursor: &mut usize| -> Result<u32, EngError> {
        let raw: [u8; 4] = take(cursor, 4)?.try_into().expect("4-byte slice");
        Ok(u32::from_le_bytes(raw))
    };
    if take(&mut cursor, 4)? != CONV_HISTORIES_MAGIC {
        return Err(EngError::Checkpoint("invalid conv history magic".into()));
    }
    let version = take_u32(&mut cursor)?;
    if version != CONV_HISTORIES_VERSION {
        return Err(EngError::Checkpoint(format!(
            "unsupported conv history version {version}"
        )));
    }
    let n_visits = take_u32(&mut cursor)? as usize;
    if n_visits != expected_visits {
        return Err(EngError::Checkpoint(format!(
            "conv history visit count {n_visits} != expected {expected_visits}"
        )));
    }
    let mut visits = Vec::with_capacity(n_visits);
    for _ in 0..n_visits {
        let mut planes: [std::collections::VecDeque<Vec<f32>>; 4] = Default::default();
        for plane in &mut planes {
            let n_rows = take_u32(&mut cursor)? as usize;
            let mut rows = std::collections::VecDeque::with_capacity(n_rows);
            for _ in 0..n_rows {
                let width = take_u32(&mut cursor)? as usize;
                let byte_len = width.checked_mul(4).ok_or_else(|| {
                    EngError::Checkpoint("conv history row byte size overflow".into())
                })?;
                let raw = take(&mut cursor, byte_len)?;
                let mut row = Vec::with_capacity(width);
                for &chunk in raw.as_chunks::<4>().0 {
                    row.push(f32::from_le_bytes(chunk));
                }
                rows.push_back(row);
            }
            *plane = rows;
        }
        visits.push(planes);
    }
    if cursor != bytes.len() {
        return Err(EngError::Checkpoint(format!(
            "trailing bytes in conv history payload ({} unread)",
            bytes.len() - cursor
        )));
    }
    Ok(visits)
}

/// Device ring storage geometry for one K or V plane of a mixed-visit attention cache
/// (e.g. Inkling2 `ResidentAttention` with `RelativeKvFormat::{F32, F16, Int8}`).
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceRingPlaneLayout {
    /// Contiguous `[capacity][row_bytes]` per plane (`F32`, `F16`, `BF16`).
    Contiguous { row_bytes: usize },
    /// Split-plane Int8: `[capacity][codes_row_bytes]` followed immediately by
    /// `[capacity][scales_row_bytes]` per plane. Stored in anchors as capacity-independent
    /// `[total_rows * codes_row_bytes][total_rows * scales_row_bytes]` so Global blocks saved at
    /// one progressive capacity restore bit-identically into any larger or smaller capacity.
    SplitInt8 {
        codes_row_bytes: usize,
        scales_row_bytes: usize,
    },
}

#[cfg(feature = "native-cuda")]
impl DeviceRingPlaneLayout {
    pub(crate) const fn row_bytes(self) -> usize {
        match self {
            Self::Contiguous { row_bytes } => row_bytes,
            Self::SplitInt8 {
                codes_row_bytes,
                scales_row_bytes,
            } => codes_row_bytes + scales_row_bytes,
        }
    }
}

/// Descriptor for one GPU K/V ring visit passed into [`SessionParkStore::save_mixed_device_anchor`]
/// and [`SessionParkStore::restore_mixed_device_anchor`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct DeviceRingVisit<'a> {
    pub(crate) kind: AttentionVisitKind,
    pub(crate) buf: &'a DeviceBuffer,
    pub(crate) k_base: usize,
    pub(crate) v_base: usize,
    pub(crate) capacity: usize,
    pub(crate) layout: DeviceRingPlaneLayout,
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_ring_plane_spans_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: Option<&mut PingPongStaging>,
    buf: &DeviceBuffer,
    base: usize,
    capacity: usize,
    layout: DeviceRingPlaneLayout,
    spans: &[(usize, usize)],
    dst: &mut [u8],
    cancel: &AtomicBool,
) -> Result<bool, EngError> {
    let total_rows: usize = spans.iter().map(|&(_, c)| c).sum();
    let expected = total_rows
        .checked_mul(layout.row_bytes())
        .ok_or_else(|| bad_request("device ring span byte size overflows"))?;
    if dst.len() != expected {
        return Err(bad_request(format!(
            "device ring span dst len {} != expected {expected}",
            dst.len()
        )));
    }
    if total_rows == 0 {
        return Ok(true);
    }
    let read_slice = |stg: &mut Option<&mut PingPongStaging>,
                      offset: usize,
                      out: &mut [u8]|
     -> Result<bool, EngError> {
        if cancel.load(Ordering::SeqCst) {
            return Ok(false);
        }
        if let Some(s) = stg.as_deref_mut() {
            s.read_into_chunked(ctx, stream, buf, offset, out, cancel)
        } else {
            buf.read_at(stream, offset, out)?;
            Ok(!cancel.load(Ordering::SeqCst))
        }
    };
    let mut stg = staging;
    match layout {
        DeviceRingPlaneLayout::Contiguous { row_bytes } => {
            let mut cursor = 0usize;
            for &(phys_start, count) in spans {
                if count == 0 {
                    continue;
                }
                if phys_start + count > capacity {
                    return Err(bad_request("device ring read span exceeds capacity"));
                }
                let len = count * row_bytes;
                if !read_slice(
                    &mut stg,
                    base + phys_start * row_bytes,
                    &mut dst[cursor..cursor + len],
                )? {
                    return Ok(false);
                }
                cursor += len;
            }
        }
        DeviceRingPlaneLayout::SplitInt8 {
            codes_row_bytes,
            scales_row_bytes,
        } => {
            let codes_total = total_rows * codes_row_bytes;
            let scales_base = base + capacity * codes_row_bytes;
            let (codes_dst, scales_dst) = dst.split_at_mut(codes_total);
            let mut c_cur = 0usize;
            let mut s_cur = 0usize;
            for &(phys_start, count) in spans {
                if count == 0 {
                    continue;
                }
                if phys_start + count > capacity {
                    return Err(bad_request(
                        "device ring SplitInt8 read span exceeds capacity",
                    ));
                }
                let clen = count * codes_row_bytes;
                let slen = count * scales_row_bytes;
                if !read_slice(
                    &mut stg,
                    base + phys_start * codes_row_bytes,
                    &mut codes_dst[c_cur..c_cur + clen],
                )? {
                    return Ok(false);
                }
                if !read_slice(
                    &mut stg,
                    scales_base + phys_start * scales_row_bytes,
                    &mut scales_dst[s_cur..s_cur + slen],
                )? {
                    return Ok(false);
                }
                c_cur += clen;
                s_cur += slen;
            }
        }
    }
    Ok(true)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_ring_kv_block_run_coalesced(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: Option<&mut PingPongStaging>,
    visit: &DeviceRingVisit<'_>,
    start_block: usize,
    run_len: usize,
    block_tokens: usize,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<u8>>>, EngError> {
    if run_len == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some(stg) = staging else {
        let mut out = Vec::with_capacity(run_len);
        for b in start_block..start_block + run_len {
            let Some(bytes) = read_ring_kv_spans_chunked(
                ctx,
                stream,
                None,
                visit,
                &[(b * block_tokens, block_tokens)],
                cancel,
            )?
            else {
                return Ok(None);
            };
            out.push(bytes);
        }
        return Ok(Some(out));
    };
    let start_row = start_block
        .checked_mul(block_tokens)
        .ok_or_else(|| bad_request("device ring coalesced start row overflows"))?;
    let total_rows = run_len
        .checked_mul(block_tokens)
        .ok_or_else(|| bad_request("device ring coalesced row count overflows"))?;
    if start_row.saturating_add(total_rows) > visit.capacity {
        return Err(bad_request("device ring coalesced read exceeds capacity"));
    }
    let single_plane = matches!(visit.kind, AttentionVisitKind::MlaLatent);
    let plane_len = block_tokens
        .checked_mul(visit.layout.row_bytes())
        .ok_or_else(|| bad_request("device ring block plane byte size overflows"))?;
    let total_len = plane_len
        .checked_mul(if single_plane { 1 } else { 2 })
        .ok_or_else(|| bad_request("device ring block total byte size overflows"))?;
    let mut out_blocks = Vec::with_capacity(run_len);
    for _ in 0..run_len {
        out_blocks.push(host_zeroed(total_len)?);
    }
    let read_plane_run = |stg: &mut PingPongStaging,
                          base: usize,
                          plane_off: usize,
                          out_blocks: &mut [Vec<u8>]|
     -> Result<bool, EngError> {
        match visit.layout {
            DeviceRingPlaneLayout::Contiguous { row_bytes } => {
                let mut dsts: Vec<&mut [u8]> = out_blocks
                    .iter_mut()
                    .map(|b| &mut b[plane_off..plane_off + plane_len])
                    .collect();
                stg.read_contiguous_blocks(
                    ctx,
                    stream,
                    visit.buf,
                    base + start_row * row_bytes,
                    plane_len,
                    &mut dsts,
                    cancel,
                )
            }
            DeviceRingPlaneLayout::SplitInt8 {
                codes_row_bytes,
                scales_row_bytes,
            } => {
                let clen = block_tokens * codes_row_bytes;
                let slen = block_tokens * scales_row_bytes;
                let scales_base = base + visit.capacity * codes_row_bytes;
                {
                    let mut c_dsts: Vec<&mut [u8]> = out_blocks
                        .iter_mut()
                        .map(|b| &mut b[plane_off..plane_off + clen])
                        .collect();
                    if !stg.read_contiguous_blocks(
                        ctx,
                        stream,
                        visit.buf,
                        base + start_row * codes_row_bytes,
                        clen,
                        &mut c_dsts,
                        cancel,
                    )? {
                        return Ok(false);
                    }
                }
                let mut s_dsts: Vec<&mut [u8]> = out_blocks
                    .iter_mut()
                    .map(|b| &mut b[plane_off + clen..plane_off + clen + slen])
                    .collect();
                stg.read_contiguous_blocks(
                    ctx,
                    stream,
                    visit.buf,
                    scales_base + start_row * scales_row_bytes,
                    slen,
                    &mut s_dsts,
                    cancel,
                )
            }
        }
    };
    if !read_plane_run(stg, visit.k_base, 0, &mut out_blocks)? {
        return Ok(None);
    }
    if !single_plane && !read_plane_run(stg, visit.v_base, plane_len, &mut out_blocks)? {
        return Ok(None);
    }
    Ok(Some(out_blocks))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn read_ring_kv_spans_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    mut staging: Option<&mut PingPongStaging>,
    visit: &DeviceRingVisit<'_>,
    spans: &[(usize, usize)],
    cancel: &AtomicBool,
) -> Result<Option<Vec<u8>>, EngError> {
    let single_plane = matches!(visit.kind, AttentionVisitKind::MlaLatent);
    let total_rows: usize = spans.iter().map(|&(_, c)| c).sum();
    let plane_len = total_rows
        .checked_mul(visit.layout.row_bytes())
        .ok_or_else(|| bad_request("device ring KV plane byte size overflows"))?;
    let total_len = plane_len
        .checked_mul(if single_plane { 1 } else { 2 })
        .ok_or_else(|| bad_request("device ring KV total byte size overflows"))?;
    let mut out = host_zeroed(total_len)?;
    if total_rows == 0 {
        return Ok(Some(out));
    }
    if single_plane {
        if !read_ring_plane_spans_chunked(
            ctx,
            stream,
            staging,
            visit.buf,
            visit.k_base,
            visit.capacity,
            visit.layout,
            spans,
            &mut out,
            cancel,
        )? {
            return Ok(None);
        }
        return Ok(Some(out));
    }
    let (k_dst, v_dst) = out.split_at_mut(plane_len);
    if !read_ring_plane_spans_chunked(
        ctx,
        stream,
        staging.as_deref_mut(),
        visit.buf,
        visit.k_base,
        visit.capacity,
        visit.layout,
        spans,
        k_dst,
        cancel,
    )? {
        return Ok(None);
    }
    if !read_ring_plane_spans_chunked(
        ctx,
        stream,
        staging,
        visit.buf,
        visit.v_base,
        visit.capacity,
        visit.layout,
        spans,
        v_dst,
        cancel,
    )? {
        return Ok(None);
    }
    Ok(Some(out))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_ring_plane_spans_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: Option<&mut PingPongStaging>,
    buf: &DeviceBuffer,
    base: usize,
    capacity: usize,
    layout: DeviceRingPlaneLayout,
    spans: &[(usize, usize, usize)],
    total_rows: usize,
    src: &[u8],
) -> Result<(), EngError> {
    let expected = total_rows
        .checked_mul(layout.row_bytes())
        .ok_or_else(|| bad_request("device ring write span byte size overflows"))?;
    if src.len() != expected {
        return Err(EngError::Checkpoint(format!(
            "device ring plane payload len {} != expected {expected}",
            src.len()
        )));
    }
    if total_rows == 0 {
        return Ok(());
    }
    let write_slice = |stg: &mut Option<&mut PingPongStaging>,
                       offset: usize,
                       data: &[u8]|
     -> Result<(), EngError> {
        if let Some(s) = stg.as_deref_mut() {
            s.write_device_chunked_async(ctx, stream, buf, offset, data)
        } else {
            buf.write_at(stream, offset, data)
        }
    };
    let mut stg = staging;
    match layout {
        DeviceRingPlaneLayout::Contiguous { row_bytes } => {
            for &(logical_start, phys_start, count) in spans {
                if count == 0 {
                    continue;
                }
                if logical_start + count > total_rows || phys_start + count > capacity {
                    return Err(EngError::Checkpoint(
                        "device ring write span out of bounds".into(),
                    ));
                }
                let src_off = logical_start * row_bytes;
                let len = count * row_bytes;
                write_slice(
                    &mut stg,
                    base + phys_start * row_bytes,
                    &src[src_off..src_off + len],
                )?;
            }
        }
        DeviceRingPlaneLayout::SplitInt8 {
            codes_row_bytes,
            scales_row_bytes,
        } => {
            let codes_total = total_rows * codes_row_bytes;
            let scales_base = base + capacity * codes_row_bytes;
            let (codes_src, scales_src) = src.split_at(codes_total);
            for &(logical_start, phys_start, count) in spans {
                if count == 0 {
                    continue;
                }
                if logical_start + count > total_rows || phys_start + count > capacity {
                    return Err(EngError::Checkpoint(
                        "device ring SplitInt8 write span out of bounds".into(),
                    ));
                }
                let c_off = logical_start * codes_row_bytes;
                let clen = count * codes_row_bytes;
                let s_off = logical_start * scales_row_bytes;
                let slen = count * scales_row_bytes;
                write_slice(
                    &mut stg,
                    base + phys_start * codes_row_bytes,
                    &codes_src[c_off..c_off + clen],
                )?;
                write_slice(
                    &mut stg,
                    scales_base + phys_start * scales_row_bytes,
                    &scales_src[s_off..s_off + slen],
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_ring_kv_block_run_coalesced_async(
    ctx: &CudaContext,
    stream: &DeviceStream,
    staging: &mut PingPongStaging,
    visit: &DeviceRingVisit<'_>,
    start_block: usize,
    block_tokens: usize,
    payloads: &[&[u8]],
) -> Result<(), EngError> {
    if payloads.is_empty() {
        return Ok(());
    }
    let start_row = start_block
        .checked_mul(block_tokens)
        .ok_or_else(|| bad_request("device ring coalesced write start row overflows"))?;
    let total_rows = payloads
        .len()
        .checked_mul(block_tokens)
        .ok_or_else(|| bad_request("device ring coalesced write row count overflows"))?;
    let end_row = start_row
        .checked_add(total_rows)
        .ok_or_else(|| bad_request("device ring coalesced write end row overflows"))?;
    if end_row > visit.capacity {
        return Err(EngError::Checkpoint(
            "device ring coalesced write exceeds capacity".into(),
        ));
    }
    let single_plane = matches!(visit.kind, AttentionVisitKind::MlaLatent);
    let plane_len = block_tokens
        .checked_mul(visit.layout.row_bytes())
        .ok_or_else(|| bad_request("device ring block plane write byte size overflows"))?;
    let total_len = plane_len
        .checked_mul(if single_plane { 1 } else { 2 })
        .ok_or_else(|| bad_request("device ring block total write byte size overflows"))?;
    for p in payloads {
        if p.len() != total_len {
            return Err(EngError::Checkpoint(format!(
                "device ring coalesced payload len {} != expected {total_len}",
                p.len()
            )));
        }
    }
    if total_rows == 0 {
        return Ok(());
    }
    let write_plane_run = |stg: &mut PingPongStaging,
                           base: usize,
                           plane_off: usize|
     -> Result<(), EngError> {
        match visit.layout {
            DeviceRingPlaneLayout::Contiguous { row_bytes } => {
                let slices: Vec<&[u8]> = payloads
                    .iter()
                    .map(|p| &p[plane_off..plane_off + plane_len])
                    .collect();
                let off = start_row
                    .checked_mul(row_bytes)
                    .and_then(|d| base.checked_add(d))
                    .ok_or_else(|| bad_request("device ring coalesced write offset overflows"))?;
                stg.write_contiguous_blocks_async(ctx, stream, visit.buf, off, plane_len, &slices)
            }
            DeviceRingPlaneLayout::SplitInt8 {
                codes_row_bytes,
                scales_row_bytes,
            } => {
                let clen = block_tokens
                    .checked_mul(codes_row_bytes)
                    .ok_or_else(|| bad_request("device ring SplitInt8 codes len overflows"))?;
                let slen = block_tokens
                    .checked_mul(scales_row_bytes)
                    .ok_or_else(|| bad_request("device ring SplitInt8 scales len overflows"))?;
                let scales_base = visit
                    .capacity
                    .checked_mul(codes_row_bytes)
                    .and_then(|d| base.checked_add(d))
                    .ok_or_else(|| bad_request("device ring SplitInt8 scales base overflows"))?;
                let c_off = start_row
                    .checked_mul(codes_row_bytes)
                    .and_then(|d| base.checked_add(d))
                    .ok_or_else(|| bad_request("device ring SplitInt8 codes offset overflows"))?;
                let s_off = start_row
                    .checked_mul(scales_row_bytes)
                    .and_then(|d| scales_base.checked_add(d))
                    .ok_or_else(|| bad_request("device ring SplitInt8 scales offset overflows"))?;
                let c_slices: Vec<&[u8]> = payloads
                    .iter()
                    .map(|p| &p[plane_off..plane_off + clen])
                    .collect();
                stg.write_contiguous_blocks_async(ctx, stream, visit.buf, c_off, clen, &c_slices)?;
                let s_slices: Vec<&[u8]> = payloads
                    .iter()
                    .map(|p| &p[plane_off + clen..plane_off + clen + slen])
                    .collect();
                stg.write_contiguous_blocks_async(ctx, stream, visit.buf, s_off, slen, &s_slices)
            }
        }
    };
    write_plane_run(staging, visit.k_base, 0)?;
    if !single_plane {
        write_plane_run(staging, visit.v_base, plane_len)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn write_ring_kv_spans_chunked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    mut staging: Option<&mut PingPongStaging>,
    visit: &DeviceRingVisit<'_>,
    spans: &[(usize, usize, usize)],
    total_rows: usize,
    payload: &[u8],
) -> Result<(), EngError> {
    let single_plane = matches!(visit.kind, AttentionVisitKind::MlaLatent);
    let plane_len = total_rows
        .checked_mul(visit.layout.row_bytes())
        .ok_or_else(|| bad_request("device ring KV write byte size overflows"))?;
    let total_len = plane_len
        .checked_mul(if single_plane { 1 } else { 2 })
        .ok_or_else(|| bad_request("device ring KV total write byte size overflows"))?;
    if payload.len() != total_len {
        return Err(EngError::Checkpoint(format!(
            "device ring KV payload len {} != expected {total_len}",
            payload.len()
        )));
    }
    if total_rows == 0 {
        return Ok(());
    }
    if single_plane {
        return write_ring_plane_spans_chunked(
            ctx,
            stream,
            staging,
            visit.buf,
            visit.k_base,
            visit.capacity,
            visit.layout,
            spans,
            total_rows,
            payload,
        );
    }
    let (k_src, v_src) = payload.split_at(plane_len);
    write_ring_plane_spans_chunked(
        ctx,
        stream,
        staging.as_deref_mut(),
        visit.buf,
        visit.k_base,
        visit.capacity,
        visit.layout,
        spans,
        total_rows,
        k_src,
    )?;
    write_ring_plane_spans_chunked(
        ctx,
        stream,
        staging,
        visit.buf,
        visit.v_base,
        visit.capacity,
        visit.layout,
        spans,
        total_rows,
        v_src,
    )
}

#[cfg(any(feature = "native-cuda", test))]
#[allow(clippy::too_many_arguments)]
fn namespace_for_mixed_device(
    family: &str,
    weights_digest_hex: &str,
    text_identity: &TokenizerIdentity,
    numeric_path: &str,
    visit_meta: &[AttentionVisitMeta],
    recurrent_kind: RecurrentKind,
    kv_format_tag: &str,
    block_tokens: usize,
    instance_id: u64,
) -> (CausalChunkNamespace, ParkIdentity, CausalNamespaceSpec) {
    let mut layout_hasher = crate::digest::FastSha256::new();
    layout_hasher.update(b"fifi-mixed-device-layout-v2:");
    layout_hasher.update(&(family.len() as u64).to_le_bytes());
    layout_hasher.update(family.as_bytes());
    layout_hasher.update(&(kv_format_tag.len() as u64).to_le_bytes());
    layout_hasher.update(kv_format_tag.as_bytes());
    layout_hasher.update(&(numeric_path.len() as u64).to_le_bytes());
    layout_hasher.update(numeric_path.as_bytes());
    layout_hasher.update(&(block_tokens as u64).to_le_bytes());
    let rec_tag: u8 = match recurrent_kind {
        RecurrentKind::None => 0,
        RecurrentKind::DeltaNet => 1,
        RecurrentKind::ConvOnly => 2,
        RecurrentKind::Mamba => 3,
        RecurrentKind::DeltaProduct => 4,
    };
    layout_hasher.update(&[rec_tag]);
    for v in visit_meta {
        match v.kind {
            AttentionVisitKind::Global => {
                layout_hasher.update(&[0u8]);
                layout_hasher.update(&0u64.to_le_bytes());
            }
            AttentionVisitKind::LocalWindow { window_rows } => {
                layout_hasher.update(&[1u8]);
                layout_hasher.update(&(window_rows as u64).to_le_bytes());
            }
            AttentionVisitKind::MlaLatent => {
                layout_hasher.update(&[2u8]);
                layout_hasher.update(&0u64.to_le_bytes());
            }
        }
        layout_hasher.update(&(v.row_bytes as u64).to_le_bytes());
    }
    let layout_digest = layout_hasher.finalize();

    let (tokenizer_digest, adapter_digest) = step_text_digests([0u8; 32], text_identity);

    let mut scope_hasher = crate::digest::FastSha256::new();
    scope_hasher.update(b"fifi-mixed-device-tenant-v1:");
    scope_hasher.update(&(family.len() as u64).to_le_bytes());
    scope_hasher.update(family.as_bytes());
    scope_hasher.update(&instance_id.to_le_bytes());
    let tenant_scope = scope_hasher.finalize();

    let model_digest = opaque_model_digest(family, weights_digest_hex);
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
        profile: if kv_format_tag == "q8" {
            ParkProfile::Q8
        } else {
            ParkProfile::F16
        },
        images: Vec::new(),
    };
    (ns, ident, spec)
}

#[cfg(feature = "native-cuda")]
impl SessionParkStore {
    /// Constructs a CUDA-backed [`SessionParkStore`] supporting heterogeneous per-slot Global
    /// and LocalWindow visits plus `ConvOnly` / `None` recurrent state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda_mixed(
        ctx: &CudaContext,
        config: SessionParkConfig,
        namespace: CausalChunkNamespace,
        park_identity: ParkIdentity,
        visit_meta: Vec<AttentionVisitMeta>,
        recurrent_kind: RecurrentKind,
        global_heads_kv: usize,
        global_head_dim: usize,
        q8_kv: bool,
        full_block_bytes: usize,
    ) -> Result<Self, EngError> {
        let has_global = visit_meta
            .iter()
            .any(|v| matches!(v.kind, AttentionVisitKind::Global));
        let has_mla = visit_meta
            .iter()
            .any(|v| matches!(v.kind, AttentionVisitKind::MlaLatent));
        let single_plane = has_mla && !has_global;
        let mut store = Self::new_host_mixed(
            config,
            namespace,
            park_identity,
            visit_meta,
            0,
            recurrent_kind,
            global_heads_kv,
            global_head_dim,
            q8_kv,
            single_plane,
            full_block_bytes,
        )?;
        if store.config.active() {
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

    /// Opens a CUDA mixed-visit [`SessionParkStore`] with explicit configuration and deterministic
    /// model/tokenizer/numeric-path namespace isolation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mixed_device_config(
        ctx: &CudaContext,
        family: &'static str,
        weights_digest_hex: &str,
        text_identity: &TokenizerIdentity,
        numeric_path: &str,
        visit_meta: Vec<AttentionVisitMeta>,
        recurrent_kind: RecurrentKind,
        global_layout: DeviceRingPlaneLayout,
        kv_format_tag: &str,
        config: SessionParkConfig,
    ) -> Result<Self, EngError> {
        let mut full_block_bytes = 0usize;
        for v in &visit_meta {
            full_block_bytes = full_block_bytes.max(v.block_bytes(config.block_tokens)?);
        }
        let instance_id = NEXT_STORE_INSTANCE.fetch_add(1, Ordering::Relaxed);
        let (ns, ident, ns_spec) = namespace_for_mixed_device(
            family,
            weights_digest_hex,
            text_identity,
            numeric_path,
            &visit_meta,
            recurrent_kind,
            kv_format_tag,
            config.block_tokens,
            instance_id,
        );
        let store = Self::new_cuda_mixed(
            ctx,
            config,
            ns,
            ident,
            visit_meta,
            recurrent_kind,
            0,
            0,
            matches!(global_layout, DeviceRingPlaneLayout::SplitInt8 { .. }),
            full_block_bytes,
        )?;
        Ok(store.with_namespace_spec(ns_spec))
    }

    /// Opens a mixed-visit CUDA [`SessionParkStore`] using the unified engine-wide Honeycomb
    /// control surface. That surface covers `FIFI_HONEYCOMB_SESSION_PARK`,
    /// `FIFI_HONEYCOMB_NVME_DIR`, `FIFI_HONEYCOMB_NVME_MAX_MIB`, `FIFI_HONEYCOMB_PARK_BUDGET_MIB`,
    /// `--kv-cache`, and [`crate::family::kv_disk::SharedDiskBudget`]. This call also takes
    /// `default_mode` (`SessionParkMode::Auto` on qualified hardware/paths, `SessionParkMode::Off`
    /// while unqualified). `FIFI_HONEYCOMB_SESSION_PARK=off` disables KV-block session parking,
    /// while `FIFI_SEMANTIC_GDN_ANCHORS=1` may still arm anchors-only mode. Full rollback requires
    /// `FIFI_HONEYCOMB_SESSION_PARK=off` with `FIFI_SEMANTIC_GDN_ANCHORS=0` (or unset).
    /// `FIFI_HONEYCOMB_NVME_DIR=off|none` always disables NVMe spill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mixed_device_env(
        ctx: &CudaContext,
        family: &'static str,
        weights_digest_hex: &str,
        text_identity: &TokenizerIdentity,
        numeric_path: &str,
        visit_meta: Vec<AttentionVisitMeta>,
        recurrent_kind: RecurrentKind,
        global_layout: DeviceRingPlaneLayout,
        kv_format_tag: &str,
        default_mode: SessionParkMode,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
        share_with_kv_disk: bool,
    ) -> Result<Option<Self>, EngError> {
        let host_budget = honeycomb_host_budget_bytes();
        let admitted_default = admit_default_park_mode_for_host(default_mode, host_budget);
        let mut cfg = SessionParkConfig::from_env_with_options(admitted_default, true)?;
        if !cfg.any_armed() {
            return Ok(None);
        }
        apply_elastic_host_park_budget(&mut cfg, host_budget)?;
        let nvme_raw = parse_env_opt("FIFI_HONEYCOMB_NVME_DIR")?;
        let shared =
            cfg.apply_kv_cache_nvme_default(nvme_raw.as_deref(), kv_cache, share_with_kv_disk)?;
        cfg.apply_env_direct_io_policy(
            host_budget,
            crate::kernels::cuda::device_is_integrated().unwrap_or(true),
            family,
        )?;
        let mut store = Self::from_mixed_device_config(
            ctx,
            family,
            weights_digest_hex,
            text_identity,
            numeric_path,
            visit_meta,
            recurrent_kind,
            global_layout,
            kv_format_tag,
            cfg,
        )?;
        if let Some((_, ref budget)) = shared {
            store.attach_shared_disk_budget(Arc::clone(budget));
        }
        Ok(Some(store))
    }

    /// Derives [`AttentionVisitMeta`] descriptors and the shared [`DeviceRingPlaneLayout`] from
    /// an already-constructed slice of mixed-visit device rings without traversing family tables
    /// a second time.
    pub(crate) fn visit_meta_from_rings(
        rings: &[DeviceRingVisit<'_>],
    ) -> (Vec<AttentionVisitMeta>, DeviceRingPlaneLayout) {
        let mut meta = Vec::with_capacity(rings.len());
        let mut global_layout = DeviceRingPlaneLayout::Contiguous { row_bytes: 0 };
        for v in rings {
            if matches!(
                v.kind,
                AttentionVisitKind::Global | AttentionVisitKind::MlaLatent
            ) {
                global_layout = v.layout;
            }
            meta.push(AttentionVisitMeta {
                kind: v.kind,
                row_bytes: v.layout.row_bytes(),
            });
        }
        (meta, global_layout)
    }

    /// Shared constructor for family CUDA mixed-visit Honeycomb stores. Resolves `--kv-cache` /
    /// unified environment configuration (or explicit test config). Opens the store and emits the
    /// structured arming telemetry line once.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_mixed_for_rings(
        ctx: &CudaContext,
        family: &'static str,
        context_label: &str,
        weights_digest_hex: &str,
        text_identity: &TokenizerIdentity,
        numeric_path: &str,
        rings: &[DeviceRingVisit<'_>],
        recurrent_kind: RecurrentKind,
        kv_format_tag: &str,
        default_mode: SessionParkMode,
        kv_cache_opts: Option<&crate::family::kv_disk::KvCacheSettings>,
        share_with_kv_disk: bool,
        override_cfg: Option<SessionParkConfig>,
    ) -> Result<Option<Self>, EngError> {
        let (visit_meta, global_layout) = Self::visit_meta_from_rings(rings);
        let store = match override_cfg {
            Some(cfg) => Some(Self::from_mixed_device_config(
                ctx,
                family,
                weights_digest_hex,
                text_identity,
                numeric_path,
                visit_meta,
                recurrent_kind,
                global_layout,
                kv_format_tag,
                cfg,
            )?),
            None => {
                let kv_resolved =
                    crate::family::kv_disk::plan_tier(kv_cache_opts, family, context_label)?
                        .map(|(resolved, _)| resolved);
                Self::from_mixed_device_env(
                    ctx,
                    family,
                    weights_digest_hex,
                    text_identity,
                    numeric_path,
                    visit_meta,
                    recurrent_kind,
                    global_layout,
                    kv_format_tag,
                    default_mode,
                    kv_resolved.as_ref(),
                    share_with_kv_disk,
                )?
            }
        };
        let Some(store) = store else {
            return Ok(None);
        };
        eprintln!(
            "{family} CUDA Honeycomb park {}",
            serde_json::json!({
                "visits": rings.len(),
                "global_visits": store.global_slots(),
                "kv_format": kv_format_tag,
                "nvme": store.has_nvme(),
                "nvme_direct_io": store.nvme_direct_io_active(),
                "nvme_direct_io_fallback": store.nvme_direct_io_fallback_reason(),
                "semantic_anchors": store.semantic_anchors_armed(),
            })
        );
        Ok(Some(store))
    }

    /// Saves a GPU-resident mixed-visit anchor with convolution histories across any `Global` +
    /// `LocalWindow` + `ConvOnly` model family using shared encoding and boundary classification.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_mixed_conv_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        visits: &[DeviceRingVisit<'_>],
        key: &[u32],
        kind: AnchorKind,
        conv_histories: &[[&std::collections::VecDeque<Vec<f32>>; 4]],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        let conv_bytes = encode_conv_histories(conv_histories)?;
        self.save_mixed_device_anchor(ctx, stream, visits, key, kind, conv_bytes, cancel)
    }

    /// Queries the longest matching mixed anchor length before reallocation (recording misses on
    /// `None`) so progressive-KV families can expand capacity before binding device ring pointers.
    pub(crate) fn mixed_restore_preflight(&mut self, prompt: &[u32], tip: usize) -> Option<usize> {
        let cand_len = self.longest_mixed_anchor_len(prompt, tip);
        if cand_len.is_none() {
            self.record_restore_miss();
        }
        cand_len
    }

    /// Restores GPU mixed-visit KV rings and decodes per-visit 4-plane causal convolution
    /// histories in one shared path across all `ConvOnly` hybrid families.
    #[allow(clippy::type_complexity)]
    pub(crate) fn restore_mixed_conv_step(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        visits: &[DeviceRingVisit<'_>],
        prompt: &[u32],
        tip: usize,
        visit_count: usize,
    ) -> Result<Option<(usize, usize, Vec<[std::collections::VecDeque<Vec<f32>>; 4]>)>, EngError>
    {
        let Some((restored_len, conv_bytes)) =
            self.restore_mixed_device_anchor(ctx, stream, visits, prompt, tip)?
        else {
            return Ok(None);
        };
        let fed = restored_len - 1;
        let convs = decode_conv_histories(&conv_bytes, visit_count)?;
        Ok(Some((restored_len, fed, convs)))
    }

    /// Saves a GPU-resident mixed-visit anchor directly from GPU buffers via [`PingPongStaging`],
    /// with zero host F32 K/V materialization. Includes `Global` 128-token content-addressed
    /// blocks + `Global` tail rows + `LocalWindow` modular ring live spans + `ConvOnly` /
    /// recurrent bytes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_mixed_device_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        visits: &[DeviceRingVisit<'_>],
        key: &[u32],
        kind: AnchorKind,
        conv_state: Vec<u8>,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if !self.config.accepts_anchor_kind(kind) || key.len() < 2 || cancel.load(Ordering::SeqCst)
        {
            return Ok(false);
        }
        if visits.len() != self.visit_meta.len() {
            return Err(bad_request(format!(
                "mixed device anchor visit count {} != store {}",
                visits.len(),
                self.visit_meta.len()
            )));
        }
        let fed = key.len() - 1;
        for (slot, (v, meta)) in visits.iter().zip(&self.visit_meta).enumerate() {
            if v.kind != meta.kind {
                return Err(bad_request(format!(
                    "mixed device anchor visit {slot} kind {:?} != store {:?}",
                    v.kind, meta.kind
                )));
            }
            match v.kind {
                AttentionVisitKind::Global | AttentionVisitKind::MlaLatent => {
                    if fed > v.capacity {
                        return Err(bad_request(format!(
                            "mixed device anchor fed {fed} exceeds global visit {slot} capacity {}",
                            v.capacity
                        )));
                    }
                }
                AttentionVisitKind::LocalWindow { window_rows } => {
                    if v.capacity != window_rows {
                        return Err(bad_request(format!(
                            "mixed device anchor local visit {slot} capacity {} != window_rows {window_rows}",
                            v.capacity
                        )));
                    }
                }
            }
        }
        let block_tokens = self.config.block_tokens;
        let full_blocks = fed / block_tokens;
        let tail_rows = fed % block_tokens;
        let global_indices = self.global_slot_indices.clone();
        let local_indices = self.local_slot_indices.clone();

        let copy_stream = self.copy_stream.take();
        let copy_fence = self.copy_fence.take();
        let fence_res: Result<(), EngError> =
            if let (Some(cs), Some(ev)) = (&copy_stream, &copy_fence) {
                stream.record(ev).and_then(|()| cs.wait(ev))
            } else {
                Ok(())
            };
        if let Err(err) = fence_res {
            self.copy_stream = copy_stream;
            self.copy_fence = copy_fence;
            return Err(err);
        }
        let d2h_stream = match (&copy_stream, &copy_fence) {
            (Some(cs), Some(_)) => cs,
            _ => stream,
        };
        let staging = std::cell::RefCell::new(self.staging.take());
        let mut conv_opt = Some(conv_state);

        let res = self.save_mixed_anchor_with_block_runs(
            key,
            kind,
            cancel,
            |block_start, run_len, visit_slot| {
                let mut stg_guard = staging.borrow_mut();
                read_ring_kv_block_run_coalesced(
                    ctx,
                    d2h_stream,
                    stg_guard.as_mut(),
                    &visits[visit_slot],
                    block_start,
                    run_len,
                    block_tokens,
                    cancel,
                )
            },
            || {
                let mut stg_guard = staging.borrow_mut();
                let mut tail_kv = Vec::with_capacity(if tail_rows > 0 {
                    global_indices.len()
                } else {
                    0
                });
                if tail_rows > 0 {
                    let start_row = full_blocks * block_tokens;
                    for &visit_slot in &global_indices {
                        let Some(bytes) = read_ring_kv_spans_chunked(
                            ctx,
                            d2h_stream,
                            stg_guard.as_mut(),
                            &visits[visit_slot],
                            &[(start_row, tail_rows)],
                            cancel,
                        )?
                        else {
                            return Ok(None);
                        };
                        tail_kv.push(bytes);
                    }
                }
                let mut local_window_kv = Vec::with_capacity(local_indices.len());
                for &(visit_slot, window_rows) in &local_indices {
                    let spans = modular_ring_live_spans(fed, window_rows);
                    let Some(bytes) = read_ring_kv_spans_chunked(
                        ctx,
                        d2h_stream,
                        stg_guard.as_mut(),
                        &visits[visit_slot],
                        &spans,
                        cancel,
                    )?
                    else {
                        return Ok(None);
                    };
                    local_window_kv.push(bytes);
                }
                let buffers = match conv_opt.take() {
                    Some(b) if !b.is_empty() => vec![b],
                    _ => Vec::new(),
                };
                Ok(Some((tail_kv, local_window_kv, GdnSnapshot { buffers })))
            },
        );
        if !matches!(res, Ok(true))
            && let Some(cs) = &copy_stream
        {
            let _ = cs.synchronize();
        }
        self.staging = staging.into_inner();
        self.copy_stream = copy_stream;
        self.copy_fence = copy_fence;
        res
    }

    /// Restores the longest valid mixed-visit [`SemanticGdnAnchor`] directly into GPU K/V rings.
    /// Checks every RAM/NVMe block before touching device memory. Heals corrupt anchors
    /// automatically by falling back to shorter valid anchors or returning `Ok(None)`.
    ///
    /// Returns `Ok(Some((key_len, conv_state_bytes)))` on hit (with `fed = key_len - 1` rows live
    /// in every GPU ring on `stream` after a single final stream drain), or `Ok(None)` on miss.
    pub(crate) fn restore_mixed_device_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        visits: &[DeviceRingVisit<'_>],
        prompt: &[u32],
        limit: usize,
    ) -> Result<Option<(usize, Vec<u8>)>, EngError> {
        if !self.config.any_armed() || prompt.len() < 2 {
            self.record_restore_miss();
            return Ok(None);
        }
        if visits.len() != self.visit_meta.len() {
            return Err(bad_request(format!(
                "mixed device restore visit count {} != store {}",
                visits.len(),
                self.visit_meta.len()
            )));
        }
        let min_global_cap = visits
            .iter()
            .filter(|v| {
                matches!(
                    v.kind,
                    AttentionVisitKind::Global | AttentionVisitKind::MlaLatent
                )
            })
            .map(|v| v.capacity)
            .min()
            .unwrap_or(usize::MAX);
        let eff_limit = limit.min(min_global_cap.saturating_add(1));
        let Some((idx, anchor, loaded)) = self.find_and_load_longest(prompt, eff_limit)? else {
            return Ok(None);
        };
        let fed = anchor.key.len() - 1;
        let global_slots = self.global_slot_indices.len();
        if anchor.tail_rows > 0 && anchor.tail_kv.len() != global_slots {
            return Err(EngError::Checkpoint(format!(
                "mixed device tail_kv count {} != global_slots {global_slots}",
                anchor.tail_kv.len()
            )));
        }
        if anchor.local_window_kv.len() != self.local_slot_indices.len() {
            return Err(EngError::Checkpoint(format!(
                "mixed device local_window_kv count {} != local_slots {}",
                anchor.local_window_kv.len(),
                self.local_slot_indices.len()
            )));
        }
        for (slot, (v, meta)) in visits.iter().zip(&self.visit_meta).enumerate() {
            if v.kind != meta.kind {
                return Err(bad_request(format!(
                    "mixed device restore visit {slot} kind {:?} != store {:?}",
                    v.kind, meta.kind
                )));
            }
            match v.kind {
                AttentionVisitKind::Global | AttentionVisitKind::MlaLatent if fed > v.capacity => {
                    return Err(bad_request(format!(
                        "mixed device restore fed {fed} exceeds global visit {slot} capacity {}",
                        v.capacity
                    )));
                }
                AttentionVisitKind::LocalWindow { window_rows } if v.capacity != window_rows => {
                    return Err(bad_request(format!(
                        "mixed device restore local visit {slot} capacity {} != window_rows {window_rows}",
                        v.capacity
                    )));
                }
                _ => {}
            }
        }

        let block_tokens = self.config.block_tokens;
        let skip_chunks = loaded
            .iter()
            .take_while(|(t, b, _)| *t == BlockTier::Peer && b.is_empty())
            .count();
        let skip_blocks = skip_chunks
            .checked_div(global_slots)
            .map_or(0, |b| b.min(anchor.full_blocks));
        let mut staging = self.staging.take();
        let mut timings: Vec<(BlockTier, u64, u64)> = Vec::with_capacity(loaded.len());
        let upload_res: Result<(), EngError> = (|| {
            if let Some(stg) = staging.as_mut() {
                let mut payloads: Vec<&[u8]> = Vec::new();
                for (global_ord, &visit_slot) in self.global_slot_indices.iter().enumerate() {
                    let mut b = skip_blocks;
                    while b < anchor.full_blocks {
                        if loaded[b * global_slots + global_ord].1.is_empty() {
                            b += 1;
                            continue;
                        }
                        let run_start = b;
                        payloads.clear();
                        while b < anchor.full_blocks {
                            let bytes = &loaded[b * global_slots + global_ord].1;
                            if bytes.is_empty() {
                                break;
                            }
                            payloads.push(bytes.as_slice());
                            b += 1;
                        }
                        let t0 = Instant::now();
                        write_ring_kv_block_run_coalesced_async(
                            ctx,
                            stream,
                            stg,
                            &visits[visit_slot],
                            run_start,
                            block_tokens,
                            &payloads,
                        )?;
                        let h2d_ns = t0.elapsed().as_nanos() as u64;
                        let run_len = (b - run_start) as u64;
                        let per_blk_h2d = h2d_ns / run_len.max(1);
                        for blk in run_start..b {
                            let (tier, ref bytes, io_ns) = loaded[blk * global_slots + global_ord];
                            timings.push((
                                tier,
                                bytes.len() as u64,
                                io_ns.saturating_add(per_blk_h2d),
                            ));
                        }
                    }
                }
            } else {
                for b in skip_blocks..anchor.full_blocks {
                    for (global_ord, &visit_slot) in self.global_slot_indices.iter().enumerate() {
                        let (tier, ref bytes, io_ns) = loaded[b * global_slots + global_ord];
                        if bytes.is_empty() {
                            continue;
                        }
                        let t0 = Instant::now();
                        write_ring_kv_spans_chunked(
                            ctx,
                            stream,
                            None,
                            &visits[visit_slot],
                            &[(0, b * block_tokens, block_tokens)],
                            block_tokens,
                            bytes,
                        )?;
                        let h2d_ns = t0.elapsed().as_nanos() as u64;
                        timings.push((tier, bytes.len() as u64, io_ns.saturating_add(h2d_ns)));
                    }
                }
            }
            if anchor.tail_rows > 0 {
                let start_row = anchor.full_blocks * block_tokens;
                for (global_ord, &visit_slot) in self.global_slot_indices.iter().enumerate() {
                    write_ring_kv_spans_chunked(
                        ctx,
                        stream,
                        staging.as_mut(),
                        &visits[visit_slot],
                        &[(0, start_row, anchor.tail_rows)],
                        anchor.tail_rows,
                        &anchor.tail_kv[global_ord],
                    )?;
                }
            }
            for (local_ord, &(visit_slot, window_rows)) in
                self.local_slot_indices.iter().enumerate()
            {
                let live_rows = fed.min(window_rows);
                let spans = modular_ring_restore_spans(fed, window_rows);
                write_ring_kv_spans_chunked(
                    ctx,
                    stream,
                    staging.as_mut(),
                    &visits[visit_slot],
                    &spans,
                    live_rows,
                    &anchor.local_window_kv[local_ord],
                )?;
            }
            if let Some(stg) = staging.as_mut() {
                stg.drain_all(stream)?;
            } else {
                stream.synchronize()?;
            }
            Ok(())
        })();
        if upload_res.is_err()
            && let Some(stg) = staging.as_mut()
        {
            let _ = stg.drain_all(stream);
        }
        self.staging = staging;
        upload_res?;

        self.commit_loaded_restore(idx, &anchor, timings);
        let conv_bytes = anchor.gdn.buffers.first().cloned().unwrap_or_default();
        Ok(Some((anchor.key.len(), conv_bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn semantic_gdn_anchor_clone_shares_heavy_payload_arcs() {
        let a = SemanticGdnAnchor {
            namespace: CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [1u8; 32],
                tokenizer_digest: [2u8; 32],
                adapter_digest: [3u8; 32],
                rope_and_layout_digest: [4u8; 32],
                tenant_scope: [5u8; 32],
            }),
            key: Arc::from([1u32, 2, 3].as_slice()),
            kind: AnchorKind::TurnPreThink,
            full_blocks: 1,
            block_chunks: Arc::from([[7u8; 32]].as_slice()),
            tail_rows: 1,
            tail_kv: Arc::from(vec![vec![9u8; 16]]),
            local_window_kv: Arc::from(vec![vec![8u8; 16]]),
            gdn: Arc::new(GdnSnapshot {
                buffers: vec![vec![0xAB; 64]],
            }),
            last_used_seq: 1,
            vram_owner_slot: None,
        };
        let mut b = a.clone();
        b.last_used_seq = 2;
        assert!(Arc::ptr_eq(&a.gdn, &b.gdn));
        assert!(Arc::ptr_eq(&a.block_chunks, &b.block_chunks));
        assert!(Arc::ptr_eq(&a.tail_kv, &b.tail_kv));
        assert!(Arc::ptr_eq(&a.local_window_kv, &b.local_window_kv));
        assert_eq!(a.last_used_seq, 1);
        assert_eq!(b.last_used_seq, 2);
        // Simulate restore_mixed_device_anchor reading conv_bytes while store still holds `a`.
        let conv_bytes = b.gdn.buffers.first().cloned().unwrap_or_default();
        assert_eq!(conv_bytes, vec![0xAB; 64]);
    }

    #[test]
    fn shared_prefix_blocks_stay_in_ram_and_promote_under_direct_io() {
        let dir = temp_nvme_dir("shared_prefix_ram_keep");
        let (ns, ident) = test_ns_and_ident();
        let full_block_bytes =
            SessionParkStore::compute_block_bytes(128, 2, 4, false, false).unwrap();
        let single_charge = ParkKey {
            identity: ident.clone(),
            tokens: chunk_id_to_tokens(&[0u8; 32]),
        }
        .byte_len()
            + full_block_bytes as u64;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Eager),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024,
            park_budget_bytes: single_charge * 2,
            nvme_dir: Some(dir.clone()),
            nvme_max_bytes: Some(full_block_bytes as u64 * 8),
            nvme_direct_io: DirectIoRequest::OptIn,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(
            cfg,
            ns,
            ident.clone(),
            1,
            0,
            RecurrentKind::None,
            2,
            4,
            false,
        )
        .unwrap();
        let make_key = |uniq: u32| -> Vec<u32> {
            // 384 tokens -> fed = 383 -> full_blocks = 383 / 128 = 2.
            let mut k: Vec<u32> = (1..=128).collect();
            k.extend(std::iter::repeat_n(uniq, 256));
            k
        };
        let cancel = AtomicBool::new(false);
        let save = |st: &mut SessionParkStore, uniq: u32| {
            st.save_anchor_with_blocks(
                &make_key(uniq),
                AnchorKind::Fork,
                &cancel,
                |b, _| {
                    let byte = if b == 0 { 0xAA } else { uniq as u8 };
                    Ok(Some(vec![byte; full_block_bytes]))
                },
                || {
                    Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0u8; 16]],
                        },
                    )))
                },
            )
            .unwrap()
        };
        assert!(save(&mut store, 1001));
        assert!(save(&mut store, 1002));
        let shared_cid = store.anchors()[0].block_chunks[0];
        let u1_cid = store.anchors()[0].block_chunks[1];
        let u2_cid = store.anchors()[1].block_chunks[1];
        assert_eq!(store.chunk_refcount.get(&shared_cid).copied(), Some(2));
        assert_eq!(store.block_tier.get(&shared_cid), Some(&BlockTier::HostRam));
        // Inserting a 3rd anchor sharing `shared_cid` must spill unique blocks before `shared_cid`.
        assert!(save(&mut store, 1003));
        assert_eq!(store.chunk_refcount.get(&shared_cid).copied(), Some(3));
        assert_eq!(store.block_tier.get(&shared_cid), Some(&BlockTier::HostRam));
        assert_eq!(store.block_tier.get(&u1_cid), Some(&BlockTier::Nvme));
        assert_eq!(store.block_tier.get(&u2_cid), Some(&BlockTier::Nvme));

        // Force `shared_cid` onto NVMe while keeping `refcount == 3` to exercise direct-IO
        // promotion back into HostRam (if the filesystem supports active O_DIRECT).
        if store
            .nvme
            .as_ref()
            .is_some_and(|n| n.direct_io_report().active)
        {
            let shared_key = store.park_key_for(&shared_cid);
            let shared_payload = store.ram.remove(&shared_key).expect("shared in RAM");
            store
                .nvme
                .as_mut()
                .unwrap()
                .enqueue_spill(shared_cid, shared_payload.kv_rows)
                .unwrap();
            store.nvme.as_mut().unwrap().flush();
            store.set_block_tier(shared_cid, BlockTier::Nvme);
            assert_eq!(store.block_tier.get(&shared_cid), Some(&BlockTier::Nvme));

            // Fill the vacated slot with an un-backed MRU block so `store.ram` is full
            // (`need_evict == true`) and `u3_cid` remains the LRU victim for both checks below.
            let u4_cid = [0x44u8; 32];
            let u4_key = store.park_key_for(&u4_cid);
            let u4_evicted = store
                .ram
                .park_with_evictions_shadow(
                    u4_key,
                    ParkedPayload {
                        state: Vec::new(),
                        kv_rows: vec![0x44; full_block_bytes],
                    },
                    false,
                )
                .unwrap();
            assert!(u4_evicted.is_empty());
            store.set_block_tier(u4_cid, BlockTier::HostRam);
            assert_eq!(store.ram.used_bytes(), single_charge * 2);

            let anchor_snap = store.anchors[0].clone();
            let u3_cid = store.anchors[2].block_chunks[1];
            // Un-backed live victim must NOT trigger a new NVMe write during read-side promotion.
            let loaded_no_amp = store.load_verified_blocks(&anchor_snap, 0).unwrap();
            assert_eq!(loaded_no_amp[0].0, BlockTier::Nvme);
            assert_eq!(store.block_tier.get(&shared_cid), Some(&BlockTier::Nvme));
            assert!(!store.nvme.as_ref().unwrap().has_committed_slot(&u3_cid));
            assert!(
                store.last_loaded_nvme_metrics.page_cache_read_bytes >= full_block_bytes as u64,
                "shared refcount>=2 NVMe block must route through buffered descriptor under O_DIRECT: {:?}",
                store.last_loaded_nvme_metrics
            );
            assert!(
                store.last_loaded_nvme_metrics.direct_nvme_read_bytes >= full_block_bytes as u64,
                "unshared refcount==1 NVMe block must stay on O_DIRECT: {:?}",
                store.last_loaded_nvme_metrics
            );

            // Once the victim is already committed on NVMe, promotion succeeds with zero NVMe writes.
            let u3_key = store.park_key_for(&u3_cid);
            let u3_payload = store.ram.peek_exact(&u3_key).expect("u3 in RAM");
            store
                .nvme
                .as_mut()
                .unwrap()
                .enqueue_spill(u3_cid, u3_payload.kv_rows.clone())
                .unwrap();
            store.nvme.as_mut().unwrap().flush();
            assert!(store.nvme.as_ref().unwrap().has_committed_slot(&u3_cid));
            let loaded = store.load_verified_blocks(&anchor_snap, 0).unwrap();
            assert_eq!(loaded[0].0, BlockTier::Nvme);
            assert_eq!(
                store.block_tier.get(&shared_cid),
                Some(&BlockTier::HostRam),
                "shared refcount>=2 NVMe block must promote over NVMe-backed victim on O_DIRECT"
            );
            assert_eq!(store.block_tier.get(&u1_cid), Some(&BlockTier::Nvme));
            assert_eq!(store.block_tier.get(&u3_cid), Some(&BlockTier::Nvme));
            assert_eq!(store.block_tier.get(&u4_cid), Some(&BlockTier::HostRam));
            assert_eq!(
                store.ram.used_bytes(),
                single_charge * 2,
                "RAM byte budget must remain exact after promotion"
            );
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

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
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(&dir)
                .expect("create owner-only test nvme dir");
        }
        #[cfg(not(unix))]
        std::fs::create_dir_all(&dir).expect("create test nvme dir");
        dir
    }

    #[test]
    fn a_demotion_only_store_requires_a_host_budget() {
        let mut cfg = SessionParkConfig::from_raw(None, None, None, None, None, None, None, None)
            .expect("default config");
        cfg.validate_demotion_only()
            .expect("the default budgets serve a demotion-only store");
        cfg.park_budget_bytes = 0;
        let err = cfg
            .validate_demotion_only()
            .expect_err("a demotion-only store without a host budget is not built");
        assert!(
            err.describe().contains("PARK_BUDGET_MIB"),
            "{}",
            err.describe()
        );
    }

    // The store's format refusal lives in the CUDA-only impl block.
    #[cfg(feature = "native-cuda")]
    #[test]
    fn a_park_store_refuses_a_kv_format_its_blocks_cannot_hold() {
        use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
        let uniform = |format| KvPlanePair::uniform(format, KvTransformMeta::NONE);
        let planes = |pair: KvPlanePair| [Some(pair.k), Some(pair.v)].into_iter().flatten();
        for format in [KvFormat::F16, KvFormat::INT8_G32] {
            assert!(
                SessionParkStore::refuse_packed_kv_formats(planes(uniform(format))).is_ok(),
                "{format:?} is a format the park blocks hold"
            );
        }
        let packed = KvPlanePair::parse_spec("k8v4_sym").expect("packed pair");
        let err = SessionParkStore::refuse_packed_kv_formats(planes(packed))
            .expect_err("no park block holds a packed plane");
        assert!(
            err.describe().contains("packed KV format"),
            "{}",
            err.describe()
        );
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
    fn a_convenience_store_keeps_the_recurrent_kind_it_is_given() {
        // Before the kind became an argument, any slot count above zero meant DeltaNet, whatever the
        // model held: an Inkling2 (conv ring only) or Mamba store was tagged as DeltaNet.
        for kind in [
            RecurrentKind::ConvOnly,
            RecurrentKind::Mamba,
            RecurrentKind::DeltaProduct,
            RecurrentKind::DeltaNet,
        ] {
            let (ns, ident) = test_ns_and_ident();
            let store = SessionParkStore::new_host(
                SessionParkConfig::default(),
                ns,
                ident,
                1,
                1,
                kind,
                2,
                256,
                true,
            )
            .unwrap();
            assert_eq!(store.recurrent_kind(), kind);
        }
        let (ns, ident) = test_ns_and_ident();
        let store = SessionParkStore::new_host(
            SessionParkConfig::default(),
            ns,
            ident,
            1,
            0,
            RecurrentKind::None,
            2,
            256,
            true,
        )
        .unwrap();
        assert_eq!(store.recurrent_kind(), RecurrentKind::None);
    }

    #[test]
    fn a_convenience_store_refuses_a_kind_and_a_slot_count_that_disagree() {
        let (ns, ident) = test_ns_and_ident();
        let none_with_slots = SessionParkStore::new_host(
            SessionParkConfig::default(),
            ns,
            ident,
            1,
            1,
            RecurrentKind::None,
            2,
            256,
            true,
        )
        .err()
        .expect("RecurrentKind::None with delta_slots=1 is refused");
        assert!(
            matches!(
                none_with_slots,
                EngError::BadRequest(ref message)
                    if message.contains("RecurrentKind::None needs delta_slots == 0 (got delta_slots=1)")
            ),
            "{none_with_slots:?}"
        );
        let (ns, ident) = test_ns_and_ident();
        let kind_without_slots = SessionParkStore::new_host(
            SessionParkConfig::default(),
            ns,
            ident,
            1,
            0,
            RecurrentKind::DeltaNet,
            2,
            256,
            true,
        )
        .err()
        .expect("DeltaNet with delta_slots=0 is refused");
        assert!(
            matches!(
                kind_without_slots,
                EngError::BadRequest(ref message)
                    if message.contains("DeltaNet needs delta_slots > 0 (got delta_slots=0)")
            ),
            "{kind_without_slots:?}"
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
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
                    assert_eq!(anchor.gdn.as_ref(), &gdn_for(&pre_think_key));
                    for (b, (_, bytes, _)) in loaded.iter().enumerate() {
                        assert_eq!(bytes, &block_bytes_for(b, &pre_think_key));
                    }
                    Ok(vec![(BlockTier::HostRam, blk_bytes as u64, 1_000)])
                })
                .unwrap();
            assert_eq!(matched, pre_think_key.len());

            if turn.is_multiple_of(25) {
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
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .expect("store");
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
        check_clean_shadow_eviction(None);
        let dir = tempfile::tempdir().unwrap();
        check_clean_shadow_eviction(Some(dir.path().join("spill")));
    }

    fn check_clean_shadow_eviction(nvme_dir: Option<PathBuf>) {
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 1,
            gdn_budget_bytes: 512,
            // Holds exactly 1 encoded block (389 B) so a 2nd evicts the unpinned HostRam shadow.
            park_budget_bytes: (blk_bytes * 2) as u64,
            spill_live_only: nvme_dir.is_some(),
            nvme_dir,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .expect("store");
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

        // Committing the same replacement discards c1. Neither attempt needs a spill.
        cancel.store(false, Ordering::SeqCst);
        assert!(
            store
                .save_anchor_with_blocks(
                    &k2,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![2u8; blk_bytes])),
                    || Ok(Some((Vec::new(), GdnSnapshot { buffers: vec![] }))),
                )
                .unwrap()
        );
        if let Some(nvme) = store.nvme_mut() {
            nvme.flush();
            assert_eq!(nvme.written_bytes, 0);
            assert_eq!(nvme.physical_bytes(), 0);
        }
        assert!(!store.has_block(&c1));
        assert_eq!(store.anchors()[0].key.as_ref(), k2.as_slice());
        assert_eq!(store.ram_used_bytes(), ram_before);
    }

    #[test]
    fn live_spill_protects_later_hits_and_keeps_existing_backing_on_rollback() {
        assert!(!SessionParkConfig::default().spill_live_only);
        let dir = tempfile::tempdir().unwrap();
        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            park_budget_bytes: 512,
            spill_live_only: true,
            nvme_dir: Some(dir.path().join("spill")),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .unwrap();
        let key: Vec<u32> = (0..257).collect();
        let ids = compute_block_chunks(ns, 128, 1, 1, &key[..256]).unwrap();
        // Only the second block survives as a clean shadow. There is room for one block.
        let mut seed = store.begin_tx();
        store
            .insert_ram_block_in_tx(&mut seed, ids[1], vec![2; 256])
            .unwrap();
        drop(seed);
        assert!(
            store
                .save_anchor_with_blocks(
                    &key,
                    AnchorKind::PostDecode,
                    &AtomicBool::new(false),
                    |b, _| {
                        assert_eq!(b, 0, "the later block cannot be exported again");
                        Ok(Some(vec![1; 256]))
                    },
                    || Ok(Some((Vec::new(), GdnSnapshot { buffers: vec![] }))),
                )
                .unwrap()
        );
        assert_eq!(store.block_tier(&ids[1]), Some(BlockTier::Nvme));
        assert_eq!(store.chunk_refcount[&ids[1]], 1);
        let nvme = store.nvme_mut().unwrap();
        nvme.flush();
        assert_eq!(nvme.read_verified(&ids[1]).unwrap().unwrap(), vec![2; 256]);

        // Simulate a previously promoted block with its original committed slot.
        nvme.enqueue_spill(ids[0], vec![1; 256]).unwrap();
        nvme.flush();
        let written = nvme.written_bytes;
        let mut tx = store.begin_tx();
        store
            .insert_ram_block_in_tx(&mut tx, [37; 32], vec![3; 256])
            .unwrap();
        assert_eq!(store.block_tier(&ids[0]), Some(BlockTier::Nvme));
        store.rollback_save(tx);
        assert_eq!(store.block_tier(&ids[0]), Some(BlockTier::HostRam));
        let nvme = store.nvme_mut().unwrap();
        assert_eq!(nvme.written_bytes, written);
        assert_eq!(nvme.read_verified(&ids[0]).unwrap().unwrap(), vec![1; 256]);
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
            nvme_dir: Some(dir.path().join("spill")),
            nvme_max_bytes: Some(65_536),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .expect("store");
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
        assert_eq!(single, vec![(0, VerifiedBlockBytes::from(p0.clone()))]);

        let (mut coalesced, runs) = store.read_verified_batch(&[(0, c0), (1, c1)]).unwrap();
        coalesced.sort_by_key(|(idx, _)| *idx);
        assert_eq!(runs, 1);
        assert_eq!(
            coalesced,
            vec![
                (0, VerifiedBlockBytes::from(p0)),
                (1, VerifiedBlockBytes::from(p1)),
            ]
        );

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn freelist_spill_zero_copy_slab_slice_and_recycle_pool_reuse() {
        let dir = temp_nvme_dir("zero-copy-slab-slice");
        let mut store = FreelistSpillStore::open(&dir, 9_216, None).unwrap();
        let c0: ChunkId = [0x31u8; 32];
        let c1: ChunkId = [0x32u8; 32];
        let p0 = vec![0x5Au8; 2_048];
        let p1 = vec![0xA5u8; 2_048];
        store.enqueue_spill(c0, p0.clone()).unwrap();
        store.enqueue_spill(c1, p1.clone()).unwrap();
        store.flush();

        assert_eq!(
            store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            0
        );
        let (mut batch, runs) = store.read_verified_batch(&[(0, c0), (1, c1)]).unwrap();
        assert_eq!(runs, 1);
        batch.sort_by_key(|(idx, _)| *idx);
        match (&batch[0].1, &batch[1].1) {
            (
                VerifiedBlockBytes::SlabSlice { run: r0, .. },
                VerifiedBlockBytes::SlabSlice { run: r1, .. },
            ) => {
                assert!(
                    Arc::ptr_eq(r0, r1),
                    "blocks in same coalesced run must share one SlabRunBuffer without to_vec"
                );
            }
            other => panic!("expected SlabSlice variants, got {other:?}"),
        }
        assert_eq!(batch[0].1, p0);
        assert_eq!(batch[1].1, p1);
        // Pool remains empty while callers still borrow slices; drop returns buffer automatically.
        assert_eq!(
            store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            0
        );
        drop(batch);
        let recycled_ptr = {
            let pool = store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            assert_eq!(pool.len(), 1);
            pool[0].as_ptr() as usize
        };

        // Second read pops the pre-faulted buffer and returns the same allocation on Drop.
        let (batch2, _) = store.read_verified_batch(&[(0, c0), (1, c1)]).unwrap();
        assert_eq!(batch2[0].1, p0);
        drop(batch2);
        let pool = store
            .read_recycle_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].as_ptr() as usize, recycled_ptr);

        drop(pool);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn freelist_spill_recycles_d2h_buffers_within_caps_and_disables_on_cross_tenant() {
        let dir = temp_nvme_dir("d2h_buf_pool_recycle");
        let mut store = FreelistSpillStore::open(&dir, 4_096, None).unwrap();
        let total = MAX_D2H_RECYCLE_BLOCKS + 4;
        for i in 0..total {
            store
                .enqueue_spill([i as u8; 32], vec![0x3Cu8; 4_096])
                .unwrap();
        }
        store.flush();
        assert_eq!(store.d2h_block_buf_pool_len(), MAX_D2H_RECYCLE_BLOCKS);
        assert!(store.d2h_block_buf_pool_bytes() <= MAX_D2H_RECYCLE_BYTES);

        let mut taken = Vec::new();
        let mut taken_bytes = 0usize;
        store.take_d2h_block_bufs(&mut taken, &mut taken_bytes);
        assert_eq!(taken.len(), MAX_D2H_RECYCLE_BLOCKS);
        assert_eq!(store.d2h_block_buf_pool_len(), 0);
        assert_eq!(store.d2h_block_buf_pool_bytes(), 0);
        let popped = taken.pop().unwrap();
        let recycled_ptr = popped.as_ptr() as usize;
        store.enqueue_spill([0xFEu8; 32], popped).unwrap();
        store.flush();
        let mut taken_again = Vec::new();
        let mut taken_again_bytes = 0usize;
        store.take_d2h_block_bufs(&mut taken_again, &mut taken_again_bytes);
        assert_eq!(taken_again.len(), 1);
        assert_eq!(taken_again[0].as_ptr() as usize, recycled_ptr);

        // Cancelled in-flight write also recycles its buffer after the writer releases it.
        // Mark cancellation directly (without flushing under the pause hook) to avoid deadlock.
        let hook: WritePauseHook =
            Arc::new((Mutex::new((false, false)), std::sync::Condvar::new()));
        store.set_write_pause_hook(Some(Arc::clone(&hook)));
        store
            .enqueue_spill([0xF1u8; 32], vec![0x55u8; 4_096])
            .unwrap();
        store
            .enqueue_spill([0xF2u8; 32], vec![0x66u8; 4_096])
            .unwrap();
        {
            let (lk, cv) = &*hook;
            let mut st = lk.lock().unwrap_or_else(|e| e.into_inner());
            while !st.0 {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            let f2_meta = store.slots.remove(&[0xF2u8; 32]).unwrap();
            {
                let mut guard = store.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.cancelled_ops.insert(f2_meta.op_seq);
            }
            st.1 = true;
            cv.notify_all();
        }
        store.flush();
        store.set_write_pause_hook(None);
        assert_eq!(store.d2h_block_buf_pool_len(), 2);

        // Cross-tenant switch clears pooled buffers and rejects both stale in-flight and later jobs.
        let hook2: WritePauseHook =
            Arc::new((Mutex::new((false, false)), std::sync::Condvar::new()));
        store.set_write_pause_hook(Some(Arc::clone(&hook2)));
        store
            .enqueue_spill([0xF4u8; 32], vec![0x88u8; 4_096])
            .unwrap();
        store
            .enqueue_spill([0xF5u8; 32], vec![0x99u8; 4_096])
            .unwrap();
        {
            let (lk, cv) = &*hook2;
            let mut st = lk.lock().unwrap_or_else(|e| e.into_inner());
            while !st.0 {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            store.disable_d2h_block_buf_pool();
            assert_eq!(store.d2h_block_buf_pool_len(), 0);
            st.1 = true;
            cv.notify_all();
        }
        store.flush();
        store.set_write_pause_hook(None);
        assert_eq!(store.d2h_block_buf_pool_len(), 0);
        store
            .enqueue_spill([0xF3u8; 32], vec![0x77u8; 4_096])
            .unwrap();
        store.flush();
        assert_eq!(store.d2h_block_buf_pool_len(), 0);

        // Byte cap prevents exceeding MAX_D2H_RECYCLE_BYTES even when block count is small.
        let big_dir = temp_nvme_dir("d2h_buf_pool_bytes_cap");
        let block_bytes = 2 * 1024 * 1024;
        let mut big = FreelistSpillStore::open(&big_dir, block_bytes, None).unwrap();
        for i in 0..9u8 {
            big.enqueue_spill([i; 32], vec![0x11u8; block_bytes])
                .unwrap();
        }
        big.flush();
        let expected_blocks = MAX_D2H_RECYCLE_BYTES / block_bytes;
        assert_eq!(big.d2h_block_buf_pool_len(), expected_blocks);
        assert!(big.d2h_block_buf_pool_bytes() <= MAX_D2H_RECYCLE_BYTES);

        // SessionParkStore namespace transitions (A -> B -> A and non-prepare A -> B) fail closed.
        let park_dir = temp_nvme_dir("d2h_buf_pool_park_ns");
        let cfg = SessionParkConfig {
            session_park: true,
            nvme_dir: Some(park_dir.clone()),
            ..SessionParkConfig::default()
        };
        let ns_a = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0xA1u8; 32],
            tokenizer_digest: [0u8; 32],
            adapter_digest: [0u8; 32],
            rope_and_layout_digest: [0u8; 32],
            tenant_scope: [0u8; 32],
        });
        let ns_b = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0xB2u8; 32],
            tokenizer_digest: [0u8; 32],
            adapter_digest: [0u8; 32],
            rope_and_layout_digest: [0u8; 32],
            tenant_scope: [0u8; 32],
        });
        let (_, ident) = test_ns_and_ident();
        let mut park = SessionParkStore::new_host(
            cfg.clone(),
            ns_a,
            ident.clone(),
            1,
            0,
            RecurrentKind::None,
            2,
            64,
            false,
        )
        .unwrap();
        {
            let nv = park.nvme.as_mut().expect("armed park opens nvme");
            nv.enqueue_spill([0xA1u8; 32], vec![0x44u8; 4_096]).unwrap();
            nv.flush();
            assert_eq!(nv.d2h_block_buf_pool_len(), 1);
        }
        let pulled = park.prepare_d2h_buf_pool().unwrap();
        assert_eq!(pulled.len(), 1);
        park.return_d2h_buf_pool(pulled);
        {
            let nv = park.nvme.as_mut().unwrap();
            nv.enqueue_spill([0xA2u8; 32], vec![0x45u8; 4_096]).unwrap();
            nv.flush();
            assert_eq!(nv.d2h_block_buf_pool_len(), 1);
        }
        // A -> B -> A must stay permanently disabled even when switching back to A.
        park.set_identity(ns_b, ident.clone());
        assert!(park.d2h_pool_cross_tenant);
        assert_eq!(park.nvme.as_ref().unwrap().d2h_block_buf_pool_len(), 0);
        assert!(park.d2h_block_buf_pool.is_empty());
        park.set_identity(ns_a, ident.clone());
        assert!(park.prepare_d2h_buf_pool().is_none());

        // Non-prepare insert_ram_block_in_tx on A latches ns_a so switching to B fails closed.
        let park_dir_b = temp_nvme_dir("d2h_buf_pool_park_ns_b");
        let cfg_b = SessionParkConfig {
            session_park: true,
            nvme_dir: Some(park_dir_b.clone()),
            ..cfg
        };
        let mut park_b =
            SessionParkStore::new_host(cfg_b, ns_a, ident, 1, 0, RecurrentKind::None, 2, 64, false)
                .unwrap();
        let mut tx = park_b.begin_tx();
        park_b
            .insert_ram_block_in_tx(&mut tx, [0xC1u8; 32], vec![0x22u8; 128])
            .unwrap();
        assert_eq!(park_b.d2h_pool_namespace, Some(ns_a));
        park_b.set_tenant_scope(Some("tenant-b"));
        assert!(park_b.d2h_pool_cross_tenant);
        assert!(park_b.prepare_d2h_buf_pool().is_none());

        drop(park_b);
        drop(park);
        drop(big);
        drop(store);
        let _ = std::fs::remove_dir_all(&park_dir_b);
        let _ = std::fs::remove_dir_all(&park_dir);
        let _ = std::fs::remove_dir_all(&big_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn read_recycle_pool_best_fit_and_byte_cap() {
        let mut pool = Vec::new();
        let small = vec![0u8; 512];
        let small_ptr = small.as_ptr() as usize;
        let large = vec![0u8; 4 * 1024 * 1024];
        let large_ptr = large.as_ptr() as usize;
        assert!(push_read_recycle_buf(&mut pool, small).is_none());
        assert!(push_read_recycle_buf(&mut pool, large).is_none());
        assert!(push_read_recycle_buf(&mut pool, Vec::new()).is_some());

        // Best-fit selects the smaller fitting buffer and preserves the large one.
        let picked_small = pop_best_fit_read_buf(&mut pool, 256).unwrap();
        assert_eq!(picked_small.as_ptr() as usize, small_ptr);
        assert_eq!(pool.len(), 1);
        assert!(push_read_recycle_buf(&mut pool, picked_small).is_none());

        // Larger request picks the large buffer; fallback picks largest capacity when none fits.
        let picked_large = pop_best_fit_read_buf(&mut pool, 1024 * 1024).unwrap();
        assert_eq!(picked_large.as_ptr() as usize, large_ptr);
        assert!(push_read_recycle_buf(&mut pool, picked_large).is_none());
        let picked_fallback = pop_best_fit_read_buf(&mut pool, 8 * 1024 * 1024).unwrap();
        assert_eq!(picked_fallback.as_ptr() as usize, large_ptr);
        drop(picked_fallback);

        // Count cap and byte cap reject excess buffers cleanly.
        pool.clear();
        for _ in 0..MAX_RECYCLED_READ_RUN_BUFS {
            assert!(push_read_recycle_buf(&mut pool, vec![0u8; 1024]).is_none());
        }
        assert!(push_read_recycle_buf(&mut pool, vec![0u8; 1024]).is_some());
        pool.clear();
        let big_bytes = 8 * 1024 * 1024;
        for _ in 0..(MAX_READ_RECYCLE_BYTES / big_bytes) {
            assert!(push_read_recycle_buf(&mut pool, vec![0u8; big_bytes]).is_none());
        }
        assert!(push_read_recycle_buf(&mut pool, vec![0u8; big_bytes]).is_some());
        // Byte cap tracks capacity(), not len(): a truncated oversized buffer is still rejected.
        let mut oversized_cap = vec![0u8; big_bytes];
        oversized_cap.truncate(16);
        assert!(push_read_recycle_buf(&mut pool, oversized_cap).is_some());

        // Cross-tenant disable clears read_recycle_pool and stops further recycling.
        let dir = temp_nvme_dir("read_pool_cross_tenant");
        let mut store = FreelistSpillStore::open(&dir, 4_096, None).unwrap();
        let c0 = [0xD1u8; 32];
        store.enqueue_spill(c0, vec![0x42u8; 4_096]).unwrap();
        store.flush();
        let (batch, _) = store.read_verified_batch(&[(0, c0)]).unwrap();
        store.disable_d2h_block_buf_pool();
        assert!(
            store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        );
        // Dropping an older SlabSlice after disable must not re-populate the cleared pool.
        drop(batch);
        assert!(
            store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        );
        let (batch2, _) = store.read_verified_batch(&[(0, c0)]).unwrap();
        drop(batch2);
        assert!(
            store
                .read_recycle_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        );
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
        // Structural hybrid geometry check (no family-name gating): hybrid DeltaNet + GQA(16/2, d=256).
        assert!(auto_park_qualified_geometry((30, 10), (16, 2, 256)));
        assert!(!auto_park_qualified_geometry((0, 40), (16, 2, 256)));
        assert!(!auto_park_qualified_geometry((0, 34), (16, 2, 256)));
        assert!(!auto_park_qualified_geometry((30, 10), (16, 4, 256)));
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

        // Verify SessionParkHostDemand accounting, >= 20 GiB discrete Ampere+ direct mixed default
        // (keeping 6 GiB RTX 4050 and pre-Ampere/integrated devices Off), FIFI_INKLING_KV_DISK=1
        // coexistence, and =0 rollback.
        let vram_24g = 24 * 1024 * 1024 * 1024u64;
        let vram_6g = 6 * 1024 * 1024 * 1024u64;
        assert_eq!(
            direct_mixed_park_default_mode(true, vram_24g, false),
            SessionParkMode::Auto
        );
        assert_eq!(
            direct_mixed_park_default_mode(true, vram_6g, false),
            SessionParkMode::Off
        );
        assert_eq!(
            direct_mixed_park_default_mode(true, vram_24g, true),
            SessionParkMode::Off
        );
        assert_eq!(
            direct_mixed_park_default_mode(false, vram_24g, false),
            SessionParkMode::Off
        );
        let demand_auto = auto_default.host_demand(false, false);
        assert_eq!(demand_auto.mode, SessionParkMode::Auto);
        assert!(demand_auto.replaces_legacy_prefix_store);
        assert!(demand_auto.auto_fallback_eligible());
        assert_eq!(demand_auto.activation_label(), "qualified-default");
        assert_eq!(demand_auto.gdn_budget_bytes, 0);
        assert_eq!(
            demand_auto.staging_bytes,
            (DEFAULT_STAGING_SLOT_BYTES as u64) * 2
        );
        assert_eq!(
            demand_auto.total_host_bytes,
            demand_auto.park_budget_bytes + demand_auto.staging_bytes
        );

        let demand_off = pre_ampere_default.host_demand(false, true);
        assert_eq!(demand_off.mode, SessionParkMode::Off);
        assert!(!demand_off.replaces_legacy_prefix_store);
        assert!(!demand_off.auto_fallback_eligible());
        assert_eq!(demand_off.activation_label(), "explicit-env");
        assert_eq!(demand_off.total_host_bytes, 0);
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .unwrap();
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .unwrap();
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

        // Another slot owns the same full blocks but a different continuation.
        let mut sibling = key.clone();
        *sibling.last_mut().unwrap() = 999;
        tel.set_save_hint(SaveHint::DeferBlocks { slot_id: 78 });
        assert!(
            store
                .save_anchor_with_blocks(
                    &sibling,
                    AnchorKind::TurnPreThink,
                    &cancel,
                    |_, _| panic!("deferred blocks must stay on device"),
                    || Ok(Some((
                        vec![vec![0x99; 16]],
                        GdnSnapshot { buffers: vec![] }
                    ))),
                )
                .unwrap()
        );
        assert_eq!(tel.max_vram_owned_blocks(78), Some(2));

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
        assert_eq!(tel.max_vram_owned_blocks(78), Some(2));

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
        // 1. Raon single-plane MLA geometry does not match the hybrid DeltaNet+GQA(16/2,256) predicate.
        assert!(!auto_park_qualified_geometry((18, 7), (16, 1, 576)));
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
        let mut store = SessionParkStore::new_host_with_planes(
            cfg,
            ns,
            ident,
            7,
            18,
            RecurrentKind::DeltaNet,
            1,
            576,
            false,
            true,
        )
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
            nvme_dir: Some(spill_dir.path().join("spill")),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::from_loop_step_config(&ctx, &spec, true, cfg.clone()).unwrap();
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

        // 6. Cross-tenant isolation across pipelined async and synchronous LoopStep restore and
        //    PostDecode subsumption: Tenant B must never restore or evict Tenant A's anchor.
        let tenant_spill_dir = tempfile::tempdir().unwrap();
        let tenant_cfg = SessionParkConfig {
            nvme_dir: Some(tenant_spill_dir.path().join("spill")),
            ..cfg
        };
        let tenant_base = CausalNamespaceSpec {
            model_digest: [0x41u8; 32],
            tokenizer_digest: [0x42u8; 32],
            adapter_digest: [0x43u8; 32],
            rope_and_layout_digest: [0x44u8; 32],
            tenant_scope: [0u8; 32],
        };
        let mut tenant_store =
            SessionParkStore::from_loop_step_config(&ctx, &spec, true, tenant_cfg)
                .unwrap()
                .with_namespace_spec(tenant_base);
        tenant_store.set_tenant_scope(Some("tenant:alpha"));
        assert!(
            tenant_store
                .save_loop_step_anchor(&ctx, &stream, &state, &key, AnchorKind::PostDecode, &cancel)
                .unwrap()
        );
        // Pipelined async restore under Tenant B must miss (return 0) and leave state untouched.
        tenant_store.set_tenant_scope(Some("tenant:beta"));
        let tenant_b_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let sentinel_k = vec![0x5Au8; plane];
        rw.write_device_chunked(
            &ctx,
            &stream,
            tenant_b_state.key_buffer(0).unwrap(),
            0,
            &sentinel_k,
        )
        .unwrap();
        assert!(
            tenant_store.staging.is_some(),
            "pipelined async staging must be active for Tenant B isolation check"
        );
        let beta_async = tenant_store
            .restore_loop_step_anchor(&ctx, &stream, &tenant_b_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            beta_async, 0,
            "Tenant B must not restore Tenant A's anchor through pipelined restore_loop_step_anchor"
        );
        assert_eq!(
            rw.read_device_chunked(
                &ctx,
                &stream,
                tenant_b_state.key_buffer(0).unwrap(),
                0,
                plane,
                &cancel
            )
            .unwrap()
            .unwrap(),
            sentinel_k,
            "Tenant B device KV buffer must remain untouched after cross-tenant restore miss"
        );
        // Synchronous fallback restore under Tenant B must also miss (return 0).
        let saved_t_staging = tenant_store.staging.take();
        let beta_sync = tenant_store
            .restore_loop_step_anchor(&ctx, &stream, &tenant_b_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            beta_sync, 0,
            "Tenant B must not restore Tenant A's anchor through sync fallback restore"
        );
        tenant_store.staging = saved_t_staging;
        // Tenant B saving a longer PostDecode sharing Tenant A's prefix must NOT subsume Tenant A.
        let mut beta_longer_key = key.clone();
        beta_longer_key.extend(5000..5004);
        assert!(
            tenant_store
                .save_loop_step_anchor(
                    &ctx,
                    &stream,
                    &state,
                    &beta_longer_key,
                    AnchorKind::PostDecode,
                    &cancel,
                )
                .unwrap()
        );
        assert_eq!(
            tenant_store.anchors().len(),
            2,
            "Tenant B PostDecode subsumption must not evict Tenant A's shorter anchor"
        );
        // Tenant A must still restore its own anchor cleanly.
        tenant_store.set_tenant_scope(Some("tenant:alpha"));
        let alpha_state = State::from_layout(&OnDevice(&ctx), &state_layout).unwrap();
        let alpha_restored = tenant_store
            .restore_loop_step_anchor(&ctx, &stream, &alpha_state, &probe, probe.len() - 1)
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(alpha_restored, key.len());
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
                RecurrentKind::DeltaNet,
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
                RecurrentKind::DeltaNet,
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
            RecurrentKind::DeltaNet,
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
        assert_eq!(store.longest_match_len(&key, key.len()), 0);
        assert_eq!(store.longest_match_len_exact(&key, key.len()), key.len());
        assert!(
            store
                .telemetry_arc()
                .best_anchor_meta(&key, key.len())
                .is_none()
        );
        assert_eq!(
            store
                .telemetry_arc()
                .best_anchor_meta_exact(&key, key.len())
                .map(|a| a.key.len()),
            Some(key.len())
        );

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
            RecurrentKind::DeltaNet,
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
        let mut store = SessionParkStore::new_host_with_planes(
            cfg,
            ns,
            ident,
            7,
            18,
            RecurrentKind::DeltaNet,
            1,
            576,
            false,
            true,
        )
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
        let global_row_bytes = row_bytes / 2;
        let block_tokens = 128usize;
        let full_block_bytes = block_tokens * global_row_bytes * 2;
        let window_rows = 64usize;
        // Inkling-style heterogeneous visit layout: Global(0), Local(1), Global(2), Local(3) + ConvOnly.
        let visit_meta = vec![
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes: global_row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes: global_row_bytes,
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
                    anchor.local_window_kv.as_ref(),
                    [local_290_a.clone(), local_290_b.clone()].as_slice()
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
                    anchor.local_window_kv.as_ref(),
                    [local_40_a.clone(), local_40_b.clone()].as_slice()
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
                    budget_bytes: 0,
                    budget_state: SlotBudgetState::None,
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
        // The ceiling of the range prints the sentinel as `unbounded`, a finite limit as its number.
        let range_error = |max_limit: usize| match parse_pool_preference(
            "FIFI_RAON_POOLED_SESSIONS",
            None,
            "FIFI_RAON_MAX_SEQS",
            Some("0"),
            4,
            max_limit,
        ) {
            Err(EngError::BadRequest(message)) => message,
            other => panic!("expected a BadRequest, got {other:?}"),
        };
        assert_eq!(
            range_error(usize::MAX),
            "FIFI_RAON_MAX_SEQS=0 must be in 1..=unbounded"
        );
        assert_eq!(range_error(16), "FIFI_RAON_MAX_SEQS=0 must be in 1..=16");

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
        let mut store = SessionParkStore::new_host_with_planes(
            cfg,
            ns,
            ident,
            1,
            1,
            RecurrentKind::DeltaNet,
            1,
            576,
            false,
            true,
        )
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
        let mut store = SessionParkStore::new_host_with_planes(
            cfg,
            ns,
            ident,
            1,
            1,
            RecurrentKind::DeltaNet,
            1,
            576,
            false,
            true,
        )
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
                RecurrentKind::DeltaNet,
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
        let mut store = SessionParkStore::new_host(
            cfg,
            ns_alpha,
            ident,
            1,
            1,
            RecurrentKind::DeltaNet,
            2,
            32,
            true,
        )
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
        let payloads: Vec<Vec<u8>> = blocks
            .into_iter()
            .map(|(_, data, _)| data.to_vec())
            .collect();
        assert_eq!(payloads, vec![vec![0x33u8; blk_bytes]]);
    }

    #[test]
    fn post_decode_subsumption_and_loop_step_anchor_selection_isolate_namespaces() {
        let (_base_ns, ident) = test_ns_and_ident();
        let base_spec = CausalNamespaceSpec {
            model_digest: [0x21u8; 32],
            tokenizer_digest: [0x22u8; 32],
            adapter_digest: [0x23u8; 32],
            rope_and_layout_digest: ident.cache_config,
            tenant_scope: [0u8; 32],
        };
        let ns_alpha =
            CausalChunkNamespace::from_spec(&base_spec.with_tenant_scope("tenant:alpha"));
        let blk_bytes = 256usize;
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024,
            park_budget_bytes: 16 * (blk_bytes as u64 + 64),
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(
            cfg,
            ns_alpha,
            ident,
            1,
            1,
            RecurrentKind::DeltaNet,
            2,
            32,
            true,
        )
        .expect("store")
        .with_namespace_spec(base_spec);
        let cancel = AtomicBool::new(false);
        let short_key: Vec<u32> = (1..=129).collect();
        let medium_key: Vec<u32> = (1..=257).collect();
        let long_key: Vec<u32> = (1..=320).collect();
        let probe: Vec<u32> = (1..=350).collect();

        // 1. Tenant Alpha saves a shorter PostDecode anchor.
        store.set_tenant_scope(Some("tenant:alpha"));
        assert!(
            store
                .save_anchor_with_blocks(
                    &short_key,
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
        assert_eq!(store.anchors().len(), 1);

        // 2. Tenant Beta saves a longer PostDecode anchor sharing Alpha's prefix.
        //    PostDecode subsumption must be scoped to Beta's namespace and keep Alpha's anchor.
        store.set_tenant_scope(Some("tenant:beta"));
        assert_eq!(
            store.find_best_matching_anchor_idx(&probe, probe.len() - 1),
            None,
            "shared anchor selector used by restore_loop_step_anchor must miss across tenants"
        );
        assert!(
            store
                .save_anchor_with_blocks(
                    &medium_key,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(Some(vec![0x22u8; blk_bytes])),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: vec![vec![0x23u8; 256]],
                        },
                    ))),
                )
                .unwrap()
        );
        assert_eq!(
            store.anchors().len(),
            2,
            "Tenant B PostDecode subsumption must not evict Tenant A's anchor"
        );
        let beta_idx = store
            .find_best_matching_anchor_idx(&probe, probe.len() - 1)
            .expect("Tenant B anchor hit");
        assert_eq!(
            store.anchors()[beta_idx].key.as_ref(),
            medium_key.as_slice()
        );

        // 3. Tenant Gamma sees neither Alpha's nor Beta's anchor.
        store.set_tenant_scope(Some("tenant:gamma"));
        assert_eq!(
            store.find_best_matching_anchor_idx(&probe, probe.len() - 1),
            None
        );

        // 4. Tenant Alpha still hits its original anchor, and saving a longer Alpha PostDecode
        //    subsumes ONLY Alpha's shorter anchor while leaving Beta's intact.
        store.set_tenant_scope(Some("tenant:alpha"));
        let alpha_idx = store
            .find_best_matching_anchor_idx(&probe, probe.len() - 1)
            .expect("Tenant A anchor must survive Tenant B subsumption");
        assert_eq!(
            store.anchors()[alpha_idx].key.as_ref(),
            short_key.as_slice()
        );
        assert!(
            store
                .save_anchor_with_blocks(
                    &long_key,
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
        assert_eq!(
            store.anchors().len(),
            2,
            "same-tenant PostDecode subsumption must replace only Alpha's own shorter anchor"
        );
        let alpha_idx2 = store
            .find_best_matching_anchor_idx(&probe, probe.len() - 1)
            .expect("Tenant A updated anchor hit");
        assert_eq!(
            store.anchors()[alpha_idx2].key.as_ref(),
            long_key.as_slice()
        );
        store.set_tenant_scope(Some("tenant:beta"));
        let beta_idx2 = store
            .find_best_matching_anchor_idx(&probe, probe.len() - 1)
            .expect("Tenant B anchor must survive Tenant A subsumption");
        assert_eq!(
            store.anchors()[beta_idx2].key.as_ref(),
            medium_key.as_slice()
        );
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
            SessionParkStore::new_host(
                cfg,
                ns,
                ident.clone(),
                1,
                1,
                RecurrentKind::DeltaNet,
                2,
                8,
                false,
            )
            .unwrap()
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
            store.attach_shared_disk_budget(Arc::clone(&budget));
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
            let sd_pre = snap.shared_disk;
            assert!(
                sd_pre.honeycomb_used_bytes + sd_pre.honeycomb_in_flight_bytes
                    >= block_bytes as u64,
                "shared budget must account spilled block either in-flight or committed: {sd_pre:?}"
            );
            store.nvme_mut().unwrap().flush();
            store.sync_tier_gauges();
            let sd = store.telemetry.snapshot().shared_disk;
            assert_eq!(sd.total_quota_bytes, 64 * 1024);
            assert_eq!(sd.kv_disk_quota_bytes, 32 * 1024);
            assert_eq!(sd.honeycomb_quota_bytes, 32 * 1024);
            assert_eq!(sd.honeycomb_in_flight_bytes, 0);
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
            store.attach_shared_disk_budget(Arc::clone(&budget));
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
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(&hc_dir)
                .unwrap();
        }
        #[cfg(not(unix))]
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
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 8, false)
                .unwrap();
        store.attach_shared_disk_budget(Arc::clone(&budget));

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
                    got = blocks[0].1.to_vec();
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
                RecurrentKind::DeltaNet,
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

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_mixed_global_and_local_window_device_roundtrip_capacity_change_and_nvme_heal() {
        const TEST: &str = "family::session_park::tests::cuda_mixed_global_and_local_window_device_roundtrip_capacity_change_and_nvme_heal";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().unwrap();
        let spill_dir = std::env::temp_dir().join(format!(
            "fifi-mixed-dev-park-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&spill_dir);

        let block_tokens = 128usize;
        let heads_kv = 2usize;
        let codes_row = heads_kv * 128;
        let scales_row = heads_kv * 8;
        let layout = DeviceRingPlaneLayout::SplitInt8 {
            codes_row_bytes: codes_row,
            scales_row_bytes: scales_row,
        };
        let window_rows = 8usize;
        let cap_small = 300usize;
        let cap_large = 512usize;

        let visit_meta = vec![
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes: layout.row_bytes(),
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes: layout.row_bytes(),
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes: layout.row_bytes(),
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes: layout.row_bytes(),
            },
        ];
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            block_tokens,
            staging_slot_bytes: 32 * 1024,
            park_budget_bytes: 80 * 1024, // holds 1 Global block in RAM so block 0 spills to NVMe on block 1
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(64 << 20),
            ..SessionParkConfig::default()
        };
        let text_ident = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [11u8; 32],
            tokenizer_config_json: [22u8; 32],
            chat_template_jinja: [33u8; 32],
            generation_config_json: [44u8; 32],
        };
        let mut store = SessionParkStore::from_mixed_device_config(
            &ctx,
            "inkling2-test",
            "deadbeef",
            &text_ident,
            "test-path",
            visit_meta,
            RecurrentKind::ConvOnly,
            layout,
            "q8",
            cfg,
        )
        .unwrap();
        assert!(store.has_nvme());

        let alloc_ring = |cap: usize| -> (DeviceBuffer, usize) {
            let plane_bytes = cap * (codes_row + scales_row);
            (ctx.allocate(plane_bytes * 2).unwrap(), plane_bytes)
        };
        let write_row_split =
            |buf: &DeviceBuffer, plane_base: usize, cap: usize, phys_row: usize, tag: u8| {
                let codes = vec![tag; codes_row];
                let scales = vec![tag.wrapping_add(0x55); scales_row];
                buf.write_at(&stream, plane_base + phys_row * codes_row, &codes)
                    .unwrap();
                buf.write_at(
                    &stream,
                    plane_base + cap * codes_row + phys_row * scales_row,
                    &scales,
                )
                .unwrap();
            };
        let read_row_split = |buf: &DeviceBuffer,
                              plane_base: usize,
                              cap: usize,
                              phys_row: usize|
         -> (Vec<u8>, Vec<u8>) {
            let mut codes = vec![0u8; codes_row];
            let mut scales = vec![0u8; scales_row];
            buf.read_at(&stream, plane_base + phys_row * codes_row, &mut codes)
                .unwrap();
            buf.read_at(
                &stream,
                plane_base + cap * codes_row + phys_row * scales_row,
                &mut scales,
            )
            .unwrap();
            (codes, scales)
        };

        let (g0_small, g0_pb) = alloc_ring(cap_small);
        let (l1_buf, l1_pb) = alloc_ring(window_rows);
        let (g2_small, g2_pb) = alloc_ring(cap_small);
        let (l3_buf, l3_pb) = alloc_ring(window_rows);

        // 1) Save a short Root anchor at fed = 19 (0 full blocks, wrapped local window).
        let fed_root = 19usize;
        for r in 0..fed_root {
            let ktag = (r as u8).wrapping_mul(3).wrapping_add(1);
            let vtag = (r as u8).wrapping_mul(5).wrapping_add(2);
            write_row_split(&g0_small, 0, cap_small, r, ktag);
            write_row_split(&g0_small, g0_pb, cap_small, r, vtag);
            write_row_split(&l1_buf, 0, window_rows, r % window_rows, ktag ^ 0x11);
            write_row_split(&l1_buf, l1_pb, window_rows, r % window_rows, vtag ^ 0x11);
            write_row_split(&g2_small, 0, cap_small, r, ktag ^ 0x22);
            write_row_split(&g2_small, g2_pb, cap_small, r, vtag ^ 0x22);
            write_row_split(&l3_buf, 0, window_rows, r % window_rows, ktag ^ 0x33);
            write_row_split(&l3_buf, l3_pb, window_rows, r % window_rows, vtag ^ 0x33);
        }
        let visits_small = [
            DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: &g0_small,
                k_base: 0,
                v_base: g0_pb,
                capacity: cap_small,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                buf: &l1_buf,
                k_base: 0,
                v_base: l1_pb,
                capacity: window_rows,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: &g2_small,
                k_base: 0,
                v_base: g2_pb,
                capacity: cap_small,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                buf: &l3_buf,
                k_base: 0,
                v_base: l3_pb,
                capacity: window_rows,
                layout,
            },
        ];
        let key_root: Vec<u32> = (100..=(100 + fed_root as u32)).collect();
        let conv_root = b"FCNV-root-conv-bytes".to_vec();
        let cancel = AtomicBool::new(false);
        assert!(
            store
                .save_mixed_device_anchor(
                    &ctx,
                    &stream,
                    &visits_small,
                    &key_root,
                    AnchorKind::Root,
                    conv_root.clone(),
                    &cancel,
                )
                .unwrap()
        );

        // 2) Extend to fed = 267 (2 full 128-tok blocks with block 0 spilled to NVMe + 11 tail rows + wrapped local ring).
        let fed_tip = 267usize;
        for r in fed_root..fed_tip {
            let ktag = (r as u8).wrapping_mul(3).wrapping_add(1);
            let vtag = (r as u8).wrapping_mul(5).wrapping_add(2);
            write_row_split(&g0_small, 0, cap_small, r, ktag);
            write_row_split(&g0_small, g0_pb, cap_small, r, vtag);
            write_row_split(&l1_buf, 0, window_rows, r % window_rows, ktag ^ 0x11);
            write_row_split(&l1_buf, l1_pb, window_rows, r % window_rows, vtag ^ 0x11);
            write_row_split(&g2_small, 0, cap_small, r, ktag ^ 0x22);
            write_row_split(&g2_small, g2_pb, cap_small, r, vtag ^ 0x22);
            write_row_split(&l3_buf, 0, window_rows, r % window_rows, ktag ^ 0x33);
            write_row_split(&l3_buf, l3_pb, window_rows, r % window_rows, vtag ^ 0x33);
        }
        let key_tip: Vec<u32> = (100..=(100 + fed_tip as u32)).collect();
        let conv_tip = b"FCNV-tip-conv-bytes-139".to_vec();
        assert!(
            store
                .save_mixed_device_anchor(
                    &ctx,
                    &stream,
                    &visits_small,
                    &key_tip,
                    AnchorKind::TurnPreThink,
                    conv_tip.clone(),
                    &cancel,
                )
                .unwrap()
        );
        store.nvme.as_mut().unwrap().flush();

        // 3) Restore into fresh Global buffers with larger capacity (512 vs 256, simulating
        //    ProgressiveGlobalKv growth!) and freshly zeroed LocalWindow rings.
        let (g0_large, g0_lpb) = alloc_ring(cap_large);
        let (l1_dst, l1_dpb) = alloc_ring(window_rows);
        let (g2_large, g2_lpb) = alloc_ring(cap_large);
        let (l3_dst, l3_dpb) = alloc_ring(window_rows);
        let visits_large = [
            DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: &g0_large,
                k_base: 0,
                v_base: g0_lpb,
                capacity: cap_large,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                buf: &l1_dst,
                k_base: 0,
                v_base: l1_dpb,
                capacity: window_rows,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: &g2_large,
                k_base: 0,
                v_base: g2_lpb,
                capacity: cap_large,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                buf: &l3_dst,
                k_base: 0,
                v_base: l3_dpb,
                capacity: window_rows,
                layout,
            },
        ];
        let mut prompt = key_tip.clone();
        prompt.push(9999);
        assert_eq!(
            store.longest_mixed_anchor_len(&prompt, cap_large),
            Some(key_tip.len())
        );
        let (restored_len, restored_conv) = store
            .restore_mixed_device_anchor(&ctx, &stream, &visits_large, &prompt, cap_large)
            .unwrap()
            .expect("should restore tip from NVMe");
        assert_eq!(restored_len, key_tip.len());
        assert_eq!(restored_conv, conv_tip);
        assert_eq!(
            store.prefix_report().tier.source,
            crate::sched::job::PrefixSource::Disk
        );

        // Verify every single Global row (codes + scales at NEW capacity=512 scales_base!).
        for r in 0..fed_tip {
            let ktag = (r as u8).wrapping_mul(3).wrapping_add(1);
            let vtag = (r as u8).wrapping_mul(5).wrapping_add(2);
            assert_eq!(
                read_row_split(&g0_large, 0, cap_large, r),
                (
                    vec![ktag; codes_row],
                    vec![ktag.wrapping_add(0x55); scales_row]
                ),
                "g0 K row {r}"
            );
            assert_eq!(
                read_row_split(&g0_large, g0_lpb, cap_large, r),
                (
                    vec![vtag; codes_row],
                    vec![vtag.wrapping_add(0x55); scales_row]
                ),
                "g0 V row {r}"
            );
            assert_eq!(
                read_row_split(&g2_large, 0, cap_large, r),
                (
                    vec![ktag ^ 0x22; codes_row],
                    vec![(ktag ^ 0x22).wrapping_add(0x55); scales_row]
                ),
                "g2 K row {r}"
            );
            assert_eq!(
                read_row_split(&g2_large, g2_lpb, cap_large, r),
                (
                    vec![vtag ^ 0x22; codes_row],
                    vec![(vtag ^ 0x22).wrapping_add(0x55); scales_row]
                ),
                "g2 V row {r}"
            );
        }
        // Verify every live LocalWindow modular-ring row landed at exact physical slot `r % 8`.
        for r in (fed_tip - window_rows)..fed_tip {
            let ktag = (r as u8).wrapping_mul(3).wrapping_add(1);
            let vtag = (r as u8).wrapping_mul(5).wrapping_add(2);
            let phys = r % window_rows;
            assert_eq!(
                read_row_split(&l1_dst, 0, window_rows, phys),
                (
                    vec![ktag ^ 0x11; codes_row],
                    vec![(ktag ^ 0x11).wrapping_add(0x55); scales_row]
                ),
                "l1 K logical {r} -> phys {phys}"
            );
            assert_eq!(
                read_row_split(&l3_dst, l3_dpb, window_rows, phys),
                (
                    vec![vtag ^ 0x33; codes_row],
                    vec![(vtag ^ 0x33).wrapping_add(0x55); scales_row]
                ),
                "l3 V logical {r} -> phys {phys}"
            );
        }

        // 4) Corrupt NVMe spill file and verify SHA-256 catches corruption, evicts the corrupt
        //    267-tok tip, and heals cleanly by falling back to the intact 19-tok Root anchor!
        {
            use std::io::{Seek, SeekFrom, Write};
            let spill_path = std::fs::read_dir(&spill_dir)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("fifi-session-park-"))
                })
                .expect("expected fifi-session-park-*.slab under spill_dir");
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&spill_path)
                .unwrap();
            f.seek(SeekFrom::Start(64)).unwrap();
            f.write_all(&[0xFF, 0x00, 0xAA, 0x55]).unwrap();
            f.sync_all().unwrap();
        }
        let (fallback_len, fallback_conv) = store
            .restore_mixed_device_anchor(&ctx, &stream, &visits_large, &prompt, cap_large)
            .unwrap()
            .expect("should heal corrupt tip and fall back to intact root");
        assert_eq!(fallback_len, key_root.len());
        assert_eq!(fallback_conv, conv_root);
        for r in (fed_root - window_rows)..fed_root {
            let ktag = (r as u8).wrapping_mul(3).wrapping_add(1);
            let phys = r % window_rows;
            assert_eq!(
                read_row_split(&l1_dst, 0, window_rows, phys),
                (
                    vec![ktag ^ 0x11; codes_row],
                    vec![(ktag ^ 0x11).wrapping_add(0x55); scales_row]
                ),
                "fallback root l1 K logical {r} -> phys {phys}"
            );
        }

        store.clear_all_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_mixed_mla_latent_single_plane_and_exact_capacity_anchor_roundtrip() {
        const TEST: &str = "family::session_park::tests::cuda_mixed_mla_latent_single_plane_and_exact_capacity_anchor_roundtrip";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().unwrap();
        let spill_dir = temp_nvme_dir("mixed_mla_exact_cap");
        let block_tokens = 2usize;
        let mla_row = 64usize; // single-plane MLA latent row = 64 B -> 128 B/block
        let row_bytes = 128usize; // two-plane Global row = 128 B -> 512 B/block
        let cap = 4usize;
        let window_rows = 3usize;
        let mla_layout = DeviceRingPlaneLayout::Contiguous { row_bytes: mla_row };
        let layout = DeviceRingPlaneLayout::Contiguous { row_bytes };
        // Place smaller MlaLatent FIRST and wider two-plane Global LAST to verify order-independent sizing.
        let visit_meta = vec![
            AttentionVisitMeta {
                kind: AttentionVisitKind::MlaLatent,
                row_bytes: mla_row,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                row_bytes,
            },
            AttentionVisitMeta {
                kind: AttentionVisitKind::Global,
                row_bytes,
            },
        ];
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            block_tokens,
            staging_slot_bytes: 4096,
            // Holds 1 Global (645 B) + 1 MLA (261 B) = 906 B in RAM; saving 2 blocks/visit (1812 B)
            // forces block 0 to spill cleanly to NVMe!
            park_budget_bytes: 1024,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(1 << 20),
            ..SessionParkConfig::default()
        };
        let text_ident = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let mut store = SessionParkStore::from_mixed_device_config(
            &ctx,
            "raon-mla-test",
            "feedface",
            &text_ident,
            "mla-f16",
            visit_meta,
            RecurrentKind::ConvOnly,
            mla_layout,
            "f16",
            cfg,
        )
        .unwrap();
        assert_eq!(store.full_block_bytes(), block_tokens * row_bytes * 2);

        let mla_plane_bytes = cap * mla_row;
        let plane_bytes = cap * row_bytes;
        // MlaLatent allocates strictly ONE plane (`mla_plane_bytes`), so reading `v_base` as a 2nd plane
        // would overrun `mla_buf`.
        let mla_buf = ctx.allocate(mla_plane_bytes).unwrap();
        let l_buf = ctx.allocate(window_rows * row_bytes * 2).unwrap();
        let g_buf = ctx.allocate(plane_bytes * 2).unwrap();

        // Populate fed = cap = 4 rows (`key.len() == 5`, testing exact capacity boundary).
        let fed = cap;
        let expected_conv = vec![0x5Au8; 64];
        for r in 0..fed {
            let tag = 0x20u8.wrapping_add(r as u8);
            mla_buf
                .write_at(&stream, r * mla_row, &vec![tag ^ 0x77; mla_row])
                .unwrap();
            let phys = r % window_rows;
            l_buf
                .write_at(&stream, phys * row_bytes, &vec![tag ^ 0x11; row_bytes])
                .unwrap();
            l_buf
                .write_at(
                    &stream,
                    window_rows * row_bytes + phys * row_bytes,
                    &vec![tag ^ 0x22; row_bytes],
                )
                .unwrap();
            g_buf
                .write_at(&stream, r * row_bytes, &vec![tag; row_bytes])
                .unwrap();
            g_buf
                .write_at(
                    &stream,
                    plane_bytes + r * row_bytes,
                    &vec![tag ^ 0x40; row_bytes],
                )
                .unwrap();
        }

        let visits = vec![
            DeviceRingVisit {
                kind: AttentionVisitKind::MlaLatent,
                buf: &mla_buf,
                k_base: 0,
                v_base: mla_plane_bytes, // intentionally unallocated if treated as two-plane!
                capacity: cap,
                layout: mla_layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::LocalWindow { window_rows },
                buf: &l_buf,
                k_base: 0,
                v_base: window_rows * row_bytes,
                capacity: window_rows,
                layout,
            },
            DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: &g_buf,
                k_base: 0,
                v_base: plane_bytes,
                capacity: cap,
                layout,
            },
        ];
        // key.len() == cap + 1 = 5 (fed == 4 == cap).
        let exact_cap_key: Vec<u32> = (10..15).collect();
        let prompt: Vec<u32> = (10..17).collect();
        let cancel = AtomicBool::new(false);
        assert!(
            store
                .save_mixed_device_anchor(
                    &ctx,
                    &stream,
                    &visits,
                    &exact_cap_key,
                    AnchorKind::PostDecode,
                    expected_conv.clone(),
                    &cancel,
                )
                .unwrap()
        );
        // Zero all device planes before restore.
        mla_buf
            .write_at(&stream, 0, &vec![0u8; mla_plane_bytes])
            .unwrap();
        l_buf
            .write_at(&stream, 0, &vec![0u8; window_rows * row_bytes * 2])
            .unwrap();
        g_buf
            .write_at(&stream, 0, &vec![0u8; plane_bytes * 2])
            .unwrap();

        // Limit = usize::MAX verifies overflow-safe `min_global_cap.saturating_add(1)` AND
        // selection of `key.len() == cap + 1` (`fed == cap`)!
        assert_eq!(
            store.longest_mixed_anchor_len(&prompt, usize::MAX),
            Some(exact_cap_key.len())
        );
        let (restored_len, restored_conv) = store
            .restore_mixed_device_anchor(&ctx, &stream, &visits, &prompt, usize::MAX)
            .unwrap()
            .expect("exact-capacity mixed MLA anchor must restore");
        assert_eq!(restored_len, exact_cap_key.len());
        assert_eq!(restored_conv, expected_conv);

        for r in 0..fed {
            let tag = 0x20u8.wrapping_add(r as u8);
            let mut got_gk = vec![0u8; row_bytes];
            let mut got_gv = vec![0u8; row_bytes];
            g_buf.read_at(&stream, r * row_bytes, &mut got_gk).unwrap();
            g_buf
                .read_at(&stream, plane_bytes + r * row_bytes, &mut got_gv)
                .unwrap();
            assert_eq!(got_gk, vec![tag; row_bytes], "global K row {r}");
            assert_eq!(got_gv, vec![tag ^ 0x40; row_bytes], "global V row {r}");
            let mut got_mla = vec![0u8; mla_row];
            mla_buf.read_at(&stream, r * mla_row, &mut got_mla).unwrap();
            assert_eq!(got_mla, vec![tag ^ 0x77; mla_row], "mla row {r}");
        }
        for r in (fed - window_rows)..fed {
            let tag = 0x20u8.wrapping_add(r as u8);
            let phys = r % window_rows;
            let mut got_lk = vec![0u8; row_bytes];
            let mut got_lv = vec![0u8; row_bytes];
            l_buf
                .read_at(&stream, phys * row_bytes, &mut got_lk)
                .unwrap();
            l_buf
                .read_at(
                    &stream,
                    window_rows * row_bytes + phys * row_bytes,
                    &mut got_lv,
                )
                .unwrap();
            assert_eq!(got_lk, vec![tag ^ 0x11; row_bytes], "local K row {r}");
            assert_eq!(got_lv, vec![tag ^ 0x22; row_bytes], "local V row {r}");
        }
        assert!(
            store.telemetry.snapshot().restore_count_nvme >= 1,
            "900 B RAM cap with 2 blocks/visit must spill block 0 to NVMe and restore it"
        );

        store.clear_all_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn freelist_spill_shared_budget_reservations_cancel_fenced_reader_and_corruption_recovery() {
        let dir = temp_nvme_dir("budget_fenced");
        let stride = 1024usize;
        // Total 8192 B shared: 4096 B Honeycomb (4 slots of 1024 B), 4096 B KV disk.
        let budget = SharedDiskBudget::partition(8 * 1024, Some(4 * 1024), true);
        let mut spill = FreelistSpillStore::open(&dir, stride, Some(4 * 1024)).unwrap();
        spill.attach_shared_budget(Arc::clone(&budget));

        let cid = |tag: u8| -> ChunkId {
            let mut id = [0u8; 32];
            id[0] = tag;
            id
        };
        let payload = |tag: u8| -> Vec<u8> { vec![tag; stride] };

        // 1. Injected write failure never leaks in-flight or committed credits.
        spill.set_inject_write_failure(true);
        assert!(spill.enqueue_spill(cid(1), payload(1)).is_err());
        spill.set_inject_write_failure(false);
        let s = budget.snapshot();
        assert_eq!(s.honeycomb_in_flight_bytes, 0);
        assert_eq!(s.honeycomb_used_bytes, 0);

        // 2. Explicit cancellation of an uncommitted spill releases credits cleanly.
        assert!(spill.enqueue_spill(cid(2), payload(2)).is_ok());
        if spill.cancel_inflight(&cid(2)) {
            let s2 = budget.snapshot();
            assert_eq!(s2.honeycomb_in_flight_bytes, 0);
            assert_eq!(s2.honeycomb_used_bytes, 0);
        } else {
            // Fast background writer already committed before cancel_inflight ran; remove cleans up.
            assert!(spill.remove(&cid(2)));
        }

        // 3. Fill all 4 Honeycomb slots (4 * 1024 == 4096) and flush to committed state.
        for i in 10u8..14u8 {
            spill.enqueue_spill(cid(i), payload(i)).unwrap();
        }
        spill.flush();
        let full = budget.snapshot();
        assert_eq!(full.honeycomb_used_bytes, 4096);
        assert_eq!(full.honeycomb_in_flight_bytes, 0);

        // 4. Exhaustion refusal on 5th block while all slots are active/un-evicted.
        assert!(matches!(
            spill.enqueue_spill(cid(14), payload(14)),
            Err(EngError::MemoryPlan(_))
        ));

        // 5. Fence oldest LRU cid(10) and cid(11..14)? First fence ONLY oldest cid(10):
        //    pop_lru_unpinned skips fenced cid(10) and evicts unfenced cid(11).
        let fence10 = spill.acquire_reader_fences(&[cid(10)]);
        assert_eq!(spill.active_reader_count(&cid(10)), 1);
        assert_eq!(budget.snapshot().honeycomb_active_readers, 1);

        // Attempting remove(cid(10)) while fenced must defer rather than dropping under reader.
        assert!(!spill.remove(&cid(10)));
        assert!(spill.contains(&cid(10)));

        let victim = spill.pop_lru_unpinned(|_| false).expect("cid(11) unfenced");
        assert_eq!(victim, cid(11));
        assert!(spill.contains(&cid(10)));
        // Evicting non-trailing cid(11) retains the slab's physical 4096 B footprint until truncated.
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 4096);
        assert!(budget.snapshot().contention_events >= 1);

        // 6. Enqueue cid(14) reusing evicted hole -> zero net physical growth, stays at 4096, and
        //    verifies passive set_honeycomb_state cannot prematurely zero committed credits.
        spill.enqueue_spill(cid(14), payload(14)).unwrap();
        spill.flush();
        budget.set_honeycomb_state(0, 0);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 4096);

        // 7. Fence ALL remaining slots -> pop_lru_unpinned returns None (safe refusal).
        let fence_rest = spill.acquire_reader_fences(&[cid(12), cid(13), cid(14)]);
        assert_eq!(spill.pop_lru_unpinned(|_| false), None);
        drop(fence_rest);
        // Drop fence10 -> deferred remove(cid(10)) drains cleanly on next reclaim/flush (still
        // non-trailing below slots 1..3 so physical slab remains 4096 B).
        drop(fence10);
        spill.flush();
        assert!(!spill.contains(&cid(10)));
        assert_eq!(budget.snapshot().honeycomb_active_readers, 0);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 4096);

        // 8. Corrupt cid(12) on disk: read_verified detects SHA-256 mismatch and purges cid(12);
        //    then removing trailing cid(13) truncates trailing free slots (2 and 3) to 2048 B.
        assert!(spill.corrupt_slot_for_test(&cid(12)));
        let err = spill.read_verified(&cid(12)).unwrap_err();
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(!spill.contains(&cid(12)));
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 4096);
        assert!(spill.remove(&cid(13)));
        assert_eq!(spill.physical_bytes(), 2048);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 2048);

        // 9. Dropping FreelistSpillStore releases remaining committed credits cleanly.
        drop(spill);
        let closed = budget.snapshot();
        assert_eq!(closed.honeycomb_used_bytes, 0);
        assert_eq!(closed.honeycomb_in_flight_bytes, 0);
        assert_eq!(closed.honeycomb_active_readers, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_park_rollback_after_spill_releases_shared_disk_credits() {
        let dir = temp_nvme_dir("rollback_shared");
        let (ns, ident) = test_ns_and_ident();
        let blk_bytes = 2 * 128 * (256 + 16) * 2;
        let budget = SharedDiskBudget::partition((blk_bytes * 4) as u64, None, true);
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024 * 1024,
            park_budget_bytes: (blk_bytes + 256) as u64,
            nvme_dir: Some(dir.clone()),
            nvme_max_bytes: Some(budget.honeycomb_quota_bytes()),
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 256, true)
                .unwrap();
        store.attach_shared_disk_budget(Arc::clone(&budget));
        let cancel = AtomicBool::new(false);

        // Multi-block save spills block 0 to NVMe, then fails mid-save during block 1.
        let k: Vec<u32> = (0..257).collect();
        let err = store
            .save_anchor_with_blocks(
                &k,
                AnchorKind::TurnPreThink,
                &cancel,
                |b, _| {
                    if b == 0 {
                        Ok(Some(vec![9u8; blk_bytes]))
                    } else {
                        Err(EngError::Checkpoint("injected mid-save failure".into()))
                    }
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
            .unwrap_err();
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert_eq!(store.nvme_slot_count(), 0);
        if let Some(nv) = store.nvme_mut() {
            nv.flush();
        }
        let s = budget.snapshot();
        assert_eq!(s.honeycomb_used_bytes, 0);
        assert_eq!(s.honeycomb_in_flight_bytes, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conv_histories_codec_roundtrips_and_rejects_corruption() {
        let mut q0 = std::collections::VecDeque::new();
        q0.push_back(vec![1.25f32, -2.5f32, 3.75f32]);
        q0.push_back(vec![0.0f32, 4.5f32, -0.125f32]);
        let q_empty: std::collections::VecDeque<Vec<f32>> = std::collections::VecDeque::new();
        let mut q1 = std::collections::VecDeque::new();
        q1.push_back(vec![9.0f32, 8.0f32]);
        let visits = [[&q0, &q_empty, &q1, &q0], [&q_empty, &q1, &q0, &q_empty]];
        let encoded = encode_conv_histories(&visits).unwrap();
        let decoded = decode_conv_histories(&encoded, 2).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0][0], q0);
        assert_eq!(decoded[0][1], q_empty);
        assert_eq!(decoded[0][2], q1);
        assert_eq!(decoded[1][1], q1);
        assert!(decode_conv_histories(&encoded, 1).is_err());
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert!(decode_conv_histories(&bad_magic, 2).is_err());
        assert!(decode_conv_histories(&encoded[..encoded.len() - 1], 2).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode_conv_histories(&trailing, 2).is_err());

        // Explicit MLA single-plane visit representation stays distinct from two-plane Global.
        let (ns, ident) = test_ns_and_ident();
        let mla_store = SessionParkStore::new_host_with_planes(
            SessionParkConfig::default(),
            ns,
            ident,
            2,
            0,
            RecurrentKind::None,
            1,
            576,
            false,
            true,
        )
        .unwrap();
        assert!(
            mla_store
                .visit_meta
                .iter()
                .all(|m| m.kind == AttentionVisitKind::MlaLatent)
        );
    }

    #[test]
    fn freelist_spill_dead_process_orphan_sweep_preserves_live_sibling_and_budget() {
        let dir = temp_nvme_dir("dead_proc_sweep");
        let cid = |b: u8| -> ChunkId { [b; 32] };
        let orphan_path = dir.join("fifi-session-park-999999-1.slab");
        std::fs::write(&orphan_path, b"stale-dead-process-slab").unwrap();
        assert!(orphan_path.exists());

        let live_budget = SharedDiskBudget::partition(4 * 1024, Some(4 * 1024), true);
        let mut live_a = FreelistSpillStore::open(&dir, 1024, Some(4 * 1024)).unwrap();
        // Opening live_a under flock directory sweep must remove unlocked dead-process orphan.
        assert!(!orphan_path.exists());
        live_a.attach_shared_budget(Arc::clone(&live_budget));
        live_a.enqueue_spill(cid(1), vec![0xAAu8; 512]).unwrap();
        live_a.flush();

        // Opening sibling process-style store in the same directory must preserve live_a's locked slab
        // while tracking its own independent SharedDiskBudget / slab cleanly.
        let sibling_budget = SharedDiskBudget::partition(4 * 1024, Some(4 * 1024), true);
        let mut live_b = FreelistSpillStore::open(&dir, 1024, Some(4 * 1024)).unwrap();
        live_b.attach_shared_budget(Arc::clone(&sibling_budget));
        live_b.enqueue_spill(cid(2), vec![0xBBu8; 512]).unwrap();
        live_b.flush();

        assert_eq!(
            live_a.read_verified(&cid(1)).unwrap().unwrap(),
            vec![0xAAu8; 512]
        );
        assert_eq!(
            live_b.read_verified(&cid(2)).unwrap().unwrap(),
            vec![0xBBu8; 512]
        );
        assert!(live_b.read_verified(&cid(1)).unwrap().is_none());
        assert_eq!(live_budget.snapshot().honeycomb_used_bytes, 1024);
        assert_eq!(sibling_budget.snapshot().honeycomb_used_bytes, 1024);

        drop(live_a);
        drop(live_b);
        assert_eq!(live_budget.snapshot().honeycomb_used_bytes, 0);
        assert_eq!(sibling_budget.snapshot().honeycomb_used_bytes, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_device_namespace_binds_adapter_digest_length_prefixes_and_filters_preflight_tenant() {
        let tid_a = TokenizerIdentity {
            tokenizer_json: [0x11; 32],
            tokenizer_config_json: [0x22; 32],
            chat_template_jinja: [0x33; 32],
            generation_config_json: [0x44; 32],
        };
        let tid_diff_adapter = TokenizerIdentity {
            chat_template_jinja: [0x99; 32],
            ..tid_a
        };
        let tid_swapped = TokenizerIdentity {
            tokenizer_json: [0x33; 32],
            tokenizer_config_json: [0x44; 32],
            chat_template_jinja: [0x11; 32],
            generation_config_json: [0x22; 32],
        };
        let visit_meta = vec![AttentionVisitMeta {
            kind: AttentionVisitKind::LocalWindow { window_rows: 16 },
            row_bytes: 128,
        }];
        let (ns_a, ident_a, spec_a) = namespace_for_mixed_device(
            "ab",
            "deadbeef",
            &tid_a,
            "c",
            &visit_meta,
            RecurrentKind::ConvOnly,
            "f16",
            4,
            7,
        );
        let (ns_diff_adapter, ident_diff_adapter, _) = namespace_for_mixed_device(
            "ab",
            "deadbeef",
            &tid_diff_adapter,
            "c",
            &visit_meta,
            RecurrentKind::ConvOnly,
            "f16",
            4,
            7,
        );
        let (_ns_swapped, ident_swapped, _) = namespace_for_mixed_device(
            "ab",
            "deadbeef",
            &tid_swapped,
            "c",
            &visit_meta,
            RecurrentKind::ConvOnly,
            "f16",
            4,
            7,
        );
        let (ns_split_collision, ident_split_collision, _) = namespace_for_mixed_device(
            "a",
            "deadbeef",
            &tid_a,
            "bc",
            &visit_meta,
            RecurrentKind::ConvOnly,
            "f16",
            4,
            7,
        );
        assert_ne!(ns_a, ns_diff_adapter);
        assert_ne!(ident_a.template, ident_diff_adapter.template);
        assert_ne!(ident_a.template, ident_swapped.template);
        assert_ne!(ns_a, ns_split_collision);
        assert_ne!(ident_a.cache_config, ident_split_collision.cache_config);

        let mut cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            block_tokens: 4,
            gdn_budget_bytes: 4096,
            park_budget_bytes: 4096,
            ..SessionParkConfig::default()
        };
        cfg.nvme_dir = None;
        let mut store = SessionParkStore::new_host_mixed(
            cfg,
            ns_a,
            ident_a,
            visit_meta,
            0,
            RecurrentKind::ConvOnly,
            1,
            32,
            false,
            false,
            64,
        )
        .expect("mixed host store")
        .with_namespace_spec(spec_a);
        let cancel = AtomicBool::new(false);
        let key = [10u32, 20, 30];
        let prompt = [10u32, 20, 30, 40];

        store.set_tenant_scope(Some("tenant-a"));
        assert!(
            store
                .save_mixed_anchor_with_blocks(
                    &key,
                    AnchorKind::PostDecode,
                    &cancel,
                    |_, _| Ok(None),
                    || Ok(Some((
                        Vec::new(),
                        vec![vec![0xAB; 256]],
                        GdnSnapshot {
                            buffers: vec![vec![0xCD; 64]],
                        },
                    ))),
                )
                .unwrap()
        );
        assert_eq!(store.longest_mixed_anchor_len(&prompt, 8), Some(3));
        store.set_tenant_scope(Some("tenant-b"));
        assert_eq!(store.longest_mixed_anchor_len(&prompt, 8), None);
        store.set_tenant_scope(None);
        assert_eq!(store.longest_mixed_anchor_len(&prompt, 8), None);
        store.set_tenant_scope(Some("tenant-a"));
        assert_eq!(store.longest_mixed_anchor_len(&prompt, 8), Some(3));
    }

    #[test]
    fn freelist_spill_fenced_replacement_retains_credit_and_reports_physical_slab_bytes() {
        let dir = temp_nvme_dir("fenced_replace_phys");
        let stride = 1024usize;
        // Quota 4096 B holds 4 Honeycomb slots.
        let budget = SharedDiskBudget::partition(4 * 1024, Some(4 * 1024), true);
        let mut spill = FreelistSpillStore::open(&dir, stride, Some(4 * 1024)).unwrap();
        spill.attach_shared_budget(Arc::clone(&budget));
        let tel = SessionParkTelemetry::default();
        tel.attach_shared_disk_budget(Arc::clone(&budget));

        let cid = |b: u8| -> ChunkId { [b; 32] };
        spill.enqueue_spill(cid(1), vec![0x11; 512]).unwrap();
        spill.enqueue_spill(cid(2), vec![0x22; 512]).unwrap();
        spill.flush();
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 2048);
        assert_eq!(spill.physical_bytes(), 2048);

        // Acquire active reader fence on cid(1) (slot 0), then replace cid(1) via enqueue_spill
        // with a different length (`640 != 512`) so the same-length fast path is NOT taken.
        let fence = spill.acquire_reader_fences(&[cid(1)]);
        spill.enqueue_spill(cid(1), vec![0x33; 640]).unwrap();
        spill.flush();
        // Old slot 0 is fenced, new slot 2 is live + cid(2) slot 1 is live => 3 * 1024 retained!
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            3072,
            "replacing a fenced spill chunk must retain old slot's committed budget until fence drops"
        );
        drop(fence);
        spill.reclaim_deferred_state();
        // Slot 0 became a non-trailing hole while slot 1 (`cid(2)`) and slot 2 (`cid(1)`) stay live:
        // `.slab` keeps `high_water = 3` (3072 B), so `SharedDiskBudget` retains 3072 B until trailing
        // truncation, preventing another tier from overcommitting the disk quota.
        assert_eq!(spill.physical_bytes(), 3072);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 3072);
        tel.set_storage_gauges(
            0,
            spill.written_entries,
            spill.written_bytes,
            spill.physical_bytes(),
            spill.evicted_entries,
        );
        let snap = tel.snapshot();
        assert_eq!(snap.shared_disk.honeycomb_used_bytes, 3072);
        assert_eq!(snap.nvme_physical_bytes, 3072);

        // Removing cid(1) while fenced queues `deferred_chunk_removals` so a subsequent same-length
        // `enqueue_spill(cid(1), 640 B)` MUST bypass the existing-length hit shortcut, write the
        // fresh payload into hole slot 0, and once the fence drops reclaim trailing slot 2 cleanly!
        let fence2 = spill.acquire_reader_fences(&[cid(1)]);
        assert!(!spill.remove(&cid(1)));
        spill.enqueue_spill(cid(1), vec![0x44; 640]).unwrap();
        spill.flush();
        drop(fence2);
        spill.reclaim_deferred_state();
        let (batch, _) = spill.read_verified_batch(&[(0, cid(1))]).unwrap();
        assert_eq!(batch[0].1, vec![0x44; 640]);
        assert_eq!(spill.physical_bytes(), 2048);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 2048);
        #[cfg(unix)]
        {
            let slab_len = std::fs::metadata(&spill.path).unwrap().len();
            assert_eq!(slab_len, 2048);
        }

        // Removing trailing cid(2) (slot 1) truncates to 1024 B; removing cid(1) (slot 0) truncates to 0 B.
        assert!(spill.remove(&cid(2)));
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 1024);
        assert_eq!(spill.physical_bytes(), 1024);
        assert!(spill.remove(&cid(1)));
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        assert_eq!(spill.physical_bytes(), 0);
        drop(spill);
        let _ = std::fs::remove_dir_all(&dir);

        // Cross-tier admission test with a non-trailing hole on a shared 4096 B pool:
        // Honeycomb writes 3 slots (3072 B), removes non-trailing slot 0 (3072 B stays allocated in `.slab`).
        // KvDisk cannot reserve 2048 B (`3072 + 2048 > 4096`), can reserve 1024 B, and can reserve
        // 2048 B once trailing slots truncate `.slab` back down.
        let dir2 = temp_nvme_dir("cross_tier_hole");
        let cross_budget = SharedDiskBudget::shared_for_test(4 * 1024);
        let mut cross_spill = FreelistSpillStore::open(&dir2, stride, Some(4 * 1024)).unwrap();
        cross_spill.attach_shared_budget(Arc::clone(&cross_budget));
        cross_spill.enqueue_spill(cid(10), vec![0x10; 512]).unwrap();
        cross_spill.enqueue_spill(cid(11), vec![0x11; 512]).unwrap();
        cross_spill.enqueue_spill(cid(12), vec![0x12; 512]).unwrap();
        cross_spill.flush();
        assert!(cross_spill.remove(&cid(10))); // non-trailing slot 0 hole
        assert_eq!(cross_spill.physical_bytes(), 3072);
        assert_eq!(cross_budget.snapshot().honeycomb_used_bytes, 3072);
        assert!(
            matches!(
                cross_budget.try_reserve_write(SharedDiskTier::KvDisk, 2048),
                Err(
                    crate::family::kv_disk::DiskReservationErr::InsufficientHeadroom {
                        requested_bytes: 2048,
                        available_bytes: 1024,
                    }
                )
            ),
            "KvDisk must see retained physical slab hole and reject overcommit"
        );
        let kv_ok = cross_budget
            .try_reserve_write(SharedDiskTier::KvDisk, 1024)
            .expect("1024 fits remaining 4096 - 3072");
        drop(kv_ok);
        assert!(cross_spill.remove(&cid(12))); // trailing slot 2 truncated -> 2048 B
        assert_eq!(cross_spill.physical_bytes(), 2048);
        assert_eq!(cross_budget.snapshot().honeycomb_used_bytes, 2048);
        let kv_after_trunc = cross_budget
            .try_reserve_write(SharedDiskTier::KvDisk, 2048)
            .expect("2048 fits after trailing truncation");
        drop(kv_after_trunc);
        drop(cross_spill);
        assert_eq!(cross_budget.snapshot().honeycomb_used_bytes, 0);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn freelist_spill_reclaim_deferred_batches_lru_and_syncs_once() {
        let dir = temp_nvme_dir("deferred_batch_reclaim");
        let stride = 1024usize;
        let budget = SharedDiskBudget::partition(16 * 1024, Some(16 * 1024), true);
        let mut spill = FreelistSpillStore::open(&dir, stride, Some(16 * 1024)).unwrap();
        spill.attach_shared_budget(Arc::clone(&budget));
        let cid = |b: u8| -> ChunkId { [b; 32] };
        for b in 0u8..12 {
            spill.enqueue_spill(cid(b), vec![b; 512]).unwrap();
        }
        spill.flush();
        assert_eq!(spill.physical_bytes(), 12 * 1024);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 12 * 1024);

        // Fence and defer removal of 10 chunks (> 8 HashSet path), keeping cid(2) and cid(9) live.
        let remove_ids: Vec<ChunkId> = (0u8..12).filter(|&b| b != 2 && b != 9).map(cid).collect();
        let fence = spill.acquire_reader_fences(&remove_ids);
        for id in &remove_ids {
            assert!(!spill.remove(id));
        }
        drop(fence);

        let syncs_before = spill.reclaim_sync_count;
        spill.reclaim_deferred_state();
        assert_eq!(
            spill.reclaim_sync_count - syncs_before,
            1,
            "batched deferred reclaim must sync trailing truncation and budget once"
        );
        assert_eq!(
            spill.lru.iter().copied().collect::<Vec<_>>(),
            vec![cid(2), cid(9)]
        );
        assert_eq!(spill.slots.len(), 2);
        assert_eq!(spill.free_slots.len(), 8);
        assert_eq!(spill.physical_bytes(), 10 * 1024);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 10 * 1024);

        // Trailing cid(9) truncates to slot 2 (3072 B), then cid(2) truncates to 0 B.
        assert!(spill.remove(&cid(9)));
        assert_eq!(spill.physical_bytes(), 3 * 1024);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 3 * 1024);
        assert!(spill.remove(&cid(2)));
        assert_eq!(spill.physical_bytes(), 0);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);
        assert!(spill.lru.is_empty());
        drop(spill);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn heterogeneous_mixed_visit_sizing_and_park_template_identity() {
        // 1. Order-independent spill stride and exact heterogeneous per-visit accounting.
        let mla_small = AttentionVisitMeta {
            kind: AttentionVisitKind::MlaLatent,
            row_bytes: 128,
        };
        let global_wide = AttentionVisitMeta {
            kind: AttentionVisitKind::Global,
            row_bytes: 256,
        };
        let block_tokens = 4usize;
        assert_eq!(mla_small.block_bytes(block_tokens).unwrap(), 512);
        assert_eq!(global_wide.block_bytes(block_tokens).unwrap(), 2048);

        let compute_stride = |visits: &[AttentionVisitMeta]| -> usize {
            visits
                .iter()
                .map(|v| v.block_bytes(block_tokens).unwrap())
                .max()
                .unwrap_or(0)
        };
        let order_a = vec![mla_small, global_wide];
        let order_b = vec![global_wide, mla_small];
        assert_eq!(compute_stride(&order_a), 2048);
        assert_eq!(compute_stride(&order_b), 2048);

        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            block_tokens,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let store_a = SessionParkStore::new_host_mixed(
            cfg.clone(),
            ns,
            ident.clone(),
            order_a,
            0,
            RecurrentKind::ConvOnly,
            1,
            128,
            false,
            false,
            2048,
        )
        .unwrap();
        let store_b = SessionParkStore::new_host_mixed(
            cfg,
            ns,
            ident,
            order_b,
            0,
            RecurrentKind::ConvOnly,
            1,
            128,
            false,
            false,
            2048,
        )
        .unwrap();
        // Order a: slot 0 = 512, slot 1 = 2048; order b: slot 0 = 2048, slot 1 = 512.
        assert_eq!(store_a.chunk_bytes_at(0) + store_a.chunk_bytes_at(1), 2560);
        assert_eq!(store_b.chunk_bytes_at(0) + store_b.chunk_bytes_at(1), 2560);
        assert_eq!(store_a.chunk_bytes_at(0), 512);
        assert_eq!(store_a.chunk_bytes_at(1), 2048);
        assert_eq!(store_b.chunk_bytes_at(0), 2048);
        assert_eq!(store_b.chunk_bytes_at(1), 512);

        // 2. Step-state and LoopStep ParkIdentity::template bind both tokenizer and adapter digests.
        #[cfg(feature = "native-cuda")]
        {
            let tok_a = [0x11; 32];
            let tok_b = [0x22; 32];
            let adp_a = [0x33; 32];
            let adp_b = [0x44; 32];
            let spec_a = StepPlanSpec {
                family: "test-family",
                delta_slots: 0,
                ring_floats: 0,
                record_floats: 0,
                attend_slots: 1,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 64,
                q8_default_on: false,
                kv_pair: None,
                kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
                indexer: None,
                sliding_per_slot: None,
                visit_kv_pairs: None,
                has_sinks: false,
                single_plane_kv: false,
                rope_params: (64, [0; 4], 10_000.0, 1.0, 0),
                model_digest: [0x01; 32],
                tokenizer_digest: tok_a,
                adapter_digest: adp_a,
                rope_digest: [0x02; 32],
                tenant_scope: [0; 32],
                recurrent_kind: crate::family::step::layout::RecurrentKind::DeltaNet,
            };
            let spec_diff_adp = StepPlanSpec {
                adapter_digest: adp_b,
                ..spec_a.clone()
            };
            let spec_diff_tok = StepPlanSpec {
                tokenizer_digest: tok_b,
                ..spec_a.clone()
            };
            let (_, _, id_a) =
                namespace_for_loop_step_with_kind(&spec_a, true, 128, RecurrentKind::DeltaNet);
            let (_, _, id_adp) = namespace_for_loop_step_with_kind(
                &spec_diff_adp,
                true,
                128,
                RecurrentKind::DeltaNet,
            );
            let (_, _, id_tok) = namespace_for_loop_step_with_kind(
                &spec_diff_tok,
                true,
                128,
                RecurrentKind::DeltaNet,
            );
            assert_ne!(id_a.template, id_adp.template);
            assert_ne!(id_a.template, id_tok.template);
        }
    }

    #[test]
    fn honeycomb_env_combined_switch_rollback_and_anchors_only_semantics() {
        let parse = |default_mode: SessionParkMode, park: Option<&str>, anchors: Option<&str>| {
            SessionParkConfig::from_raw_with_options(
                (default_mode, default_mode == SessionParkMode::Auto),
                park,
                anchors,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        };

        // Default-off + unset or 0 disables everything.
        let c_default_off = parse(SessionParkMode::Off, None, None);
        assert!(!c_default_off.any_armed());

        let c_full_rollback_off_unset = parse(SessionParkMode::Auto, Some("off"), None);
        assert!(!c_full_rollback_off_unset.session_park);
        assert!(!c_full_rollback_off_unset.semantic_anchors);
        assert!(!c_full_rollback_off_unset.any_armed());

        let c_full_rollback_off_zero = parse(SessionParkMode::Auto, Some("off"), Some("0"));
        assert!(!c_full_rollback_off_zero.session_park);
        assert!(!c_full_rollback_off_zero.semantic_anchors);
        assert!(!c_full_rollback_off_zero.any_armed());

        // Intentional anchors-only mode: KV session parking off, semantic anchors explicitly 1.
        let c_anchors_only = parse(SessionParkMode::Auto, Some("off"), Some("1"));
        assert!(!c_anchors_only.session_park);
        assert!(c_anchors_only.semantic_anchors);
        assert!(c_anchors_only.any_armed());

        // Parking only: session_park auto, semantic anchors explicitly rolled back to 0.
        let c_park_only = parse(SessionParkMode::Off, Some("auto"), Some("0"));
        assert!(c_park_only.session_park);
        assert!(!c_park_only.semantic_anchors);
        assert!(c_park_only.any_armed());
    }

    #[cfg(unix)]
    #[test]
    fn freelist_spill_worker_cancel_partial_write_and_truncate_unlink_failures_retain_budget() {
        let cid = |b: u8| -> ChunkId { [b; 32] };
        let stride = 1024usize;

        // 1. Mid-write worker cancel race + partial write error retain in-flight/committed credit
        //    until worker exits write_exact_at and physical truncation succeeds.
        let dir1 = temp_nvme_dir("midwrite_cancel_race");
        let budget1 = SharedDiskBudget::shared_for_test(stride as u64);
        let mut spill1 = FreelistSpillStore::open(&dir1, stride, Some(stride as u64)).unwrap();
        spill1.attach_shared_budget(Arc::clone(&budget1));

        let hook = Arc::new((Mutex::new((false, false)), std::sync::Condvar::new()));
        spill1.set_write_pause_hook(Some(Arc::clone(&hook)));
        spill1.set_inject_partial_write_error(true);
        spill1.enqueue_spill(cid(1), vec![0xAB; 512]).unwrap();

        {
            let (lock, cvar) = &*hook;
            let mut st = lock.lock().unwrap();
            while !st.0 {
                st = cvar.wait(st).unwrap();
            }
        }
        // Worker is paused mid-write outside shared lock: calling remove(cid(1)) must NOT drop
        // its reservation prematurely, and a sibling KvDisk write must still be refused!
        assert!(spill1.remove(&cid(1)));
        let mid_snap = budget1.snapshot();
        assert_eq!(
            mid_snap.honeycomb_in_flight_bytes + mid_snap.honeycomb_used_bytes,
            stride as u64,
            "mid-write removal must retain budget until worker stops writing: {mid_snap:?}"
        );
        assert!(
            matches!(
                budget1.try_reserve_write(SharedDiskTier::KvDisk, stride as u64),
                Err(crate::family::kv_disk::DiskReservationErr::InsufficientHeadroom { .. })
            ),
            "another tier must not consume mid-write slot while worker still writes"
        );

        // Allow worker to perform partial write + finish, then flush/reclaim -> now truncates to 0!
        {
            let (lock, cvar) = &*hook;
            let mut st = lock.lock().unwrap();
            st.1 = true;
            cvar.notify_all();
        }
        spill1.set_write_pause_hook(None);
        spill1.flush();
        let reclaimed_snap = budget1.snapshot();
        assert_eq!(reclaimed_snap.honeycomb_in_flight_bytes, 0);
        assert_eq!(reclaimed_snap.honeycomb_used_bytes, 0);

        // Partial write error without concurrent remove must ALSO reclaim once flush drains it.
        spill1.enqueue_spill(cid(2), vec![0xCD; 512]).unwrap();
        spill1.flush();
        let after_partial_fail = budget1.snapshot();
        assert_eq!(after_partial_fail.honeycomb_in_flight_bytes, 0);
        assert_eq!(after_partial_fail.honeycomb_used_bytes, 0);
        drop(spill1);
        let _ = std::fs::remove_dir_all(&dir1);

        // 2. Truncation failure retains physical charge & blocks cross-tier overcommit until recovery.
        let dir2 = temp_nvme_dir("trunc_unlink_fail");
        let budget2 = SharedDiskBudget::shared_for_test(2048);
        let mut spill2 = FreelistSpillStore::open(&dir2, stride, Some(2048)).unwrap();
        spill2.attach_shared_budget(Arc::clone(&budget2));
        spill2.enqueue_spill(cid(3), vec![0x11; 512]).unwrap();
        spill2.flush();
        assert_eq!(budget2.snapshot().honeycomb_used_bytes, 1024);

        spill2.set_inject_truncate_failure(true);
        assert!(spill2.remove(&cid(3)));
        assert_eq!(spill2.physical_bytes(), 1024);
        assert_eq!(budget2.snapshot().honeycomb_used_bytes, 1024);
        assert!(matches!(
            budget2.try_reserve_write(SharedDiskTier::KvDisk, 2048),
            Err(crate::family::kv_disk::DiskReservationErr::InsufficientHeadroom { .. })
        ));

        spill2.set_inject_truncate_failure(false);
        spill2.reclaim_deferred_state();
        assert_eq!(spill2.physical_bytes(), 0);
        assert_eq!(budget2.snapshot().honeycomb_used_bytes, 0);

        // 3. Unlink failure on Drop retains slab file credit on budget until file actually unlinks.
        spill2.enqueue_spill(cid(4), vec![0x22; 512]).unwrap();
        spill2.flush();
        spill2.set_inject_unlink_failure(true);
        let slab_path = spill2.path().to_path_buf();
        drop(spill2);
        assert!(slab_path.exists());
        assert_eq!(
            budget2.snapshot().honeycomb_used_bytes,
            1024,
            "failed Drop unlink must retain slab charge until file disappears"
        );
        let failed_ledger = budget2
            .disk_ledger_snapshot()
            .expect("dir2-backed budget must expose DiskLedger");
        assert_eq!(failed_ledger.scoped_committed_bytes, 1024);
        assert_eq!(failed_ledger.scoped_failed_deletion_bytes, 1024);
        let _ = std::fs::remove_file(&slab_path);
        assert_eq!(
            budget2.snapshot().honeycomb_used_bytes,
            0,
            "a later snapshot releases the failed-unlink charge after cleanup"
        );
        let reconciled_ledger = budget2
            .disk_ledger_snapshot()
            .expect("dir2-backed budget must keep DiskLedger attached");
        assert_eq!(
            reconciled_ledger.scoped_committed_bytes, 0,
            "reconcile_failed_unlinks must clear committed_bytes from DiskLedger"
        );
        assert_eq!(
            reconciled_ledger.scoped_failed_deletion_bytes, 0,
            "reconcile_failed_unlinks must clear failed_deletion_bytes from DiskLedger"
        );
        let restored = budget2
            .try_reserve_write(SharedDiskTier::KvDisk, 2048)
            .expect("the released charge restores cross-tier headroom");
        restored.commit(2048);
        assert_eq!(
            budget2
                .disk_ledger_snapshot()
                .unwrap()
                .scoped_committed_bytes,
            2048,
            "next commit after failed-unlink reconciliation must not double-count released charge"
        );
        budget2.release_committed(SharedDiskTier::KvDisk, 2048);
        drop(budget2);
        let budget3 = SharedDiskBudget::shared_for_test(2048);
        budget3
            .attach_local_storage_backing_if_unset(&dir2, 0)
            .expect("reattach budget3");
        let after_drop = budget3.disk_ledger_snapshot().unwrap();
        assert_eq!(
            (
                after_drop.scoped_committed_bytes,
                after_drop.scoped_failed_deletion_bytes,
                after_drop.scoped_orphaned_bytes
            ),
            (0, 0, 0),
            "clean teardown after failed-unlink reconciliation must leave zero scoped residue or phantom orphans"
        );
        drop(budget3);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn freelist_spill_failed_unlink_is_ledgered_and_retried_on_next_open() {
        let cid = |b: u8| -> ChunkId { [b; 32] };
        let stride = 1024usize;
        let dir = temp_nvme_dir("unlink_ledger");
        let slab_path = {
            let mut spill = FreelistSpillStore::open(&dir, stride, Some(stride as u64)).unwrap();
            spill.enqueue_spill(cid(1), vec![0x11; 512]).unwrap();
            spill.flush();
            spill.set_inject_unlink_failure(true);
            spill.path().to_path_buf()
        };
        assert!(slab_path.exists());
        let ledger = dir.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);
        assert!(ledger.is_file(), "a failed Drop unlink is recorded");
        // A retry that cannot clear the obligation keeps it for a later open, so host load that
        // fails one syscall of the retry moves the unlink to the next open. The test tolerates
        // only that keep, with its error reported. A silent keep fails, and any other reason
        // fails: no second holder of this slab exists, so a live owner is a descriptor regression.
        let mut keeps = Vec::new();
        let mut reclaimed = false;
        for _ in 0..OPENS_THAT_TOLERATE_A_PRESSURE_KEEP {
            let (_store, reported) = open_spill_and_collect_keeps(&dir, stride);
            if !slab_path.exists() {
                reclaimed = true;
                break;
            }
            assert!(
                !reported.is_empty(),
                "the slab survived the retry without a reported reason"
            );
            assert!(
                reported.iter().all(host_load_caused),
                "the slab survived the retry for a reason other than host load: {reported:?}"
            );
            keeps.extend(reported);
        }
        assert!(
            reclaimed,
            "the slab is still present after {OPENS_THAT_TOLERATE_A_PRESSURE_KEEP} opens; kept for {keeps:?}"
        );
        assert!(
            !ledger.exists(),
            "the ledger clears when the obligation is gone"
        );
    }

    /// Opens that may each keep the slab once for host load before the test calls it a defect.
    const OPENS_THAT_TOLERATE_A_PRESSURE_KEEP: usize = 4;

    /// Whether a reported keep came from host load: the retry calls it expected and names the OS
    /// error of the syscall that failed.
    fn host_load_caused(keep: &ReportedKeep) -> bool {
        keep.state == "expected" && keep.error_code.is_some()
    }

    #[cfg(unix)]
    #[test]
    fn freelist_spill_live_owner_defers_the_unlink_to_the_next_open() {
        let cid = |b: u8| -> ChunkId { [b; 32] };
        let stride = 1024usize;
        let dir = temp_nvme_dir("unlink_live_owner");
        let slab_path = {
            let mut spill = FreelistSpillStore::open(&dir, stride, Some(stride as u64)).unwrap();
            spill.enqueue_spill(cid(1), vec![0x11; 512]).unwrap();
            spill.flush();
            spill.set_inject_unlink_failure(true);
            spill.path().to_path_buf()
        };
        let ledger = dir.join(crate::family::kv_disk::SLAB_UNLINK_LEDGER_FILE);
        assert!(ledger.is_file(), "a failed Drop unlink is recorded");
        // A second handle that still holds the slab's lock stands in for a store that is closing.
        let holder = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab_path)
            .unwrap();
        rustix::fs::flock(&holder, rustix::fs::FlockOperation::LockExclusive).unwrap();
        let (_store2, keeps) = open_spill_and_collect_keeps(&dir, stride);
        assert!(
            slab_path.exists(),
            "a slab with a live owner survives the retry"
        );
        assert!(ledger.exists(), "the obligation stays recorded");
        assert_eq!(keeps.len(), 1, "one keep is reported for the slab");
        assert_eq!(keeps[0].reason, "live_owner");
        assert_eq!(keeps[0].state, "expected");
        assert_eq!(
            keeps[0].path,
            slab_path.to_str().unwrap(),
            "the report names the slab"
        );
        drop(holder);
        let (_store3, keeps) = open_spill_and_collect_keeps(&dir, stride);
        assert!(
            keeps.is_empty(),
            "a cleared obligation reports nothing: {keeps:?}"
        );
        assert!(
            !slab_path.exists(),
            "the next open unlinks the released slab"
        );
        assert!(
            !ledger.exists(),
            "the ledger clears when the obligation is gone"
        );
    }

    /// One keep the unlink retry reported during an open.
    #[derive(Debug)]
    struct ReportedKeep {
        path: String,
        reason: String,
        state: String,
        error_code: Option<String>,
    }

    /// Opens one spill store and returns it with every keep the retry reported. The events are
    /// scoped to the calling thread, so they all belong to this open and its directory.
    fn open_spill_and_collect_keeps(
        dir: &Path,
        stride: usize,
    ) -> (FreelistSpillStore, Vec<ReportedKeep>) {
        let (store, events) = crate::trace::capture_thread_events(|| {
            FreelistSpillStore::open(dir, stride, Some(stride as u64)).unwrap()
        });
        let keeps = events
            .iter()
            .filter(|event| event.field("operation") == Some("slab_unlink_retry"))
            .map(|event| ReportedKeep {
                path: event.field("path").unwrap_or("").to_string(),
                reason: event.field("reason").unwrap_or("<no reason>").to_string(),
                state: event.field("state").unwrap_or("<no state>").to_string(),
                error_code: event.field("error_code").map(str::to_string),
            })
            .collect();
        (store, keeps)
    }

    #[test]
    fn estimate_restore_bytes_matches_legacy_f16_q8_and_single_plane_mla_without_double_count() {
        let (ns, ident) = test_ns_and_ident();
        let cancel = AtomicBool::new(false);
        for (q8_kv, single_plane, heads_kv, head_dim) in [
            (false, false, 2usize, 32usize),
            (true, false, 2usize, 64usize),
            (false, true, 1usize, 576usize),
        ] {
            let mut store = SessionParkStore::new_host_with_planes(
                SessionParkConfig {
                    session_park: true,
                    semantic_anchors: true,
                    block_tokens: 128,
                    nvme_dir: None,
                    ..SessionParkConfig::default()
                },
                ns,
                ident.clone(),
                2,
                0,
                RecurrentKind::None,
                heads_kv,
                head_dim,
                q8_kv,
                single_plane,
            )
            .unwrap();
            let blk = store.full_block_bytes();
            let key: Vec<u32> = (1..=129).collect();
            assert!(
                store
                    .save_anchor_with_blocks(
                        &key,
                        AnchorKind::PostDecode,
                        &cancel,
                        |_, _| Ok(Some(vec![0x55; blk])),
                        || Ok(Some((
                            vec![],
                            GdnSnapshot {
                                buffers: Vec::new()
                            }
                        ))),
                    )
                    .unwrap()
            );
            let anchor = &store.anchors[0];
            assert_eq!(anchor.block_chunks.len(), 2);
            let expected = (anchor.block_chunks.len() as u64) * (blk as u64);
            assert_eq!(
                store.estimate_restore_bytes(anchor),
                expected,
                "legacy q8={q8_kv} single_plane={single_plane} must not double-count two-plane blocks"
            );
        }
    }

    #[test]
    fn gpu_cow_policy_tri_state_and_cc_scope() {
        assert!(is_honeycomb_gpu_cow_qualified_cc((8, 6)));
        assert!(is_honeycomb_gpu_cow_qualified_cc((8, 9)));
        assert!(!is_honeycomb_gpu_cow_qualified_cc((7, 2)));
        assert!(!is_honeycomb_gpu_cow_qualified_cc((8, 0)));
        assert!(gpu_cow_armed_from_with_default(None, true).unwrap());
        assert!(!gpu_cow_armed_from_with_default(None, false).unwrap());
        assert!(!gpu_cow_armed_from_with_default(Some("0"), true).unwrap());
        assert!(!gpu_cow_armed_from_with_default(Some("off"), true).unwrap());
        assert!(gpu_cow_armed_from_with_default(Some("1"), false).unwrap());
        assert!(gpu_cow_armed_from_with_default(Some("on"), false).unwrap());
        assert!(gpu_cow_armed_from_with_default(Some("maybe"), true).is_err());
    }

    #[test]
    fn independent_coalesce_structural_capability_and_parking_isolation() {
        use crate::family::kv_disk::RecurrenceDescriptor;
        use crate::family::step::snapshot::{VisitSnapshotShape, WindowSnapshotSpec};

        let q36_shape = SnapshotShape {
            recurrent_kind: Some(StepRecurrentKind::DeltaNet),
            ring: Some(4096),
            record: Some(65536),
            extra_fixed: None,
            visits: vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    k_format: KvFormat::Int8 {
                        group: 32,
                        scale_bytes: 2,
                    },
                    v_format: Some(KvFormat::Int8 {
                        group: 32,
                        scale_bytes: 2,
                    }),
                    window: None,
                    indexer: None,
                };
                10
            ],
            visit_transforms: Vec::new(),
            position_encoding: None,
            recurrence: RecurrenceDescriptor::stock(),
        };
        assert!(auto_coalesce_qualified_step_shape(&q36_shape));

        // Qualified native Hadamard Int8G32 (default on Qwen3.6) qualifies together with unrotated
        // KV, while research Q4 carriers stay independently opt-in.
        let mut hadamard_q36 = q36_shape.clone();
        hadamard_q36.visit_transforms =
            vec![crate::family::kv_format::KvTransformMeta::FWHT_Q8_D256; 10];
        assert!(auto_coalesce_qualified_step_shape(&hadamard_q36));

        let mut research_q4 = q36_shape.clone();
        research_q4.visit_transforms =
            vec![crate::family::kv_format::KvTransformMeta::RESEARCH_Q4_SYM_DH256; 10];
        assert!(!auto_coalesce_qualified_step_shape(&research_q4));

        // F16 two-plane variant also qualifies.
        let mut q36_f16 = q36_shape.clone();
        for v in &mut q36_f16.visits {
            v.k_format = KvFormat::F16;
            v.v_format = Some(KvFormat::F16);
        }
        assert!(auto_coalesce_qualified_step_shape(&q36_f16));

        // Single-plane F16 MLA hybrid DeltaNet (Raon-1 stock single-pass) qualifies.
        let raon_shape = SnapshotShape {
            recurrent_kind: Some(StepRecurrentKind::DeltaNet),
            ring: Some(4096),
            record: Some(65536),
            extra_fixed: None,
            visits: vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 1,
                        head_dim: 576,
                    },
                    k_format: KvFormat::F16,
                    v_format: None,
                    window: None,
                    indexer: None,
                };
                7
            ],
            visit_transforms: Vec::new(),
            position_encoding: None,
            recurrence: RecurrenceDescriptor {
                passes: 1,
                core: (4, 20),
                adapter: String::new(),
            },
        };
        assert!(auto_coalesce_qualified_step_shape(&raon_shape));

        // Looped recurrence stays opt-in.
        let mut looped_raon = raon_shape.clone();
        looped_raon.recurrence.passes = 2;
        assert!(!auto_coalesce_qualified_step_shape(&looped_raon));

        // Unqualified wider GQA (heads_kv=4, e.g. SenseNova) stays opt-in.
        let mut gqa4 = q36_shape.clone();
        for v in &mut gqa4.visits {
            v.row_shape.heads_kv = 4;
        }
        assert!(!auto_coalesce_qualified_step_shape(&gqa4));

        // Pure-attention, sliding-window, and extra-fixed-ring shapes stay opt-in.
        let mut pure_attn = q36_shape.clone();
        pure_attn.recurrent_kind = None;
        pure_attn.ring = None;
        pure_attn.record = None;
        assert!(!auto_coalesce_qualified_step_shape(&pure_attn));

        let mut sliding = q36_shape.clone();
        sliding.visits[0].window = Some(WindowSnapshotSpec {
            window: 512,
            rollback_slack: 0,
        });
        assert!(!auto_coalesce_qualified_step_shape(&sliding));

        let mut extra = q36_shape.clone();
        extra.extra_fixed = Some(1024);
        assert!(!auto_coalesce_qualified_step_shape(&extra));

        // Admission gates: discrete Ampere+, pooled multi-session, hot resident state.
        let base = CoalesceCapabilityInput {
            is_ampere: true,
            is_integrated: false,
            pooled_multi_session: true,
            resident_state_hot: true,
            shape_qualified: true,
        };
        assert!(scoped_auto_coalesce_admitted(base));
        assert!(!scoped_auto_coalesce_admitted(CoalesceCapabilityInput {
            is_ampere: false,
            ..base
        }));
        assert!(!scoped_auto_coalesce_admitted(CoalesceCapabilityInput {
            is_integrated: true,
            ..base
        }));
        assert!(!scoped_auto_coalesce_admitted(CoalesceCapabilityInput {
            pooled_multi_session: false,
            ..base
        }));
        assert!(!scoped_auto_coalesce_admitted(CoalesceCapabilityInput {
            resident_state_hot: false,
            ..base
        }));
        assert!(!scoped_auto_coalesce_admitted(CoalesceCapabilityInput {
            shape_qualified: false,
            ..base
        }));
    }

    #[test]
    fn qwen36_auto_park_reconciles_discrete_and_host_memory_admission() {
        let base = AutoParkAdmissionInput {
            geometry_qualified: true,
            is_ampere: true,
            is_integrated: false,
            pooled_funded: true,
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
        };
        assert_eq!(auto_park_admitted_mode(base), SessionParkMode::Auto);
        // Integrated / unified-memory Ampere+ SoC stays Off by default.
        assert_eq!(
            auto_park_admitted_mode(AutoParkAdmissionInput {
                is_integrated: true,
                ..base
            }),
            SessionParkMode::Off
        );
        // Single-session funded discrete GPU stays Off without needing Raon's 20 GiB VRAM floor.
        assert_eq!(
            auto_park_admitted_mode(AutoParkAdmissionInput {
                pooled_funded: false,
                ..base
            }),
            SessionParkMode::Off
        );
        // Host physical memory below minimum park headroom stays Off to protect the OS floor.
        assert_eq!(
            auto_park_admitted_mode(AutoParkAdmissionInput {
                host_budget_bytes: Some(MIN_AUTO_PARK_HOST_BYTES - 1),
                ..base
            }),
            SessionParkMode::Off
        );
        // Roomy host keeps full default park budget; tighter host elastically clamps it.
        let default_park = DEFAULT_PARK_BUDGET_MIB * 1024 * 1024;
        let gdn = DEFAULT_GDN_ANCHOR_BUDGET_MIB * 1024 * 1024;
        assert_eq!(
            clamp_default_park_budget_to_host(default_park, gdn, Some(16 * 1024 * 1024 * 1024)),
            default_park
        );
        assert_eq!(
            clamp_default_park_budget_to_host(default_park, gdn, Some(1024 * 1024 * 1024)),
            512 * 1024 * 1024
        );
        assert_eq!(
            clamp_default_park_budget_to_host(default_park, gdn, Some(128 * 1024 * 1024)),
            MIN_CLAMPED_PARK_BUDGET_BYTES
        );
    }

    #[test]
    fn elastic_host_budget_combines_store_and_host_ledger_room_for_step_state_consumers() {
        use crate::family::mem::{FAKE_HOST, GIB, HostFacts};

        // Combined budget takes the tighter of static store budget and live payload room.
        assert_eq!(
            combine_host_budgets(Some(8 * GIB), Some(3 * GIB)),
            Some(3 * GIB)
        );
        assert_eq!(
            combine_host_budgets(Some(2 * GIB), Some(6 * GIB)),
            Some(2 * GIB)
        );
        assert_eq!(combine_host_budgets(Some(4 * GIB), None), Some(4 * GIB));
        assert_eq!(combine_host_budgets(None, Some(5 * GIB)), Some(5 * GIB));
        assert_eq!(combine_host_budgets(None, None), None);

        // StepState / mixed-device default mode honors MIN_AUTO_PARK_HOST_BYTES while keeping Off untouched.
        assert_eq!(
            admit_default_park_mode_for_host(SessionParkMode::Auto, Some(MIN_AUTO_PARK_HOST_BYTES)),
            SessionParkMode::Auto
        );
        assert_eq!(
            admit_default_park_mode_for_host(
                SessionParkMode::Auto,
                Some(MIN_AUTO_PARK_HOST_BYTES - 1)
            ),
            SessionParkMode::Off
        );
        assert_eq!(
            admit_default_park_mode_for_host(SessionParkMode::Off, Some(16 * GIB)),
            SessionParkMode::Off
        );

        // HostLedger promises from concurrent fifisrv loads reduce honeycomb_host_budget_bytes.
        let meminfo = "MemTotal:       33554432 kB\nMemAvailable:   16777216 kB\n";
        let baseline = HostFacts::from_meminfo("test", meminfo, None).expect("meminfo");
        // 32 GiB total -> 8 GiB OS floor; 16 GiB available -> 8 GiB payload_spare.
        assert_eq!(baseline.payload_spare(), 8 * GIB);
        let contended = baseline.with_others_promised(7 * GIB + 512 * 1024 * 1024);
        // Only 512 MiB left after concurrent HostLedger promises (< MIN_AUTO_PARK_HOST_BYTES = 768 MiB).
        assert_eq!(contended.payload_spare(), 512 * 1024 * 1024);

        FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(contended));
        let live_room = crate::family::mem::entry_room_bytes("honeycomb park");
        let combined = combine_host_budgets(Some(16 * GIB), live_room);
        FAKE_HOST.with(|slot| *slot.borrow_mut() = None);

        assert_eq!(combined, Some(512 * 1024 * 1024));
        assert_eq!(
            admit_default_park_mode_for_host(SessionParkMode::Auto, combined),
            SessionParkMode::Off
        );
    }

    #[test]
    fn honeycomb_plan_decisions_record_provenance_and_separate_vram_accounting() {
        use crate::family::plan_decision::{PlanNumerics, PlanScope, PlanSource};

        let coal = CoalesceCapabilityInput {
            is_ampere: true,
            is_integrated: false,
            pooled_multi_session: true,
            resident_state_hot: true,
            shape_qualified: true,
        };
        let d_default = coal.plan_decision(None, 256);
        assert_eq!(d_default.name, "honeycomb.coalesce");
        assert_eq!(d_default.source, PlanSource::Default);
        assert_eq!(d_default.env, None);
        assert_eq!(d_default.scope, PlanScope::ShapeClass);
        assert_eq!(d_default.numerics, PlanNumerics::TokenIdentical);
        assert_eq!(d_default.vram_bytes, Some(0));
        assert!(d_default.chosen.contains("compute reuse only"));

        let d_rollback = coal.plan_decision(Some(false), 256);
        assert_eq!(d_rollback.source, PlanSource::Env);
        assert_eq!(d_rollback.env.as_deref(), Some("FIFI_HONEYCOMB_COALESCE"));
        assert_eq!(d_rollback.chosen, "off");
        assert_eq!(d_rollback.alternatives.len(), 1);

        let park_input = AutoParkAdmissionInput {
            geometry_qualified: true,
            is_ampere: true,
            is_integrated: false,
            pooled_funded: true,
            host_budget_bytes: Some(4 * 1024 * 1024 * 1024),
        };
        let d_park = park_input.plan_decision(
            SessionParkMode::Auto,
            false,
            2 * 1024 * 1024 * 1024,
            512 * 1024 * 1024,
        );
        assert_eq!(d_park.name, "honeycomb.session_park");
        assert_eq!(d_park.source, PlanSource::Default);
        assert_eq!(d_park.numerics, PlanNumerics::BitIdentical);
        assert!(d_park.chosen.starts_with("auto "));

        let d_cow = gpu_cow_plan_decision((8, 6), None, true, Some(512 * 1024 * 1024));
        assert_eq!(d_cow.name, "honeycomb.gpu_cow");
        assert_eq!(d_cow.source, PlanSource::Default);
        assert_eq!(d_cow.vram_bytes, Some(512 * 1024 * 1024));
        assert!(d_cow.chosen.contains("physical KV block dedup"));

        let d_cow_unqual = gpu_cow_plan_decision((7, 2), None, false, None);
        assert_eq!(d_cow_unqual.source, PlanSource::Default);
        assert!(d_cow_unqual.chosen.starts_with("off "));
        assert_eq!(d_cow_unqual.alternatives.len(), 1);

        assert!(!honeycomb_nvme_direct_io_pressured(
            Some(32 * 1024 * 1024 * 1024),
            Some(4 * 1024 * 1024 * 1024)
        ));
        assert!(honeycomb_nvme_direct_io_pressured(
            Some(3 * 1024 * 1024 * 1024),
            Some(4 * 1024 * 1024 * 1024)
        ));
        assert!(!honeycomb_nvme_direct_io_pressured(
            None,
            Some(4 * 1024 * 1024 * 1024)
        ));

        let (req_spacious, d_dio_spacious) = resolve_honeycomb_direct_io_decision_from_override(
            DirectIoEnvOverride::Auto,
            Some(32 * 1024 * 1024 * 1024),
            true,
            Some(4 * 1024 * 1024 * 1024),
            false,
        )
        .expect("spacious direct-io policy decision");
        assert_eq!(req_spacious, DirectIoRequest::DefaultOff);
        assert_eq!(d_dio_spacious.name, "honeycomb.nvme_direct_io");
        assert!(d_dio_spacious.chosen.contains("pressured=false"));
        assert_eq!(d_dio_spacious.vram_bytes, Some(0));

        let (req_opt_in, d_dio_opt_in) = resolve_honeycomb_direct_io_decision_from_override(
            DirectIoEnvOverride::ForceDirect,
            Some(3 * 1024 * 1024 * 1024),
            true,
            Some(4 * 1024 * 1024 * 1024),
            false,
        )
        .expect("opt-in direct-io policy decision");
        assert_eq!(req_opt_in, DirectIoRequest::OptIn);
        assert_eq!(d_dio_opt_in.source, PlanSource::Env);
        assert!(d_dio_opt_in.chosen.contains("pressured=true"));

        let (req_integrated, d_dio_integrated) =
            resolve_honeycomb_direct_io_decision_from_override(
                DirectIoEnvOverride::Auto,
                Some(3 * 1024 * 1024 * 1024),
                true,
                Some(4 * 1024 * 1024 * 1024),
                true,
            )
            .expect("integrated direct-io policy decision");
        assert_eq!(req_integrated, DirectIoRequest::DefaultOff);
        assert!(
            d_dio_integrated.alternatives[0]
                .reason
                .contains("hardware_qualified=false")
        );
        assert!(
            d_dio_spacious.alternatives[0]
                .reason
                .contains("hardware_qualified=true")
        );
    }

    #[test]
    fn session_park_telemetry_and_shared_budget_sync_local_nvme_into_resource_ledger() {
        use crate::family::kv_disk::SharedDiskBudget;
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceLedger};

        let budget = SharedDiskBudget::partition(4096, None, true);
        budget.set_honeycomb_state(1024, 0);

        let ledger = Arc::new(ResourceLedger::discrete(8 << 30, 16 << 30));
        let tel = SessionParkTelemetry::default();
        tel.attach_shared_disk_budget(Arc::clone(&budget));
        tel.set_storage_gauges(0, 1, 1024, 1024, 0);
        tel.attach_resource_ledger(Arc::clone(&ledger));

        let snap = ledger.snapshot();
        assert_eq!(snap.local_nvme().logical_bytes, 4096);
        assert_eq!(snap.local_nvme().occupied_bytes, 1024);
        assert_eq!(snap.local_nvme().reclaimable_bytes, 1024);
        assert_eq!(
            snap.effective_physical.backed_bytes, 0,
            "LocalNvme Honeycomb bytes must stay isolated from RAM/VRAM rollups"
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            8 << 30
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::HostRam),
            16 << 30
        );
    }

    #[test]
    fn c3_freelist_spill_direct_io_aligned_coalesced_reads_accounting_and_fallback() {
        use crate::family::expert_bank::host_tier::{DirectIoFallbackReason, DirectIoRequest};
        use crate::family::kv_disk::SharedDiskBudget;

        let dir = tempfile::tempdir().expect("tempdir");
        let spill_root = dir.path().join("spill");
        // Non-4KiB stride exercises alignment rounding, padding overhead, and coalesced direct
        // reads through the recycled Vec<u8> pool.
        let logical_stride = 5_197usize;

        // 1. DefaultOff & ForceBuffered record explicit fallback reasons and keep zero padding.
        for (req, want_reason) in [
            (
                DirectIoRequest::DefaultOff,
                DirectIoFallbackReason::ExperimentalDefaultOff,
            ),
            (
                DirectIoRequest::ForceBuffered,
                DirectIoFallbackReason::DisabledByOperator,
            ),
        ] {
            let store =
                FreelistSpillStore::open_with_direct_io(&spill_root, logical_stride, None, req)
                    .expect("open buffered");
            assert!(!store.direct_io_report().active);
            assert_eq!(store.direct_io_report().fallback_reason, Some(want_reason));
            assert_eq!(store.aligned_slot_stride_bytes(), logical_stride);
        }

        // 2. OptIn probes kernel alignment, writes & coalesces reads across 8 chunks with a
        // recycled buffer pool, checks reader fences, corrupt purge, and SharedDiskBudget balance.
        let mut store = FreelistSpillStore::open_with_direct_io(
            &spill_root,
            logical_stride,
            None,
            DirectIoRequest::OptIn,
        )
        .expect("open opt-in direct");
        let aligned_stride = store.aligned_slot_stride_bytes();
        assert!(aligned_stride >= logical_stride);
        assert!(store.direct_io_report().direct_io_is_not_durable);
        if store.direct_io_report().active {
            let salign = store
                .direct_io_report()
                .alignment
                .stride_align_bytes()
                .expect("active direct I/O stride alignment") as usize;
            assert_eq!(aligned_stride % salign, 0);
        }

        let quota = (aligned_stride as u64) * 16;
        let budget = SharedDiskBudget::partition(quota, None, false);
        store.attach_shared_budget(Arc::clone(&budget));

        let mut expected: Vec<(ChunkId, Vec<u8>)> = Vec::new();
        for idx in 0..8usize {
            let mut cid = [0u8; 32];
            cid[0] = (idx as u8).wrapping_add(1);
            cid[31] = 0xC3;
            let len = logical_stride - (idx * 37);
            let payload: Vec<u8> = (0..len)
                .map(|j| ((j.wrapping_mul(17) ^ idx.wrapping_mul(53)) & 0xFF) as u8)
                .collect();
            store
                .enqueue_spill(cid, payload.clone())
                .expect("enqueue spill");
            expected.push((cid, payload));
        }
        store.flush();
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            (aligned_stride as u64) * 8
        );
        assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, 0);

        let acct = store.physical_accounting();
        let expected_logical: u64 = expected.iter().map(|(_, p)| p.len() as u64).sum();
        assert_eq!(acct.logical_payload_bytes, expected_logical);
        assert_eq!(acct.aligned_extent_bytes, (aligned_stride as u64) * 8);
        assert_eq!(
            acct.padding_overhead_bytes,
            acct.aligned_extent_bytes - expected_logical
        );
        assert_eq!(acct.reclaimable_bytes, 0);

        // Coalesced reads through recycled Vec<u8> pool across two waves verify bit-exact data.
        let recycle_pool: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
        let reqs: Vec<(usize, ChunkId)> = expected
            .iter()
            .enumerate()
            .map(|(i, (cid, _))| (i, *cid))
            .collect();
        for _wave in 0..2 {
            let (ready, disk_items) = store.prepare_disk_read_items(&reqs).expect("prepare");
            assert!(ready.is_empty());
            assert_eq!(disk_items.len(), 8);
            let summary = store
                .execute_disk_read_items_summary_with_pool(&disk_items, Some(&recycle_pool))
                .expect("coalesced direct read");
            assert_eq!(
                summary.coalesced_requests, 1,
                "8 contiguous slots should coalesce to 1 run"
            );
            let mut seen = vec![false; 8];
            for run in summary.runs {
                for (out_idx, off, len) in run.items {
                    assert_eq!(&run.buf[off..off + len], expected[out_idx].1.as_slice());
                    seen[out_idx] = true;
                }
                recycle_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(run.buf);
            }
            assert!(seen.into_iter().all(|ok| ok));
        }

        // Active reader fence blocks eviction of chunk 0; dropping fence allows reclaiming chunk 0
        // and trailing shrink once chunk 7 is also removed.
        let fence = store.acquire_reader_fences(&[expected[0].0]);
        assert!(store.is_reader_fenced(&expected[0].0));
        assert!(!store.remove(&expected[0].0));
        drop(fence);
        assert!(store.remove(&expected[0].0));
        assert!(!store.contains(&expected[0].0));
        assert!(store.remove(&expected[7].0));
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            (aligned_stride as u64) * 7
        );

        // Corrupting chunk 6 fails batch verification and purges it cleanly.
        assert!(store.corrupt_slot_for_test(&expected[6].0));
        assert!(store.read_verified_batch(&[(0, expected[6].0)]).is_err());
        assert!(!store.contains(&expected[6].0));
        assert_eq!(
            budget.snapshot().honeycomb_used_bytes,
            (aligned_stride as u64) * 6
        );

        drop(store);
        assert_eq!(budget.snapshot().honeycomb_used_bytes, 0);

        // 3. Verify late-bound `attach_kv_cache_nvme_default` propagates `nvme_direct_io` (B3).
        let kv_tmp = tempfile::tempdir().expect("kv tempdir");
        let kv_root = kv_tmp.path().join("late-kv-cache");
        let kv_resolved = crate::family::kv_disk::Resolved {
            dir: kv_root,
            quota_bytes: 64 << 20,
            host_bytes: None,
        };
        let mut late_cfg = SessionParkConfig::from_raw_with_options(
            (SessionParkMode::Auto, true),
            None,
            None,
            None,
            None,
            Some("32"),
            None,
            None,
            None,
        )
        .expect("late cfg");
        late_cfg.nvme_direct_io = DirectIoRequest::ForceBuffered;
        let (ns, ident) = test_ns_and_ident();
        let mut late_store = SessionParkStore::new_host(
            late_cfg,
            ns,
            ident,
            1,
            0,
            RecurrentKind::None,
            2,
            128,
            true,
        )
        .expect("late store");
        let attached = late_store
            .attach_kv_cache_nvme_default(&kv_resolved)
            .expect("attach late kv_cache");
        assert!(attached.is_some());
        let late_nvme = late_store.nvme.as_ref().expect("late nvme opened");
        assert_eq!(
            late_nvme.direct_io_report().fallback_reason,
            Some(DirectIoFallbackReason::DisabledByOperator),
            "attach_kv_cache_nvme_default must propagate config.nvme_direct_io rather than defaulting off"
        );
        let late_acct = late_store
            .nvme_physical_accounting()
            .expect("late nvme accounting present");
        assert_eq!(late_acct.logical_payload_bytes, 0);
        assert_eq!(late_acct.aligned_extent_bytes, 0);
    }

    #[cfg(unix)]
    #[test]
    fn freelist_spill_inflight_writes_do_not_double_count_and_sync_slab_to_resource_ledger() {
        use crate::family::kv_disk::SharedDiskBudget;
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };

        let dir = temp_nvme_dir("inflight_and_ledger_sync");
        let stride = 4096usize;
        let payload_len = 3000usize;
        let budget = SharedDiskBudget::partition(32 * 4096, None, false);
        let ledger = Arc::new(ResourceLedger::discrete(8 << 30, 16 << 30));

        let mut spill = FreelistSpillStore::open(&dir, stride, Some(16 * 4096)).unwrap();
        spill.attach_shared_budget(Arc::clone(&budget));

        let tel = SessionParkTelemetry::default();
        tel.attach_shared_disk_budget(Arc::clone(&budget));
        tel.attach_resource_ledger(Arc::clone(&ledger));

        let hook = Arc::new((Mutex::new((false, false)), std::sync::Condvar::new()));
        spill.set_write_pause_hook(Some(Arc::clone(&hook)));

        let cid = |b: u8| -> ChunkId { [b; 32] };
        spill
            .enqueue_spill(cid(1), vec![0x55; payload_len])
            .unwrap();

        {
            let (lock, cvar) = &*hook;
            let mut st = lock.lock().unwrap();
            while !st.0 {
                st = cvar.wait(st).unwrap();
            }
        }

        // While paused mid-write, slot 0 is queued as `InFlight`: it must NOT count as live
        // committed payload/extent yet, and must appear strictly once in `in_flight_reservation_bytes`.
        let mid_acct = spill.physical_accounting();
        assert_eq!(mid_acct.logical_payload_bytes, 0);
        assert_eq!(mid_acct.aligned_extent_bytes, 0);
        assert_eq!(mid_acct.in_flight_reservation_bytes, stride as u64);

        tel.sync_resource_ledger();
        let mid_snap = ledger.snapshot();
        let mid_hc = mid_snap.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(mid_hc.logical_payload_before_padding_bytes(), 0);
        assert_eq!(mid_hc.occupied_bytes, 0);
        assert_eq!(mid_hc.outstanding_credits, stride as u64);

        // Unpause worker and flush: slot commits cleanly into logical + aligned extent + padding.
        {
            let (lock, cvar) = &*hook;
            let mut st = lock.lock().unwrap();
            st.1 = true;
            cvar.notify_all();
        }
        spill.set_write_pause_hook(None);
        spill.flush();

        let done_acct = spill.physical_accounting();
        assert_eq!(done_acct.logical_payload_bytes, payload_len as u64);
        assert_eq!(done_acct.aligned_extent_bytes, stride as u64);
        assert_eq!(
            done_acct.padding_overhead_bytes,
            (stride - payload_len) as u64
        );
        assert_eq!(done_acct.in_flight_reservation_bytes, 0);

        tel.sync_resource_ledger();
        let done_snap = ledger.snapshot();
        let done_hc = done_snap.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(
            done_hc.logical_payload_before_padding_bytes(),
            payload_len as u64
        );
        assert_eq!(done_hc.padding_bytes, (stride - payload_len) as u64);
        assert_eq!(done_hc.occupied_bytes, stride as u64);
        assert_eq!(done_hc.outstanding_credits, 0);
        // Unpinned flushed Honeycomb slab entries remain reclaimable under disk quota pressure.
        assert_eq!(done_hc.reclaimable_bytes, stride as u64);

        // Acquiring an active reader fence protects the entry so reclaimable_bytes drops to 0.
        let reader_fence = spill.acquire_reader_fences(&[cid(1)]);
        tel.sync_resource_ledger();
        let fenced_hc = ledger.snapshot().category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(fenced_hc.reclaimable_bytes, 0);
        drop(reader_fence);

        drop(spill);
        tel.sync_resource_ledger();
        assert_eq!(budget.aggregated_honeycomb_slab_accounting(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_mixed_anchor_with_runs_coalesces_across_dedup_gaps_and_cancel() {
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            park_budget_bytes: 32 << 20,
            ..SessionParkConfig::default()
        };
        let (ns, ident) = test_ns_and_ident();
        let block_tokens = 128usize;
        let attend_slots = 2usize;
        let mut store = SessionParkStore::new_host(
            cfg,
            ns,
            ident,
            attend_slots,
            0,
            RecurrentKind::None,
            1,
            64,
            false,
        )
        .expect("store");
        let block_bytes = store.full_block_bytes;
        let cancel = AtomicBool::new(false);

        // Seed 2 leading blocks via single-block save so blocks 0..2 are deduplicated.
        let key_short: Vec<u32> = (0..(2 * block_tokens + 1) as u32).collect();
        let make_payload = |b: usize, slot: usize| -> Vec<u8> {
            (0..block_bytes)
                .map(|i| ((b * 31 + slot * 17 + i) & 0xff) as u8)
                .collect()
        };
        assert!(
            store
                .save_anchor_with_blocks(
                    &key_short,
                    AnchorKind::Root,
                    &cancel,
                    |b, slot| Ok(Some(make_payload(b, slot))),
                    || Ok(Some((
                        Vec::new(),
                        GdnSnapshot {
                            buffers: Vec::new()
                        }
                    ))),
                )
                .expect("seed save")
        );

        // Save 7 full blocks using runs capped at 3 blocks: blocks 0..2 must dedup, leaving runs
        // (2, 1) in wave 0..3, (3, 3) in wave 3..6, and (6, 1) in wave 6..7 for each slot.
        let key_long: Vec<u32> = (0..(7 * block_tokens + 1) as u32).collect();
        let mut observed_runs: Vec<(usize, usize, usize)> = Vec::new();
        assert!(
            store
                .save_mixed_anchor_with_runs_hint(
                    &key_long,
                    AnchorKind::Root,
                    &cancel,
                    SaveHint::Full,
                    3,
                    |start_b, run_len, slot| {
                        observed_runs.push((slot, start_b, run_len));
                        Ok(Some(
                            (start_b..start_b + run_len)
                                .map(|b| make_payload(b, slot))
                                .collect(),
                        ))
                    },
                    || Ok(Some((
                        Vec::new(),
                        Vec::new(),
                        GdnSnapshot {
                            buffers: Vec::new()
                        }
                    ))),
                )
                .expect("run save")
        );
        assert_eq!(
            observed_runs,
            vec![
                (0, 2, 1),
                (1, 2, 1),
                (0, 3, 3),
                (1, 3, 3),
                (0, 6, 1),
                (1, 6, 1),
            ]
        );
        let anchor = store
            .anchors
            .iter()
            .find(|a| a.key.len() == key_long.len())
            .expect("long anchor stored")
            .clone();
        for b in 0..7 {
            for slot in 0..attend_slots {
                let cid = anchor.block_chunks[b * attend_slots + slot];
                let pkey = store.park_key_for(&cid);
                let got = store.ram.restore_exact(&pkey).expect("chunk in ram");
                assert_eq!(got.kv_rows.as_slice(), make_payload(b, slot).as_slice());
            }
        }

        // Mid-run cancellation must roll back cleanly without leaking uncommitted blocks.
        let before_blocks = store.block_tier.len();
        let key_cancel: Vec<u32> = (10_000..(10_000 + 5 * block_tokens + 1) as u32).collect();
        let mut calls = 0usize;
        let saved = store
            .save_mixed_anchor_with_runs_hint(
                &key_cancel,
                AnchorKind::Root,
                &cancel,
                SaveHint::Full,
                3,
                |start_b, run_len, slot| {
                    calls += 1;
                    if calls == 2 {
                        return Ok(None);
                    }
                    Ok(Some(
                        (start_b..start_b + run_len)
                            .map(|b| make_payload(b + 100, slot))
                            .collect(),
                    ))
                },
                || {
                    Ok(Some((
                        Vec::new(),
                        Vec::new(),
                        GdnSnapshot {
                            buffers: Vec::new(),
                        },
                    )))
                },
            )
            .expect("cancel save");
        assert!(!saved);
        assert_eq!(store.block_tier.len(), before_blocks);
    }

    #[test]
    fn restore_guard_boundary_and_unwind_safety() {
        let shared = SharedResourceCost::shared(
            crate::family::mem::resource_cost::HardwareClass::DiscreteCuda,
        );
        // 1. Pure NVMe read window must keep in_flight_pcie_h2d == 0 and zero PCIe contention.
        {
            let _nvme = shared.begin_transfer(TransferChannel::NvmeRead);
            let snap = shared.snapshot_telemetry();
            assert_eq!(snap.in_flight_nvme_read, 1);
            assert_eq!(snap.in_flight_pcie_h2d, 0);
            let _solo_pcie = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            assert_eq!(
                shared.snapshot_telemetry().pcie_contention_events,
                0,
                "pure NVMe phase must not trigger phantom PCIe contention"
            );
        }
        assert_eq!(shared.snapshot_telemetry().in_flight_nvme_read, 0);
        assert_eq!(shared.snapshot_telemetry().in_flight_pcie_h2d, 0);

        // 2. Overlapped H2D window reports in_flight_pcie_h2d == 1 and contention, and unwind
        //    releases the guard cleanly back to 0.
        let shared_panic = Arc::clone(&shared);
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _h2d = shared_panic.begin_transfer(TransferChannel::HostToDevicePcie);
            assert_eq!(shared_panic.snapshot_telemetry().in_flight_pcie_h2d, 1);
            {
                let _peer = shared_panic.begin_transfer(TransferChannel::HostToDevicePcie);
                assert_eq!(shared_panic.snapshot_telemetry().pcie_contention_events, 1);
            }
            panic!("simulated restore H2D unwind");
        }));
        assert!(unwind_res.is_err());
        let after = shared.snapshot_telemetry();
        assert_eq!(after.in_flight_pcie_h2d, 0);
        assert_eq!(after.in_flight_nvme_read, 0);
        assert_eq!(after.pcie_contention_events, 1);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cuda_coalesced_kv_dma_bit_exact_and_transfer_benchmark() {
        use crate::kernels::cuda::device_present;
        use crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlabShape;

        const NAME: &str = "cuda_coalesced_kv_dma_bit_exact_and_transfer_benchmark";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let mut staging = PingPongStaging::new(&ctx, 2 << 20).expect("staging 2MiB x2");
        let cancel = AtomicBool::new(false);

        let fill_pattern = |len: usize, seed: u8| -> Vec<u8> {
            (0..len)
                .map(|i| seed.wrapping_add(((i * 131 + (i >> 7) * 17) & 0xff) as u8))
                .collect()
        };

        // 1) Q8 dual-plane coalesced D2H + H2D (including sparse empty peer-restored gap).
        let block_tokens = 128usize;
        let capacity = 128 * block_tokens;
        let heads_kv = 2usize;
        let head_dim = 256usize;
        let shape = KvRowShape {
            heads_kv: heads_kv as u64,
            head_dim: head_dim as u64,
        };
        let q8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let q8_dual = BlockPlaneLayout::symmetric(q8_fmt, shape, capacity, block_tokens)
            .expect("q8 dual layout");
        let k_codes_bytes = capacity * heads_kv * head_dim;
        let k_scales_bytes = capacity * heads_kv * (head_dim / 32) * 2;
        let plane_total = k_codes_bytes + k_scales_bytes;
        let d_k = ctx.allocate(plane_total).expect("d_k");
        let d_v = ctx.allocate(plane_total).expect("d_v");
        let host_k = fill_pattern(plane_total, 0x11);
        let host_v = fill_pattern(plane_total, 0x57);
        d_k.write_at(&stream, 0, &host_k).expect("upload k");
        d_v.write_at(&stream, 0, &host_v).expect("upload v");
        stream.synchronize().expect("sync upload");

        let planes_dual = [
            (&d_k, 0),
            (&d_k, k_codes_bytes),
            (&d_v, 0),
            (&d_v, k_codes_bytes),
        ];
        let run_len = 32usize;
        let start_block = 5usize;
        let coalesced_q8 = read_q8_block_run_coalesced(
            &ctx,
            &stream,
            &mut staging,
            &q8_dual,
            &planes_dual,
            start_block,
            run_len,
            block_tokens,
            &cancel,
        )
        .expect("coalesced q8 d2h")
        .expect("not canceled");
        assert_eq!(coalesced_q8.len(), run_len);
        for (i, got) in coalesced_q8.iter().enumerate() {
            let expected = read_q8_slices_chunked(
                &ctx,
                &stream,
                &mut staging,
                &q8_dual,
                &planes_dual,
                start_block + i,
                block_tokens,
                &cancel,
            )
            .expect("per-block q8 d2h")
            .expect("not canceled");
            assert_eq!(got, &expected, "Q8 dual-plane D2H mismatch at block {i}");
        }

        // H2D coalesced restore with a sparse peer-restored empty gap at index 3.
        let d_k_dst = ctx.allocate(plane_total).expect("d_k_dst");
        let d_v_dst = ctx.allocate(plane_total).expect("d_v_dst");
        d_k_dst
            .zero_at(&stream, 0, plane_total)
            .expect("zero k dst");
        d_v_dst
            .zero_at(&stream, 0, plane_total)
            .expect("zero v dst");
        stream.synchronize().expect("sync zero dst");
        let dst_planes = [
            (&d_k_dst, 0),
            (&d_k_dst, k_codes_bytes),
            (&d_v_dst, 0),
            (&d_v_dst, k_codes_bytes),
        ];
        let mut restore_slices: Vec<&[u8]> = coalesced_q8.iter().map(|v| v.as_slice()).collect();
        restore_slices[3] = &[];
        write_q8_block_run_coalesced_async(
            &ctx,
            &stream,
            &mut staging,
            &q8_dual,
            &dst_planes,
            start_block,
            block_tokens,
            &restore_slices,
        )
        .expect("coalesced q8 h2d");
        staging.drain_all(&stream).expect("drain h2d");
        let roundtrip_q8 = read_q8_block_run_coalesced(
            &ctx,
            &stream,
            &mut staging,
            &q8_dual,
            &dst_planes,
            start_block,
            run_len,
            block_tokens,
            &cancel,
        )
        .expect("roundtrip q8")
        .expect("not canceled");
        for i in 0..run_len {
            if i == 3 {
                assert!(
                    roundtrip_q8[i].iter().all(|&b| b == 0),
                    "skipped empty gap must remain untouched"
                );
            } else {
                assert_eq!(
                    roundtrip_q8[i], coalesced_q8[i],
                    "Q8 dual-plane H2D roundtrip mismatch at block {i}"
                );
            }
        }

        // 2) F16 single-plane (Raon MLA) coalesced D2H parity.
        let mla_row_bytes = 576 * 2;
        let mla_blocks = 32usize;
        let mla_bytes = mla_blocks * block_tokens * mla_row_bytes;
        let d_mla = ctx.allocate(mla_bytes).expect("d_mla");
        let host_mla = fill_pattern(mla_bytes, 0x3a);
        d_mla.write_at(&stream, 0, &host_mla).expect("upload mla");
        stream.synchronize().expect("sync mla");
        let mla_run = read_f16_single_block_run_coalesced(
            &ctx,
            &stream,
            &mut staging,
            (&d_mla, 0),
            0,
            mla_blocks,
            block_tokens,
            mla_row_bytes,
            &cancel,
        )
        .expect("mla d2h")
        .expect("not canceled");
        for (i, got) in mla_run.iter().enumerate() {
            let expected = read_f16_single_span_chunked(
                &ctx,
                &stream,
                &mut staging,
                (&d_mla, 0),
                i * block_tokens,
                block_tokens,
                mla_row_bytes,
                &cancel,
            )
            .expect("mla single block")
            .expect("not canceled");
            assert_eq!(got, &expected, "MLA F16 D2H mismatch at block {i}");
        }

        // 3) Fragmented physical CoW slab D2H parity across BOTH HeadMajor and BlockMajor layouts,
        // plus OOB physical block refusal check.
        let total_blocks = 16usize;
        for slab_shape in [
            Kv8BtSlabShape::conventional(heads_kv, head_dim, total_blocks),
            Kv8BtSlabShape::block_major(heads_kv, head_dim, total_blocks),
        ] {
            let code_plane_bytes = slab_shape.code_bytes();
            let scale_plane_bytes = slab_shape.scale_bytes();
            let d_kc = ctx.allocate(code_plane_bytes).expect("cow kc");
            let d_ks = ctx.allocate(scale_plane_bytes).expect("cow ks");
            let d_vc = ctx.allocate(code_plane_bytes).expect("cow vc");
            let d_vs = ctx.allocate(scale_plane_bytes).expect("cow vs");
            d_kc.write_at(&stream, 0, &fill_pattern(code_plane_bytes, 0x21))
                .expect("w kc");
            d_ks.write_at(&stream, 0, &fill_pattern(scale_plane_bytes, 0x42))
                .expect("w ks");
            d_vc.write_at(&stream, 0, &fill_pattern(code_plane_bytes, 0x63))
                .expect("w vc");
            d_vs.write_at(&stream, 0, &fill_pattern(scale_plane_bytes, 0x84))
                .expect("w vs");
            stream.synchronize().expect("sync cow");
            let cow_planes = [&d_kc, &d_ks, &d_vc, &d_vs];
            let cow_layout = BlockPlaneLayout::symmetric(
                q8_fmt,
                shape,
                total_blocks * block_tokens,
                block_tokens,
            )
            .expect("cow layout");
            let frag_phys = [7usize, 8, 9, 2, 5, 6, 1, 12, 13, 14];
            let got_cow = read_q8_cow_block_run_coalesced(
                &ctx,
                &stream,
                &mut staging,
                &cow_layout,
                slab_shape,
                cow_planes,
                &frag_phys,
                block_tokens,
                &cancel,
            )
            .expect("cow coalesced")
            .expect("not canceled");
            for (i, &phys) in frag_phys.iter().enumerate() {
                let exp = read_q8_cow_slices_chunked(
                    &ctx,
                    &stream,
                    &mut staging,
                    &cow_layout,
                    slab_shape,
                    cow_planes,
                    phys,
                    block_tokens,
                    &cancel,
                )
                .expect("cow single")
                .expect("not canceled");
                assert_eq!(
                    got_cow[i], exp,
                    "CoW fragmented D2H mismatch ({:?}) at idx {i} phys {phys}",
                    slab_shape.layout
                );
            }
            // Out-of-range phys block after index 0 must fail closed instead of aliasing heads.
            assert!(
                read_q8_cow_block_run_coalesced(
                    &ctx,
                    &stream,
                    &mut staging,
                    &cow_layout,
                    slab_shape,
                    cow_planes,
                    &[1, total_blocks],
                    block_tokens,
                    &cancel,
                )
                .is_err(),
                "OOB physical block must be rejected"
            );
        }

        // 4) Inkling2 / MlaLatent ring visit coalesced D2H parity (SplitInt8).
        let ring_cap = 16 * block_tokens;
        let ring_codes_row = 2 * 256;
        let ring_scales_row = 2 * (256 / 32) * 2;
        let ring_plane_bytes = ring_cap * (ring_codes_row + ring_scales_row);
        let d_ring = ctx.allocate(ring_plane_bytes * 2).expect("d_ring");
        d_ring
            .write_at(&stream, 0, &fill_pattern(ring_plane_bytes * 2, 0x99))
            .expect("w ring");
        stream.synchronize().expect("sync ring");
        let visit = DeviceRingVisit {
            kind: AttentionVisitKind::Global,
            buf: &d_ring,
            k_base: 0,
            v_base: ring_plane_bytes,
            capacity: ring_cap,
            layout: DeviceRingPlaneLayout::SplitInt8 {
                codes_row_bytes: ring_codes_row,
                scales_row_bytes: ring_scales_row,
            },
        };
        let got_ring = read_ring_kv_block_run_coalesced(
            &ctx,
            &stream,
            Some(&mut staging),
            &visit,
            2,
            8,
            block_tokens,
            &cancel,
        )
        .expect("ring coalesced")
        .expect("not canceled");
        for (i, got) in got_ring.iter().enumerate() {
            let exp = read_ring_kv_spans_chunked(
                &ctx,
                &stream,
                Some(&mut staging),
                &visit,
                &[((2 + i) * block_tokens, block_tokens)],
                &cancel,
            )
            .expect("ring single")
            .expect("not canceled");
            assert_eq!(got, &exp, "SplitInt8 ring D2H mismatch at block {i}");
        }

        // 5) Matched RTX benchmark: 128 Q8 dual-plane blocks (16K tokens, 17.0 MiB) per-block
        // uncoalesced baseline (read_into_chunked per slice) vs coalesced 32-block runs.
        let bench_blocks = 128usize;
        let total_bytes = bench_blocks * q8_dual.block_payload_bytes(block_tokens).unwrap();
        let t_base_d2h = Instant::now();
        for b in 0..bench_blocks {
            let slices = q8_dual.slice_ranges(b, block_tokens).unwrap();
            let mut out = host_zeroed(q8_dual.block_payload_bytes(block_tokens).unwrap()).unwrap();
            let mut cur = 0usize;
            for s in slices {
                let (buf, base) = planes_dual[s.plane_idx];
                staging
                    .read_into_chunked(
                        &ctx,
                        &stream,
                        buf,
                        base + s.byte_offset,
                        &mut out[cur..cur + s.byte_len],
                        &cancel,
                    )
                    .unwrap();
                cur += s.byte_len;
            }
        }
        let base_d2h_ms = t_base_d2h.elapsed().as_secs_f64() * 1e3;

        let t_coal_d2h = Instant::now();
        let mut coal_all = Vec::with_capacity(bench_blocks);
        for w in (0..bench_blocks).step_by(32) {
            let v = read_q8_block_run_coalesced(
                &ctx,
                &stream,
                &mut staging,
                &q8_dual,
                &planes_dual,
                w,
                32,
                block_tokens,
                &cancel,
            )
            .unwrap()
            .unwrap();
            coal_all.extend(v);
        }
        let coal_d2h_ms = t_coal_d2h.elapsed().as_secs_f64() * 1e3;

        // Warm pre-faulted poison-filled recycle pool (isolates host_zeroed mmap/fault cost from
        // DMA and strictly proves full 0..total overwrite rather than matching periodic fill bytes).
        let block_bytes = q8_dual.block_payload_bytes(block_tokens).unwrap();
        let mut warm_pool: Vec<Vec<u8>> = (0..bench_blocks)
            .map(|_| vec![0xA5u8; block_bytes])
            .collect();
        let t_warm_d2h = Instant::now();
        let mut warm_all = Vec::with_capacity(bench_blocks);
        for w in (0..bench_blocks).step_by(32) {
            let v = read_q8_block_run_coalesced_into(
                &ctx,
                &stream,
                &mut staging,
                &q8_dual,
                &planes_dual,
                w,
                32,
                block_tokens,
                &cancel,
                Some(&mut warm_pool),
            )
            .unwrap()
            .unwrap();
            warm_all.extend(v);
        }
        let warm_d2h_ms = t_warm_d2h.elapsed().as_secs_f64() * 1e3;
        assert_eq!(warm_all, coal_all, "warm recycled D2H mismatch");

        let t_base_h2d = Instant::now();
        for (b, blk) in coal_all.iter().enumerate() {
            write_q8_slices_chunked_async(
                &ctx,
                &stream,
                &mut staging,
                &q8_dual,
                &dst_planes,
                b,
                block_tokens,
                blk,
            )
            .unwrap();
        }
        staging.drain_all(&stream).unwrap();
        stream.synchronize().unwrap();
        let base_h2d_ms = t_base_h2d.elapsed().as_secs_f64() * 1e3;

        let all_refs: Vec<&[u8]> = coal_all.iter().map(|v| v.as_slice()).collect();
        let t_coal_h2d = Instant::now();
        for w in (0..bench_blocks).step_by(32) {
            write_q8_block_run_coalesced_async(
                &ctx,
                &stream,
                &mut staging,
                &q8_dual,
                &dst_planes,
                w,
                block_tokens,
                &all_refs[w..w + 32],
            )
            .unwrap();
        }
        staging.drain_all(&stream).unwrap();
        stream.synchronize().unwrap();
        let coal_h2d_ms = t_coal_h2d.elapsed().as_secs_f64() * 1e3;

        let mib = total_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "COALESCED_DMA_BENCH q8_dual blocks={bench_blocks} mib={mib:.2} \
             d2h_base_ms={base_d2h_ms:.2} d2h_coal_ms={coal_d2h_ms:.2} d2h_speedup={:.2}x \
             d2h_coal_gbps={:.2} d2h_warm_ms={warm_d2h_ms:.2} d2h_warm_gbps={:.2} \
             h2d_base_ms={base_h2d_ms:.2} h2d_coal_ms={coal_h2d_ms:.2} \
             h2d_speedup={:.2}x h2d_coal_gbps={:.2}",
            base_d2h_ms / coal_d2h_ms.max(1e-6),
            (total_bytes as f64 / 1e9) / (coal_d2h_ms / 1e3).max(1e-9),
            (total_bytes as f64 / 1e9) / (warm_d2h_ms / 1e3).max(1e-9),
            base_h2d_ms / coal_h2d_ms.max(1e-6),
            (total_bytes as f64 / 1e9) / (coal_h2d_ms / 1e3).max(1e-9),
        );

        // 6) Edge cases: take_or_alloc_block_bufs, zero-byte spans, >slot_bytes fallback, and
        // read_f16_block_run_coalesced parity.
        let mut edge_pool = vec![
            vec![0x11u8; 4],  // capacity < total (dropped)
            vec![0x22u8; 10], // len > total (resized down)
            Vec::with_capacity(32),
        ];
        edge_pool[2].extend_from_slice(&[0x33u8; 3]); // len < total, cap >= total
        let edge_bufs = take_or_alloc_block_bufs(3, 8, Some(&mut edge_pool)).unwrap();
        assert_eq!(edge_bufs.len(), 3);
        assert!(edge_bufs.iter().all(|b| b.len() == 8));
        assert_eq!(&edge_bufs[0][..3], &[0x33u8; 3]);
        assert_eq!(&edge_bufs[0][3..], &[0u8; 5]);
        assert_eq!(edge_bufs[1], vec![0x22u8; 8]);
        assert_eq!(edge_bufs[2], vec![0u8; 8]);

        // Zero-byte solo span.
        let mut z_out = vec![vec![0x99u8; 16]; 2];
        assert!(
            staging
                .read_contiguous_spans_pipelined(
                    &ctx,
                    &stream,
                    &[ContiguousD2hSpan {
                        buf: &d_k,
                        start_offset: 0,
                        block_bytes: 0,
                        slice_off: 0,
                    }],
                    2,
                    &mut z_out,
                    &cancel,
                )
                .unwrap()
        );
        // Mixed zero-byte + >slot_bytes fallback (64 KiB slot vs 80 KiB huge span).
        let mut tiny_stg = PingPongStaging::new(&ctx, 64 << 10).expect("staging 64KiB x2");
        let small_len = 4096usize;
        let huge_len = 80 << 10;
        let mut fb_out = vec![vec![0xAAu8; small_len * 2 + huge_len]; 3];
        let fb_spans = [
            ContiguousD2hSpan {
                buf: &d_k,
                start_offset: 0,
                block_bytes: small_len,
                slice_off: 0,
            },
            ContiguousD2hSpan {
                buf: &d_k,
                start_offset: 0,
                block_bytes: 0,
                slice_off: small_len,
            },
            ContiguousD2hSpan {
                buf: &d_v,
                start_offset: 16 << 10,
                block_bytes: huge_len,
                slice_off: small_len,
            },
            ContiguousD2hSpan {
                buf: &d_k,
                start_offset: 128 << 10,
                block_bytes: small_len,
                slice_off: small_len + huge_len,
            },
        ];
        assert!(
            tiny_stg
                .read_contiguous_spans_pipelined(&ctx, &stream, &fb_spans, 3, &mut fb_out, &cancel)
                .unwrap()
        );
        for (i, blk) in fb_out.iter().enumerate() {
            assert_eq!(
                &blk[..small_len],
                &host_k[i * small_len..(i + 1) * small_len]
            );
            assert_eq!(
                &blk[small_len..small_len + huge_len],
                &host_v[(16 << 10) + i * huge_len..(16 << 10) + (i + 1) * huge_len]
            );
            assert_eq!(
                &blk[small_len + huge_len..],
                &host_k[(128 << 10) + i * small_len..(128 << 10) + (i + 1) * small_len]
            );
        }
        // read_f16_block_run_coalesced parity (two planes packed continuously).
        let f16_row_bytes = 512usize;
        let f16_plane = block_tokens * f16_row_bytes;
        let f16_got = read_f16_block_run_coalesced(
            &ctx,
            &stream,
            &mut staging,
            (&d_k, 0),
            (&d_v, 0),
            2,
            4,
            block_tokens,
            f16_row_bytes,
            &cancel,
        )
        .unwrap()
        .unwrap();
        for (i, blk) in f16_got.iter().enumerate() {
            let off = (2 + i) * f16_plane;
            assert_eq!(&blk[..f16_plane], &host_k[off..off + f16_plane]);
            assert_eq!(&blk[f16_plane..], &host_v[off..off + f16_plane]);
        }
    }

    #[test]
    fn nvme_freelist_spill_distinguishes_ram_page_cache_direct_io_and_proc_io() {
        use crate::family::expert_bank::host_tier::DirectIoRequest;
        use crate::family::kv_disk::{
            SharedDiskBudget, parse_proc_self_io_bytes, read_proc_self_io_bytes,
        };

        assert_eq!(
            parse_proc_self_io_bytes("rchar: 123\nread_bytes: 4096\nwrite_bytes: 8192\n"),
            Some((4096, 8192))
        );
        assert_eq!(parse_proc_self_io_bytes("rchar: 123\n"), None);

        let dir = tempfile::tempdir().expect("tempdir");
        let logical_stride = 139_264usize; // Qwen3.6 128-token natural aligned block size
        let num_blocks = 8usize;
        let expected: Vec<(ChunkId, Vec<u8>)> = (0..num_blocks)
            .map(|b| {
                let mut cid = [0u8; 32];
                cid[0] = (b as u8) + 1;
                cid[31] = 0xD3;
                let payload: Vec<u8> = (0..logical_stride)
                    .map(|j| ((j.wrapping_mul(31) ^ b.wrapping_mul(97)) & 0xFF) as u8)
                    .collect();
                (cid, payload)
            })
            .collect();
        let reqs: Vec<(usize, ChunkId)> = expected
            .iter()
            .enumerate()
            .map(|(i, (cid, _))| (i, *cid))
            .collect();

        // 1. ForceBuffered exercises OS page cache path (`direct_nvme_read_bytes == 0`).
        let buf_root = dir.path().join("buffered");
        let mut buf_store = FreelistSpillStore::open_with_direct_io(
            &buf_root,
            logical_stride,
            None,
            DirectIoRequest::ForceBuffered,
        )
        .expect("open buffered spill");
        assert!(!buf_store.direct_io_report().active);
        for (cid, payload) in &expected {
            buf_store
                .enqueue_spill(*cid, payload.clone())
                .expect("enqueue buffered");
        }
        buf_store.flush();
        let (buf_batch, buf_coal) = buf_store.read_verified_batch(&reqs).expect("buffered read");
        assert_eq!(buf_coal, 1);
        assert_eq!(buf_batch.len(), num_blocks);
        for (idx, bytes) in &buf_batch {
            assert_eq!(bytes.as_slice(), expected[*idx].1.as_slice());
        }
        drop(buf_batch);
        let buf_m = buf_store.last_read_metrics();
        assert_eq!(
            buf_m.logical_read_bytes,
            (num_blocks * logical_stride) as u64
        );
        assert_eq!(buf_m.direct_nvme_read_bytes, 0);
        assert_eq!(
            buf_m.page_cache_read_bytes,
            (num_blocks * logical_stride) as u64
        );
        assert!(buf_m.verify_ns > 0);
        drop(buf_store);

        // 2. OptIn O_DIRECT exercises page-cache bypass (`direct_nvme_read_bytes > 0` when active),
        //    measures `/proc/self/io` `read_bytes` delta and SharedDiskBudget accounting.
        let direct_root = dir.path().join("direct");
        let quota = (logical_stride as u64) * 16;
        let budget = SharedDiskBudget::partition(quota, None, false);
        let mut direct_store = FreelistSpillStore::open_with_direct_io(
            &direct_root,
            logical_stride,
            Some(quota),
            DirectIoRequest::OptIn,
        )
        .expect("open direct spill");
        direct_store.attach_shared_budget(Arc::clone(&budget));
        for (cid, payload) in &expected {
            direct_store
                .enqueue_spill(*cid, payload.clone())
                .expect("enqueue direct");
        }
        direct_store.flush();
        let proc_before = read_proc_self_io_bytes();
        let (dir_batch, dir_coal) = direct_store
            .read_verified_batch(&reqs)
            .expect("direct read");
        let proc_after = read_proc_self_io_bytes();
        assert_eq!(dir_coal, 1);
        assert_eq!(dir_batch.len(), num_blocks);
        for (idx, bytes) in &dir_batch {
            assert_eq!(bytes.as_slice(), expected[*idx].1.as_slice());
        }
        let dir_m = direct_store.last_read_metrics();
        let dir_tot = direct_store.read_metrics_totals();
        assert_eq!(dir_tot.logical_read_bytes, dir_m.logical_read_bytes);
        assert_eq!(dir_tot.direct_nvme_read_bytes, dir_m.direct_nvme_read_bytes);
        assert_eq!(dir_tot.page_cache_read_bytes, dir_m.page_cache_read_bytes);
        assert_eq!(
            dir_m.logical_read_bytes,
            (num_blocks * logical_stride) as u64
        );
        if direct_store.direct_io_report().active {
            assert_eq!(dir_m.page_cache_read_bytes, 0);
            assert!(dir_m.direct_nvme_read_bytes >= dir_m.logical_read_bytes);
            if let (Some((r0, _)), Some((r1, _))) = (proc_before, proc_after) {
                assert!(
                    r1 >= r0,
                    "/proc/self/io read_bytes must be monotonic across O_DIRECT reads"
                );
            }
        } else {
            assert_eq!(dir_m.direct_nvme_read_bytes, 0);
            assert!(dir_m.page_cache_read_bytes >= dir_m.logical_read_bytes);
        }
        assert!(dir_m.io_ns > 0 && dir_m.verify_ns > 0 && dir_m.wall_ns > 0);
        // Active `DiskReaderFence` defers cid0 removal even though `dir_batch` holds `SlabSlice`.
        let cid0 = expected[0].0;
        let fence = direct_store.acquire_reader_fences(&[cid0]);
        assert!(!direct_store.remove(&cid0));
        drop(fence);
        drop(dir_batch);
        assert!(direct_store.remove(&cid0));
        let proc_delta = proc_before
            .zip(proc_after)
            .map_or(0, |((r0, _), (r1, _))| r1.saturating_sub(r0));
        let dir_mib_s = (dir_m.logical_read_bytes as f64 / (1024.0 * 1024.0))
            / (dir_m.wall_ns as f64 / 1e9).max(1e-9);
        println!(
            "STORAGE_TIER_DISTINCTION active={} logical_b={} direct_b={} page_cache_b={} \
             proc_io_read_delta_b={} buf_io_ms={:.3} dir_io_ms={:.3} verify_ms={:.3} \
             throughput_mib_s={dir_mib_s:.2}",
            direct_store.direct_io_report().active,
            dir_m.logical_read_bytes,
            dir_m.direct_nvme_read_bytes,
            dir_m.page_cache_read_bytes,
            proc_delta,
            buf_m.io_ns as f64 / 1e6,
            dir_m.io_ns as f64 / 1e6,
            dir_m.verify_ns as f64 / 1e6,
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn restore_loop_step_anchor_guard_boundary_on_cuda() {
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::OnDevice;
        use crate::kernels::cuda::device_present;
        use std::sync::atomic::AtomicUsize;

        let test_name =
            "family::session_park::tests::restore_loop_step_anchor_guard_boundary_on_cuda";
        if !device_present(test_name) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda");
        let stream = ctx.stream().expect("stream");
        let rows = 512usize;
        let hkv = 2usize;
        let hd = 256usize;
        let attend_slots = 2usize;
        let state_layout = StepStateLayout::builder(rows)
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
            .expect("layout");
        let spec = StepPlanSpec::from_parts(
            "session_park_guard_boundary",
            [0, 0, 0, attend_slots],
            [8, hkv, hd],
            true,
            (64, [16, 16, 16, 16], 10_000.0, 1.0, 4096),
        );
        let spill_dir = tempfile::tempdir().expect("tempdir");
        let blk_bytes = hkv * 128 * (hd + 16) * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024 * 1024,
            // Force NVMe spill so restore executes the pipelined NVMe wave thread.
            park_budget_bytes: blk_bytes as u64 + 512,
            nvme_dir: Some(spill_dir.path().join("spill")),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::from_loop_step_config(&ctx, &spec, true, cfg).expect("store");
        let shared = SharedResourceCost::shared(
            crate::family::mem::resource_cost::HardwareClass::DiscreteCuda,
        );
        store.attach_shared_cost(Arc::clone(&shared));

        let cancel = AtomicBool::new(false);
        let mut rw = PingPongStaging::new(&ctx, 64 * 1024).expect("rw");
        let state = State::from_layout(&OnDevice(&ctx), &state_layout).expect("state");
        let plane = state.key_buffer(0).expect("k").bytes();
        let fed = 260usize;
        for slot in 0..attend_slots {
            let kb = vec![(slot as u8) + 1; plane];
            let vb = vec![(slot as u8) + 5; plane];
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
        }
        stream.synchronize().unwrap();

        let key: Vec<u32> = (1..=(fed as u32 + 1)).collect();
        assert!(
            store
                .save_loop_step_anchor(&ctx, &stream, &state, &key, AnchorKind::PostDecode, &cancel)
                .unwrap()
        );
        // Save a second anchor to evict the first anchor's cold blocks to NVMe.
        let other_key: Vec<u32> = (9000..=(9000 + fed as u32)).collect();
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
        assert!(
            store.telemetry_arc().snapshot().parked_blocks_nvme > 0,
            "anchor blocks must spill to NVMe for wave-thread guard verification"
        );

        let nvme_obs = Arc::new(AtomicUsize::new(0));
        let h2d_obs = Arc::new(AtomicUsize::new(0));
        let nvme_obs_cl = Arc::clone(&nvme_obs);
        let shared_nvme = Arc::clone(&shared);
        store.on_wave_nvme_read_for_test = Some(Arc::new(move || {
            // Pace wave 0 NVMe read slightly so parent thread is blocked on rx.recv().
            std::thread::sleep(std::time::Duration::from_millis(5));
            let snap = shared_nvme.snapshot_telemetry();
            assert!(
                snap.in_flight_nvme_read >= 1,
                "NVMe guard must be active inside wave read"
            );
            if nvme_obs_cl.fetch_add(1, Ordering::SeqCst) == 0 {
                assert_eq!(
                    snap.in_flight_pcie_h2d, 0,
                    "wave 0 pure NVMe read must have in_flight_pcie_h2d == 0"
                );
                let before_pcie_c = snap.pcie_contention_events;
                let _solo_h2d = shared_nvme.begin_transfer(TransferChannel::HostToDevicePcie);
                assert_eq!(
                    shared_nvme.snapshot_telemetry().pcie_contention_events,
                    before_pcie_c,
                    "no phantom PCIe contention during wave 0 pure NVMe phase"
                );
            }
        }));
        let h2d_obs_cl = Arc::clone(&h2d_obs);
        let shared_h2d = Arc::clone(&shared);
        store.on_wave_h2d_active_for_test = Some(Arc::new(move || {
            let snap = shared_h2d.snapshot_telemetry();
            assert_eq!(
                snap.in_flight_pcie_h2d, 1,
                "H2D guard must be active during wave H2D submission"
            );
            let before_c = snap.pcie_contention_events;
            let _peer = shared_h2d.begin_transfer(TransferChannel::HostToDevicePcie);
            assert_eq!(
                shared_h2d.snapshot_telemetry().pcie_contention_events,
                before_c + 1,
                "overlapped H2D must report PCIe contention"
            );
            h2d_obs_cl.fetch_add(1, Ordering::SeqCst);
        }));

        let mut probe = key.clone();
        probe.push(7777);
        let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).expect("cold_state");
        let n = store
            .restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1)
            .expect("restore");
        assert_eq!(n, key.len());
        assert!(
            nvme_obs.load(Ordering::SeqCst) >= 1,
            "NVMe wave hook must fire"
        );
        assert!(
            h2d_obs.load(Ordering::SeqCst) >= 1,
            "H2D wave hook must fire"
        );
        let after_ok = shared.snapshot_telemetry();
        assert_eq!(after_ok.in_flight_pcie_h2d, 0);
        assert_eq!(after_ok.in_flight_nvme_read, 0);
        assert!(after_ok.pcie_contention_events >= 1);

        // Verify unwind during H2D phase releases both flight guards cleanly back to 0.
        store.on_wave_nvme_read_for_test = None;
        store.on_wave_h2d_active_for_test = Some(Arc::new(|| {
            panic!("simulated restore wave H2D panic");
        }));
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ =
                store.restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1);
        }));
        assert!(panic_res.is_err());
        let after_unwind = shared.snapshot_telemetry();
        assert_eq!(after_unwind.in_flight_pcie_h2d, 0);
        assert_eq!(after_unwind.in_flight_nvme_read, 0);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn promote_fork_matches_multi_branch_and_tier_counts_stay_exact() {
        let (ns, ident) = test_ns_and_ident();
        let other_ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [9u8; 32],
            tokenizer_digest: [2u8; 32],
            adapter_digest: [3u8; 32],
            rope_and_layout_digest: ident.cache_config,
            tenant_scope: [0u8; 32],
        });
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 16,
            gdn_budget_bytes: 8 * 1024,
            park_budget_bytes: 16 * 1024,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .expect("store");
        let mk_anchor = |namespace, key: Vec<u32>, kind| SemanticGdnAnchor {
            namespace,
            key: Arc::from(key),
            kind,
            full_blocks: 0,
            block_chunks: Arc::from(Vec::new()),
            tail_rows: 0,
            tail_kv: Arc::from(Vec::new()),
            local_window_kv: Arc::from(Vec::new()),
            gdn: Arc::new(GdnSnapshot {
                buffers: Vec::new(),
            }),
            last_used_seq: 0,
            vram_owner_slot: None,
        };
        // A single anchor, then an entire chain, cannot be a fork. Neither a foreign
        // sibling nor a post-decode snapshot in this namespace witnesses divergence.
        let incoming = vec![7; 4096];
        store.push_anchor(mk_anchor(
            ns,
            incoming[..1024].to_vec(),
            AnchorKind::TurnPreThink,
        ));
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        let mut sibling = incoming[..2048].to_vec();
        sibling[1536] = 8;
        store.push_anchor(mk_anchor(
            other_ns,
            sibling.clone(),
            AnchorKind::TurnPreThink,
        ));
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        store.push_anchor(mk_anchor(
            ns,
            incoming[..2048].to_vec(),
            AnchorKind::TurnPreThink,
        ));
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        store.push_anchor(mk_anchor(ns, sibling.clone(), AnchorKind::PostDecode));
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        store.evict_anchor_at(3);
        // A sibling of the same length as a matching prefix must not be skipped.
        store.push_anchor(mk_anchor(ns, sibling, AnchorKind::TurnPreThink));
        // A closer post-decode prefix shadows the older turn until it is evicted.
        store.push_anchor(mk_anchor(
            ns,
            incoming[..1536].to_vec(),
            AnchorKind::PostDecode,
        ));
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        store.evict_anchor_at(4);
        assert!(store.promote_fork_ancestor_for_key(&incoming));
        assert_eq!(store.anchors[0].kind, AnchorKind::Fork);
        assert_eq!(store.anchors[2].kind, AnchorKind::TurnPreThink);
        assert!(!store.promote_fork_ancestor_for_key(&incoming));
        while !store.anchors.is_empty() {
            store.evict_anchor_at(0);
        }

        // Two prefix ancestors at lengths 4 and 8, plus diverging siblings matching lengths 5 and 9.
        store.push_anchor(mk_anchor(ns, vec![1, 2, 3, 4], AnchorKind::TurnPreThink));
        store.push_anchor(mk_anchor(
            ns,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            AnchorKind::TurnPreThink,
        ));
        store.push_anchor(mk_anchor(
            ns,
            vec![1, 2, 3, 4, 5, 99],
            AnchorKind::TurnPreThink,
        ));
        store.push_anchor(mk_anchor(
            ns,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 88],
            AnchorKind::TurnPreThink,
        ));
        store.push_anchor(mk_anchor(
            other_ns,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 77],
            AnchorKind::TurnPreThink,
        ));
        // Incoming key shares len 5 with anchor[2] (deepest ancestor len 4 -> idx 0) and len 9 with anchor[3] (len 8 -> idx 1).
        assert!(store.promote_fork_ancestor_for_key(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]));
        assert_eq!(store.anchors[0].kind, AnchorKind::Fork);
        assert_eq!(store.anchors[1].kind, AnchorKind::Fork);
        assert_eq!(store.anchors[2].kind, AnchorKind::TurnPreThink);
        assert_eq!(store.anchors[3].kind, AnchorKind::TurnPreThink);
        assert_eq!(store.anchors[4].kind, AnchorKind::TurnPreThink);
        // Repeating is a no-op.
        assert!(!store.promote_fork_ancestor_for_key(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]));

        // Verify incremental tier_counts match full block_tier scan across insert/overwrite/remove.
        let tally = |s: &SessionParkStore| {
            let mut c = [0u64; 3];
            for &t in s.block_tier.values() {
                c[SessionParkStore::tier_idx(t)] += 1;
            }
            c
        };
        let (a, b, c) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        store.set_block_tier(a, BlockTier::HostRam);
        store.set_block_tier(b, BlockTier::Nvme);
        store.set_block_tier(c, BlockTier::Peer);
        assert_eq!(store.tier_counts, [1, 1, 1]);
        assert_eq!(store.tier_counts, tally(&store));
        store.set_block_tier(a, BlockTier::Nvme);
        assert_eq!(store.tier_counts, [1, 0, 2]);
        assert_eq!(store.tier_counts, tally(&store));
        store.remove_block_tier(&b);
        store.remove_block_tier(&b);
        assert_eq!(store.tier_counts, [1, 0, 1]);
        assert_eq!(store.tier_counts, tally(&store));
    }

    #[test]
    fn lookup_key_tracks_identity_and_anchor_meta_dirty_gates_sync() {
        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 8 * 1024,
            park_budget_bytes: 16 * 1024,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(
            cfg,
            ns,
            ident.clone(),
            1,
            1,
            RecurrentKind::DeltaNet,
            2,
            32,
            true,
        )
        .expect("store");
        let cid = [0xABu8; 32];
        store.fill_lookup_key(&cid);
        assert_eq!(store.lookup_key, store.park_key_for(&cid));

        let mut ident2 = ident;
        ident2.model = [0x77u8; 32];
        store.set_identity(ns, ident2);
        store.fill_lookup_key(&cid);
        assert_eq!(store.lookup_key, store.park_key_for(&cid));

        // Initial sync publishes anchor_meta and clears dirty bit; repeated sync skips rebuild.
        assert!(store.anchor_meta_dirty.load(Ordering::Relaxed));
        store.sync_tier_gauges();
        assert!(!store.anchor_meta_dirty.load(Ordering::Relaxed));

        let anchor = SemanticGdnAnchor {
            namespace: ns,
            key: Arc::from(vec![1u32, 2, 3, 4]),
            kind: AnchorKind::PostDecode,
            full_blocks: 0,
            block_chunks: Arc::from(Vec::new()),
            tail_rows: 0,
            tail_kv: Arc::from(Vec::new()),
            local_window_kv: Arc::from(Vec::new()),
            gdn: Arc::new(GdnSnapshot {
                buffers: Vec::new(),
            }),
            last_used_seq: 0,
            vram_owner_slot: Some(7),
        };
        assert!(store.commit_anchor(anchor, None).unwrap());
        assert!(store.anchor_meta_dirty.load(Ordering::Relaxed));
        store.sync_tier_gauges();
        assert!(!store.anchor_meta_dirty.load(Ordering::Relaxed));
        assert!(
            store
                .telemetry_arc()
                .best_anchor_meta(&[1, 2, 3, 4, 5], 5)
                .is_some()
        );
        store.evict_anchor_at(0);
        assert!(store.anchor_meta_dirty.load(Ordering::Relaxed));
        store.sync_tier_gauges();
        assert!(
            store
                .telemetry_arc()
                .best_anchor_meta(&[1, 2, 3, 4, 5], 5)
                .is_none()
        );
    }

    #[test]
    fn shared_promotion_stager_gates_copy_on_nvme_backed_victims() {
        let (_ns, ident) = test_ns_and_ident();
        let make_key = |cid: &ChunkId| ParkKey {
            identity: ident.clone(),
            tokens: chunk_id_to_tokens(cid),
        };
        let payload_len = 256usize;
        let sample_key = make_key(&[0u8; 32]);
        let charge = sample_key.byte_len() + payload_len as u64;
        let mut ram = ParkStore::new(charge * 2);

        let v1 = [0x01u8; 32];
        let v2 = [0x02u8; 32];
        assert!(
            ram.park_with_evictions_shadow(
                make_key(&v1),
                ParkedPayload {
                    state: Vec::new(),
                    kv_rows: vec![1u8; payload_len],
                },
                false,
            )
            .unwrap()
            .is_empty()
        );
        assert!(
            ram.park_with_evictions_shadow(
                make_key(&v2),
                ParkedPayload {
                    state: Vec::new(),
                    kv_rows: vec![2u8; payload_len],
                },
                false,
            )
            .unwrap()
            .is_empty()
        );

        let s1 = [0xA1u8; 32];
        let s2 = [0xA2u8; 32];
        let mut refcounts = HashMap::new();
        refcounts.insert(s1, 2);
        refcounts.insert(s2, 2);
        let mut lookup_key = make_key(&[0u8; 32]);
        let bytes1 = vec![0x11u8; payload_len];
        let bytes2 = vec![0x22u8; payload_len];

        // When the LRU victim (`v1`) lacks NVMe backing, staging stops before copying any block.
        let mut stager = SharedPromotionStager::new(true, &ram);
        let mut checks = 0usize;
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s1, &bytes1, |_| {
            checks += 1;
            false
        });
        assert_eq!(checks, 1);
        assert!(stager.items.is_empty());
        assert_eq!(stager.verified_budget_left, Some(0));
        assert_eq!(lookup_key, make_key(&s1));
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s2, &bytes2, |_| {
            panic!("must not re-scan after verified_budget_left hits 0");
        });

        // When `v1` is NVMe-backed and `v2` is un-backed, one single prefix scan covers all
        // candidates and stages exactly one block without copying `s2`.
        let mut stager = SharedPromotionStager::new(true, &ram);
        let mut checks = 0usize;
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s1, &bytes1, |cid| {
            checks += 1;
            *cid == v1
        });
        // Duplicate `s1` is ignored without charging, scanning, or cloning.
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s1, &bytes1, |_| {
            panic!("must not re-scan for duplicate cid");
        });
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s2, &bytes2, |_| {
            panic!("must not re-scan once prefix budget is exhausted");
        });
        assert_eq!(checks, 2);
        assert_eq!(stager.items.len(), 1);
        assert_eq!(stager.items[0].0, s1);
        assert_eq!(stager.items[0].1, bytes1);
        assert_eq!(stager.verified_budget_left, Some(0));

        // When both victims are NVMe-backed, a single `O(victims)` scan stages both blocks.
        let mut stager = SharedPromotionStager::new(true, &ram);
        let mut checks = 0usize;
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s1, &bytes1, |_| {
            checks += 1;
            true
        });
        stager.maybe_stage(&ram, &refcounts, &mut lookup_key, s2, &bytes2, |_| {
            panic!("must reuse verified prefix budget instead of rescanning");
        });
        assert_eq!(checks, 2);
        assert_eq!(stager.items.len(), 2);
        assert_eq!(stager.verified_budget_left, Some(0));
    }

    #[test]
    fn speculative_block_anchor_evicts_before_leaf_and_promotes_to_fork_on_reuse_or_diverge() {
        let (ns, ident) = test_ns_and_ident();
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 64 * 1024,
            park_budget_bytes: 64 * 1024,
            block_tokens: 128,
            ..SessionParkConfig::default()
        };
        let mut store = SessionParkStore::new_host(
            cfg.clone(),
            ns,
            ident.clone(),
            1,
            1,
            RecurrentKind::DeltaNet,
            2,
            32,
            true,
        )
        .expect("store");
        let mk_anchor = |key: Vec<u32>, kind, seq| SemanticGdnAnchor {
            namespace: ns,
            key: Arc::from(key),
            kind,
            full_blocks: 0,
            block_chunks: Arc::from(Vec::new()),
            tail_rows: 0,
            tail_kv: Arc::from(Vec::new()),
            local_window_kv: Arc::from(Vec::new()),
            gdn: Arc::new(GdnSnapshot {
                buffers: Vec::new(),
            }),
            last_used_seq: seq,
            vram_owner_slot: None,
        };

        // 4 sole surviving user TurnPreThink anchors + 4 speculative Block anchors (8/8 full).
        for i in 0u32..4 {
            store.push_anchor(mk_anchor(
                vec![100 + i, 1, 2],
                AnchorKind::TurnPreThink,
                u64::from(i + 1),
            ));
        }
        for i in 0u32..4 {
            store.push_anchor(mk_anchor(
                vec![200 + i, 1, 2],
                AnchorKind::Block,
                u64::from(10 + i),
            ));
        }
        // Oldest speculative Block (idx 4) is evicted before older sole TurnPreThink (seq 1..4).
        assert_eq!(store.pick_anchor_victim(None), Some(4));

        // Restoring a speculative Block promotes it to Fork, protecting it above sole TurnPreThink.
        let hit_anchor = store.anchors[4].clone();
        store.commit_loaded_restore(4, &hit_anchor, Vec::new());
        assert_eq!(store.anchors[4].kind, AnchorKind::Fork);
        assert_eq!(store.pick_anchor_victim(None), Some(5));

        // Committing a diverging sibling sharing a prefix covering a Block promotes it to Fork.
        store.push_anchor(mk_anchor(vec![300, 1, 2, 3], AnchorKind::Block, 50));
        store.push_anchor(mk_anchor(
            vec![300, 1, 2, 3, 4, 99],
            AnchorKind::TurnPreThink,
            51,
        ));
        assert!(store.promote_fork_ancestor_for_key(&[300, 1, 2, 3, 4, 77]));
        let promoted = store
            .anchors
            .iter()
            .find(|a| a.key.as_ref() == [300, 1, 2, 3])
            .expect("block anchor");
        assert_eq!(promoted.kind, AnchorKind::Fork);

        // Incoming speculative Block extending a sole PostDecode must evict a tier-4 Block,
        // never its own chain's sole surviving leaf, and must not downgrade PostDecode on exact key.
        let mut chain_store =
            SessionParkStore::new_host(cfg, ns, ident, 1, 1, RecurrentKind::DeltaNet, 2, 32, true)
                .expect("store");
        chain_store.push_anchor(mk_anchor(vec![400, 1, 2], AnchorKind::PostDecode, 1));
        for i in 0u32..7 {
            chain_store.push_anchor(mk_anchor(
                vec![500 + i, 1, 2],
                AnchorKind::Block,
                u64::from(10 + i),
            ));
        }
        assert!(
            chain_store
                .commit_anchor(
                    mk_anchor(vec![400, 1, 2, 3, 4], AnchorKind::Block, 20),
                    None
                )
                .expect("commit extending block")
        );
        assert!(
            chain_store
                .anchors
                .iter()
                .any(|a| a.key.as_ref() == [400, 1, 2] && a.kind == AnchorKind::PostDecode),
            "sole PostDecode must survive speculative Block extending its chain"
        );
        assert!(
            chain_store
                .commit_anchor(mk_anchor(vec![400, 1, 2], AnchorKind::Block, 21), None)
                .expect("commit duplicate key block")
        );
        assert!(
            chain_store
                .anchors
                .iter()
                .any(|a| a.key.as_ref() == [400, 1, 2] && a.kind == AnchorKind::PostDecode),
            "duplicate-key Block must not downgrade PostDecode"
        );
    }

    #[test]
    fn recurrent_kinds_isolate_namespaces_and_none_and_deltanet_keep_the_base_digest() {
        let base = [0x42u8; 32];
        assert_eq!(
            mix_step_state_recurrent_digest(base, RecurrentKind::None),
            base
        );
        assert_eq!(
            mix_step_state_recurrent_digest(base, RecurrentKind::DeltaNet),
            base
        );
        // Every tagged kind gets its own digest: a GDP record has the DeltaNet buffer shape and
        // a different meaning, and a conv or mamba record has its own shape.
        let tagged = [
            RecurrentKind::DeltaProduct,
            RecurrentKind::ConvOnly,
            RecurrentKind::Mamba,
        ];
        for (i, kind) in tagged.iter().enumerate() {
            let digest = mix_step_state_recurrent_digest(base, *kind);
            assert_ne!(digest, base, "{kind:?}");
            for other in &tagged[..i] {
                assert_ne!(
                    digest,
                    mix_step_state_recurrent_digest(base, *other),
                    "{kind:?} vs {other:?}"
                );
            }
        }
        assert_eq!(
            park_recurrent_kind_from_step(2, Some(StepRecurrentKind::DeltaProduct)).unwrap(),
            RecurrentKind::DeltaProduct
        );

        let text_id = TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            generation_config_json: [3u8; 32],
            chat_template_jinja: [4u8; 32],
        };
        let meta = vec![AttentionVisitMeta {
            kind: AttentionVisitKind::Global,
            row_bytes: 512,
        }];
        // The mixed-device namespace carries one layout-hash code per kind: every pair differs.
        let mixed = |kind| {
            namespace_for_mixed_device(
                "mamba-test",
                "00",
                &text_id,
                "q8",
                &meta,
                kind,
                "q8",
                128,
                1,
            )
        };
        let mut mixed_digests = Vec::new();
        for kind in [
            RecurrentKind::DeltaNet,
            RecurrentKind::ConvOnly,
            RecurrentKind::Mamba,
            RecurrentKind::DeltaProduct,
        ] {
            let (_, _, spec) = mixed(kind);
            let digest = spec.rope_and_layout_digest;
            for (other_kind, other) in &mixed_digests {
                assert_ne!(digest, *other, "{kind:?} vs {other_kind:?}");
            }
            mixed_digests.push((kind, digest));
        }
        let (ns_mamba, ident_mamba, _) = mixed(RecurrentKind::Mamba);
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            block_tokens: 128,
            gdn_budget_bytes: 4096,
            park_budget_bytes: 4096,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let store = SessionParkStore::new_host_mixed(
            cfg,
            ns_mamba,
            ident_mamba,
            meta,
            1,
            RecurrentKind::Mamba,
            2,
            128,
            true,
            false,
            128 * 512 * 2,
        )
        .expect("mamba mixed host store");
        assert_eq!(store.recurrent_kind(), RecurrentKind::Mamba);

        let mut hdr_bytes = [0u8; 24];
        hdr_bytes[..4].copy_from_slice(b"GGUF");
        hdr_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        let header =
            crate::weights::GgufHeader::parse(&mut &hdr_bytes[..], hdr_bytes.len() as u64, 1024)
                .expect("parse minimal GGUF header");
        let pos_enc = crate::family::step::layout::PositionEncoding::None;
        let step_ns = |kind: RecurrentKind| {
            namespace_for_step_state(
                &header,
                &text_id,
                &pos_enc,
                (6, 23, 2, 128),
                (true, false),
                crate::family::kv_format::KvTransformMeta::NONE,
                kind,
                128,
                7,
            )
            .0
        };
        let step = [
            RecurrentKind::DeltaNet,
            RecurrentKind::DeltaProduct,
            RecurrentKind::ConvOnly,
            RecurrentKind::Mamba,
        ]
        .map(step_ns);
        for (i, ns) in step.iter().enumerate() {
            for other in &step[..i] {
                assert_ne!(ns.rope_and_layout_digest, other.rope_and_layout_digest);
            }
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn loop_step_park_recurrent_kind_namespace_and_packed_kv_refusal() {
        use crate::family::kv_format::{KvPlanePair, KvTransformMeta};
        assert_eq!(
            park_recurrent_kind_from_step(0, Some(StepRecurrentKind::DeltaProduct)).unwrap(),
            RecurrentKind::None
        );
        assert_eq!(
            park_recurrent_kind_from_step(1, Some(StepRecurrentKind::Mamba)).unwrap(),
            RecurrentKind::Mamba
        );
        assert!(park_recurrent_kind_from_step(1, None).is_err());

        let base_spec = StepPlanSpec::with_geometry(
            "loop-park-parity",
            1,
            16,
            32,
            1,
            32,
            2,
            128,
            true,
            (0, [0; 4], 10_000.0, 1.0, 4096),
        );
        let ns_delta =
            namespace_for_loop_step_with_kind(&base_spec, true, 128, RecurrentKind::DeltaNet).0;
        let ns_mamba =
            namespace_for_loop_step_with_kind(&base_spec, true, 128, RecurrentKind::Mamba).0;
        let ns_conv =
            namespace_for_loop_step_with_kind(&base_spec, true, 128, RecurrentKind::ConvOnly).0;
        let ns_product =
            namespace_for_loop_step_with_kind(&base_spec, true, 128, RecurrentKind::DeltaProduct).0;
        for other in [&ns_delta, &ns_mamba, &ns_conv] {
            assert_ne!(
                ns_product.rope_and_layout_digest,
                other.rope_and_layout_digest
            );
        }
        assert_ne!(
            ns_delta.rope_and_layout_digest,
            ns_mamba.rope_and_layout_digest
        );
        assert_ne!(
            ns_delta.rope_and_layout_digest,
            ns_conv.rope_and_layout_digest
        );
        assert_ne!(
            ns_mamba.rope_and_layout_digest,
            ns_conv.rope_and_layout_digest
        );

        assert!(
            SessionParkStore::refuse_packed_kv_for_spec(
                &base_spec.clone().with_kv_pair(KvPlanePair::INT8_G32)
            )
            .is_ok()
        );
        let packed = KvPlanePair::uniform(KvFormat::INT4_G32, KvTransformMeta::NONE);
        assert!(
            SessionParkStore::refuse_packed_kv_for_spec(&base_spec.clone().with_kv_pair(packed))
                .is_err()
        );
        assert!(
            SessionParkStore::refuse_packed_kv_for_spec(
                &base_spec.with_visit_kv_pairs(vec![packed]).unwrap()
            )
            .is_err()
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn restore_loop_step_anchor_gdn_guard_boundary_on_cuda() {
        use crate::family::step::layout::{KV_INT8_G32, StepStateLayout};
        use crate::family::step::scratch::OnDevice;
        use crate::kernels::cuda::device_present;
        use std::sync::atomic::AtomicUsize;

        let test_name =
            "family::session_park::tests::restore_loop_step_anchor_gdn_guard_boundary_on_cuda";
        if !device_present(test_name) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda");
        let stream = ctx.stream().expect("stream");
        let rows = 512usize;
        let hkv = 2usize;
        let hd = 256usize;
        let attend_slots = 2usize;
        // GDN-capable layout with real delta ring + record buffers so restore enqueues async GDN
        // H2D uploads BEFORE Wave 0 NVMe read.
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
            .expect("layout");
        let spec = StepPlanSpec::from_parts(
            "session_park_gdn_guard_boundary",
            [2, 128, 256, attend_slots],
            [8, hkv, hd],
            true,
            (64, [16, 16, 16, 16], 10_000.0, 1.0, 4096),
        );
        let spill_dir = tempfile::tempdir().expect("tempdir");
        let blk_bytes = hkv * 128 * (hd + 16) * 2;
        let cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 16 * 1024 * 1024,
            // Force NVMe spill so restore executes the pipelined NVMe wave thread.
            park_budget_bytes: blk_bytes as u64 + 512,
            nvme_dir: Some(spill_dir.path().join("spill")),
            nvme_max_bytes: Some(16 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let mut store =
            SessionParkStore::from_loop_step_config(&ctx, &spec, true, cfg).expect("store");
        let shared = SharedResourceCost::shared(
            crate::family::mem::resource_cost::HardwareClass::DiscreteCuda,
        );
        store.attach_shared_cost(Arc::clone(&shared));

        let cancel = AtomicBool::new(false);
        let mut rw = PingPongStaging::new(&ctx, 64 * 1024).expect("rw");
        let state = State::from_layout(&OnDevice(&ctx), &state_layout).expect("state");
        assert!(
            state.delta_buffers_opt().is_some(),
            "test must exercise a GDN-capable state with delta ring + record buffers"
        );
        let plane = state.key_buffer(0).expect("k").bytes();
        let fed = 260usize;
        for slot in 0..attend_slots {
            let kb = vec![(slot as u8) + 1; plane];
            let vb = vec![(slot as u8) + 5; plane];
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
        }
        let (ring_buf, rec_buf) = state.delta_buffers_opt().unwrap();
        let ring_bytes = vec![0x3Cu8; ring_buf.bytes()];
        let rec_bytes = vec![0x5Au8; rec_buf.bytes()];
        rw.write_device_chunked(&ctx, &stream, ring_buf, 0, &ring_bytes)
            .unwrap();
        rw.write_device_chunked(&ctx, &stream, rec_buf, 0, &rec_bytes)
            .unwrap();
        stream.synchronize().unwrap();

        let key: Vec<u32> = (1..=(fed as u32 + 1)).collect();
        assert!(
            store
                .save_loop_step_anchor(&ctx, &stream, &state, &key, AnchorKind::PostDecode, &cancel)
                .unwrap()
        );
        let other_key: Vec<u32> = (9000..=(9000 + fed as u32)).collect();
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
        assert!(
            store.telemetry_arc().snapshot().parked_blocks_nvme > 0,
            "GDN anchor blocks must spill to NVMe for wave-thread verification"
        );

        let wave0_gdn_obs = Arc::new(AtomicUsize::new(0));
        let wave0_gdn_obs_cl = Arc::clone(&wave0_gdn_obs);
        let shared_nvme = Arc::clone(&shared);
        store.on_wave_nvme_read_for_test = Some(Arc::new(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            let snap = shared_nvme.snapshot_telemetry();
            assert!(
                snap.in_flight_nvme_read >= 1,
                "NVMe guard must be active inside Wave 0 read"
            );
            // Because GDN H2D was enqueued BEFORE Wave 0, `in_flight_pcie_h2d` MUST be 1 during
            // Wave 0 NVMe read and a peer PCIe transfer MUST observe contention.
            assert_eq!(
                snap.in_flight_pcie_h2d, 1,
                "GDN H2D guard must be active during overlapped Wave 0 NVMe read"
            );
            let before_pcie_c = snap.pcie_contention_events;
            let _peer_h2d = shared_nvme.begin_transfer(TransferChannel::HostToDevicePcie);
            assert_eq!(
                shared_nvme.snapshot_telemetry().pcie_contention_events,
                before_pcie_c + 1,
                "peer H2D during overlapped GDN DMA + Wave 0 NVMe phase must report PCIe contention"
            );
            wave0_gdn_obs_cl.fetch_add(1, Ordering::SeqCst);
        }));

        let mut probe = key.clone();
        probe.push(7777);
        let cold_state = State::from_layout(&OnDevice(&ctx), &state_layout).expect("cold_state");
        let n = store
            .restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1)
            .expect("GDN restore");
        assert_eq!(n, key.len());
        assert!(
            wave0_gdn_obs.load(Ordering::SeqCst) >= 1,
            "Wave 0 hook must observe overlapped GDN H2D guard"
        );
        let after_ok = shared.snapshot_telemetry();
        assert_eq!(after_ok.in_flight_pcie_h2d, 0);
        assert_eq!(after_ok.in_flight_nvme_read, 0);
        assert!(after_ok.pcie_contention_events >= 1);

        // Verify unwind during Wave 0 NVMe read (while GDN H2D guard is ALREADY held!) releases
        // both the GDN H2D guard and the NVMe guard cleanly back to 0.
        store.on_wave_nvme_read_for_test = Some(Arc::new(|| {
            panic!("simulated wave-0 panic while GDN H2D guard is held");
        }));
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ =
                store.restore_loop_step_anchor(&ctx, &stream, &cold_state, &probe, probe.len() - 1);
        }));
        assert!(panic_res.is_err());
        let after_unwind = shared.snapshot_telemetry();
        assert_eq!(after_unwind.in_flight_pcie_h2d, 0);
        assert_eq!(after_unwind.in_flight_nvme_read, 0);
        crate::kernels::cuda::record_device_test_passed(test_name);
    }
}
