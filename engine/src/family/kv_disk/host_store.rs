//! The disk tier behind a family's host prefix store. A family whose saved prefixes are copies in
//! host memory (`PrefixStore<Snapshot, Path>`) describes them with a [`HostFamily`]. The
//! description gives snapshot positions, reader-visible bytes, object layout, and rebuild logic
//! from a checked read. Everything else lives here, once. This covers spill policy (past the
//! watermark during short host memory), chunked write-behind, graceful-stop writes, hit promotion,
//! and fallback on a damaged entry. The family keeps its own store and its own restore.

use super::tier::{SharedStored, spill_picks_shared, stop_picks_shared};
use super::{
    AdaptivePumpInputs, Capture, DiskMiss, DiskTier, Held, Hit, KvCacheSettings, KvDisk,
    LoadIdentity, MIN_POSITIONS, ObjectRole, PUMP_IDLE_BYTES, Plan, PumpPhase, Reason, Resolved,
    Run, SlabLayout, SlotBytes, adaptive_pump_budget, adaptive_pump_enabled, drain_bound,
    host_memory_is_short, hurry_flag, restore_report, retry_while_removed, spill_candidates,
    start_line, start_plan,
};
use crate::{
    EngError,
    family::{
        expert_bank::disk_store::H64,
        mem::resource_cost::{
            ContentionState, ResourceCostEstimator, SharedResourceCost, StorageCalibrationInput,
            TransferChannel,
        },
        session::{PrefixStore, SaveKind},
    },
    sched::job::{PrefixSource, PrefixTier},
};
use std::{
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

/// Lookups one restore may spend on entries that turn out damaged.
const PROMOTE_ATTEMPTS: usize = 3;

/// What the disk tier sees of one stored snapshot: the positions it covers, the host bytes it
/// holds and a reader of them.
pub(crate) struct SnapshotView {
    pub(crate) positions: usize,
    pub(crate) bytes: u64,
    /// A second owner of the snapshot's bytes, to copy out of while the store still holds it.
    pub(crate) slot: Rc<dyn SlotBytes>,
}

/// What a family tells the tier about its host snapshots.
pub(crate) trait HostFamily {
    type Snapshot;
    type Path: PartialEq + Clone;
    /// Where the bytes of a disk read land before they become a snapshot.
    type Landing;

    /// What the disk may take of a snapshot, or `None` for one that cannot be written (an entry
    /// that is not kept in host memory).
    fn view(&self, snapshot: &Self::Snapshot) -> Option<SnapshotView>;
    /// The slot to read `snapshot` from for a family that builds its host copy on demand
    /// because its state lives in device memory. The copy lives while the queued write holds the
    /// slot. The tier calls this method before queueing a snapshot for a write. An error leaves the
    /// snapshot out of the queue. Families whose snapshot already lives in host memory keep the
    /// default, and the view's slot serves.
    fn prepare(&self, _snapshot: &Self::Snapshot) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        Ok(None)
    }
    /// Incremental variant of [`Self::prepare`]. For `skip_prefix_rows > 0`, every `PageChunk`
    /// object covering rows `< skip_prefix_rows` already resides on disk. Thus a device-backed
    /// family may read back only fixed state and attention rows `skip_prefix_rows..positions`.
    /// Defaults to [`Self::prepare`].
    fn prepare_incremental(
        &self,
        snapshot: &Self::Snapshot,
        _skip_prefix_rows: usize,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        self.prepare(snapshot)
    }
    /// Whether background spills (`Watermark`/`Budget`) should avoid eagerly preparing a second
    /// device host copy while a prior spill is still in flight. True for device-authoritative
    /// unified-memory families so concurrent multi-GB readbacks never starve active decode and
    /// each spill can reuse `PageChunk` frames published by the previous one.
    fn serializes_device_prepare(&self) -> bool {
        false
    }
    /// The host memory a stored entry may still take, read now. This method returns `None` for an
    /// unreadable figure, which the spill check counts as short and a landing counts as room. The
    /// default is the room a save of an entry is admitted against
    /// ([`crate::family::mem::entry_room_bytes`]). Thus a read lands wherever a save of the same
    /// entry is admitted. A family under its own memory budget bounds the figure by its remaining
    /// memory budget.
    fn host_available(&self) -> Option<u64> {
        crate::family::mem::entry_room_bytes("kv disk")
    }
    /// The bytes of snapshots the host store may hold before the tier writes the oldest to disk,
    /// for a family whose planner funds a figure. `None` leaves the count watermark and the host's
    /// free memory to decide.
    fn host_budget(&self) -> Option<u64> {
        default_host_budget(self.resident_bytes())
    }
    /// The host bytes the engine already holds resident (excluded from the default budget). This is
    /// the process's resident set, which includes pinned buffers. A family whose memory lives
    /// outside that set (the Mac's device arrays) reads its own figure.
    fn resident_bytes(&self) -> u64 {
        crate::family::mem::process_resident_bytes()
    }
    /// The layout of an entry of `positions`, or why this load cannot hold one that long.
    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError>;
    fn candidate_layout(&self, candidate: &super::Candidate) -> Result<SlabLayout, EngError> {
        let positions = candidate.key_len - 1;
        if candidate.legacy {
            self.legacy_layout(positions)
        } else {
            self.layout(positions)
        }
    }
    /// The layout of a compatible legacy entry of `positions` admitted for lossless migration.
    fn legacy_layout(&self, _positions: usize) -> Result<SlabLayout, EngError> {
        Err(EngError::BadRequest(
            "this family does not support legacy disk migration".into(),
        ))
    }
    /// Makes room for a snapshot of `positions` laid out as `layout`: a free slot, or host memory.
    /// `tier` lets a family give up the spills that hold the slots it needs.
    fn begin_landing(
        &mut self,
        tier: &mut DiskTier,
        positions: usize,
        layout: &SlabLayout,
    ) -> Result<Self::Landing, EngError>;
    /// Puts `part`, which belongs at `slab` of the entry's slab, into the landing.
    fn place(&self, landing: &mut Self::Landing, slab: usize, part: &[u8]) -> Result<(), EngError>;
    /// Exposes the contiguous host backing slice of `landing` (where available) for direct
    /// parallel scatter of checked objects by `KvDisk` without intermediate chunk copies.
    fn landing_bytes_mut(_landing: &mut Self::Landing) -> Option<&mut [u8]> {
        None
    }
    /// Scoped alternative to [`Self::landing_bytes_mut`] for landings whose contiguous host buffer
    /// sits behind interior mutability (for example DMA-pinned `RefCell<PinnedBuf>` slots).
    /// Returns `Some(result)` after `read` runs against the backing slice. Returns `None` to fall
    /// back to [`Self::place`].
    fn with_landing_bytes_mut<R>(
        _landing: &mut Self::Landing,
        _read: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        None
    }
    /// The snapshot a filled landing becomes.
    fn finish_landing(
        &mut self,
        landing: Self::Landing,
        positions: usize,
    ) -> Result<Self::Snapshot, EngError>;
    /// Losslessly converts a checked legacy landing into a live canonical snapshot.
    fn finish_legacy_landing(
        &mut self,
        _landing: Self::Landing,
        _positions: usize,
    ) -> Result<Self::Snapshot, EngError> {
        Err(EngError::BadRequest(
            "this family does not support legacy disk migration".into(),
        ))
    }
}

/// The layout of an entry with one object per part, placed back to back in one slab in the given
/// order. A family that cuts a snapshot per layer supplies the byte size of each layer.
pub(crate) fn object_per_part(part_bytes: &[usize]) -> SlabLayout {
    let mut at = 0;
    let objects = part_bytes
        .iter()
        .map(|&bytes| {
            let run = Run { slab: at, bytes };
            at += bytes;
            vec![run]
        })
        .collect();
    SlabLayout {
        objects,
        roles: vec![ObjectRole::Pages; part_bytes.len()],
    }
}

pub(crate) use crate::alloc_zeroed_bytes;

/// A landing in a vector of host memory for a family whose snapshot is one. The tier checks the
/// layout against the `available` host memory the family reads, including its own budget bound. The
/// allocation is fallible. It uses OS `alloc_zeroed` so large buffers skip eager user-space
/// zero-fill before restore overwrites them. This keeps gaps safely zeroed and leaves untouched
/// pages unfaulted on early failure or cancellation. Unknown availability counts as room.
pub(crate) fn vec_landing(
    label: &str,
    layout: &SlabLayout,
    available: Option<u64>,
) -> Result<Vec<u8>, EngError> {
    let total = slab_bytes(layout);
    if let Some(room) = available.filter(|&room| total as u64 > room) {
        return Err(EngError::MemoryPlan(format!(
            "{label}: an entry of {total} B is over the {room} B of room the host has for one"
        )));
    }
    alloc_zeroed_bytes(label, total)
}

/// Copies `part` to `slab` of a vector landing.
pub(crate) fn place_in_vec(data: &mut [u8], slab: usize, part: &[u8]) -> Result<(), EngError> {
    let end = slab
        .checked_add(part.len())
        .filter(|end| *end <= data.len())
        .ok_or_else(|| EngError::BadRequest("kv disk: a part past the snapshot".into()))?;
    data[slab..end].copy_from_slice(part);
    Ok(())
}

pub(crate) type Store<F> = PrefixStore<<F as HostFamily>::Snapshot, <F as HostFamily>::Path>;

fn capture_of(kind: SaveKind) -> Capture {
    match kind {
        SaveKind::Tip => Capture::Tip,
        SaveKind::Root | SaveKind::Periodic | SaveKind::Block => Capture::Periodic,
    }
}

fn kind_of(capture: Capture) -> SaveKind {
    match capture {
        Capture::Tip => SaveKind::Tip,
        Capture::Periodic => SaveKind::Periodic,
    }
}

/// A stored snapshot as a spill. Returns `None` for a snapshot too short to repay a read or with a
/// key other than positions plus pending token.
pub(crate) fn held_of<F: HostFamily>(
    family: &F,
    key: &[u32],
    kind: SaveKind,
    snapshot: &F::Snapshot,
    reason: Reason,
    tenant_scope: Option<&str>,
) -> Option<Held> {
    let prepared = match family.prepare(snapshot) {
        Ok(prepared) => prepared,
        Err(error) => {
            eprintln!("kv disk: a snapshot could not be prepared for a write: {error:?}");
            return None;
        }
    };
    let mut view = family.view(snapshot)?;
    if let Some(slot) = prepared {
        view.slot = slot;
    }
    if view.positions < MIN_POSITIONS || key.len() != view.positions + 1 {
        return None;
    }
    Some(Held {
        reason,
        slot: view.slot,
        key: key.to_vec(),
        capture: capture_of(kind),
        positions: view.positions,
        bytes: view.bytes,
        reused_objects: Vec::new(),
        tenant_scope: tenant_scope
            .filter(|s| !s.is_empty())
            .map(std::sync::Arc::from),
    })
}

/// The bytes a slab of this layout spans.
fn slab_bytes(layout: &SlabLayout) -> usize {
    layout
        .flat()
        .iter()
        .map(|run| run.slab + run.bytes)
        .max()
        .unwrap_or(0)
}

/// Plans the tier of `family_key`'s engines from the config member, the environment, and the build
/// default. Logs one line explaining an inactive tier. A malformed override stops startup. The tier
/// finds an unusable directory later during open and stays off.
pub(crate) fn plan_tier(
    settings: Option<&KvCacheSettings>,
    family_key: &'static str,
    label: &str,
) -> Result<Option<(Resolved, &'static str)>, EngError> {
    match start_plan(settings, family_key, None)? {
        Plan::Off(reason) => {
            eprintln!("{label}: kv disk tier off: {reason}");
            Ok(None)
        }
        Plan::On { resolved, origin } => Ok(Some((resolved, origin))),
    }
}

/// Like [`plan_tier`], but stays off without explicit `kv_cache` configuration or environment
/// opt-in. Never auto-opens a default cache directory.
pub(crate) fn plan_tier_explicit(
    settings: Option<&KvCacheSettings>,
    family_key: &'static str,
    label: &str,
) -> Result<Option<(Resolved, &'static str)>, EngError> {
    let env = crate::family::kv_disk::KvEnv::from_process().for_family(family_key);
    match crate::family::kv_disk::start_plan_with(
        settings,
        None,
        &env,
        false,
        crate::family::kv_disk::free_bytes,
    )? {
        Plan::Off(reason) => {
            eprintln!("{label}: kv disk tier off: {reason}");
            Ok(None)
        }
        Plan::On { resolved, origin } => Ok(Some((resolved, origin))),
    }
}

/// Silently checks whether [`plan_tier_explicit`] would arm the disk tier for `family_key`,
/// returning its origin (`"config"` or `"environment"`) without emitting a duplicate off-log.
pub(crate) fn plan_explicit_origin(
    settings: Option<&KvCacheSettings>,
    family_key: &'static str,
) -> Result<Option<&'static str>, EngError> {
    let env = crate::family::kv_disk::KvEnv::from_process().for_family(family_key);
    match crate::family::kv_disk::start_plan_with(
        settings,
        None,
        &env,
        false,
        crate::family::kv_disk::free_bytes,
    )? {
        Plan::Off(_) => Ok(None),
        Plan::On { origin, .. } => Ok(Some(origin)),
    }
}

/// Conservative NVMe read throughput fallback (bytes/ms = 400 MB/s) before the first observed
/// checked disk restore completes, plus fixed manifest, open, and check overhead (ms).
const WARMUP_DISK_READ_BYTES_PER_MS: f64 = 400_000.0;
const DISK_READ_BASE_OVERHEAD_MS: f64 = 12.0;
const DISK_READ_EWMA_ALPHA: f64 = 0.30;
/// Faster downward EWMA adaptation applied after detection of sustained read degradation.
const DEGRADED_READ_EWMA_ALPHA: f64 = 0.50;
/// Read throughput floor (220 MB/s, corresponding to `HEALTHY_DEFAULT_PROBE_FLOOR_BPS * 2.2`)
/// below which consecutive slow restores are classified as sustained storage degradation.
const DEGRADED_READ_BYTES_PER_MS: f64 = 220_000.0;
/// Consecutive degraded reads required before invalidating the persisted probe cache and
/// stepping down live concurrency (hysteresis against single transient blips).
const DEGRADED_READ_STREAK_TRIGGER: u32 = 2;
/// Consecutive healthy reads required to clear runtime storage degradation on a running engine.
const HEALTHY_READ_STREAK_RECOVERY: u32 = 2;
/// Minimum checked restore payload (4 MiB) required before classifying a read as sustained storage
/// degradation or saving calibrated read throughput into the device profile. This prevents tiny
/// reads dominated by open and check overhead from skewing sustained NVMe throughput calibration.
const PROFILE_READ_MIN_BYTES: u64 = 4 << 20;
const MIN_DISK_READ_BYTES_PER_MS: f64 = 50_000.0;
const MAX_DISK_READ_BYTES_PER_MS: f64 = 20_000_000.0;

/// Outcome of attempting to start an asynchronous disk promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsyncPromoteStart {
    /// No longer prefix exists on disk, or host RAM refused admission. Proceed synchronously.
    NotNeeded,
    /// Concurrent reader cap reached, the same prefix is already being read, or combined in-flight
    /// landing bytes would exceed host room. The caller should queue or retry.
    Busy,
    /// Background NVMe read and SHA-256 check started under this opaque promotion ID.
    Started(u64),
}

type SharedEntry<'a, S> = (&'a std::sync::Arc<[u32]>, SaveKind, &'a S, Option<&'a str>);

fn shared_stored_views<'a, S>(entries: &[SharedEntry<'a, S>]) -> Vec<SharedStored<'a>> {
    entries
        .iter()
        .map(|&(key, kind, _, tenant_scope)| SharedStored {
            key,
            tip: kind == SaveKind::Tip,
            tenant_scope,
        })
        .collect()
}

struct AsyncPromoteJob {
    job_id: u64,
    read_id: u64,
    candidate_sha: H64,
    tenant_scope: Option<String>,
    reserved_landing_bytes: u64,
    prompt: Vec<u32>,
    cancel: Arc<AtomicBool>,
    began: Instant,
    attempts_left: usize,
}

fn with_store_tenant_scope<S, P, R>(
    store: &mut PrefixStore<S, P>,
    scope: Option<&str>,
    f: impl FnOnce(&mut PrefixStore<S, P>) -> R,
) -> R {
    let prev = store.tenant_scope().map(str::to_owned);
    store.set_tenant_scope(scope);
    let out = f(store);
    store.set_tenant_scope(prev.as_deref());
    out
}

/// The disk tier of one engine whose prefixes live in a host store.
pub(crate) struct HostStoreDisk {
    pub(crate) tier: DiskTier,
    label: &'static str,
    /// An operator's bound on the bytes of snapshots the host store holds, which replaces the
    /// family's own (`FIFI_KV_CACHE_HOST_BYTES`).
    pub(crate) host_bytes: Option<u64>,
    /// Startup wall-promotion throughput prior (bytes/ms) derived from the O_DIRECT probe.
    warmup_read_bytes_per_ms: f64,
    /// Observed end-to-end NVMe promotion throughput EWMA (bytes/ms, including host landing
    /// allocation + checked read), for tier-aware SLO admission.
    ewma_read_bytes_per_ms: Option<f64>,
    /// Calibrated dual-regime restoration breakeven cost model (`T_restore + T_delta <= T_cold`).
    cost: super::cost::RestoreCostModel,
    /// Number of disk promotion lookups skipped because recomputation was estimated faster.
    cost_skipped: u64,
    /// Observed EWMA mean absolute deviation of NVMe promotion throughput (bytes/ms), for
    /// confidence-aware conservative upper-bound restore estimates (F3d).
    ewma_read_dev_bytes_per_ms: Option<f64>,
    /// Rolling empirical read distribution (P50/P95/P99 slow-tail throughput, payload scale,
    /// trend, and learned pipeline overlap).
    read_dist: super::cost_model::ReadDistributionTracker,
    /// Running F3d.3 shadow-mode prediction accuracy and counterfactual audit counters.
    shadow_audit: super::cost_model::ShadowAuditCounters,
    /// Total calibrated checked read samples observed (loaded + live).
    observed_read_samples: u32,
    /// Consecutive slow reads observed below `DEGRADED_READ_BYTES_PER_MS` (hysteresis).
    degraded_read_streak: u32,
    /// Consecutive healthy reads observed at or above `DEGRADED_READ_BYTES_PER_MS`.
    healthy_read_streak: u32,
    /// Active off-thread NVMe promotions (bounded by drive health + host RAM admission).
    async_promotes: Vec<AsyncPromoteJob>,
    next_promote_id: u64,
    /// Shared resource-cost estimator fed from F3d storage calibration without duplicating probes.
    cost_estimator: ResourceCostEstimator,
    /// Monotonic origin for `cost_estimator` sample ages.
    opened_at: Instant,
    /// True for multi-session configurations where concurrent sessions may issue competing async
    /// disk restores. In solo reads, this reserves 1 `ODirectRing` for a peer. False for
    /// single-session serial executors so solo restores may use the full `READ_WORKERS` ring pool.
    allow_concurrent_readers: bool,
    /// Ring count used by the most recent checked async read, so single-ring CPU-SHA256-bound reads
    /// (`~350-500 MB/s`) do not falsely cap multi-ring drive parallelism below 4 rings.
    last_async_read_rings: usize,
    /// Shared physical storage budget coordinated with Honeycomb NVMe spill for tiers sharing the
    /// same `--kv-cache` directory and quota.
    shared_budget: Option<Arc<super::SharedDiskBudget>>,
    /// Per-device shared cost and live contention handle coordinating with expert residency and
    /// Honeycomb session parking.
    shared_cost: Option<Arc<SharedResourceCost>>,
    /// Skips NVMe prefix lookup, promotion, catalog publication, and spills for an active runtime
    /// MoE cassette. Keeps base-weight disk entries unread and unchanged.
    cassette_bypass: bool,
}

impl HostStoreDisk {
    /// Opens the tier at `resolved`, or logs why it stays off. A directory that cannot be used
    /// never fails the start. `retained` is how many entries the host store keeps.
    pub(crate) fn open(
        label: &'static str,
        resolved: &Resolved,
        origin: &str,
        load: &LoadIdentity,
        retained: usize,
    ) -> Option<Self> {
        Self::open_with_legacy(label, resolved, origin, load, None, retained)
    }

    /// Opens the tier at `resolved`, optionally admitting checked reads from one compatible
    /// `legacy` load identity for lossless read-time migration into the current schema.
    pub(crate) fn open_with_legacy(
        label: &'static str,
        resolved: &Resolved,
        origin: &str,
        load: &LoadIdentity,
        legacy: Option<&LoadIdentity>,
        retained: usize,
    ) -> Option<Self> {
        match KvDisk::open_with_legacy(&resolved.dir, resolved.quota_bytes, load, legacy) {
            Ok((cache, report)) => {
                eprintln!("{}", start_line(label, resolved, origin, &report, retained));
                let host_bytes = resolved.host_bytes;
                if let Some(bytes) = host_bytes {
                    eprintln!(
                        "{label}: kv disk host budget {bytes} B ({}): older entries go to disk past it",
                        super::HOST_BYTES_ENV
                    );
                }
                let (warmup_read_bytes_per_ms, warmup_source) = match cache.calibrated_read_bps() {
                    Some(read_bps) => (
                        (read_bps / 1_000.0)
                            .clamp(MIN_DISK_READ_BYTES_PER_MS, MAX_DISK_READ_BYTES_PER_MS),
                        "calibrated",
                    ),
                    None => (
                        ((cache.probe_rate() / 1_000.0) * 2.2)
                            .clamp(MIN_DISK_READ_BYTES_PER_MS, 1_800_000.0),
                        "probe",
                    ),
                };
                let degraded_read_streak = cache.initial_degraded_streak();
                let ewma_read_dev_bytes_per_ms =
                    cache.calibrated_read_dev_bps().map(|d| d / 1_000.0);
                let observed_read_samples = cache.calibrated_read_samples();
                let read_dist = super::cost_model::ReadDistributionTracker::with_persisted(
                    cache.calibrated_read_max_bytes(),
                    cache.calibrated_read_p95_bps(),
                );
                let mut disk = Self {
                    tier: DiskTier::new(label, cache, retained),
                    label,
                    host_bytes,
                    warmup_read_bytes_per_ms,
                    ewma_read_bytes_per_ms: None,
                    cost: super::cost::RestoreCostModel::default(),
                    cost_skipped: 0,
                    ewma_read_dev_bytes_per_ms,
                    read_dist,
                    shadow_audit: super::cost_model::ShadowAuditCounters::default(),
                    observed_read_samples,
                    degraded_read_streak,
                    healthy_read_streak: 0,
                    async_promotes: Vec::new(),
                    next_promote_id: 1,
                    cost_estimator: ResourceCostEstimator::new(
                        SharedResourceCost::default_hardware_class(),
                    ),
                    opened_at: Instant::now(),
                    allow_concurrent_readers: true,
                    last_async_read_rings: 0,
                    shared_budget: None,
                    shared_cost: None,
                    cassette_bypass: false,
                };
                disk.sync_cost_estimator();
                let healthy = disk.is_healthy_for_default_enable();
                let max_readers = disk.tier.cache.max_concurrent_async_reads();
                eprintln!(
                    "{label}: kv disk policy: default_enable_healthy={healthy}, max_concurrent_async_reads={max_readers}, probe_mib_s={:.1}, warmup_read_mb_s={:.1} ({warmup_source})",
                    disk.tier.cache.probe_rate() / (1024.0 * 1024.0),
                    warmup_read_bytes_per_ms / 1_000.0
                );
                Some(disk)
            }
            Err(error) => {
                eprintln!(
                    "{label}: kv disk tier off: {} cannot be used: {error}",
                    resolved.dir.display()
                );
                None
            }
        }
    }

    /// Updates the active tenant/namespace scope on the underlying disk cache.
    pub(crate) fn set_tenant_scope(&mut self, tenant_scope: Option<&str>) {
        self.tier.cache.set_tenant_scope(tenant_scope);
    }

    /// Bypasses NVMe prefix lookup, catalog publication, and spills while a cassette is active.
    pub(crate) fn set_cassette_active(&mut self, active: bool) {
        self.cassette_bypass = active;
        if active {
            self.tier.hit = None;
        }
    }

    /// Returns whether NVMe prefix access is currently bypassed for an active cassette.
    pub(crate) fn is_cassette_active(&self) -> bool {
        self.cassette_bypass
    }

    /// Checked disk-resident catalog entries for this load's namespace whose manifest and object
    /// files exist on disk with exact expected sizes and fit `max_positions`.
    pub(crate) fn verified_catalog_entries(
        &self,
        max_positions: usize,
    ) -> Vec<(std::sync::Arc<[u32]>, u64)> {
        if self.cassette_bypass {
            return Vec::new();
        }
        self.tier.cache.verified_catalog_entries(max_positions)
    }

    /// Appends checked disk-resident catalog entries that are not already present in `out`.
    pub(crate) fn append_catalog_entries(
        &self,
        out: &mut Vec<crate::sched::slo::PrefixCatalogEntry>,
        max_positions: usize,
    ) {
        let disk_entries = self.verified_catalog_entries(max_positions);
        if disk_entries.is_empty() {
            return;
        }
        let mut seen: std::collections::HashSet<std::sync::Arc<[u32]>> = out
            .iter()
            .map(|ram| std::sync::Arc::clone(&ram.key))
            .collect();
        for (key, bytes) in disk_entries {
            if !seen.insert(std::sync::Arc::clone(&key)) {
                continue;
            }
            let nvme_ms = self.estimate_read_ms(bytes);
            out.push(crate::sched::slo::PrefixCatalogEntry {
                key,
                pinned: false,
                restore_ms_hint: Some(nvme_ms),
                restore_bytes: bytes,
            });
        }
    }

    /// Builds a live [`super::cost_model::StorageDeviceProfile`] combining persisted startup
    /// calibration with live observed read throughput EWMA, deviation, empirical tail quantiles,
    /// payload scale, recovery trend, and learned pipeline overlap.
    pub(crate) fn device_profile(&self) -> super::cost_model::StorageDeviceProfile {
        let mut profile = self.tier.cache.device_profile();
        if let Some(ewma) = self.ewma_read_bytes_per_ms {
            profile.seq_read_bps = ewma * 1_000.0;
            profile.read_age_secs = 0;
        } else if self.tier.cache.is_runtime_degraded() {
            profile.seq_read_bps = self
                .warmup_read_bytes_per_ms
                .min(DEGRADED_READ_BYTES_PER_MS)
                * 1_000.0;
        }
        if let Some(dev) = self.ewma_read_dev_bytes_per_ms {
            profile.seq_read_dev_bps = dev * 1_000.0;
        }
        let quantiles = self.read_dist.quantiles();
        if quantiles.p95_tail_bps.is_some() {
            profile.seq_read_p95_bps = quantiles.p95_tail_bps;
        }
        if quantiles.p99_tail_bps.is_some() {
            profile.seq_read_p99_bps = quantiles.p99_tail_bps;
        }
        profile.max_calibrated_read_bytes = profile
            .max_calibrated_read_bytes
            .max(self.read_dist.max_observed_bytes());
        profile.recovery_trend = self.read_dist.recovery_trend();
        profile.seq_read_samples = self.observed_read_samples.max(profile.seq_read_samples);
        profile
    }

    /// Confidence-aware restoration cost estimate (expected + conservative upper bound + stage
    /// overlap breakdown) for `bytes`.
    pub(crate) fn estimate_restore_cost(
        &self,
        bytes: u64,
        access: super::cost_model::StorageAccessPattern,
        pipeline: super::cost_model::RestorePipelineMode,
        load: super::cost_model::StorageWorkloadLoad,
        include_h2d: bool,
    ) -> super::cost_model::RestoreCostEstimate {
        let mut profile = self.device_profile();
        if let Some(bucket) = self.read_dist.bucket_calibration(bytes) {
            profile.seq_read_bps = bucket.ewma_bps;
            profile.seq_read_dev_bps = bucket.dev_bps;
            profile.seq_read_p95_bps = bucket.quantiles.p95_tail_bps.or(profile.seq_read_p95_bps);
            profile.seq_read_p99_bps = bucket.quantiles.p99_tail_bps.or(profile.seq_read_p99_bps);
            profile.seq_read_samples = bucket.samples;
        }
        let ctx = super::cost_model::OverlapContext {
            backend: if include_h2d {
                #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
                {
                    super::cost_model::OverlapBackend::Mlx
                }
                #[cfg(not(all(
                    feature = "native-mlx",
                    target_os = "macos",
                    target_arch = "aarch64"
                )))]
                {
                    super::cost_model::OverlapBackend::Cuda
                }
            } else {
                super::cost_model::OverlapBackend::Host
            },
            size_bucket: super::cost_model::PayloadSizeBucket::of_bytes(bytes),
            contended: load.active_restores > 0
                || load.active_spills > 0
                || load.expert_stream_bps > 0.0
                || profile.runtime_degraded,
        };
        profile.learned_overlap_ratio = self.read_dist.learned_overlap_for(ctx);
        super::cost_model::estimate_restore_cost(
            bytes,
            &profile,
            access,
            pipeline,
            load,
            include_h2d,
        )
    }

    /// Current F3d.3 shadow-mode prediction accuracy and counterfactual audit counters.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "queried by shadow-mode audit consumers and unit tests"
        )
    )]
    pub(crate) fn shadow_audit(&self) -> super::cost_model::ShadowAuditCounters {
        self.shadow_audit
    }

    /// Estimates end-to-end NVMe promotion latency (ms, including landing allocation and checked
    /// read) for an entry of `bytes`. Uses observed wall throughput after calibration, or the
    /// startup probe-seeded prior beforehand. Before calibration, runtime write failures cap the
    /// throughput prior conservatively on a degraded handle.
    pub(crate) fn estimate_read_ms(&self, bytes: u64) -> f64 {
        let base_rate = match self.ewma_read_bytes_per_ms {
            Some(ewma) => ewma,
            None if self.tier.cache.is_runtime_degraded() => self
                .warmup_read_bytes_per_ms
                .min(DEGRADED_READ_BYTES_PER_MS),
            None => self.warmup_read_bytes_per_ms,
        };
        let rate = base_rate.clamp(MIN_DISK_READ_BYTES_PER_MS, MAX_DISK_READ_BYTES_PER_MS);
        DISK_READ_BASE_OVERHEAD_MS + (bytes as f64) / rate
    }

    pub(crate) fn record_read_sample(&mut self, bytes: u64, ms: f64) {
        self.cost.record_restore_sample(bytes, ms);
        if bytes == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if bytes < PROFILE_READ_MIN_BYTES {
            return;
        }
        let predicted_ms = self.estimate_read_ms(bytes);
        let pre_profile = self.device_profile();
        let pre_cost = self.estimate_restore_cost(
            bytes,
            super::cost_model::StorageAccessPattern::Sequential,
            super::cost_model::RestorePipelineMode::Serialized,
            super::cost_model::StorageWorkloadLoad {
                active_restores: self.async_promotes.len(),
                active_spills: usize::from(self.tier.pending()),
                expert_stream_bps: 0.0,
                pcie_competing_bps: 0.0,
            },
            false,
        );
        super::cost_model::shadow_observe_restore(
            &mut self.shadow_audit,
            self.label,
            bytes,
            0,
            None,
            &pre_profile,
            pre_cost,
            ms,
            Some(super::cost_model::RestoreAction::Restore),
        );
        let sample =
            ((bytes as f64) / ms).clamp(MIN_DISK_READ_BYTES_PER_MS, MAX_DISK_READ_BYTES_PER_MS);
        let mut invalidated = false;
        let alpha = if sample < DEGRADED_READ_BYTES_PER_MS {
            self.degraded_read_streak = self.degraded_read_streak.saturating_add(1);
            self.healthy_read_streak = 0;
            if self.degraded_read_streak >= DEGRADED_READ_STREAK_TRIGGER {
                self.tier.cache.set_runtime_degraded(true);
                invalidated = true;
                DEGRADED_READ_EWMA_ALPHA
            } else {
                DISK_READ_EWMA_ALPHA
            }
        } else {
            self.degraded_read_streak = 0;
            self.healthy_read_streak = self.healthy_read_streak.saturating_add(1);
            if self.healthy_read_streak >= HEALTHY_READ_STREAK_RECOVERY
                && self.tier.cache.is_runtime_degraded()
            {
                self.tier.cache.set_runtime_degraded(false);
            }
            DISK_READ_EWMA_ALPHA
        };
        let prior_rate = self
            .ewma_read_bytes_per_ms
            .unwrap_or(self.warmup_read_bytes_per_ms);
        let abs_err = (sample - prior_rate).abs();
        let updated_dev = match self.ewma_read_dev_bytes_per_ms {
            Some(prev_dev) => 0.25 * abs_err + 0.75 * prev_dev,
            None => abs_err,
        };
        let updated = match self.ewma_read_bytes_per_ms {
            Some(prev) => alpha * sample + (1.0 - alpha) * prev,
            None => sample,
        };
        self.ewma_read_bytes_per_ms = Some(updated);
        self.ewma_read_dev_bytes_per_ms = Some(updated_dev);
        self.read_dist
            .record_read(bytes, sample * 1_000.0, prior_rate * 1_000.0);
        self.observed_read_samples = self.observed_read_samples.saturating_add(1);
        let p95_bps = self.read_dist.quantiles().p95_tail_bps;
        let published = self.tier.cache.record_observed_read_bps(
            updated * 1_000.0,
            Some(updated_dev * 1_000.0),
            p95_bps,
            self.read_dist.max_observed_bytes(),
            self.degraded_read_streak,
            invalidated,
        );
        if invalidated && !published {
            self.tier.cache.invalidate_probe_cache();
        }
        self.sync_cost_estimator();
        if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
            let r = |v: f64| (v * 100.0).round() / 100.0;
            eprintln!(
                "fifi: restore_estimator {}",
                serde_json::json!({
                    "label": self.label,
                    "bytes": bytes,
                    "predicted_ms": r(predicted_ms),
                    "conservative_ms": r(pre_cost.conservative_ms),
                    "confidence": r(pre_cost.confidence),
                    "actual_ms": r(ms),
                    "error_ms": r(ms - predicted_ms),
                    "sample_mb_s": r(sample / 1_000.0),
                    "ewma_mb_s": r(updated / 1_000.0),
                    "dev_mb_s": r(updated_dev / 1_000.0),
                    "runtime_degraded": self.tier.cache.is_runtime_degraded(),
                    "cache_invalidated": invalidated,
                })
            );
        }
    }

    /// Records an observed prefill throughput sample (`rows` tokens fed in `ms` milliseconds) for
    /// the shared restoration breakeven cost gate.
    pub(crate) fn record_prefill_sample(&mut self, rows: usize, ms: f64) {
        self.cost.record_prefill_sample(rows, ms);
        self.sync_cost_estimator();
    }

    /// Configures whether this disk tier serves a single-session serial executor. `true` lets a
    /// solo async NVMe restore check out the full `READ_WORKERS` ring pool. `false` reserves one
    /// ring for an immediate competing restore under pooled concurrency.
    pub(crate) fn set_single_session_mode(&mut self, single_session: bool) {
        self.allow_concurrent_readers = !single_session;
    }

    /// Whether this disk tier is exclusively configured for single-session operation without
    /// concurrent reader streams.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn is_single_session_mode(&self) -> bool {
        !self.allow_concurrent_readers
    }

    /// Whether a shared NVMe disk budget (e.g. Honeycomb) is attached to this tier.
    pub(crate) fn has_shared_budget(&self) -> bool {
        self.shared_budget.is_some()
    }

    /// Whether any asynchronous NVMe restore or reader handle is currently active.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn has_active_readers(&self) -> bool {
        self.tier.cache.active_async_read_count() > 0 || !self.async_promotes.is_empty()
    }

    /// Whether `(key, tenant_scope)` is durably committed in the on-disk catalog (not merely queued
    /// or copying in host RAM).
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn is_durably_published_in_scope(
        &self,
        key: &[u32],
        tenant_scope: Option<&str>,
    ) -> bool {
        self.tier.is_durably_published_in_scope(key, tenant_scope)
    }

    /// Attaches the device's shared [`SharedResourceCost`] handle and immediately propagates
    /// calibrated F3d storage throughput and degradation state into it.
    pub(crate) fn attach_shared_cost(&mut self, shared: Arc<SharedResourceCost>) {
        self.shared_cost = Some(shared);
        self.sync_cost_estimator();
    }

    /// Synchronizes F3d storage calibration and `RestoreCostModel` state into the shared
    /// [`ResourceCostEstimator`] without issuing duplicate storage probes.
    pub(crate) fn sync_cost_estimator(&mut self) {
        let now_secs = self.opened_at.elapsed().as_secs_f64();
        let observed_read_bps = self
            .ewma_read_bytes_per_ms
            .map(|bpms| bpms * 1_000.0)
            .or_else(|| self.tier.cache.calibrated_read_bps());
        let seq_read_samples = u32::from(observed_read_bps.is_some());
        let seq_read_bps =
            observed_read_bps.unwrap_or_else(|| self.tier.cache.effective_read_bps());
        let input = StorageCalibrationInput {
            seq_read_bps,
            seq_read_samples,
            read_age_secs: 0.0,
            write_bps: Some(self.tier.cache.effective_write_bps()),
            runtime_degraded: self.tier.cache.is_runtime_degraded(),
            payload_bytes_hint: PUMP_IDLE_BYTES as u64,
            ..Default::default()
        };
        self.cost_estimator.ingest_storage_profile(input, now_secs);
        self.cost_estimator
            .sync_from_restore_cost_model(&self.cost, now_secs);
        if let Some(shared) = self.shared_cost.as_ref() {
            shared.ingest_authoritative_storage_profile(input);
            shared.sync_from_restore_cost_model(&self.cost);
        }
    }

    /// Current live storage contention state derived from F3d degradation, anti-thrash cooldown,
    /// in-flight asynchronous NVMe readers, and cross-subsystem shared NVMe transfers.
    pub(crate) fn contention_state(&mut self) -> ContentionState {
        let degraded = self.tier.cache.is_runtime_degraded() || self.tier.in_thrash_cooldown();
        let active = self.tier.cache.active_async_read_count();
        let local = if degraded {
            ContentionState::Degraded
        } else if active == 0 {
            ContentionState::Idle
        } else if active >= self.tier.cache.max_concurrent_async_reads() {
            ContentionState::Contended
        } else {
            ContentionState::Moderate
        };
        match self.shared_cost.as_ref() {
            Some(shared) => {
                local.max(shared.live_contention(TransferChannel::NvmeRead, active, degraded))
            }
            None => local,
        }
    }

    /// Records an explicit end-to-end restore sample (`bytes` restored + imported in `ms` ms).
    #[cfg(test)]
    pub(crate) fn record_restore_sample_for_test(&mut self, bytes: u64, ms: f64) {
        self.cost.record_restore_sample(bytes, ms);
        self.sync_cost_estimator();
    }

    /// Count of disk promotion lookups skipped by the restoration breakeven cost gate.
    #[cfg(test)]
    pub(crate) fn cost_skipped_promotions(&self) -> u64 {
        self.cost_skipped
    }

    pub(crate) fn pending(&self) -> bool {
        self.tier.pending()
    }

    /// Copies a bounded part of the pending saves (a few MiB per call) to the writer. A batching
    /// worker calls this between ticks, and an idle worker calls it every 2 ms.
    pub(crate) fn pump<F: HostFamily>(&mut self, family: &F) {
        self.pump_phase(family, PumpPhase::Decode);
    }

    /// Phase-aware adaptive spill pumping informed by `ResourceCostEstimator`, F3d storage
    /// throughput/degradation, concurrent async-read contention, and host memory pressure.
    pub(crate) fn pump_phase<F: HostFamily>(&mut self, family: &F, phase: PumpPhase) {
        if !self.tier.pending() {
            return;
        }
        let budget = self.compute_adaptive_pump_budget(family, phase);
        self.pump_with(family, budget);
    }

    pub(crate) fn compute_adaptive_pump_budget<F: HostFamily>(
        &mut self,
        family: &F,
        phase: PumpPhase,
    ) -> usize {
        self.sync_cost_estimator();
        let contention = self.contention_state();
        let now_secs = self.opened_at.elapsed().as_secs_f64();
        let probe_bytes = PUMP_IDLE_BYTES as u64;
        let (exp_ms, _cons_ms, _conf, _age) = match self.shared_cost.as_ref() {
            Some(shared) => {
                shared.estimate_transfer_ms(TransferChannel::NvmeWrite, probe_bytes, contention)
            }
            None => self.cost_estimator.estimate_transfer_ms(
                TransferChannel::NvmeWrite,
                probe_bytes,
                contention,
                now_secs,
            ),
        };
        let write_bps = if exp_ms.is_finite() && exp_ms > 0.0 {
            (probe_bytes as f64) * 1_000.0 / exp_ms
        } else {
            self.tier.cache.effective_write_bps()
        };
        let memory_short = host_memory_is_short(
            family.host_available(),
            crate::family::mem::HOST_HEADROOM_BYTES,
            self.tier.pending_bytes().max(PUMP_IDLE_BYTES as u64),
        );
        adaptive_pump_budget(
            phase,
            AdaptivePumpInputs {
                write_bps,
                contention,
                memory_short,
                adaptive_enabled: adaptive_pump_enabled(),
            },
        )
    }

    /// Attaches the authoritative physical storage budget coordinated with Honeycomb NVMe spill
    /// into [`KvDisk`] and syncs this tier's current live byte usage and eviction counter into
    /// it. A non-zero Honeycomb NVMe quota on the same storage tier preserves concurrent reader
    /// ring headroom.
    pub(crate) fn attach_shared_budget(&mut self, budget: Arc<super::SharedDiskBudget>) {
        if budget.kv_disk_quota_bytes() > 0 && budget.honeycomb_quota_bytes() > 0 {
            self.set_single_session_mode(false);
        }
        self.tier.cache.attach_shared_budget(Arc::clone(&budget));
        self.shared_budget = Some(budget);
        self.sync_shared_budget();
    }

    /// Returns the attached [`SharedDiskBudget`]. With no budget attached yet, initializes a
    /// `KvDisk`-scoped budget so non-Honeycomb paths share the exact same `ResourceLedger`
    /// NVMe sync.
    pub(crate) fn ensure_shared_budget(&mut self) -> Arc<super::SharedDiskBudget> {
        if let Some(budget) = self.shared_budget.as_ref() {
            return Arc::clone(budget);
        }
        let budget =
            super::SharedDiskBudget::partition(self.tier.cache.quota_bytes(), Some(0), true);
        self.attach_shared_budget(Arc::clone(&budget));
        budget
    }

    /// Binds `ledger` onto this disk store's [`SharedDiskBudget`]. Without an attached Honeycomb
    /// budget, creates a `KvDisk`-scoped shared budget.
    pub(crate) fn attach_resource_ledger(
        &mut self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.ensure_shared_budget().attach_resource_ledger(ledger);
    }

    /// Builder form of [`Self::attach_resource_ledger`].
    #[allow(
        dead_code,
        reason = "used by direct HostStoreDisk starters across engines"
    )]
    pub(crate) fn with_resource_ledger(
        mut self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) -> Self {
        self.attach_resource_ledger(ledger);
        self
    }

    pub(crate) fn sync_shared_budget(&self) {
        if self.shared_budget.is_some() {
            self.tier.cache.sync_shared_budget();
        }
    }

    /// [`Self::pump`] with the byte count to copy this call given by the caller. A decode token
    /// copies a few MiB, whereas a prefill piece or an idle poll copies many.
    pub(crate) fn pump_with<F: HostFamily>(&mut self, family: &F, budget: usize) {
        self.tier
            .pump(&|positions| family.layout(positions), budget);
        self.sync_shared_budget();
    }

    /// Resolves already-persisted `PageChunk` dependencies for `key` and prepares a [`Held`] spill
    /// reading back only dirty rows `skip_prefix_rows..positions`.
    fn prepare_held<F: HostFamily>(
        &mut self,
        family: &F,
        key: &[u32],
        kind: SaveKind,
        snapshot: &F::Snapshot,
        reason: Reason,
        tenant_scope: Option<&str>,
    ) -> Option<Held> {
        if self.cassette_bypass || key.len() < MIN_POSITIONS + 1 {
            return None;
        }
        let capture = capture_of(kind);
        if self.tier.has_scoped(key, tenant_scope) {
            return None;
        }
        if reason != Reason::Stop {
            if self
                .tier
                .would_throttle_spill(key, tenant_scope, capture, reason)
            {
                return None;
            }
            if family.serializes_device_prepare() && self.tier.pending() {
                return None;
            }
        }
        let positions = key.len() - 1;
        let (reused_objects, skip_prefix_rows) = match family.layout(positions) {
            Ok(shape)
                if shape
                    .roles
                    .iter()
                    .any(|role| matches!(role, ObjectRole::PageChunk { .. })) =>
            {
                let reusable = self
                    .tier
                    .cache
                    .reusable_page_chunks_in_scope(key, tenant_scope);
                if reusable.is_empty() {
                    (Vec::new(), 0)
                } else {
                    let obj_bytes = shape.object_bytes();
                    let mut reused = Vec::with_capacity(shape.roles.len());
                    let mut min_dirty_pos = positions;
                    let mut any_reused = false;
                    for (idx, role) in shape.roles.iter().enumerate() {
                        match *role {
                            ObjectRole::PageChunk {
                                layer,
                                first_pos,
                                valid_rows,
                            } => {
                                if let Some(dep) = reusable.get(&(layer, first_pos, valid_rows))
                                    && dep.file_bytes == obj_bytes[idx]
                                {
                                    reused.push(Some(dep.clone()));
                                    any_reused = true;
                                } else {
                                    min_dirty_pos = min_dirty_pos.min(first_pos as usize);
                                    reused.push(None);
                                }
                            }
                            ObjectRole::FixedState { .. } | ObjectRole::Pages => {
                                reused.push(None);
                            }
                        }
                    }
                    if any_reused {
                        (reused, min_dirty_pos)
                    } else {
                        (Vec::new(), 0)
                    }
                }
            }
            _ => (Vec::new(), 0),
        };
        let prepared = match family.prepare_incremental(snapshot, skip_prefix_rows) {
            Ok(prepared) => prepared,
            Err(error) => {
                eprintln!("kv disk: a snapshot could not be prepared for a write: {error:?}");
                return None;
            }
        };
        let mut view = family.view(snapshot)?;
        if let Some(slot) = prepared {
            view.slot = slot;
        }
        if view.positions < MIN_POSITIONS || key.len() != view.positions + 1 {
            return None;
        }
        Some(Held {
            reason,
            slot: view.slot,
            key: key.to_vec(),
            capture,
            positions: view.positions,
            bytes: view.bytes,
            reused_objects,
            tenant_scope: tenant_scope
                .filter(|s| !s.is_empty())
                .map(std::sync::Arc::from),
        })
    }

    /// After a save, queues the entries the next saves would push out after the store reaches
    /// the watermark and `short` reports short host memory. With memory to spare, the disk
    /// stays untouched.
    pub(crate) fn spill_over_watermark<F: HostFamily>(
        &mut self,
        family: &F,
        store: &Store<F>,
        short: bool,
    ) {
        let stored = store.entries_len() + store.roots_len();
        let want = spill_candidates(stored, self.tier.retained);
        if want == 0 || !short {
            return;
        }
        let entries: Vec<_> = store.entries_lru_with_tenant_arc().collect();
        let view = shared_stored_views(&entries);
        for at in spill_picks_shared(&view, want) {
            let (key, kind, snapshot, tenant_scope) = entries[at];
            if let Some(held) = self.prepare_held(
                family,
                key.as_ref(),
                kind,
                snapshot,
                Reason::Watermark,
                tenant_scope,
            ) {
                self.tier.enqueue(held);
            }
        }
    }

    /// After a save, queues the oldest entries the host store holds beyond its byte bound (the
    /// operator's bound or the family's budget). A newest entry alone over the bound queues every
    /// entry. Nothing happens without a bound. The least recently used entries go first and pinned
    /// roots go last, because the store can release only the former. Every entry's bytes count.
    /// Spilling writes a copy to disk. The entry stays in the store, and the store releases its
    /// memory only on eviction.
    pub(crate) fn spill_over_budget<F: HostFamily>(&mut self, family: &F, store: &Store<F>) {
        let Some(budget) = self.host_bytes.or_else(|| family.host_budget()) else {
            return;
        };
        let mut entries: Vec<_> = store.entries_lru_with_tenant().collect();
        entries.sort_by_key(|&(_, kind, _, _)| kind == SaveKind::Root);
        let sizes: Vec<u64> = entries
            .iter()
            .map(|&(_, _, snapshot, _)| family.view(snapshot).map_or(0, |view| view.bytes))
            .collect();
        for at in over_budget_picks(&sizes, budget) {
            let (key, kind, snapshot, tenant_scope) = entries[at];
            if let Some(held) =
                self.prepare_held(family, key, kind, snapshot, Reason::Budget, tenant_scope)
            {
                self.tier.enqueue(held);
            }
        }
    }

    /// After a save, sends entries over the byte bound to disk. During short host memory, also
    /// sends the entries the next saves would push out.
    pub(crate) fn spill_after_save<F: HostFamily>(&mut self, family: &F, store: &Store<F>) {
        self.spill_over_budget(family, store);
        let short = host_memory_is_short(
            family.host_available(),
            crate::family::mem::HOST_HEADROOM_BYTES,
            Self::largest(family, store),
        );
        self.spill_over_watermark(family, store, short);
    }

    /// Immediately prepares and enqueues a specific saved snapshot for background NVMe persistence.
    /// Unified-memory retention uses this path after admitting a single copy in disk-backed
    /// zero-COW mode, so the checkpoint becomes durable before host RAM pressure triggers.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn spill_entry_now<F: HostFamily>(
        &mut self,
        family: &F,
        key: &[u32],
        kind: SaveKind,
        snapshot: &F::Snapshot,
        tenant_scope: Option<&str>,
    ) {
        if let Some(held) =
            self.prepare_held(family, key, kind, snapshot, Reason::Budget, tenant_scope)
        {
            self.tier.enqueue(held);
        }
    }

    /// Ensures `(key, tenant_scope)` is durably published in the NVMe catalog before releasing its
    /// host RAM copy. Queues an unqueued entry with `Reason::Stop` and pumps until commit
    /// or `timeout` expiration.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    pub(crate) fn ensure_entry_durable<F: HostFamily>(
        &mut self,
        family: &F,
        key: &[u32],
        kind: SaveKind,
        snapshot: &F::Snapshot,
        tenant_scope: Option<&str>,
        timeout: std::time::Duration,
    ) -> bool {
        if self.is_durably_published_in_scope(key, tenant_scope) && !self.tier.pending() {
            return true;
        }
        if !self.tier.has_scoped(key, tenant_scope)
            && let Some(held) =
                self.prepare_held(family, key, kind, snapshot, Reason::Stop, tenant_scope)
        {
            self.tier.enqueue(held);
        }
        let hurry = hurry_flag();
        let began = Instant::now();
        while (!self.is_durably_published_in_scope(key, tenant_scope) || self.tier.pending())
            && self.tier.pending()
            && !hurry.load(Ordering::Relaxed)
            && began.elapsed() < timeout
        {
            self.pump_with(family, super::PUMP_IDLE_BYTES);
            if (!self.is_durably_published_in_scope(key, tenant_scope) || self.tier.pending())
                && !hurry.load(Ordering::Relaxed)
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        self.sync_shared_budget();
        self.is_durably_published_in_scope(key, tenant_scope) && !self.tier.pending()
    }

    /// Checks single-session exclusivity, absence of active async disk readers, durable NVMe
    /// publication, and absence of external live snapshot references before releasing host RAM.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn ensure_entry_durable_for_release<F: HostFamily>(
        &mut self,
        family: &F,
        key: &[u32],
        kind: SaveKind,
        snapshot: &F::Snapshot,
        tenant_scope: Option<&str>,
        unshared: &impl Fn(&F::Snapshot) -> bool,
    ) -> bool {
        if !self.is_single_session_mode() || self.has_active_readers() {
            return false;
        }
        self.ensure_entry_durable(
            family,
            key,
            kind,
            snapshot,
            tenant_scope,
            std::time::Duration::from_secs(60),
        ) && !self.has_active_readers()
            && unshared(snapshot)
    }

    /// Shared unified-memory save admission over `parts`, proving durable NVMe publication and
    /// exclusive ownership before displacing a zero-COW tip from RAM.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn admit_zero_cow_parts<F: HostFamily>(
        parts: DiskParts<'_, F>,
        new_charge: u64,
        charge_of: impl Fn(&F::Snapshot) -> u64,
        cap: u64,
        unshared: impl Fn(&F::Snapshot) -> bool,
    ) -> (crate::family::mlx_budget::RetentionAdmission, u64) {
        let disk = parts.disk;
        let family = &parts.family;
        let single = disk.is_single_session_mode();
        crate::family::mlx_budget::admit_prefix_save_in_store(
            parts.store,
            new_charge,
            charge_of,
            cap,
            true,
            single,
            |k, kind, snap, scope| {
                disk.ensure_entry_durable_for_release(family, k, kind, snap, scope, &unshared)
            },
        )
    }

    /// Shared unified-memory post-restore RAM release over `parts`. Drops the duplicate RAM handle
    /// only under single-session zero-COW mode for a durably published entry with no active readers
    /// or extra live references.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn release_zero_cow_parts<F: HostFamily>(
        parts: DiskParts<'_, F>,
        restored_charge: u64,
        cap: u64,
        unshared: impl Fn(&F::Snapshot) -> bool,
    ) -> bool {
        let disk = parts.disk;
        let family = &parts.family;
        let single = disk.is_single_session_mode();
        crate::family::mlx_budget::release_ram_if_disk_backed_zero_cow(
            parts.store,
            restored_charge,
            cap,
            true,
            single,
            |k, kind, snap, scope| {
                disk.ensure_entry_durable_for_release(family, k, kind, snap, scope, &unshared)
            },
        )
    }

    /// The largest snapshot the store holds, for the host-memory check of a spill.
    pub(crate) fn largest<F: HostFamily>(family: &F, store: &Store<F>) -> u64 {
        store
            .snapshots()
            .filter_map(|snapshot| family.view(snapshot))
            .map(|view| view.bytes)
            .max()
            .unwrap_or(0)
    }

    /// Graceful stop. Writes live tips that exist only in memory, newest first, within the time
    /// bound derived from their bytes and the disk's write rate.
    pub(crate) fn drain<F: HostFamily>(&mut self, family: &F, store: &Store<F>) {
        self.drain_within(family, store, &drain_bound);
    }

    /// [`Self::drain`] with a caller-supplied wait bound. This avoids cutting off a test on a
    /// loaded host at the disk's pace.
    pub(crate) fn drain_within<F: HostFamily>(
        &mut self,
        family: &F,
        store: &Store<F>,
        bound: &dyn Fn(u64, Option<f64>) -> std::time::Duration,
    ) {
        // Finish any already-in-flight spill before preparing stop tips so stop-time incremental
        // `prepare_held` discovers and reuses the `PageChunk`s that spill is about to publish.
        let hurry = hurry_flag();
        let inflight_deadline = Instant::now() + std::time::Duration::from_secs(10);
        while self.tier.pending()
            && !hurry.load(Ordering::Relaxed)
            && Instant::now() < inflight_deadline
        {
            self.pump_with(family, super::PUMP_IDLE_BYTES);
            if self.tier.pending() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let entries: Vec<_> = store.entries_lru_with_tenant_arc().collect();
        let view = shared_stored_views(&entries);
        let tips: Vec<Held> = stop_picks_shared(&view)
            .into_iter()
            .filter_map(|at| {
                let (key, kind, snapshot, tenant_scope) = entries[at];
                self.prepare_held(
                    family,
                    key.as_ref(),
                    kind,
                    snapshot,
                    Reason::Stop,
                    tenant_scope,
                )
            })
            .collect();
        let left_in_memory = entries.len().saturating_sub(tips.len());
        self.tier.drain(
            tips,
            left_in_memory,
            &|positions| family.layout(positions),
            hurry_flag(),
            bound,
        );
        self.sync_shared_budget();
    }

    /// Before a restore, checks for a longer stored prefix of `prompt` on disk than in the host
    /// store. Reads a found prefix (checked in full) into host memory and stores it as an ordinary
    /// entry for the following restore. A miss changes nothing.
    pub(crate) fn promote<F: HostFamily>(
        &mut self,
        family: &mut F,
        store: &mut Store<F>,
        path: &F::Path,
        prompt: &[u32],
    ) {
        self.tier.hit = None;
        if self.cassette_bypass {
            return;
        }
        retry_while_removed(PROMOTE_ATTEMPTS, || {
            self.promote_once(family, store, path, prompt)
        });
    }

    /// Selects the fastest admissible disk candidate strictly longer than `store` for `prompt`.
    /// After prefill and restore throughput calibration, applies the shared restoration breakeven
    /// cost gate (`T_restore + T_delta <= T_cold`). Preserves valid checkpoints on disk in cases
    /// where the gate estimates recomputation as faster.
    fn select_promote_candidate<F: HostFamily>(
        &mut self,
        family: &F,
        store: &Store<F>,
        path: &F::Path,
        prompt: &[u32],
        tenant_scope: Option<&str>,
        check_inflight_dedup: bool,
    ) -> Result<Option<(super::Candidate, SlabLayout, usize)>, ()> {
        if self.cassette_bypass {
            return Ok(None);
        }
        let label = self.label;
        let ram_best = store.longest_candidate_len(prompt, path).unwrap_or(0);
        let candidates = self.tier.cache.lookup_all_in_scope(prompt, tenant_scope);
        if candidates.is_empty() {
            return Ok(None);
        }
        let check_cost = super::cost::cost_gate_enabled() && self.cost.has_prefill_calibration();
        let mut skipped_by_cost = false;
        let mut eligible = Vec::new();
        for (idx, candidate) in candidates.into_iter().enumerate() {
            if candidate.key_len <= ram_best || candidate.key_len < 2 {
                break;
            }
            let shape = match family.candidate_layout(&candidate) {
                Ok(shape) => shape,
                Err(error) => {
                    eprintln!("{label}: kv disk restore skipped: {error:?}");
                    continue;
                }
            };
            let total = slab_bytes(&shape);
            if check_cost
                && let Some(est) = self.cost.estimate_restore_cost(
                    prompt.len(),
                    ram_best,
                    candidate.key_len,
                    total as u64,
                )
            {
                #[cfg(test)]
                super::cost::push_cost_decision_for_test(prompt.len(), candidate.key_len, est);
                if !est.favors_restore() {
                    skipped_by_cost = true;
                    continue;
                }
                eligible.push((idx, candidate, shape, total, Some(est.total_restored_ms())));
                continue;
            }
            eligible.push((idx, candidate, shape, total, None));
        }
        if eligible.is_empty() {
            if skipped_by_cost {
                self.cost_skipped += 1;
                eprintln!(
                    "{label}: kv disk cost gate skipped restore for {} tokens (recomputation faster); checkpoints preserved",
                    prompt.len()
                );
            }
            return Ok(None);
        }
        if check_cost {
            eligible.sort_by(|a, b| match (a.4, b.4) {
                (Some(ca), Some(cb)) => ca
                    .total_cmp(&cb)
                    .then_with(|| b.1.key_len.cmp(&a.1.key_len)),
                _ => a.0.cmp(&b.0),
            });
        }
        let (_, candidate, shape, total, _) = eligible.remove(0);
        if check_inflight_dedup
            && self.async_promotes.iter().any(|active| {
                active.candidate_sha == candidate.sha
                    && active.tenant_scope.as_deref() == tenant_scope
            })
        {
            return Err(());
        }
        Ok(Some((candidate, shape, total)))
    }

    /// One lookup and read. Returns true for an entry that failed its integrity check and was
    /// removed, so another candidate may serve the prompt.
    fn promote_once<F: HostFamily>(
        &mut self,
        family: &mut F,
        store: &mut Store<F>,
        path: &F::Path,
        prompt: &[u32],
    ) -> bool {
        let tenant_scope = store.tenant_scope().map(str::to_owned);
        let Ok(Some((candidate, shape, _total))) = self.select_promote_candidate(
            family,
            store,
            path,
            prompt,
            tenant_scope.as_deref(),
            false,
        ) else {
            return false;
        };
        let key = &prompt[..candidate.key_len];
        let Some(&pending) = key.last() else {
            return false;
        };
        self.promote_candidate(family, prompt, &candidate, shape, |snapshot| {
            store.save_loaded(
                key,
                pending,
                path.clone(),
                kind_of(candidate.capture),
                snapshot,
            )
        })
    }

    /// Land exactly the caller's scoped candidate. Only the selector may choose a fallback.
    /// Returns `true` only on removal of a damaged entry during the read.
    pub(crate) fn promote_candidate<F: HostFamily>(
        &mut self,
        family: &mut F,
        prompt: &[u32],
        candidate: &super::Candidate,
        shape: SlabLayout,
        accept: impl FnOnce(F::Snapshot) -> Result<bool, EngError>,
    ) -> bool {
        let label = self.label;
        let tier = &mut self.tier;
        let began = Instant::now();
        let positions = candidate.key_len - 1;
        let mut landing = match family.begin_landing(tier, positions, &shape) {
            Ok(landing) => landing,
            Err(error) => {
                tier.counters.missed += 1;
                eprintln!("{label}: kv disk restore skipped: {error:?}");
                return false;
            }
        };
        let read_outcome = if let Some(target) = F::landing_bytes_mut(&mut landing) {
            tier.read_into_slice(candidate, prompt, &shape, target)
        } else if let Some(res) = F::with_landing_bytes_mut(&mut landing, |target| {
            tier.read_into_slice(candidate, prompt, &shape, target)
        }) {
            res
        } else {
            tier.read_into(candidate, prompt, &shape, &mut |slab, part| {
                family.place(&mut landing, slab, part)
            })
        };
        let stats = match read_outcome {
            Ok(stats) => stats,
            Err(removed) => return removed,
        };
        let snapshot = match if candidate.legacy {
            family.finish_legacy_landing(landing, positions)
        } else {
            family.finish_landing(landing, positions)
        } {
            Ok(snapshot) => snapshot,
            Err(error) => {
                tier.counters.missed += 1;
                eprintln!("{label}: kv disk restore dropped: {error:?}");
                return false;
            }
        };
        match accept(snapshot) {
            Ok(true) => {
                tier.counters.restored += 1;
                tier.record_hit(Hit {
                    key_len: candidate.key_len,
                    bytes: stats.bytes,
                    ms: stats.ms,
                });
                let wall_ms = (began.elapsed().as_secs_f64() * 1000.0).max(stats.ms);
                if candidate.legacy {
                    eprintln!(
                        "{label}: kv disk migrated legacy entry {positions} positions, {} B, {:.1} ms (verified), {:.1} ms with the lookup",
                        stats.bytes, stats.ms, wall_ms
                    );
                } else {
                    eprintln!(
                        "{label}: kv disk read {positions} positions, {} B, {:.1} ms (verified), {:.1} ms with the lookup",
                        stats.bytes, stats.ms, wall_ms
                    );
                }
                self.record_read_sample(stats.bytes, wall_ms);
            }
            Ok(false) => {
                tier.counters.missed += 1;
                eprintln!(
                    "{label}: kv disk entry read but the store refused it; the prompt is prefilled"
                );
            }
            Err(error) => {
                tier.counters.missed += 1;
                eprintln!("{label}: kv disk entry could not be stored: {error:?}");
            }
        }
        false
    }

    /// Pure in-memory check. Returns the longest prompt prefix (tokens) indexed on disk for this
    /// load, or `0` with no matching prefix on disk. Does no filesystem I/O.
    pub(crate) fn longest_disk_candidate_len(&self, prompt: &[u32]) -> usize {
        self.tier
            .cache
            .lookup(prompt)
            .map_or(0, |candidate| candidate.key_len)
    }

    /// Outcome recorded by the latest graceful-stop drain, or absent before any drain.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn last_drain_outcome(&self) -> Option<super::DrainOutcome> {
        self.tier.last_drain_outcome
    }

    /// Pure in-memory check: whether disk currently indexes a strictly longer prefix of `prompt`
    /// than `store` holds for `path` (does no filesystem I/O).
    pub(crate) fn has_longer_disk_candidate<S, P: Eq>(
        &self,
        store: &PrefixStore<S, P>,
        path: &P,
        prompt: &[u32],
    ) -> bool {
        let Some(candidate) = self
            .tier
            .cache
            .lookup_in_scope(prompt, store.tenant_scope())
        else {
            return false;
        };
        !store
            .longest_candidate_len(prompt, path)
            .is_some_and(|len| len >= candidate.key_len)
    }

    /// Whether the underlying drive meets the healthy throughput & state thresholds for default-on
    /// persistence (probe >= 150 MiB/s, non-zero quota, not paused or thrash-throttled).
    pub(crate) fn is_healthy_for_default_enable(&mut self) -> bool {
        self.tier.is_healthy_for_default_enable()
    }

    /// Starts an asynchronous background NVMe promotion for `prompt`. Runs for a longer disk prefix
    /// than `store` after host memory admission permits the landing allocation.
    ///
    /// `KvDisk::max_concurrent_async_reads()` strictly bounds concurrency (`2` on healthy NVMe,
    /// clamped to `1` on slow drives). Deduplication by candidate SHA prevents two waking sessions
    /// from reading the same prefix twice. Memory gating against `family.host_available()` less all
    /// in-flight landing reservations prevents burst wakeups from overcommitting host RAM.
    pub(crate) fn begin_async_promote<F: HostFamily<Landing = Vec<u8>>>(
        &mut self,
        family: &F,
        store: &Store<F>,
        path: &F::Path,
        prompt: &[u32],
        cancel: Arc<AtomicBool>,
    ) -> AsyncPromoteStart {
        if cancel.load(Ordering::Relaxed) {
            return AsyncPromoteStart::NotNeeded;
        }
        let max_readers = self.tier.cache.max_concurrent_async_reads();
        if self.async_promotes.len() >= max_readers {
            return AsyncPromoteStart::Busy;
        }
        let prompt_vec = prompt.to_vec();
        let tenant_scope = store.tenant_scope().map(str::to_owned);
        let began = Instant::now();
        match self.start_next_async_candidate(
            family,
            store,
            path,
            &prompt_vec,
            tenant_scope.as_deref(),
            &cancel,
        ) {
            AsyncCandidateStart::Started {
                read_id,
                candidate_sha,
                landing_bytes,
            } => {
                let job_id = self.next_promote_id;
                self.next_promote_id = self.next_promote_id.wrapping_add(1).max(1);
                self.async_promotes.push(AsyncPromoteJob {
                    job_id,
                    read_id,
                    candidate_sha,
                    tenant_scope,
                    reserved_landing_bytes: landing_bytes,
                    prompt: prompt_vec,
                    cancel,
                    began,
                    attempts_left: PROMOTE_ATTEMPTS,
                });
                AsyncPromoteStart::Started(job_id)
            }
            AsyncCandidateStart::Busy => AsyncPromoteStart::Busy,
            AsyncCandidateStart::NotNeeded => AsyncPromoteStart::NotNeeded,
        }
    }

    fn start_next_async_candidate<F: HostFamily<Landing = Vec<u8>>>(
        &mut self,
        family: &F,
        store: &Store<F>,
        path: &F::Path,
        prompt: &[u32],
        tenant_scope: Option<&str>,
        cancel: &Arc<AtomicBool>,
    ) -> AsyncCandidateStart {
        let label = self.label;
        let (candidate, shape, total) =
            match self.select_promote_candidate(family, store, path, prompt, tenant_scope, true) {
                Ok(Some(selected)) => selected,
                Ok(None) => return AsyncCandidateStart::NotNeeded,
                Err(()) => return AsyncCandidateStart::Busy,
            };
        let inflight_bytes: u64 = self
            .async_promotes
            .iter()
            .map(|j| j.reserved_landing_bytes)
            .sum();
        if let Some(available) = family.host_available() {
            if total as u64 > available {
                self.tier.counters.missed += 1;
                eprintln!(
                    "{label}: kv disk async restore skipped: an entry of {total} B is over the {available} B of room the host has for one"
                );
                return AsyncCandidateStart::NotNeeded;
            }
            if inflight_bytes.saturating_add(total as u64) > available {
                // Entry fits alone once in-flight readers release/finish, so queue as Busy rather
                // than overcommitting host RAM or dropping the restore.
                return AsyncCandidateStart::Busy;
            }
        }
        let candidate_sha = candidate.sha;
        self.sync_cost_estimator();
        let contention = self.contention_state();
        let now_secs = self.opened_at.elapsed().as_secs_f64();
        let (exp_ms, _cons_ms, conf, _age) = match self.shared_cost.as_ref() {
            Some(shared) => {
                shared.estimate_transfer_ms(TransferChannel::NvmeRead, total as u64, contention)
            }
            None => self.cost_estimator.estimate_transfer_ms(
                TransferChannel::NvmeRead,
                total as u64,
                contention,
                now_secs,
            ),
        };
        // Only treat observed read throughput as a multi-ring bandwidth ceiling when it came from
        // a multi-ring read (`>= 2` rings) or fell below `CONCURRENT_READ_RATE_FLOOR` (slow/SLC
        // drive). A healthy 1-ring peer read is single-thread SHA-256 bound (~350-500 MB/s) and
        // must not downgrade subsequent solo reads from 4 rings to 2.
        let estimator_read_bps = (conf.sample_count > 0 && exp_ms.is_finite() && exp_ms > 0.0)
            .then_some((total as f64) * 1_000.0 / exp_ms)
            .filter(|&bps| {
                bps < super::CONCURRENT_READ_RATE_FLOOR || self.last_async_read_rings >= 2
            });
        let write_active = self.tier.pending();
        let reserve_peer_ring = self.allow_concurrent_readers;
        match self.tier.cache.start_async_read_slab(
            candidate,
            prompt.to_vec(),
            shape,
            total,
            Arc::clone(cancel),
            write_active,
            reserve_peer_ring,
            estimator_read_bps,
        ) {
            Ok(read_id) => AsyncCandidateStart::Started {
                read_id,
                candidate_sha,
                landing_bytes: total as u64,
            },
            Err(miss) => {
                if self.tier.cache.active_async_read_count() > 0 {
                    AsyncCandidateStart::Busy
                } else {
                    self.tier.counters.missed += 1;
                    eprintln!("{label}: kv disk async restore start refused: {miss}");
                    AsyncCandidateStart::NotNeeded
                }
            }
        }
    }

    /// Non-blocking poll across all active asynchronous NVMe promotions, returning every
    /// completed `(job_id, promoted_ok)`.
    ///
    /// On a checked hit, inserts the snapshot into `store`, records per-key `tier.record_hit`
    /// and read-rate EWMA, and emits `(job_id, true)`. On a corrupt or absent disk entry,
    /// removes it (already done by `KvDisk`) and automatically starts the next shorter candidate
    /// up to `PROMOTE_ATTEMPTS`.
    pub(crate) fn poll_async_promotes<F: HostFamily<Landing = Vec<u8>>>(
        &mut self,
        family: &mut F,
        store: &mut Store<F>,
        path: &F::Path,
    ) -> Vec<(u64, bool)> {
        let completed = self.tier.cache.poll_async_reads();
        let mut finished = Vec::with_capacity(completed.len());
        let label = self.label;
        for (read_id, candidate, result) in completed {
            let Some(pos) = self
                .async_promotes
                .iter()
                .position(|j| j.read_id == read_id)
            else {
                continue;
            };
            let mut job = self.async_promotes.remove(pos);
            if job.cancel.load(Ordering::Relaxed) {
                finished.push((job.job_id, false));
                continue;
            }
            match result {
                Ok((landing, stats)) => {
                    let positions = candidate.key_len.saturating_sub(1);
                    let snapshot = match if candidate.legacy {
                        family.finish_legacy_landing(landing, positions)
                    } else {
                        family.finish_landing(landing, positions)
                    } {
                        Ok(snapshot) => snapshot,
                        Err(error) => {
                            self.tier.counters.missed += 1;
                            eprintln!("{label}: kv disk async restore dropped: {error:?}");
                            finished.push((job.job_id, false));
                            continue;
                        }
                    };
                    let Some(&pending) = job.prompt.get(..candidate.key_len).and_then(|s| s.last())
                    else {
                        finished.push((job.job_id, false));
                        continue;
                    };
                    match with_store_tenant_scope(store, job.tenant_scope.as_deref(), |store| {
                        store.save_loaded(
                            &job.prompt[..candidate.key_len],
                            pending,
                            path.clone(),
                            kind_of(candidate.capture),
                            snapshot,
                        )
                    }) {
                        Ok(true) => {
                            self.tier.counters.restored += 1;
                            self.tier.record_hit(Hit {
                                key_len: candidate.key_len,
                                bytes: stats.bytes,
                                ms: stats.ms,
                            });
                            let wall_ms =
                                (job.began.elapsed().as_secs_f64() * 1000.0).max(stats.ms);
                            if candidate.legacy {
                                eprintln!(
                                    "{label}: kv disk async migrated legacy entry {positions} positions, {} B, {:.1} ms (verified, rings={}), {:.1} ms wall",
                                    stats.bytes, stats.ms, stats.rings_used, wall_ms
                                );
                            } else {
                                eprintln!(
                                    "{label}: kv disk async read {positions} positions, {} B, {:.1} ms (verified, rings={}), {:.1} ms wall",
                                    stats.bytes, stats.ms, stats.rings_used, wall_ms
                                );
                            }
                            self.last_async_read_rings = stats.rings_used;
                            self.record_read_sample(stats.bytes, wall_ms);
                            finished.push((job.job_id, true));
                        }
                        Ok(false) => {
                            self.tier.counters.missed += 1;
                            eprintln!(
                                "{label}: kv disk async entry read but the store refused it; the prompt is prefilled"
                            );
                            finished.push((job.job_id, false));
                        }
                        Err(error) => {
                            self.tier.counters.missed += 1;
                            eprintln!(
                                "{label}: kv disk async entry could not be stored: {error:?}"
                            );
                            finished.push((job.job_id, false));
                        }
                    }
                }
                Err(miss) => {
                    self.tier.counters.missed += 1;
                    let removed = matches!(miss, DiskMiss::Corrupt(_) | DiskMiss::Absent);
                    eprintln!(
                        "{label}: kv disk async miss for {} tokens ({miss}){}",
                        candidate.key_len,
                        if removed {
                            "; the entry is removed"
                        } else {
                            "; the prompt is prefilled"
                        }
                    );
                    if removed && job.attempts_left > 1 && !job.cancel.load(Ordering::Relaxed) {
                        job.attempts_left -= 1;
                        if let AsyncCandidateStart::Started {
                            read_id,
                            candidate_sha,
                            landing_bytes,
                        } =
                            with_store_tenant_scope(store, job.tenant_scope.as_deref(), |store| {
                                self.start_next_async_candidate(
                                    family,
                                    store,
                                    path,
                                    &job.prompt,
                                    job.tenant_scope.as_deref(),
                                    &job.cancel,
                                )
                            })
                        {
                            job.read_id = read_id;
                            job.candidate_sha = candidate_sha;
                            job.reserved_landing_bytes = landing_bytes;
                            self.async_promotes.push(job);
                            continue;
                        }
                    }
                    finished.push((job.job_id, false));
                }
            }
        }
        finished
    }

    pub(crate) fn cancel_async_promote_id(&mut self, job_id: u64) {
        if let Some(pos) = self.async_promotes.iter().position(|j| j.job_id == job_id) {
            let job = self.async_promotes.remove(pos);
            self.tier.cache.cancel_async_read_by_id(job.read_id);
        }
    }

    pub(crate) fn cancel_async_promote(&mut self) {
        self.async_promotes.clear();
        self.tier.cache.cancel_async_read();
    }

    #[cfg(test)]
    pub(crate) fn async_promote_pending(&self) -> bool {
        !self.async_promotes.is_empty() || self.tier.cache.async_read_pending()
    }
}

enum AsyncCandidateStart {
    Started {
        read_id: u64,
        candidate_sha: H64,
        landing_bytes: u64,
    },
    Busy,
    NotNeeded,
}

/// The host memory a stored entry may take. This is `system` (the save admission room), bounded by
/// what device budget `cap` leaves beside the `active` bytes the engine holds. That bound is zero
/// bytes for an engine holding more than the cap.
pub(crate) fn bounded_by_cap(system: Option<u64>, cap: u64, active: u64) -> Option<u64> {
    system.map(|bytes| bytes.min(cap.saturating_sub(active)))
}

/// The bytes of snapshots a host store may hold with no planner funding a figure. Uses the shared
/// planner's host figure ([`crate::family::mem::host_store_budget`]). That figure excludes the OS
/// floor, the `resident` bytes the engine holds, and what a cgroup limit removes. Returns `None`
/// for unknown machine memory.
pub(crate) fn default_host_budget(resident: u64) -> Option<u64> {
    crate::family::mem::host_store_budget(resident)
}

/// Selects which entries (oldest first, `sizes` bytes each) to write so the rest fit in `budget`
/// bytes. Picks the oldest entries until the remaining bytes fit, or every entry where none fits.
pub(crate) fn over_budget_picks(sizes: &[u64], budget: u64) -> Vec<usize> {
    let mut left: u64 = sizes.iter().sum();
    let mut picks = Vec::new();
    for (at, &size) in sizes.iter().enumerate() {
        if left <= budget {
            break;
        }
        picks.push(at);
        left -= size;
    }
    picks
}

/// The tier facts of the restore that just covered `covered` tokens.
pub(crate) fn restore_tier(
    disk: Option<&mut HostStoreDisk>,
    covered: usize,
    source: Option<PrefixSource>,
) -> PrefixTier {
    restore_report(
        disk.map(|disk| &mut disk.tier),
        covered,
        source,
        PrefixSource::Pinned,
    )
}

/// A family whose snapshot reads back into one vector of host memory and splits into one object
/// per part. The blanket implementation provides the layout (with the context check), the landing,
/// and the placing. The family states byte size per part, writer snapshot view, and what a filled
/// vector becomes. Every `VecFamily` is a [`HostFamily`].
pub(crate) trait VecFamily {
    type Snapshot;
    type Path: PartialEq + Clone;

    /// What the shared tier calls this engine in its log lines.
    const LABEL: &'static str;

    /// The longest entry, in positions, a session of this load can hold. Refuses a longer entry.
    fn longest_entry(&self) -> usize;
    /// The bytes of each part (a layer) of an entry of `positions`, in order.
    fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError>;
    /// The slab layout of an entry of `positions`. Defaults to `ObjectRole::Pages` per part. Splits
    /// oversized objects (`> FIXED_STATE_STRIPE_BYTES`) into prefix-stable stripes so all
    /// `VecFamily` adopters unlock parallel checked reads and hash-first dedup.
    fn slab_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let mut layout = object_per_part(&self.part_bytes(positions)?);
        layout.stripe_large_objects();
        Ok(layout)
    }
    /// The slab layout of a compatible legacy entry of `positions` admitted for migration.
    fn legacy_slab_layout(&self, _positions: usize) -> Result<SlabLayout, EngError> {
        Err(EngError::BadRequest(
            "this family does not support legacy disk migration".into(),
        ))
    }
    /// What the disk may take of a snapshot, as [`HostFamily::view`].
    fn view_of(&self, snapshot: &Self::Snapshot) -> Option<SnapshotView>;
    /// The snapshot a filled landing becomes.
    fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<Self::Snapshot, EngError>;
    /// Losslessly converts a checked legacy landing into a live canonical snapshot.
    fn finish_legacy(
        &mut self,
        _landing: Vec<u8>,
        _positions: usize,
    ) -> Result<Self::Snapshot, EngError> {
        Err(EngError::BadRequest(
            "this family does not support legacy disk migration".into(),
        ))
    }
    /// The host memory a stored entry may still take, as [`HostFamily::host_available`].
    fn available_bytes(&self) -> Option<u64> {
        crate::family::mem::entry_room_bytes(Self::LABEL)
    }
    /// The bytes of snapshots the host store may hold, as [`HostFamily::host_budget`].
    fn budget_bytes(&self) -> Option<u64> {
        default_host_budget(self.resident())
    }
    /// The host bytes the engine already holds resident, as [`HostFamily::resident_bytes`].
    fn resident(&self) -> u64 {
        crate::family::mem::process_resident_bytes()
    }
    /// Whether the host has room to hold an entry of `positions` beyond what is stored. A family
    /// with its own stored-prefix budget checks that room here.
    fn room_for(&self, _positions: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// The slot to read `snapshot` from, as [`HostFamily::prepare`].
    fn prepare_slot(
        &self,
        _snapshot: &Self::Snapshot,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        Ok(None)
    }
    /// Incremental variant of [`Self::prepare_slot`], skipping persisted prefix rows.
    fn prepare_slot_incremental(
        &self,
        snapshot: &Self::Snapshot,
        _skip_prefix_rows: usize,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        self.prepare_slot(snapshot)
    }
    /// Whether background spills avoid preparing a second device copy while a spill is in flight.
    fn serializes_device_prepare(&self) -> bool {
        false
    }
}

impl<T: VecFamily> HostFamily for T {
    type Snapshot = <T as VecFamily>::Snapshot;
    type Path = <T as VecFamily>::Path;
    type Landing = Vec<u8>;

    fn prepare(&self, snapshot: &Self::Snapshot) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        self.prepare_slot(snapshot)
    }

    fn prepare_incremental(
        &self,
        snapshot: &Self::Snapshot,
        skip_prefix_rows: usize,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        self.prepare_slot_incremental(snapshot, skip_prefix_rows)
    }

    fn serializes_device_prepare(&self) -> bool {
        VecFamily::serializes_device_prepare(self)
    }

    fn view(&self, snapshot: &Self::Snapshot) -> Option<SnapshotView> {
        self.view_of(snapshot)
    }

    fn host_available(&self) -> Option<u64> {
        self.available_bytes()
    }

    fn host_budget(&self) -> Option<u64> {
        self.budget_bytes()
    }

    fn resident_bytes(&self) -> u64 {
        self.resident()
    }

    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let longest = self.longest_entry();
        if positions > longest {
            return Err(EngError::ContextLimit(format!(
                "a kv disk entry of {positions} positions is longer than the {longest} this load can hold"
            )));
        }
        self.slab_layout(positions)
    }

    fn legacy_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let longest = self.longest_entry();
        if positions > longest {
            return Err(EngError::ContextLimit(format!(
                "a legacy kv disk entry of {positions} positions is longer than the {longest} this load can hold"
            )));
        }
        self.legacy_slab_layout(positions)
    }

    fn begin_landing(
        &mut self,
        _tier: &mut DiskTier,
        positions: usize,
        layout: &SlabLayout,
    ) -> Result<Vec<u8>, EngError> {
        self.room_for(positions)?;
        vec_landing(T::LABEL, layout, self.available_bytes())
    }

    fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
        place_in_vec(landing, slab, part)
    }

    fn landing_bytes_mut(landing: &mut Vec<u8>) -> Option<&mut [u8]> {
        Some(landing.as_mut_slice())
    }

    fn finish_landing(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<Self::Snapshot, EngError> {
        self.finish(landing, positions)
    }

    fn finish_legacy_landing(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<Self::Snapshot, EngError> {
        self.finish_legacy(landing, positions)
    }
}

/// The three parts of an engine's disk tier that a call works on at once. These are the tier, the
/// family view of the model, and the host store.
pub(crate) struct DiskParts<'a, F: HostFamily> {
    pub(crate) disk: &'a mut HostStoreDisk,
    pub(crate) family: F,
    pub(crate) store: &'a mut Store<F>,
}

/// An engine that keeps its saved prefixes in a host store with a [`HostStoreDisk`] behind it.
/// The engine supplies how to separate its own parts. This trait provides every call the engine
/// makes on the tier.
pub(crate) trait DiskOwner {
    type Snapshot;
    type Path: PartialEq + Clone;
    /// The family view of the model, borrowing from the engine for one call.
    type Family<'a>: HostFamily<Snapshot = Self::Snapshot, Path = Self::Path>
    where
        Self: 'a;
    /// What a restore needs from the session it restores into. Nothing for a write.
    type Restore: Copy;

    fn disk_ref(&self) -> Option<&HostStoreDisk>;
    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk>;
    /// The tier, the family, and the store, or `None` for an inactive tier. A restore passes
    /// what it needs from the session. A write passes `None`.
    fn disk_parts(
        &mut self,
        restore: Option<Self::Restore>,
    ) -> Option<DiskParts<'_, Self::Family<'_>>>;
    /// The store path a restore looks entries up under.
    fn restore_path(&self) -> Self::Path;

    /// After a save, queues the entries the next saves would push out during short host memory.
    /// With memory to spare, the disk is not touched.
    fn spill_after_save(&mut self) {
        if let Some(parts) = self.disk_parts(None) {
            parts.disk.spill_after_save(&parts.family, parts.store);
        }
    }

    /// Spills entries past the byte bound and memory watermark. For true `force_entry` (disk-backed
    /// zero-COW unified-memory retention), immediately queues `(key, kind)` from the store for
    /// incremental NVMe persistence regardless of byte watermarks.
    #[cfg_attr(
        not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by unified-memory disk-backed retention paths"
        )
    )]
    fn spill_after_save_or_now(&mut self, force_entry: bool, key: &[u32], kind: SaveKind) {
        self.spill_after_save();
        if force_entry
            && let Some(parts) = self.disk_parts(None)
            && let Some((_, _, snapshot, tenant_scope)) = parts
                .store
                .entries_lru_with_tenant()
                .filter(|&(k, _, _, _)| k == key)
                .last()
        {
            parts
                .disk
                .spill_entry_now(&parts.family, key, kind, snapshot, tenant_scope);
        }
    }

    /// Ensures `(key, kind)` is durably published in the NVMe catalog and free of active disk
    /// readers or non-exclusive live handles before releasing its host RAM copy. Test support:
    /// queues the entries the next saves would push out, treating the host as short.
    #[cfg(test)]
    fn spill_now(&mut self) {
        if let Some(parts) = self.disk_parts(None) {
            parts
                .disk
                .spill_over_watermark(&parts.family, parts.store, true);
        }
    }

    /// Before a restore, reads a longer stored prefix of `prompt` than the store holds from disk
    /// into the store as an ordinary entry. A miss changes nothing.
    fn promote_from_disk(&mut self, restore: Self::Restore, prompt: &[u32]) {
        let path = self.restore_path();
        if let Some(mut parts) = self.disk_parts(Some(restore)) {
            parts
                .disk
                .promote(&mut parts.family, parts.store, &path, prompt);
        }
    }

    /// One start line with the bytes of snapshots the host store may hold before the oldest go to
    /// disk. Uses the operator's bound, or else the family's planner room. Without either, uses the
    /// machine's memory minus the OS floor and what the engine holds, capped by what the enclosing
    /// cgroup limit leaves.
    fn log_host_budget(&mut self) {
        if let Some(parts) = self.disk_parts(None)
            && parts.disk.host_bytes.is_none()
        {
            match parts.family.host_budget() {
                Some(bytes) => eprintln!(
                    "{}: kv disk host budget {bytes} B at start (the planner's room, else the machine's memory less the OS floor, what the engine holds and what the cgroup limit leaves): older entries go to disk past it",
                    parts.disk.label
                ),
                None => eprintln!(
                    "{}: kv disk host budget unknown: only the count watermark and free memory decide",
                    parts.disk.label
                ),
            }
        }
    }

    /// Whether the tier has saves the engine thread should advance while it waits.
    fn disk_pending(&self) -> bool {
        self.disk_ref().is_some_and(HostStoreDisk::pending)
    }

    /// Copies up to `budget` bytes of the pending saves to the writer.
    fn pump_disk(&mut self, budget: usize) {
        if let Some(parts) = self.disk_parts(None) {
            parts.disk.pump_with(&parts.family, budget);
        }
    }

    /// Advances pending spill writes using the phase-aware adaptive byte budget.
    fn pump_disk_phase(&mut self, phase: PumpPhase) {
        if let Some(parts) = self.disk_parts(None) {
            parts.disk.pump_phase(&parts.family, phase);
        }
    }

    /// Shared `ExecutorOps::background_step_phase` handler for `DiskOwner` executors that already
    /// pump `PumpPhase::Decode` in `after_emit()`, avoiding duplicate pumps per decode tick while
    /// accelerating prefill and idle draining.
    fn background_step_disk_phase(&mut self, phase: crate::family::executor::BackgroundPhase) {
        match phase {
            crate::family::executor::BackgroundPhase::Decode => {}
            crate::family::executor::BackgroundPhase::Prefill => {
                self.pump_disk_phase(PumpPhase::Prefill);
            }
            crate::family::executor::BackgroundPhase::Idle => {
                self.pump_disk_phase(PumpPhase::Idle);
            }
        }
    }

    /// A graceful stop: writes the tips that exist only in memory, within the tier's bound.
    fn drain_disk(&mut self) {
        if let Some(parts) = self.disk_parts(None) {
            parts.disk.drain(&parts.family, parts.store);
        }
    }

    /// The tier facts of the restore that just covered `covered` tokens. `source` names where a
    /// restore served from memory came from.
    fn restore_tier_of(&mut self, covered: usize, source: Option<PrefixSource>) -> PrefixTier {
        restore_tier(self.disk_mut(), covered, source)
    }

    /// Feeds an observed prefill latency sample into the disk tier's restoration breakeven cost
    /// model for an enabled tier.
    fn record_prefill_sample_owner(&mut self, rows: usize, ms: f64) {
        if let Some(disk) = self.disk_mut() {
            disk.record_prefill_sample(rows, ms);
        }
    }
}

/// Blanket-implemented off-thread NVMe promotion hooks for every [`DiskOwner`] whose family lands
/// checked disk reads into host `Vec<u8>` buffers (`CardHost`, Gemma 4 `BoltServe`, Qwen3.6 MLX
/// `Q36Executor`, and any shared `VecFamily` adapter).
pub(crate) trait AsyncDiskOwner: DiskOwner
where
    for<'a> Self::Family<'a>: HostFamily<Landing = Vec<u8>>,
{
    fn start_async_disk_promote_owner(
        &mut self,
        restore: Self::Restore,
        prompt: &[u32],
        cancel: Arc<AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        if !crate::family::executor::async_disk_promote_enabled() {
            return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
        }
        let path = self.restore_path();
        let Some(parts) = self.disk_parts(Some(restore)) else {
            return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
        };
        match parts
            .disk
            .begin_async_promote(&parts.family, parts.store, &path, prompt, cancel)
        {
            AsyncPromoteStart::Started(id) => {
                crate::family::executor::AsyncDiskPromoteStart::Started(id)
            }
            AsyncPromoteStart::Busy => crate::family::executor::AsyncDiskPromoteStart::Busy,
            AsyncPromoteStart::NotNeeded => {
                crate::family::executor::AsyncDiskPromoteStart::NotNeeded
            }
        }
    }

    fn poll_async_disk_promotes_owner(&mut self, restore: Self::Restore) -> Vec<(u64, bool)> {
        let path = self.restore_path();
        let Some(mut parts) = self.disk_parts(Some(restore)) else {
            return Vec::new();
        };
        parts
            .disk
            .poll_async_promotes(&mut parts.family, parts.store, &path)
    }

    fn cancel_async_disk_promote_owner(&mut self, job_id: Option<u64>) {
        if let Some(disk) = self.disk_mut() {
            match job_id {
                Some(id) => disk.cancel_async_promote_id(id),
                None => disk.cancel_async_promote(),
            }
        }
    }
}

impl<T> AsyncDiskOwner for T
where
    T: DiskOwner,
    for<'a> T::Family<'a>: HostFamily<Landing = Vec<u8>>,
{
}

#[cfg(test)]
#[path = "host_store_tests.rs"]
mod tests;

#[cfg(test)]
mod async_promote_tests {
    use super::*;
    use crate::family::kv_disk::{FamilyContract, ObjectRole, Resolved, Run};
    use crate::family::session::StoreLimits;
    use std::time::Duration;

    const CELL: usize = 64;

    #[derive(Clone)]
    struct TestSnap {
        positions: usize,
        data: Rc<Vec<u8>>,
    }

    struct AsyncTestFamily {
        avail_override: Option<u64>,
    }

    impl AsyncTestFamily {
        fn new() -> Self {
            Self {
                avail_override: None,
            }
        }
    }

    impl HostFamily for AsyncTestFamily {
        type Snapshot = TestSnap;
        type Path = u8;
        type Landing = Vec<u8>;

        fn host_available(&self) -> Option<u64> {
            self.avail_override
        }

        fn view(&self, snapshot: &TestSnap) -> Option<SnapshotView> {
            Some(SnapshotView {
                positions: snapshot.positions,
                bytes: snapshot.data.len() as u64,
                slot: Rc::clone(&snapshot.data) as Rc<dyn SlotBytes>,
            })
        }

        fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
            if positions > 4_096 {
                return Err(EngError::BadRequest("longer than capacity".into()));
            }
            let bytes = positions * CELL;
            Ok(SlabLayout {
                objects: vec![vec![Run { slab: 0, bytes }]],
                roles: vec![ObjectRole::Pages],
            })
        }

        fn begin_landing(
            &mut self,
            _tier: &mut DiskTier,
            _positions: usize,
            layout: &SlabLayout,
        ) -> Result<Vec<u8>, EngError> {
            vec_landing("async-test", layout, None)
        }

        fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
            place_in_vec(landing, slab, part)
        }

        fn finish_landing(
            &mut self,
            landing: Vec<u8>,
            positions: usize,
        ) -> Result<TestSnap, EngError> {
            Ok(TestSnap {
                positions,
                data: Rc::new(landing),
            })
        }
    }

    fn load_id() -> LoadIdentity {
        LoadIdentity::unscoped(
            "w-async",
            "tok-async",
            "tpl-async",
            "q8",
            "test-layout",
            FamilyContract {
                adapter: "test.async",
                backend: "cpu",
                snapshot_schema: "vec.v1",
                payload_abi: "flat.v1",
                position_policy: "abs",
                render_mode: "chat",
            },
        )
    }

    fn key(len: usize, seed: u32) -> Vec<u32> {
        (0..len as u32)
            .map(|i| i.wrapping_mul(13).wrapping_add(seed))
            .collect()
    }

    fn open_disk(dir: &std::path::Path) -> HostStoreDisk {
        let resolved = Resolved {
            dir: dir.to_path_buf(),
            quota_bytes: 64 * 1024 * 1024,
            host_bytes: None,
        };
        crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || HostStoreDisk::open("async-test", &resolved, "test", &load_id(), 4),
        )
        .expect("open disk")
    }

    fn seed_entry(
        disk: &mut HostStoreDisk,
        family: &AsyncTestFamily,
        tokens: &[u32],
        kind: SaveKind,
        fill: u8,
    ) -> Vec<u8> {
        let positions = tokens.len() - 1;
        let bytes = positions * CELL;
        let payload: Vec<u8> = (0..bytes)
            .map(|i| ((i * 7) as u8).wrapping_add(fill))
            .collect();
        let mut store = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let pending = *tokens.last().unwrap();
        assert!(
            store
                .save_loaded(
                    tokens,
                    pending,
                    0u8,
                    kind,
                    TestSnap {
                        positions,
                        data: Rc::new(payload.clone()),
                    },
                )
                .unwrap()
        );
        if matches!(kind, SaveKind::Tip) {
            disk.drain_within(family, &store, &|_, _| Duration::from_secs(30));
        } else {
            let prev = disk.host_bytes;
            disk.host_bytes = Some(1);
            disk.spill_over_budget(family, &store);
            let deadline = Instant::now() + Duration::from_secs(30);
            while disk.pending() {
                disk.pump(family);
                assert!(Instant::now() < deadline, "seed spill timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
            disk.host_bytes = prev;
        }
        payload
    }

    fn poll_until_id(
        disk: &mut HostStoreDisk,
        family: &mut AsyncTestFamily,
        store: &mut PrefixStore<TestSnap, u8>,
        target_id: u64,
    ) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            for (id, ok) in disk.poll_async_promotes(family, store, &0u8) {
                if id == target_id {
                    return ok;
                }
            }
            assert!(Instant::now() < deadline, "async promote timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn async_promote_roundtrips_handles_corrupt_fallback_cancel_and_memory_cap() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("kv");
        let mut family = AsyncTestFamily::new();

        let short_key = key(MIN_POSITIONS + 2, 1);
        let mut long_key = short_key.clone();
        long_key.extend((0..128u32).map(|i| 100_000 + i));
        let mut prompt = long_key.clone();
        prompt.extend([999_001, 999_002]);

        let other_key = key(MIN_POSITIONS + 64, 77);
        let mut other_prompt = other_key.clone();
        other_prompt.extend([888_001, 888_002]);

        let short_payload;
        let long_payload;
        let other_payload;
        {
            let mut disk = open_disk(&root);
            short_payload = seed_entry(&mut disk, &family, &short_key, SaveKind::Periodic, 11);
            long_payload = seed_entry(&mut disk, &family, &long_key, SaveKind::Tip, 29);
            other_payload = seed_entry(&mut disk, &family, &other_key, SaveKind::Tip, 53);
        }

        // 1. Fresh restart: async promote reads the longest prefix off-thread into PrefixStore,
        //    deduplicates identical-SHA concurrent requests, and supports 2 distinct concurrent reads.
        let mut disk = open_disk(&root);
        assert!(disk.is_healthy_for_default_enable());
        let mut store = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        assert!(disk.has_longer_disk_candidate(&store, &0u8, &prompt));
        let cancel = Arc::new(AtomicBool::new(false));
        let AsyncPromoteStart::Started(id1) =
            disk.begin_async_promote(&family, &store, &0u8, &prompt, Arc::clone(&cancel))
        else {
            panic!("expected Started for first prompt");
        };
        // Anti-thrash deduplication: a second concurrent start for the SAME prefix returns Busy
        // instead of reading the exact same NVMe entry twice.
        assert_eq!(
            disk.begin_async_promote(&family, &store, &0u8, &prompt, Arc::clone(&cancel)),
            AsyncPromoteStart::Busy
        );
        // Memory-cap admission: if host_available fits 1 entry but not 2 concurrently, 2nd distinct
        // prompt receives Busy rather than overcommitting host RAM.
        family.avail_override = Some(long_payload.len() as u64 + 1024);
        assert_eq!(
            disk.begin_async_promote(&family, &store, &0u8, &other_prompt, Arc::clone(&cancel)),
            AsyncPromoteStart::Busy
        );
        // With ample host RAM, a 2nd distinct prefix starts concurrently when drive allows >=2.
        family.avail_override = None;
        let id2_opt = match disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &other_prompt,
            Arc::clone(&cancel),
        ) {
            AsyncPromoteStart::Started(id2) => Some(id2),
            AsyncPromoteStart::Busy => None,
            AsyncPromoteStart::NotNeeded => panic!("expected Started or Busy for other_prompt"),
        };
        let mut got1 = false;
        let mut got2 = id2_opt.is_none();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !got1 || !got2 {
            for (id, ok) in disk.poll_async_promotes(&mut family, &mut store, &0u8) {
                assert!(ok);
                if id == id1 {
                    got1 = true;
                } else if Some(id) == id2_opt {
                    got2 = true;
                }
            }
            if !got1 || !got2 {
                assert!(
                    Instant::now() < deadline,
                    "concurrent async promotes timed out"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(disk.tier.hit.is_some());
        assert_eq!(
            store.longest_candidate_len(&prompt, &0u8),
            Some(long_key.len())
        );
        let found_long = store
            .snapshots()
            .find(|s| s.positions == long_key.len() - 1)
            .expect("long entry in store");
        assert_eq!(*found_long.data, long_payload);
        if id2_opt.is_some() {
            let found_other = store
                .snapshots()
                .find(|s| s.positions == other_key.len() - 1)
                .expect("other entry in store");
            assert_eq!(*found_other.data, other_payload);
        }

        // 2. Cancellation before/during async promote must not delete the valid entry on disk.
        let store_cancel = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let pre_cancel = Arc::new(AtomicBool::new(false));
        let AsyncPromoteStart::Started(cancel_id) = disk.begin_async_promote(
            &family,
            &store_cancel,
            &0u8,
            &prompt,
            Arc::clone(&pre_cancel),
        ) else {
            panic!("expected Started for cancel test");
        };
        disk.cancel_async_promote_id(cancel_id);
        assert!(!disk.async_promote_pending());
        // Valid entry is still on disk and readable after cancel.
        assert!(disk.has_longer_disk_candidate(&store_cancel, &0u8, &prompt));

        // 3. Anti-thrash: a periodic spill that is >= 90% covered by an existing persisted prefix
        //    is skipped automatically (zero redundant write amplification).
        let mut near_dup = long_key.clone();
        near_dup.extend([700_001, 700_002, 700_003]);
        let throttled_before = disk.tier.counters.throttled;
        let _ = seed_entry(&mut disk, &family, &near_dup, SaveKind::Periodic, 99);
        assert!(
            disk.tier.counters.throttled > throttled_before,
            "expected >=90% overlapping periodic spill to be throttled"
        );
        assert!(!disk.tier.cache.has_exact(&near_dup));

        // 4. Corrupt longest entry on disk -> async promote removes it and falls back to short_key.
        let mut longest_obj = None;
        for entry in std::fs::read_dir(root.join("objects")).unwrap().flatten() {
            let len = entry.metadata().unwrap().len();
            if len == long_payload.len() as u64 {
                longest_obj = Some(entry.path());
            }
        }
        let corrupt_path = longest_obj.expect("find longest object");
        let mut raw = std::fs::read(&corrupt_path).unwrap();
        raw[0] ^= 0xff;
        std::fs::write(&corrupt_path, &raw).unwrap();

        let mut store_fb = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let AsyncPromoteStart::Started(fb_id) = disk.begin_async_promote(
            &family,
            &store_fb,
            &0u8,
            &prompt,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected Started for corrupt fallback test");
        };
        assert!(poll_until_id(&mut disk, &mut family, &mut store_fb, fb_id));
        assert_eq!(
            store_fb.longest_candidate_len(&prompt, &0u8),
            Some(short_key.len())
        );
        let fb = store_fb
            .snapshots()
            .next()
            .expect("fallback entry in store");
        assert_eq!(fb.positions, short_key.len() - 1);
        assert_eq!(*fb.data, short_payload);
    }

    #[test]
    fn host_store_cost_gate_skips_unprofitable_sync_and_async_restores_and_preserves_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("kv-cost-gate");
        let mut disk = open_disk(&root);
        let mut family = AsyncTestFamily {
            avail_override: Some(64 * 1024 * 1024),
        };
        let short_key = key(1_025, 11);
        let short_payload = seed_entry(&mut disk, &family, &short_key, SaveKind::Periodic, 33);
        let mut prompt_short = short_key.clone();
        prompt_short.extend([900_001, 900_002, 900_003, 900_004]);

        // Calibrate fast prefill (100 tok/ms => 1,024 pos cold = 10.24 ms) vs slow restore
        // (10,000 B/ms => 262,144 B restore = 12 + 26.2 = 38.2 ms > 10.24 ms).
        let _cost_guard = crate::family::kv_disk::cost::cost_gate_test_guard();
        crate::family::kv_disk::cost::set_cost_gate_override_for_test(Some(true));
        disk.record_prefill_sample(1_024, 10.24);
        disk.record_prefill_sample(64, 1.0);
        disk.record_restore_sample_for_test(100_000, 10.0);

        let mut store = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        // 1. Async promote skips unprofitable short restore without deleting the disk manifest.
        let start = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt_short,
            Arc::new(AtomicBool::new(false)),
        );
        assert_eq!(start, AsyncPromoteStart::NotNeeded);
        assert_eq!(disk.cost_skipped_promotions(), 1);
        assert!(
            disk.tier.cache.has_exact(&short_key),
            "cost-skipped checkpoint must stay intact on disk"
        );

        // 2. Sync promote obeys the exact same breakeven gate and preserves the checkpoint.
        disk.promote(&mut family, &mut store, &0u8, &prompt_short);
        assert_eq!(store.longest_candidate_len(&prompt_short, &0u8), None);
        assert_eq!(disk.cost_skipped_promotions(), 2);
        assert!(disk.tier.cache.has_exact(&short_key));

        // 3. Once restore throughput is fast (20,000,000 B/ms) or prefill is slow (0.5 tok/ms =>
        //    1,024 pos cold = 2,048 ms >> restore ~12.01 ms), async promote admits and restores.
        for _ in 0..8 {
            disk.record_prefill_sample(1_024, 2_048.0);
            disk.record_restore_sample_for_test(20_000_000, 1.0);
        }
        let AsyncPromoteStart::Started(job_id) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt_short,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected Started once restore beats cold recomputation");
        };
        assert!(poll_until_id(&mut disk, &mut family, &mut store, job_id));
        assert_eq!(
            store.longest_candidate_len(&prompt_short, &0u8),
            Some(short_key.len())
        );
        assert_eq!(*store.snapshots().next().unwrap().data, short_payload);

        // 4. Explicit rollback override (`FIFI_KV_DISK_COST_GATE=0`) forces restore even when slow.
        crate::family::kv_disk::cost::set_cost_gate_override_for_test(Some(false));
        for _ in 0..8 {
            disk.record_prefill_sample(1_024, 10.24);
            disk.record_restore_sample_for_test(100_000, 10.0);
        }
        let mut store_override = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let AsyncPromoteStart::Started(job_id2) = disk.begin_async_promote(
            &family,
            &store_override,
            &0u8,
            &prompt_short,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("cost gate override=false must allow unconditional disk promote");
        };
        assert!(poll_until_id(
            &mut disk,
            &mut family,
            &mut store_override,
            job_id2
        ));
        assert_eq!(
            store_override.longest_candidate_len(&prompt_short, &0u8),
            Some(short_key.len())
        );
    }

    #[test]
    fn adaptive_pump_budget_scales_by_phase_throughput_contention_memory_and_rollback() {
        use crate::family::kv_disk::tier::{PUMP_EMIT_MIN_BYTES, PUMP_PREFILL_BYTES};
        use crate::family::kv_disk::{
            AdaptivePumpInputs, PUMP_EMIT_BYTES, PUMP_IDLE_BYTES, PumpPhase, adaptive_pump_budget,
        };
        use crate::family::mem::resource_cost::ContentionState;

        let fast_idle = AdaptivePumpInputs {
            write_bps: 2.0 * 1024.0 * 1024.0 * 1024.0,
            contention: ContentionState::Idle,
            memory_short: false,
            adaptive_enabled: true,
        };
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Decode, fast_idle),
            PUMP_EMIT_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Prefill, fast_idle),
            PUMP_PREFILL_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Idle, fast_idle),
            PUMP_IDLE_BYTES
        );

        // Healthy APFS NVMe (~350 MiB/s startup write probe) keeps full 64 MiB Prefill/Idle and
        // 4 MiB Decode; slower drives (< 125 MiB/s) step down while preserving >= 1 MiB Decode.
        let apfs_idle = AdaptivePumpInputs {
            write_bps: 350.0 * 1024.0 * 1024.0,
            ..fast_idle
        };
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Decode, apfs_idle),
            PUMP_EMIT_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Prefill, apfs_idle),
            PUMP_PREFILL_BYTES
        );
        let slow_idle = AdaptivePumpInputs {
            write_bps: 80.0 * 1024.0 * 1024.0,
            ..fast_idle
        };
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Decode, slow_idle),
            PUMP_EMIT_MIN_BYTES
        );
        let slow_prefill = adaptive_pump_budget(PumpPhase::Prefill, slow_idle);
        assert!(
            (PUMP_EMIT_BYTES..PUMP_PREFILL_BYTES).contains(&slow_prefill),
            "slow drive should pace prefill budget: got {slow_prefill}"
        );

        // Contention and degradation reduce all phases dynamically while keeping decode >= 1 MiB.
        let moderate = AdaptivePumpInputs {
            contention: ContentionState::Moderate,
            ..fast_idle
        };
        assert_eq!(adaptive_pump_budget(PumpPhase::Decode, moderate), 2 << 20);
        assert_eq!(adaptive_pump_budget(PumpPhase::Prefill, moderate), 32 << 20);
        assert_eq!(adaptive_pump_budget(PumpPhase::Idle, moderate), 32 << 20);

        let degraded = AdaptivePumpInputs {
            contention: ContentionState::Degraded,
            memory_short: true,
            ..fast_idle
        };
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Decode, degraded),
            PUMP_EMIT_MIN_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Prefill, degraded),
            PUMP_EMIT_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Idle, degraded),
            PUMP_EMIT_BYTES
        );

        // Rollback (`adaptive_enabled = false`) restores fixed 4 MiB emission across all phases.
        let rollback = AdaptivePumpInputs {
            adaptive_enabled: false,
            ..fast_idle
        };
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Decode, rollback),
            PUMP_EMIT_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Prefill, rollback),
            PUMP_EMIT_BYTES
        );
        assert_eq!(
            adaptive_pump_budget(PumpPhase::Idle, rollback),
            PUMP_EMIT_BYTES
        );
    }

    #[test]
    fn adaptive_pump_budget_matches_oracle_across_all_96_cells() {
        use crate::family::kv_disk::{AdaptivePumpInputs, PumpPhase, adaptive_pump_budget};
        use crate::family::mem::resource_cost::ContentionState;

        const MIB: f64 = 1024.0 * 1024.0;
        let rates = [300.0 * MIB, 150.0 * MIB, 80.0 * MIB, 20.0 * MIB];
        let states = [
            ContentionState::Idle,
            ContentionState::Moderate,
            ContentionState::Contended,
            ContentionState::Degraded,
        ];
        // Rows: (phase, rate_tier). Columns: [Idle/F, Idle/T, Mod/F, Mod/T, Cont/F, Cont/T, Deg/F, Deg/T] in MiB.
        let oracle: [(PumpPhase, usize, [usize; 8]); 12] = [
            (PumpPhase::Decode, 0, [4, 2, 2, 2, 1, 1, 1, 1]),
            (PumpPhase::Prefill, 0, [64, 16, 32, 16, 16, 16, 8, 4]),
            (PumpPhase::Idle, 0, [64, 32, 32, 32, 16, 16, 16, 4]),
            (PumpPhase::Decode, 1, [2, 1, 1, 1, 1, 1, 1, 1]),
            (PumpPhase::Prefill, 1, [32, 16, 16, 16, 8, 8, 8, 4]),
            (PumpPhase::Idle, 1, [32, 16, 16, 16, 8, 8, 8, 4]),
            (PumpPhase::Decode, 2, [1, 1, 1, 1, 1, 1, 1, 1]),
            (PumpPhase::Prefill, 2, [16, 8, 8, 8, 4, 4, 4, 4]),
            (PumpPhase::Idle, 2, [16, 8, 8, 8, 4, 4, 4, 4]),
            (PumpPhase::Decode, 3, [1, 1, 1, 1, 1, 1, 1, 1]),
            (PumpPhase::Prefill, 3, [8, 4, 4, 4, 4, 4, 4, 4]),
            (PumpPhase::Idle, 3, [8, 4, 4, 4, 4, 4, 4, 4]),
        ];
        let mut checked = 0usize;
        for (phase, rate_idx, expected_mib) in oracle {
            for (s_idx, contention) in states.into_iter().enumerate() {
                for (m_idx, memory_short) in [false, true].into_iter().enumerate() {
                    let inputs = AdaptivePumpInputs {
                        write_bps: rates[rate_idx],
                        contention,
                        memory_short,
                        adaptive_enabled: true,
                    };
                    let got = adaptive_pump_budget(phase, inputs);
                    let want = expected_mib[s_idx * 2 + m_idx] << 20;
                    assert_eq!(
                        got, want,
                        "phase={phase:?} rate={} contention={contention:?} memory_short={memory_short}",
                        rates[rate_idx]
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 96);
        for bad_rate in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            let inputs = AdaptivePumpInputs {
                write_bps: bad_rate,
                contention: ContentionState::Idle,
                memory_short: false,
                adaptive_enabled: true,
            };
            assert_eq!(adaptive_pump_budget(PumpPhase::Prefill, inputs), 64 << 20);
        }
    }

    #[test]
    fn adaptive_ring_checkout_scales_with_f3d_rate_contention_peer_reserve_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let fast_dir = dir.path().join("fast");
        let resolved_fast = Resolved {
            dir: fast_dir,
            quota_bytes: 128 * 1024 * 1024,
            host_bytes: None,
        };
        let fast_disk =
            crate::family::kv_disk::with_test_probe_rate(1_500.0 * 1024.0 * 1024.0, || {
                HostStoreDisk::open("ring-fast", &resolved_fast, "test", &load_id(), 4)
            })
            .expect("open fast disk");

        // Single-session fast NVMe gets full 4 rings; active write yields 1 ring (-> 3).
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, false, false, None, true),
            4
        );
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, true, false, None, true),
            3
        );
        // Pooled multi-session reserves 1 ring for an immediate competing peer (-> 3 solo).
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, false, true, None, true),
            3
        );
        // Small entry (< 16 MiB) or single object uses 1 ring.
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 4 << 20, false, false, None, true),
            1
        );
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(1, 32 << 20, false, false, None, true),
            1
        );
        // Rollback forces 1 ring.
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, false, false, None, false),
            1
        );
        // Runtime degradation clamps immediately to 1 ring.
        fast_disk.tier.cache.set_runtime_degraded(true);
        assert_eq!(
            fast_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, false, false, None, true),
            1
        );
        fast_disk.tier.cache.set_runtime_degraded(false);

        // Moderate drive (400 MiB/s calibrated read) checks out 2 rings when idle, 1 ring when
        // writing; fast APFS NVMe with 480 MiB/s write probe (2.2x read prior = 1056 MiB/s) checks
        // out 4 rings solo; slow SLC-cached OEM drive (174 MiB/s calibrated read) clamps to 1 ring.
        let med_dir = dir.path().join("med");
        let resolved_med = Resolved {
            dir: med_dir,
            quota_bytes: 128 * 1024 * 1024,
            host_bytes: None,
        };
        let med_disk =
            crate::family::kv_disk::with_test_probe_rate(480.0 * 1024.0 * 1024.0, || {
                HostStoreDisk::open("ring-med", &resolved_med, "test", &load_id(), 4)
            })
            .expect("open med disk");
        assert_eq!(
            med_disk
                .tier
                .cache
                .select_async_read_rings(8, 32 << 20, false, false, None, true),
            4
        );
        assert_eq!(
            med_disk.tier.cache.select_async_read_rings(
                8,
                32 << 20,
                false,
                false,
                Some(400.0 * 1024.0 * 1024.0),
                true,
            ),
            2
        );
        assert_eq!(
            med_disk.tier.cache.select_async_read_rings(
                8,
                32 << 20,
                true,
                false,
                Some(400.0 * 1024.0 * 1024.0),
                true,
            ),
            1
        );
        assert_eq!(
            med_disk.tier.cache.select_async_read_rings(
                8,
                32 << 20,
                false,
                false,
                Some(174.0 * 1024.0 * 1024.0),
                true,
            ),
            1
        );
    }

    const MULTI_OBJECTS: usize = 8;
    const MULTI_OBJ_BYTES: usize = 2 << 20; // 8 * 2 MiB = 16 MiB (>= PARALLEL_READ_MIN_BYTES)

    struct MultiObjFamily {
        avail_override: Option<u64>,
    }

    impl HostFamily for MultiObjFamily {
        type Snapshot = TestSnap;
        type Path = u8;
        type Landing = Vec<u8>;

        fn host_available(&self) -> Option<u64> {
            self.avail_override
        }

        fn view(&self, snapshot: &TestSnap) -> Option<SnapshotView> {
            Some(SnapshotView {
                positions: snapshot.positions,
                bytes: snapshot.data.len() as u64,
                slot: Rc::clone(&snapshot.data) as Rc<dyn SlotBytes>,
            })
        }

        fn layout(&self, _positions: usize) -> Result<SlabLayout, EngError> {
            let mut objects = Vec::with_capacity(MULTI_OBJECTS);
            let mut roles = Vec::with_capacity(MULTI_OBJECTS);
            for idx in 0..MULTI_OBJECTS {
                objects.push(vec![Run {
                    slab: idx * MULTI_OBJ_BYTES,
                    bytes: MULTI_OBJ_BYTES,
                }]);
                roles.push(ObjectRole::Pages);
            }
            Ok(SlabLayout { objects, roles })
        }

        fn begin_landing(
            &mut self,
            _tier: &mut DiskTier,
            _positions: usize,
            layout: &SlabLayout,
        ) -> Result<Vec<u8>, EngError> {
            vec_landing("multi-ring-test", layout, None)
        }

        fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
            place_in_vec(landing, slab, part)
        }

        fn finish_landing(
            &mut self,
            landing: Vec<u8>,
            positions: usize,
        ) -> Result<TestSnap, EngError> {
            Ok(TestSnap {
                positions,
                data: Rc::new(landing),
            })
        }
    }

    fn seed_multi_obj_entry(
        disk: &mut HostStoreDisk,
        family: &MultiObjFamily,
        k: &[u32],
        seed: u8,
    ) {
        let total_bytes = MULTI_OBJECTS * MULTI_OBJ_BYTES;
        let payload: Vec<u8> = (0..total_bytes)
            .map(|i| {
                let obj = (i / MULTI_OBJ_BYTES) as u8;
                ((i.wrapping_mul(31)) as u8)
                    .wrapping_add(seed)
                    .wrapping_add(obj.wrapping_mul(17))
            })
            .collect();
        let mut st = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        assert!(
            st.save_loaded(
                k,
                *k.last().unwrap(),
                0u8,
                SaveKind::Tip,
                TestSnap {
                    positions: k.len() - 1,
                    data: Rc::new(payload),
                },
            )
            .unwrap()
        );
        disk.drain_within(family, &st, &|_, _| Duration::from_secs(60));
        assert!(disk.tier.cache.has_exact(k), "seeded entry must be on disk");
    }

    #[test]
    fn multi_ring_async_promote_competing_readers_cancel_fallback_and_pump_phase() {
        let dir = tempfile::tempdir().unwrap();
        let resolved = Resolved {
            dir: dir.path().join("kv-multi-ring"),
            quota_bytes: 256 * 1024 * 1024,
            host_bytes: None,
        };
        let mut disk =
            crate::family::kv_disk::with_test_probe_rate(1_500.0 * 1024.0 * 1024.0, || {
                HostStoreDisk::open("multi-ring", &resolved, "test", &load_id(), 4)
            })
            .expect("open disk");
        let mut family = MultiObjFamily {
            avail_override: Some(512 * 1024 * 1024),
        };

        // Verify phase-aware adaptive pump budgets driven by F3d + ResourceCostEstimator.
        let decode_budget = disk.compute_adaptive_pump_budget(&family, PumpPhase::Decode);
        let prefill_budget = disk.compute_adaptive_pump_budget(&family, PumpPhase::Prefill);
        let idle_budget = disk.compute_adaptive_pump_budget(&family, PumpPhase::Idle);
        assert!(decode_budget <= crate::family::kv_disk::PUMP_EMIT_BYTES);
        assert!(
            prefill_budget > decode_budget && idle_budget > decode_budget,
            "expected prefill ({prefill_budget}) and idle ({idle_budget}) > decode ({decode_budget})"
        );
        disk.tier.cache.set_runtime_degraded(true);
        let degraded_prefill = disk.compute_adaptive_pump_budget(&family, PumpPhase::Prefill);
        assert!(
            degraded_prefill < prefill_budget,
            "degraded storage must reduce prefill pump budget ({degraded_prefill} vs {prefill_budget})"
        );
        disk.tier.cache.set_runtime_degraded(false);

        // Seed three distinct 16 MiB multi-object entries on disk (distinct bytes per object so
        // intra-entry deduplication does not collapse objects, and Tip drain so loaded CI hosts
        // never anti-thrash skip periodic seeding).
        let k1 = key(MIN_POSITIONS + 16, 101);
        let k2 = key(MIN_POSITIONS + 16, 202);
        let k3 = key(MIN_POSITIONS + 16, 303);
        seed_multi_obj_entry(&mut disk, &family, &k1, 11);
        seed_multi_obj_entry(&mut disk, &family, &k2, 22);
        seed_multi_obj_entry(&mut disk, &family, &k3, 33);
        assert_eq!(disk.tier.cache.available_rings(), 4);

        // 1. Pooled mode: competing Reader 1 (3 rings) + Reader 2 (1 ring) = 4 global cap, Reader 3 -> Busy.
        let mut prompt1 = k1.clone();
        prompt1.extend([901, 902]);
        let mut prompt2 = k2.clone();
        prompt2.extend([903, 904]);
        let mut prompt3 = k3.clone();
        prompt3.extend([905, 906]);
        let mut store = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });

        let AsyncPromoteStart::Started(id1) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt1,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected Reader 1 Started");
        };
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 3);
        assert_eq!(disk.tier.cache.available_rings(), 1);

        let AsyncPromoteStart::Started(id2) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt2,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected competing Reader 2 Started immediately via reserved peer ring");
        };
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 4);
        assert_eq!(disk.tier.cache.available_rings(), 0);

        assert_eq!(
            disk.begin_async_promote(
                &family,
                &store,
                &0u8,
                &prompt3,
                Arc::new(AtomicBool::new(false)),
            ),
            AsyncPromoteStart::Busy
        );

        // Cancel Reader 1 mid-flight: its 3 rings reclaim immediately while Reader 2 completes cleanly.
        disk.cancel_async_promote_id(id1);
        assert_eq!(disk.tier.cache.available_rings(), 3);
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 1);

        let deadline = Instant::now() + Duration::from_secs(15);
        let mut done2 = false;
        while !done2 {
            for (id, ok) in disk.poll_async_promotes(&mut family, &mut store, &0u8) {
                assert!(ok);
                if id == id2 {
                    done2 = true;
                }
            }
            if !done2 {
                assert!(Instant::now() < deadline, "Reader 2 timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(disk.tier.cache.available_rings(), 4);
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 0);
        assert_eq!(store.longest_candidate_len(&prompt2, &0u8), Some(k2.len()));

        // 2. Single-session mode: solo reader checks out all 4 rings and returns all 4 on completion
        // (resetting any slow unoptimized-debug SHA-256 EWMA from Reader 2 above so debug and
        // release builds exercise the exact fast-NVMe 4-ring path deterministically).
        disk.ewma_read_bytes_per_ms = None;
        disk.degraded_read_streak = 0;
        disk.tier.cache.set_runtime_degraded(false);
        disk.set_single_session_mode(true);
        let AsyncPromoteStart::Started(id_solo) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt1,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected single-session solo reader Started");
        };
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 4);
        assert_eq!(disk.tier.cache.available_rings(), 0);
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut done_solo = false;
        while !done_solo {
            for (id, ok) in disk.poll_async_promotes(&mut family, &mut store, &0u8) {
                assert!(ok);
                if id == id_solo {
                    done_solo = true;
                }
            }
            if !done_solo {
                assert!(Instant::now() < deadline, "solo reader timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(disk.tier.cache.available_rings(), 4);
        assert_eq!(store.longest_candidate_len(&prompt1, &0u8), Some(k1.len()));

        // 3. Synchronous promote fallback cancels any active async read, reclaims rings, and succeeds.
        let mut store_sync = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let _ = disk.begin_async_promote(
            &family,
            &store_sync,
            &0u8,
            &prompt3,
            Arc::new(AtomicBool::new(false)),
        );
        disk.promote(&mut family, &mut store_sync, &0u8, &prompt3);
        assert_eq!(disk.tier.cache.available_rings(), 4);
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 0);
        assert_eq!(
            store_sync.longest_candidate_len(&prompt3, &0u8),
            Some(k3.len())
        );
    }

    #[test]
    fn attach_shared_budget_preserves_ring_headroom_and_budget_accounting() {
        use crate::family::kv_disk::{
            Capture, DiskReservationErr, DiskWriteReservation, ObjectRole, SharedDiskBudget,
            SharedDiskTier, WriteSpec,
        };

        let dir = tempfile::tempdir().unwrap();
        let resolved = Resolved {
            dir: dir.path().join("kv-shared-budget"),
            quota_bytes: 256 * 1024 * 1024,
            host_bytes: None,
        };
        let mut disk =
            crate::family::kv_disk::with_test_probe_rate(1_500.0 * 1024.0 * 1024.0, || {
                HostStoreDisk::open("shared-budget", &resolved, "test", &load_id(), 4)
            })
            .expect("open disk");
        let mut family = MultiObjFamily {
            avail_override: Some(512 * 1024 * 1024),
        };

        // Start in single-session mode with two 16 MiB entries on disk.
        disk.set_single_session_mode(true);
        assert!(disk.is_single_session_mode());
        let k1 = key(MIN_POSITIONS + 16, 401);
        let k2 = key(MIN_POSITIONS + 16, 402);
        seed_multi_obj_entry(&mut disk, &family, &k1, 41);
        let one_used = disk.tier.cache.used_bytes();
        seed_multi_obj_entry(&mut disk, &family, &k2, 42);
        let two_used = disk.tier.cache.used_bytes();
        assert!(two_used > one_used);

        // Attach partitioned SharedDiskBudget with non-zero KV and Honeycomb quotas: switches off
        // single-session mode to preserve concurrent peer-ring headroom while reconciling usage.
        let hc_quota = 4 * 1024 * 1024u64;
        let budget = SharedDiskBudget::partition(
            two_used + hc_quota + 4 * 1024 * 1024,
            Some(hc_quota),
            true,
        );
        disk.attach_shared_budget(Arc::clone(&budget));
        assert!(!disk.is_single_session_mode());
        assert!(disk.has_shared_budget());
        assert_eq!(budget.snapshot().kv_disk_used_bytes, two_used);

        // Duplicate attachment of the same budget preserves ring headroom and avoids double-counting.
        disk.attach_shared_budget(Arc::clone(&budget));
        assert!(!disk.is_single_session_mode());
        let dup_snap = budget.snapshot();
        assert_eq!(dup_snap.kv_disk_used_bytes, two_used);
        assert_eq!(dup_snap.contention_events, 0);
        assert_eq!(disk.tier.cache.evicted(), 0);

        // Solo async read leaves 1 peer ring available so a competing reader starts immediately,
        // and cancelling the first reader reclaims its rings and reader fences cleanly.
        let mut prompt1 = k1.clone();
        prompt1.extend([911, 912]);
        let mut prompt2 = k2.clone();
        prompt2.extend([913, 914]);
        let mut store = PrefixStore::<TestSnap, u8>::with_limits(StoreLimits {
            entries: 4,
            roots: 0,
        });
        let AsyncPromoteStart::Started(id1) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt1,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected Reader 1 Started");
        };
        assert_eq!(disk.tier.cache.active_checked_out_rings(), 3);
        assert_eq!(disk.tier.cache.available_rings(), 1);
        let AsyncPromoteStart::Started(id2) = disk.begin_async_promote(
            &family,
            &store,
            &0u8,
            &prompt2,
            Arc::new(AtomicBool::new(false)),
        ) else {
            panic!("expected competing Reader 2 Started with reserved peer ring");
        };
        disk.cancel_async_promote_id(id1);
        assert_eq!(disk.tier.cache.available_rings(), 3);
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if disk
                .poll_async_promotes(&mut family, &mut store, &0u8)
                .into_iter()
                .any(|(id, ok)| {
                    assert!(ok);
                    id == id2
                })
            {
                break;
            }
            assert!(Instant::now() < deadline, "Reader 2 timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(disk.tier.cache.available_rings(), 4);
        assert_eq!(budget.snapshot().kv_disk_active_readers, 0);

        // Temporary allocation peak & cancellation on in-flight KV write + simultaneous
        // multi-thread Honeycomb reservation competition.
        assert!(matches!(
            budget.try_reserve_write(SharedDiskTier::Honeycomb, hc_quota + 1),
            Err(DiskReservationErr::ExceedsQuota { .. })
        ));
        let barrier = std::sync::Barrier::new(4);
        let results: Vec<Result<DiskWriteReservation, DiskReservationErr>> =
            std::thread::scope(|s| {
                (0..4)
                    .map(|_| {
                        let b = Arc::clone(&budget);
                        let bar = &barrier;
                        s.spawn(move || {
                            bar.wait();
                            b.try_reserve_write(SharedDiskTier::Honeycomb, 2 * 1024 * 1024)
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect()
            });
        let mut granted: Vec<DiskWriteReservation> = Vec::new();
        let mut denied = 0usize;
        for res in results {
            match res {
                Ok(g) => granted.push(g),
                Err(DiskReservationErr::InsufficientHeadroom { .. }) => denied += 1,
                Err(other) => panic!("unexpected reservation error: {other:?}"),
            }
        }
        assert_eq!(granted.len(), 2);
        assert_eq!(denied, 2);
        assert_eq!(budget.snapshot().honeycomb_in_flight_bytes, hc_quota);

        // Abort an active KV write while Honeycomb reservations are held; both tiers reconcile
        // cleanly on cancellation and RAII drop.
        let abort_job = disk
            .tier
            .cache
            .begin_write(WriteSpec {
                tokens: key(MIN_POSITIONS + 4, 499),
                capture: Capture::Tip,
                object_bytes: vec![64 * 1024],
                object_roles: vec![ObjectRole::Pages],
                reused_objects: Vec::new(),
            })
            .expect("in-flight KV write under remaining headroom");
        assert!(budget.snapshot().kv_disk_in_flight_bytes > 0);
        disk.tier.cache.abort(&abort_job);
        assert!(disk.tier.cache.wait_idle(Duration::from_secs(15)));
        disk.sync_shared_budget();
        assert_eq!(budget.snapshot().kv_disk_in_flight_bytes, 0);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, two_used);

        let transient = granted.pop().unwrap();
        let kept = granted.pop().unwrap();
        kept.commit(2 * 1024 * 1024);
        transient.cancel();
        let raii_drop = budget
            .try_reserve_write(SharedDiskTier::Honeycomb, 2 * 1024 * 1024)
            .unwrap();
        drop(raii_drop);
        let post_cancel = budget.snapshot();
        assert_eq!(post_cancel.honeycomb_in_flight_bytes, 0);
        assert_eq!(post_cancel.honeycomb_used_bytes, 2 * 1024 * 1024);
        budget.release_committed(SharedDiskTier::Honeycomb, 2 * 1024 * 1024);

        // Storage pressure on attach_shared_budget: attaching a tighter shared budget clamps KV
        // quota below two_used, evicts LRU k1 while retaining k2, reconciles eviction counters,
        // and preserves idempotent accounting on duplicate attachment.
        let tight_hc = 2 * 1024 * 1024u64;
        let tight_total = one_used + tight_hc + 2 * 1024 * 1024;
        assert!(tight_total - tight_hc < two_used);
        let tight_budget = SharedDiskBudget::partition(tight_total, Some(tight_hc), true);
        disk.attach_shared_budget(Arc::clone(&tight_budget));
        let tight_snap = tight_budget.snapshot();
        assert!(tight_snap.contention_events >= 1);
        assert_eq!(disk.tier.cache.evicted(), tight_snap.contention_events);
        assert_eq!(tight_snap.kv_disk_used_bytes, disk.tier.cache.used_bytes());
        assert!(tight_snap.kv_disk_used_bytes <= tight_budget.kv_disk_quota_bytes());
        assert!(!disk.tier.cache.has_exact(&k1));
        assert!(disk.tier.cache.has_exact(&k2));

        disk.attach_shared_budget(Arc::clone(&tight_budget));
        assert_eq!(
            tight_budget.snapshot().kv_disk_used_bytes,
            tight_snap.kv_disk_used_bytes
        );
        assert_eq!(
            tight_budget.snapshot().contention_events,
            tight_snap.contention_events
        );
        assert!(
            tight_budget
                .try_reserve_write(SharedDiskTier::Honeycomb, tight_hc)
                .is_ok()
        );
    }

    #[test]
    fn host_store_disk_shares_nvme_contention_and_degradation_through_shared_resource_cost() {
        use crate::family::mem::moe_evict::{MoeEvictConfig, MoeEvictController};
        use crate::family::mem::moe_heat::MoeHeatGeometry;
        use crate::family::mem::resource_cost::HardwareClass;
        use crate::family::session_park::HoneycombCostShadow;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("kv-shared-cost");
        let mut disk = open_disk(&root);
        let shared = SharedResourceCost::shared(HardwareClass::DiscreteCuda);
        disk.attach_shared_cost(Arc::clone(&shared));

        let geom = MoeHeatGeometry {
            layers: 4,
            routed_visits_per_token: 4,
            experts_per_layer: 16,
            top_k: 2,
            expert_bytes: 2 << 20,
            kv_bytes_per_cell: 4096,
            cell_granule: 1024,
        };
        let mut evict =
            MoeEvictController::new(geom, MoeEvictConfig::default()).expect("moe_evict controller");
        evict.attach_shared_cost(Arc::clone(&shared));

        let mut shadow = HoneycombCostShadow::new();
        shadow.attach_shared_cost(Arc::clone(&shared));

        // 1. Concurrent expert NVMe read elevates HostStoreDisk::contention_state immediately.
        assert_eq!(disk.contention_state(), ContentionState::Idle);
        {
            let _expert_nvme_1 = shared.begin_transfer(TransferChannel::NvmeRead);
            assert_eq!(disk.contention_state(), ContentionState::Moderate);
            let _expert_nvme_2 = shared.begin_transfer(TransferChannel::NvmeRead);
            assert_eq!(disk.contention_state(), ContentionState::Contended);
        }
        assert_eq!(disk.contention_state(), ContentionState::Idle);

        // 2. Honeycomb restore overlapping an expert PCIe H2D upload records Moderate contention
        // (never hard-coded Idle) and accumulates shared bytes.
        {
            let _expert_h2d = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            shadow.record_restore_shadow(4 << 20, 2.0, 4 << 20, 0.5, 2.2, 1024, 2, 2 << 20, 2.0e9);
        }
        // 3. MoeEvictController PCIe upload overlapping a Honeycomb H2D restore records Moderate
        // contention into the same shared estimator.
        {
            let _kv_h2d = shared.begin_transfer(TransferChannel::HostToDevicePcie);
            evict.record_pcie_bandwidth_sample(8 << 20, 1_000);
        }
        let snap = shared.snapshot_telemetry();
        assert_eq!(snap.pcie_h2d_bytes_total, (4 << 20) + (8 << 20));
        assert_eq!(snap.nvme_read_bytes_total, 4 << 20);
        shared.with_estimator(|est| {
            let (_exp, _cons, conf, _age) = est.estimate_transfer_ms(
                TransferChannel::HostToDevicePcie,
                8 << 20,
                ContentionState::Moderate,
                0.0,
            );
            assert_eq!(
                conf.sample_count, 2,
                "both Honeycomb and MoeEvict H2D samples under live overlap must calibrate Moderate bucket"
            );
        });

        // 4. F3d storage degradation propagates immediately across HostStoreDisk and MoeEvictController.
        assert!(!evict.is_storage_degraded());
        shared.ingest_authoritative_storage_profile(StorageCalibrationInput {
            seq_read_bps: 120.0e6,
            seq_read_samples: 4,
            runtime_degraded: true,
            ..Default::default()
        });
        assert!(evict.is_storage_degraded());
        assert_eq!(disk.contention_state(), ContentionState::Degraded);
    }

    #[test]
    fn f3d_degradation_and_measured_pcie_survive_honeycomb_restore_shadow() {
        use crate::family::mem::moe_evict::{MoeEvictConfig, MoeEvictController};
        use crate::family::mem::moe_heat::MoeHeatGeometry;
        use crate::family::mem::resource_cost::HardwareClass;
        use crate::family::session_park::HoneycombCostShadow;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("kv-shared-degraded-survives");
        let mut disk = open_disk(&root);
        let shared = SharedResourceCost::shared(HardwareClass::DiscreteCuda);
        disk.attach_shared_cost(Arc::clone(&shared));

        let geom = MoeHeatGeometry {
            layers: 4,
            routed_visits_per_token: 4,
            experts_per_layer: 16,
            top_k: 2,
            expert_bytes: 2 << 20,
            kv_bytes_per_cell: 4096,
            cell_granule: 1024,
        };
        let mut evict =
            MoeEvictController::new(geom, MoeEvictConfig::default()).expect("moe_evict controller");
        evict.attach_shared_cost(Arc::clone(&shared));

        let mut shadow = HoneycombCostShadow::new();
        shadow.attach_shared_cost(Arc::clone(&shared));

        // 1. Seed a real measured ~24 GiB/s PCIe H2D sample (48 MiB in 2.0 ms) into shared Idle bucket.
        let sample_bytes = 48u64 << 20;
        evict.record_pcie_bandwidth_sample(sample_bytes, 2_000);
        let (h2d_before_ms, _, conf_before, _) = shared.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            sample_bytes,
            ContentionState::Idle,
        );
        assert!(
            conf_before.sample_count >= 1 && h2d_before_ms < 2.5,
            "expected ~2.0 ms measured H2D estimate before restore shadow, got {h2d_before_ms} ms (samples={})",
            conf_before.sample_count
        );

        // 2. Establish authoritative F3d runtime degradation through HostStoreDisk::sync_cost_estimator.
        disk.tier.cache.set_runtime_degraded(true);
        disk.sync_cost_estimator();
        assert!(shared.is_storage_degraded());
        assert!(evict.is_storage_degraded());
        assert_eq!(disk.contention_state(), ContentionState::Degraded);

        // 3. Run Honeycomb restore shadow observation (NVMe read only; no H2D measurement).
        //    Consumer shadow must NEVER clear authoritative F3d degradation or overwrite measured
        //    PCIe H2D calibration with 12 GB/s defaults.
        shadow.record_restore_shadow(sample_bytes, 30.0, 0, 0.0, 30.0, 2048, 2, 16 << 20, 2.0e9);
        assert!(
            shared.is_storage_degraded(),
            "Honeycomb record_restore_shadow must not clear authoritative F3d storage_degraded"
        );
        assert!(
            evict.is_storage_degraded(),
            "MoeEvictController must continue observing F3d storage_degraded after Honeycomb restore"
        );
        assert_eq!(
            disk.contention_state(),
            ContentionState::Degraded,
            "HostStoreDisk must remain Degraded after Honeycomb restore"
        );
        let (h2d_after_ms, _, conf_after, _) = shared.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            sample_bytes,
            ContentionState::Idle,
        );
        assert!(
            h2d_after_ms < 2.5,
            "measured ~24 GiB/s H2D calibration must not be overwritten by 12 GB/s default (before={h2d_before_ms} ms, after={h2d_after_ms} ms, samples={})",
            conf_after.sample_count
        );
    }

    #[test]
    fn shared_estimator_propagates_f3d_nvme_and_moe_pcie_calibration_into_production_estimates() {
        use crate::family::mem::moe_evict::{MoeEvictConfig, MoeEvictController};
        use crate::family::mem::moe_heat::MoeHeatGeometry;
        use crate::family::mem::resource_cost::{ColdReloadRequest, HardwareClass};

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("kv-shared-prod-estimate");
        let mut disk = open_disk(&root);
        let shared = SharedResourceCost::shared(HardwareClass::DiscreteCuda);
        disk.attach_shared_cost(Arc::clone(&shared));

        let geom = MoeHeatGeometry {
            layers: 4,
            routed_visits_per_token: 4,
            experts_per_layer: 16,
            top_k: 2,
            expert_bytes: 16 << 20,
            kv_bytes_per_cell: 4096,
            cell_granule: 1024,
        };
        let mut evict =
            MoeEvictController::new(geom, MoeEvictConfig::default()).expect("moe_evict controller");
        evict.attach_shared_cost(Arc::clone(&shared));

        let req = ColdReloadRequest {
            transfer_bytes: 16 << 20,
            backing_is_nvme: true,
            async_overlapped: false,
            contention: ContentionState::Idle,
        };
        let before_nvme = evict.estimate_cold_reload(req, 0.0);

        // Record a slow ~160 MB/s NVMe read calibration on HostStoreDisk and sync to shared.
        disk.ewma_read_bytes_per_ms = Some(160_000.0);
        disk.sync_cost_estimator();

        let after_nvme = evict.estimate_cold_reload(req, 0.0);
        assert!(
            after_nvme.expected_latency_ms > before_nvme.expected_latency_ms * 3.0
                && after_nvme.expected_latency_ms > 80.0,
            "MoeEvictController production cold-reload estimate must consume F3d slow-NVMe shared calibration: before={} ms, after={} ms",
            before_nvme.expected_latency_ms,
            after_nvme.expected_latency_ms
        );

        // Production HostStoreDisk::compute_adaptive_pump_budget consumes shared NVMe
        // calibration and live cross-subsystem contention directly.
        let family = MultiObjFamily {
            avail_override: Some(16 << 30),
        };
        let fast_budget = disk.compute_adaptive_pump_budget(&family, PumpPhase::Prefill);
        let _nvme_peer_a = shared.begin_transfer(TransferChannel::NvmeRead);
        let _nvme_peer_b = shared.begin_transfer(TransferChannel::NvmeRead);
        shared.record_transfer(
            TransferChannel::NvmeWrite,
            16 << 20,
            200.0,
            Some(ContentionState::Contended),
        );
        let slow_contended_budget = disk.compute_adaptive_pump_budget(&family, PumpPhase::Prefill);
        drop(_nvme_peer_b);
        drop(_nvme_peer_a);
        assert!(
            slow_contended_budget < fast_budget,
            "HostStoreDisk::compute_adaptive_pump_budget must reduce pump budget under slow/contended shared NVMe calibration: fast={fast_budget}, slow_contended={slow_contended_budget}"
        );

        // Reverse direction: slow PCIe H2D sample from MoeEvictController changes shared H2D estimate.
        let pcie_bytes = 16u64 << 20;
        let (pcie_before_ms, _, _, _) = shared.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            pcie_bytes,
            ContentionState::Idle,
        );
        // 16 MiB in 16 ms ~= 1.0 GiB/s (much slower than discrete prior).
        evict.record_pcie_bandwidth_sample(pcie_bytes, 16_000);
        let (pcie_after_ms, _, conf_after, _) = shared.estimate_transfer_ms(
            TransferChannel::HostToDevicePcie,
            pcie_bytes,
            ContentionState::Idle,
        );
        assert!(
            conf_after.sample_count >= 1 && pcie_after_ms > pcie_before_ms * 3.0,
            "shared H2D production estimate must reflect MoeEvictController PCIe sample: before={pcie_before_ms} ms, after={pcie_after_ms} ms"
        );
    }
}
