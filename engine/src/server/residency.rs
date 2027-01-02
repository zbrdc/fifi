//! Opt-in single-GPU dynamic model residency manager.
//!
//! With `residency` configured, each configured engine runs inside a supervised
//! `fifisrv serve --config` worker process with at most `max_resident` models loaded
//! simultaneously. On a switch to a dormant model, the manager waits for in-flight requests on the
//! resident victim. It then triggers a bounded graceful durability drain (`SIGTERM`) and inspects
//! the worker's structured `DrainOutcome` telemetry. It reaps the process and verifies GPU VRAM
//! returned to baseline. It then loads the target worker with its exact original configuration
//! (`LoadIdentity` preserved).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;

use super::config::{Config, ResidencyOptions, StartupError};
#[cfg(test)]
use super::residency_staging::reclaim_model_file_page_cache;
use super::residency_staging::{
    ActiveStageJob, PageCacheResidency, PredictiveStageReceipt, VictimPageCacheReceipt,
    WorkerIoReceipt, apply_victim_page_cache_policy, is_integrated_uma_host,
    local_model_weight_files, predictive_stage_selection, probe_model_page_cache,
    probe_worker_io_and_rss, round2,
};
use super::supervisor::{WorkerProcess, WorkerView};
use crate::family::admission::{self, PhysicalBackendDomain, RuntimeMemoryDemand};
use crate::family::mem::resource_cost::MemoryHeadroomInput;
use crate::family::mem::resource_ledger::{
    CommittedAllocation, IssueWorkerGrantInput, IssuedWorkerGrantGuard, LedgerReservation,
    PHYSICAL_DOMAIN_COUNT, PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerId,
    ResourceOwnerKind,
};
use crate::family::mem::{
    HOST_LEDGER_STAGE_KEY_ENV, HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV, HostFacts,
    HostLedger, Provenance, canonical_gpu_device_key,
};
use crate::family::serve_config::EngineConfig;
use crate::weights::host_backing::{
    HostBackingClass, HostWeightBackingReceipt, LogicalRegionKind, SharedHostWeightBacking,
    WeightRegionExtent, host_weight_backing_enabled,
};

static STAGE_KEY_SEQ: AtomicU64 = AtomicU64::new(0);
static SPAWN_SEQ: AtomicU64 = AtomicU64::new(0);

struct StageGuard {
    key: Option<String>,
}

impl StageGuard {
    fn acquire(engine: &EngineConfig) -> Result<Self, String> {
        if !HostLedger::enabled() {
            return Ok(Self { key: None });
        }
        let staged_bytes = stage_bytes_for_engine(engine);
        if staged_bytes == 0 {
            return Ok(Self { key: None });
        }
        let seq = STAGE_KEY_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let key = format!(
            "pid={}:seq={seq}:{}",
            std::process::id(),
            engine.model_dir.display()
        );
        if HostLedger::try_stage(&key, staged_bytes) {
            Ok(Self { key: Some(key) })
        } else {
            Err(format!(
                "host ledger failed to record {staged_bytes} B stage reservation for {}",
                engine.model_dir.display()
            ))
        }
    }

    fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }
}

fn stage_bytes_for_engine(engine: &EngineConfig) -> u64 {
    if let Ok(paths) = admission::resolved_checkpoint_files(engine)
        && !paths.is_empty()
        && let Ok(resolved) = crate::weights::resolve_referenced_files(&paths)
    {
        return resolved.unique_bytes;
    }
    path_regular_file_bytes(&engine.model_dir)
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if let Some(ref key) = self.key {
            HostLedger::unstage(key);
        }
    }
}

fn path_regular_file_bytes(path: &Path) -> u64 {
    if let Ok(meta) = std::fs::metadata(path)
        && meta.is_file()
    {
        return meta.len();
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .fold(0u64, u64::saturating_add)
}

const MIB_BYTES: u64 = 1024 * 1024;

const LISTEN_PREFIX: &str = "fifisrv listening on ";
const SWITCH_HISTORY_CAP: usize = 64;
const STDERR_TAIL_CAP: usize = 24;
const READY_POLL_INTERVAL: Duration = Duration::from_millis(100);
const VRAM_SETTLE_TIMEOUT: Duration = Duration::from_secs(3);
const VRAM_SETTLE_POLL: Duration = Duration::from_millis(100);
/// How long a failed slot answers its failure before a request may load it again. A failed
/// load costs a worker start and the model's recovery window. A client that retries a 503 at
/// once would repeat it for every request. So the requests inside the cooldown get the failure
/// with `Retry-After`.
const FAILED_COOLDOWN: Duration = Duration::from_secs(30);

/// GPU memory reading in MiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct VramReading {
    pub(crate) used_mib: u64,
    pub(crate) total_mib: u64,
}

type VramProbeFn = Arc<dyn Fn() -> Option<VramReading> + Send + Sync>;

/// Structured durability drain outcome captured from a worker's stderr on graceful exit.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DrainOutcomeRecord {
    #[serde(default)]
    pub(crate) label: String,
    #[serde(default)]
    pub(crate) observed: bool,
    #[serde(default)]
    pub(crate) complete: bool,
    #[serde(default)]
    pub(crate) persisted_entries: u64,
    #[serde(default)]
    pub(crate) persisted_bytes: u64,
    #[serde(default)]
    pub(crate) disk_entries: usize,
    #[serde(default)]
    pub(crate) unwritten: usize,
    #[serde(default)]
    pub(crate) dropped: usize,
    #[serde(default)]
    pub(crate) paused: bool,
    #[serde(default)]
    pub(crate) timed_out: bool,
    #[serde(default)]
    pub(crate) hurried: bool,
    #[serde(default)]
    pub(crate) failed: u64,
    #[serde(default)]
    pub(crate) elapsed_ms: u64,
    #[serde(default)]
    pub(crate) forced_kill: bool,
    #[serde(default)]
    pub(crate) exit_code: Option<i32>,
}

/// Worker-side GGUF upload telemetry captured from `fifi: load_profile` with `FIFI_LOAD_PROFILE=1`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct LoadProfileRecord {
    #[serde(default)]
    pub(crate) native_tensors: usize,
    #[serde(default)]
    pub(crate) native_bytes: u64,
    #[serde(default)]
    pub(crate) native_chunks: u64,
    #[serde(default)]
    pub(crate) scan_ms: f64,
    #[serde(default)]
    pub(crate) alloc_ms: f64,
    #[serde(default)]
    pub(crate) read_ms: f64,
    #[serde(default)]
    pub(crate) wait_ms: f64,
    #[serde(default)]
    pub(crate) h2d_ms: f64,
    #[serde(default)]
    pub(crate) drain_ms: f64,
    #[serde(default)]
    pub(crate) total_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_backing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_backing_fallback: Option<String>,
}

/// Timing, VRAM, and durability telemetry for one residency transition.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SwitchReceipt {
    pub(crate) switch_id: u64,
    pub(crate) from_engine: Option<String>,
    pub(crate) to_engine: String,
    pub(crate) wait_inflight_ms: f64,
    pub(crate) drain_and_unload_ms: f64,
    pub(crate) vram_verify_ms: f64,
    pub(crate) load_ms: f64,
    pub(crate) total_switch_ms: f64,
    pub(crate) vram_baseline_mib: Option<u64>,
    pub(crate) vram_before_unload_mib: Option<u64>,
    pub(crate) vram_after_unload_mib: Option<u64>,
    pub(crate) vram_released_mib: Option<i64>,
    pub(crate) vram_within_baseline: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) vram_after_load_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) vram_loaded_delta_mib: Option<i64>,
    pub(crate) drain_outcome: Option<DrainOutcomeRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) victim_page_cache: Option<VictimPageCacheReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) target_page_cache_before: Option<PageCacheResidency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) target_page_cache_after: Option<PageCacheResidency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) worker_io: Option<WorkerIoReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) load_profile: Option<LoadProfileRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) predictive_stage: Option<PredictiveStageReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) host_weight_backing: Option<HostWeightBackingReceipt>,
    /// Pre-spawn planned device memory requirement for the loaded worker (bytes), under active
    /// co-resident / multi-slot admission estimation (`max_resident > 1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) planned_device_bytes: Option<u64>,
    /// Post-load observed device VRAM delta attributed to this load (bytes), for a probed load.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) observed_device_delta_bytes: Option<u64>,
    /// Signed calibration difference `observed_device_delta_bytes - planned_device_bytes` (bytes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) estimator_delta_bytes: Option<i64>,
    /// Pre-spawn vs post-load estimator calibration classification (`within_plan`,
    /// `overshoot_admitted`, `probe_unavailable`, or `plan_unavailable`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) estimator_outcome: Option<String>,
}

/// Why a request could not reach its managed engine. A failed load leaves the engine not
/// serviceable until a later request reloads it. The answer carries the rest of the cooldown as
/// `Retry-After` (`supervisor.rs` builds the response).
#[derive(Debug)]
pub(crate) struct ResidencyRefusal {
    pub(crate) message: String,
    pub(crate) retry_after_secs: Option<u64>,
}

/// Snapshot row of one managed engine for `/v1/engines` and `/v1/models`.
#[derive(Clone, Debug)]
pub(crate) struct ManagedEngineRow {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) family: String,
    pub(crate) model_dir: PathBuf,
    pub(crate) context_limit: Option<u32>,
    pub(crate) state: &'static str,
    pub(crate) residency_state: &'static str,
    pub(crate) resident: bool,
    pub(crate) load_count: u64,
    /// The resident worker's own instance identity, once its engine row reported one.
    pub(crate) instance_id: Option<String>,
    pub(crate) error: Option<String>,
    pub(crate) degradation: Option<String>,
    /// The accounting snapshot the worker's execution owner published, for a worker that carried
    /// one. It is reported for diagnosis and cross-validation only. No reservation is released
    /// from it.
    pub(crate) accounting: Option<crate::family::mem::accounting_report::AccountingReport>,
}

/// Summary snapshot of the residency manager for `/v1/engines`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ResidencySummary {
    pub(crate) max_resident: usize,
    pub(crate) drain_timeout_secs: u64,
    pub(crate) load_timeout_secs: u64,
    pub(crate) vram_tolerance_mib: u64,
    pub(crate) vram_baseline_mib: Option<u64>,
    pub(crate) total_switches: u64,
    pub(crate) resident_engine: Option<String>,
    pub(crate) resident_engines: Vec<String>,
    pub(crate) predictive_staging_enabled: bool,
    pub(crate) predictive_staging_selection_reason: &'static str,
    pub(crate) host_weight_backing_enabled: bool,
    pub(crate) retained_backing_models: usize,
    pub(crate) retained_backing_bytes: u64,
    pub(crate) wasted_stage_jobs: u64,
    pub(crate) wasted_stage_bytes: u64,
    pub(crate) wasted_stage_physical_read_bytes: u64,
    pub(crate) switches: Vec<SwitchReceipt>,
}

#[derive(Clone)]
struct ManagedSpec {
    id: String,
    model: String,
    family: String,
    model_dir: PathBuf,
    context_limit: Option<u32>,
    worker_config_json: String,
    engine: EngineConfig,
}

struct LiveWorker {
    id: String,
    model: String,
    addr: String,
    key: String,
    context_limit: Option<u32>,
    /// The worker's own instance identity, once its engine row reported one.
    instance_id: Option<String>,
    /// What the worker's engine said it serves without, once it reported ready.
    degradation: Option<String>,
    /// The accounting snapshot the worker's execution owner published, for a worker that
    /// carried one.
    accounting: Option<crate::family::mem::accounting_report::AccountingReport>,
    process: Mutex<Option<WorkerProcess>>,
    config_path: PathBuf,
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    paired_receipt: Option<PathBuf>,
    drain_outcome: Arc<Mutex<Option<DrainOutcomeRecord>>>,
}

impl LiveWorker {
    fn view(&self) -> WorkerView {
        WorkerView {
            id: self.id.clone(),
            model: Some(self.model.clone()),
            addr: Some(self.addr.clone()),
            key: self.key.clone(),
        }
    }

    fn live_pid(&self) -> Option<u32> {
        let mut guard = self.process.lock().unwrap_or_else(poison);
        let child = &mut guard.as_mut()?.child;
        matches!(child.try_wait(), Ok(None)).then(|| child.id())
    }

    fn is_alive(&self) -> bool {
        self.live_pid().is_some()
    }

    /// Sends SIGTERM and waits synchronously up to `timeout` for graceful durability drain
    /// and exit, returning the observed `DrainOutcomeRecord`. It uses SIGKILL only after
    /// `timeout` expires.
    fn graceful_stop(&self, timeout: Duration) -> DrainOutcomeRecord {
        let mut process = self.process.lock().unwrap_or_else(poison).take();
        let mut forced_kill = false;
        let mut exit_code = None;
        if let Some(child) = process.as_mut().map(|p| &mut p.child) {
            let pid = child.id();
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            let requested = self.paired_receipt.is_some()
                && child.stdin.take().is_some_and(|mut input| {
                    use std::io::Write;
                    writeln!(input, "drain").is_ok()
                });
            #[cfg(not(all(test, feature = "native-cuda", target_os = "linux")))]
            let requested = false;
            if !requested {
                let _ = Command::new("kill")
                    .arg("-TERM")
                    .arg(pid.to_string())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let deadline = Instant::now() + timeout;
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        exit_code = status.code();
                        break;
                    }
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    _ => {
                        forced_kill = true;
                        let _ = child.kill();
                        if let Ok(status) = child.wait() {
                            exit_code = status.code();
                        }
                        break;
                    }
                }
            }
        }
        // The paired fixture uses a process-specific, sync-before-exit
        // receipt. Neither a clean exit alone nor a stale receipt suffices.
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        if let Some(path) = &self.paired_receipt {
            let outcome = tests::paired::read_receipt(
                path,
                self.instance_id.as_deref(),
                exit_code,
                forced_kill,
            );
            *self.drain_outcome.lock().unwrap_or_else(poison) = Some(outcome.clone());
            return outcome;
        }
        // Give the stderr reader thread a brief moment to flush the final JSON line after exit.
        let flush_deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < flush_deadline {
            if self.drain_outcome.lock().unwrap_or_else(poison).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = std::fs::remove_file(&self.config_path);
        let mut outcome = self
            .drain_outcome
            .lock()
            .unwrap_or_else(poison)
            .clone()
            .unwrap_or_default();
        outcome.forced_kill = forced_kill;
        outcome.exit_code = exit_code;
        if forced_kill {
            outcome.complete = false;
            outcome.timed_out = true;
        }
        outcome
    }
}

impl Drop for LiveWorker {
    fn drop(&mut self) {
        drop(self.process.get_mut().unwrap_or_else(poison).take());
        let _ = std::fs::remove_file(&self.config_path);
    }
}

enum SlotPhase {
    Dormant,
    Loading,
    Resident(Arc<LiveWorker>),
    Draining,
    Failed(String),
}

struct ManagedSlot {
    spec: ManagedSpec,
    phase: SlotPhase,
    inflight: usize,
    load_count: u64,
    last_used_seq: u64,
    /// The moment the phase became `Failed`. The cooldown starts there.
    failed_at: Option<Instant>,
    owner_id: ResourceOwnerId,
    resident_allocs: Vec<CommittedAllocation>,
    worker_grant: Option<Arc<IssuedWorkerGrantGuard>>,
}

struct ResidencyInner {
    slots: Vec<ManagedSlot>,
    use_seq: u64,
    switch_seq: u64,
    switching_target: Option<String>,
    wasted_stage_jobs: u64,
    wasted_stage_bytes: u64,
    wasted_stage_physical_read_bytes: u64,
    switches: VecDeque<SwitchReceipt>,
}

struct SwitchTargetGuard<'a> {
    inner: &'a Mutex<ResidencyInner>,
}

impl Drop for SwitchTargetGuard<'_> {
    fn drop(&mut self) {
        self.inner.lock().unwrap_or_else(poison).switching_target = None;
    }
}

struct VictimDrainOutcome {
    from_engine: Option<String>,
    wait_inflight_ms: f64,
    drain_and_unload_ms: f64,
    vram_verify_ms: f64,
    vram_before_unload_mib: Option<u64>,
    vram_after_unload_mib: Option<u64>,
    vram_released_mib: Option<i64>,
    vram_within_baseline: Option<bool>,
    drain_outcome: Option<DrainOutcomeRecord>,
    victim_page_cache: Option<VictimPageCacheReceipt>,
}

struct SwitchVictimPlan {
    target_model_dir: PathBuf,
    target_owner_id: ResourceOwnerId,
    target_engine: EngineConfig,
    dead_victims: Vec<(String, PathBuf, Arc<LiveWorker>)>,
    lru_victim: Option<(String, PathBuf, Arc<LiveWorker>)>,
    live_count_after_dead: usize,
    remaining_live_residents: usize,
}

#[derive(Default)]
struct CoResidentReservation {
    dev_reservations: Vec<(ResourceCategory, LedgerReservation)>,
    finalized_requirements: Vec<(ResourceCategory, u64)>,
    host_staging_reservation: Option<LedgerReservation>,
    host_persistent_reservation: Option<LedgerReservation>,
    step1b_vram_used_mib: Option<u64>,
    planned_device_bytes: Option<u64>,
    planned_host_bytes: Option<u64>,
}

impl CoResidentReservation {
    fn clear_all(&mut self) {
        self.dev_reservations.clear();
        drop(self.host_staging_reservation.take());
        drop(self.host_persistent_reservation.take());
    }
}

/// Active RAII lease on a resident worker. Keeps `inflight > 0` until the forwarded HTTP
/// request (including its full SSE response stream) finishes or cancels, preventing eviction
/// mid-generation.
pub(crate) struct ResidentLease {
    manager: Arc<ResidencyManager>,
    engine_id: String,
    worker: Arc<LiveWorker>,
}

impl ResidentLease {
    pub(crate) fn worker_view(&self) -> WorkerView {
        self.worker.view()
    }
}

impl Drop for ResidentLease {
    fn drop(&mut self) {
        let mut inner = self.manager.inner.lock().unwrap_or_else(poison);
        if let Some(slot) = inner
            .slots
            .iter_mut()
            .find(|slot| slot.spec.id == self.engine_id)
        {
            slot.inflight = slot.inflight.saturating_sub(1);
            if slot.inflight == 0 {
                self.manager.inflight_zero.notify_waiters();
            }
        }
    }
}

static COORD_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Owned local temporary host-ledger coordination directory removed cleanly on drop.
struct OwnedTempCoordDir(PathBuf);

impl OwnedTempCoordDir {
    fn create() -> std::io::Result<Self> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = COORD_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("fifi-residency-host-ledger-{pid}-{seq}"));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted unique temporary host-ledger directory attempts",
        ))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for OwnedTempCoordDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct ResidencyManager {
    policy: ResidencyOptions,
    backend_domain: PhysicalBackendDomain,
    binary: Option<PathBuf>,
    vram_probe: VramProbeFn,
    vram_baseline_mib: Option<u64>,
    device_key: Option<String>,
    strict_worker_grants: bool,
    predictive_staging_enabled: bool,
    predictive_staging_selection_reason: &'static str,
    host_weight_backing_enabled: bool,
    retained_backings: Arc<Mutex<RetainedBackingStore>>,
    backing_promote: Mutex<BackingPromoteState>,
    inner: Mutex<ResidencyInner>,
    active_stage: Mutex<Option<ActiveStageJob>>,
    ledger: Arc<ResourceLedger>,
    // Declared after `ledger` so `ledger` drops and removes its `.phys.` record before any owned
    // temporary coordination directory is deleted on drop.
    _owned_coord_dir: Option<OwnedTempCoordDir>,
    switch_lock: Arc<tokio::sync::Mutex<()>>,
    inflight_zero: Notify,
}

/// A test-only seam between the reconciliation's category decisions and its releases. A regression
/// can thus invalidate the commitment at exactly the point where the original defect could.
#[cfg(test)]
type BeforeReleaseHook = Box<dyn Fn(&str) + Send + Sync>;

#[cfg(test)]
pub(crate) static BEFORE_RELEASE_HOOK: std::sync::Mutex<Option<BeforeReleaseHook>> =
    std::sync::Mutex::new(None);

/// The host the residency tests plan against: 128 GiB with 96 GiB available, far above every
/// plan these tests load.
#[cfg(test)]
const TEST_HOST_MEMINFO: &str = "MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n";

impl ResidencyManager {
    /// The host a manager is constructed against. Production reads the live host.
    #[cfg(not(test))]
    fn construction_host_facts() -> Result<HostFacts, crate::EngError> {
        HostFacts::read("residency coordinator", "residency")
    }

    /// The host a manager is constructed against. The tests plan against a fixed ample snapshot.
    /// A loaded host once left a test 19 MiB of headroom and refused its load. The device figures
    /// still come from each test's own probe.
    #[cfg(test)]
    fn construction_host_facts() -> Result<HostFacts, crate::EngError> {
        HostFacts::from_meminfo("residency test", TEST_HOST_MEMINFO, None)
    }

    pub(crate) fn from_config(config: &Config) -> Result<Self, StartupError> {
        let policy = config
            .residency
            .clone()
            .ok_or_else(|| StartupError("residency policy is absent".into()))?;
        let probe: VramProbeFn = Arc::new(probe_gpu_vram_mib);
        let backend_domain = if is_integrated_uma_host() {
            PhysicalBackendDomain::UnifiedMemory
        } else {
            PhysicalBackendDomain::DiscreteGpu
        };
        Self::from_config_with_options(config, policy, None, probe, backend_domain, None, None)
    }

    #[cfg(test)]
    fn from_config_with(
        config: &Config,
        policy: ResidencyOptions,
        binary: Option<PathBuf>,
        vram_probe: VramProbeFn,
    ) -> Result<Self, StartupError> {
        Self::from_config_with_options(
            config,
            policy,
            binary,
            vram_probe,
            PhysicalBackendDomain::DiscreteGpu,
            None,
            None,
        )
    }

    #[cfg(test)]
    fn from_config_with_domain(
        config: &Config,
        policy: ResidencyOptions,
        binary: Option<PathBuf>,
        vram_probe: VramProbeFn,
        backend_domain: PhysicalBackendDomain,
        ledger_override: Option<Arc<ResourceLedger>>,
    ) -> Result<Self, StartupError> {
        Self::from_config_with_options(
            config,
            policy,
            binary,
            vram_probe,
            backend_domain,
            ledger_override,
            None,
        )
    }

    #[cfg(test)]
    fn from_config_with_host_ledger_dir(
        config: &Config,
        policy: ResidencyOptions,
        binary: Option<PathBuf>,
        vram_probe: VramProbeFn,
        host_ledger_dir: PathBuf,
    ) -> Result<Self, StartupError> {
        Self::from_config_with_options(
            config,
            policy,
            binary,
            vram_probe,
            PhysicalBackendDomain::DiscreteGpu,
            None,
            Some(host_ledger_dir),
        )
    }

    fn from_config_with_options(
        config: &Config,
        policy: ResidencyOptions,
        binary: Option<PathBuf>,
        vram_probe: VramProbeFn,
        backend_domain: PhysicalBackendDomain,
        ledger_override: Option<Arc<ResourceLedger>>,
        host_ledger_dir_override: Option<PathBuf>,
    ) -> Result<Self, StartupError> {
        let initial_reading = vram_probe();
        let (dev_total, dev_free) = initial_reading.map_or((0, 0), |reading| {
            let total = reading.total_mib.saturating_mul(MIB_BYTES);
            let used = reading.used_mib.saturating_mul(MIB_BYTES);
            (total, total.saturating_sub(used))
        });
        let device_key = Some(probe_gpu_device_key(backend_domain));
        let ledger = ledger_override.unwrap_or_else(|| {
            if backend_domain == PhysicalBackendDomain::UnifiedMemory {
                let phys = Self::construction_host_facts()
                    .ok()
                    .map_or(dev_total, |facts| facts.total());
                let ceiling = (dev_total > 0).then(|| dev_total.min(phys));
                Arc::new(ResourceLedger::unified(phys, ceiling))
            } else {
                match Self::construction_host_facts() {
                    Ok(facts) if !matches!(facts.provenance(), Provenance::Unified) => Arc::new(
                        ResourceLedger::from_host_facts(&facts, dev_total, dev_free, 0),
                    ),
                    Ok(facts) => Arc::new(ResourceLedger::discrete_with_device_snapshot(
                        dev_total,
                        dev_free,
                        0,
                        facts.total(),
                    )),
                    Err(_) => Arc::new(ResourceLedger::discrete_with_device_snapshot(
                        dev_total, dev_free, 0, 0,
                    )),
                }
            }
        });

        let mut owned_coord_dir: Option<OwnedTempCoordDir> = None;
        if HostLedger::env_override() != Some(false) && !ledger.has_cross_process_ledger() {
            let grant = HostLedger::worker_grant_from_env().map_err(|err| {
                StartupError(format!("residency host ledger error: {}", err.describe()))
            })?;
            if let Some(claim) = grant {
                ledger
                    .attach_host_ledger(claim.directory.clone(), device_key.clone(), Some(claim))
                    .map_err(|err| {
                        StartupError(format!(
                            "residency host ledger attach failed: {}",
                            err.describe()
                        ))
                    })?;
            } else if let Some(explicit_dir) = host_ledger_dir_override {
                ledger
                    .attach_host_ledger(explicit_dir, device_key.clone(), None)
                    .map_err(|err| {
                        StartupError(format!(
                            "residency host ledger attach failed: {}",
                            err.describe()
                        ))
                    })?;
            } else if HostLedger::enabled() {
                ledger
                    .attach_host_ledger(HostLedger::shared_directory(), device_key.clone(), None)
                    .map_err(|err| {
                        StartupError(format!(
                            "residency host ledger attach failed: {}",
                            err.describe()
                        ))
                    })?;
            } else if policy.max_resident > 1 {
                let td = OwnedTempCoordDir::create().map_err(|err| {
                    StartupError(format!(
                        "residency failed creating local coordination directory: {err}"
                    ))
                })?;
                ledger
                    .attach_host_ledger(td.path().to_path_buf(), device_key.clone(), None)
                    .map_err(|err| {
                        StartupError(format!(
                            "residency host ledger attach failed: {}",
                            err.describe()
                        ))
                    })?;
                owned_coord_dir = Some(td);
            }
        }

        let mut slots = Vec::with_capacity(config.engines.len());
        for (idx, engine) in config.engines.iter().enumerate() {
            let raw = config.raw_engines.get(idx);
            let worker_config_json = build_worker_config_json(config, engine, raw);
            let owner_id = ledger.register_owner(ResourceOwnerKind::ResidencyModel, &engine.id);
            slots.push(ManagedSlot {
                spec: ManagedSpec {
                    id: engine.id.clone(),
                    model: engine.model_name(),
                    family: engine.family.clone(),
                    model_dir: engine.model_dir.clone(),
                    context_limit: engine.context_limit,
                    worker_config_json,
                    engine: engine.clone(),
                },
                phase: SlotPhase::Dormant,
                inflight: 0,
                load_count: 0,
                failed_at: None,
                last_used_seq: 0,
                owner_id,
                resident_allocs: Vec::new(),
                worker_grant: None,
            });
        }
        let vram_baseline_mib = initial_reading.map(|reading| reading.used_mib);
        let stage_selection = predictive_stage_selection();
        if let Some(baseline) = vram_baseline_mib {
            eprintln!(
                "residency: enabled (max_resident={}, drain_timeout={}s, vram_baseline={} MiB, tolerance={} MiB, predictive_staging={} [{}], engines={})",
                policy.max_resident,
                policy.drain_timeout_secs,
                baseline,
                policy.vram_tolerance_mib,
                stage_selection.enabled,
                stage_selection.selection_reason,
                slots
                    .iter()
                    .map(|s| s.spec.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        } else {
            eprintln!(
                "residency: enabled (max_resident={}, drain_timeout={}s, vram_probe=unavailable, predictive_staging={} [{}], engines={})",
                policy.max_resident,
                policy.drain_timeout_secs,
                stage_selection.enabled,
                stage_selection.selection_reason,
                slots
                    .iter()
                    .map(|s| s.spec.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        let host_weight_backing_enabled = host_weight_backing_enabled();
        Ok(Self {
            policy,
            backend_domain,
            binary,
            vram_probe,
            vram_baseline_mib,
            device_key,
            strict_worker_grants: false,
            predictive_staging_enabled: stage_selection.enabled,
            predictive_staging_selection_reason: stage_selection.selection_reason,
            host_weight_backing_enabled,
            retained_backings: Arc::new(Mutex::new(RetainedBackingStore::default())),
            backing_promote: Mutex::new(BackingPromoteState::default()),
            inner: Mutex::new(ResidencyInner {
                slots,
                use_seq: 0,
                switch_seq: 0,
                switching_target: None,
                wasted_stage_jobs: 0,
                wasted_stage_bytes: 0,
                wasted_stage_physical_read_bytes: 0,
                switches: VecDeque::new(),
            }),
            active_stage: Mutex::new(None),
            ledger,
            _owned_coord_dir: owned_coord_dir,
            switch_lock: Arc::new(tokio::sync::Mutex::new(())),
            inflight_zero: Notify::new(),
        })
    }

    #[cfg(test)]
    fn with_strict_worker_grants(mut self, strict: bool) -> Self {
        self.strict_worker_grants = strict;
        self
    }

    #[cfg(test)]
    fn with_predictive_staging(mut self, enabled: bool) -> Self {
        self.predictive_staging_enabled = enabled;
        self.predictive_staging_selection_reason = if enabled {
            "test_override_on"
        } else {
            "test_override_off"
        };
        self
    }

    #[cfg(test)]
    pub(crate) fn resource_ledger_arc(&self) -> &Arc<ResourceLedger> {
        &self.ledger
    }

    #[cfg(test)]
    pub(crate) fn slot_owner_id(&self, engine_id: &str) -> Option<ResourceOwnerId> {
        self.inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter()
            .find(|s| s.spec.id == engine_id)
            .map(|s| s.owner_id)
    }

    pub(crate) fn headroom_input(
        &self,
        domain: PhysicalMemoryDomain,
        transient_peak_bytes: u64,
    ) -> MemoryHeadroomInput {
        let active_sessions = self
            .inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter()
            .filter(|s| matches!(s.phase, SlotPhase::Resident(_)))
            .count();
        self.ledger
            .snapshot()
            .to_headroom_input(domain, transient_peak_bytes, active_sessions)
    }

    /// Returns whether opt-in predictive staging is enabled on this manager.
    pub(crate) fn predictive_staging_enabled(&self) -> bool {
        self.predictive_staging_enabled
    }

    /// Returns the selection reason recorded for predictive staging.
    pub(crate) fn predictive_staging_selection_reason(&self) -> &'static str {
        self.predictive_staging_selection_reason
    }

    /// Starts opt-in advisory in-process page-cache warming for a dormant managed engine ahead of
    /// an expected model switch. Returns `false` for disabled predictive staging, an unknown
    /// target, or an already resident target.
    pub(crate) fn start_predictive_stage(&self, target_id: &str) -> bool {
        if !self.predictive_staging_enabled {
            return false;
        }
        let target_dir = {
            let inner = self.inner.lock().unwrap_or_else(poison);
            if inner.switching_target.is_some() {
                return false;
            }
            let Some(slot) = inner.slots.iter().find(|s| s.spec.id == target_id) else {
                return false;
            };
            if matches!(
                slot.phase,
                SlotPhase::Resident(_) | SlotPhase::Loading | SlotPhase::Draining
            ) {
                return false;
            }
            slot.spec.model_dir.clone()
        };
        let prev = {
            let mut active = self.active_stage.lock().unwrap_or_else(poison);
            if active
                .as_ref()
                .is_some_and(|job| job.target_id() == target_id)
            {
                return true;
            }
            active.take()
        };
        if let Some(prev_job) = prev {
            self.cancel_stage_job(prev_job, "superseded_by_new_hint");
        }
        let job = ActiveStageJob::start(target_id.to_string(), target_dir, "in_process_prewarmed");
        let still_eligible = {
            let inner = self.inner.lock().unwrap_or_else(poison);
            inner.switching_target.is_none()
                && inner
                    .slots
                    .iter()
                    .find(|s| s.spec.id == target_id)
                    .is_some_and(|slot| {
                        !matches!(
                            slot.phase,
                            SlotPhase::Resident(_) | SlotPhase::Loading | SlotPhase::Draining
                        )
                    })
        };
        if !still_eligible {
            self.cancel_stage_job(job, "target_became_active_during_stage_start");
            return false;
        }
        let displaced = self.active_stage.lock().unwrap_or_else(poison).replace(job);
        if let Some(prev_job) = displaced {
            self.cancel_stage_job(prev_job, "superseded_by_new_hint");
        }
        true
    }

    fn cancel_stage_job(&self, job: ActiveStageJob, reason: &'static str) {
        let discarded_target = job.target_id().to_string();
        let discarded = job.cancel_and_join();
        self.record_wasted_stage(&discarded_target, &discarded, reason);
    }

    async fn cancel_stage_job_async(&self, job: ActiveStageJob, reason: &'static str) {
        let discarded_target = job.target_id().to_string();
        if let Ok(discarded) = tokio::task::spawn_blocking(move || job.cancel_and_join()).await {
            self.record_wasted_stage(&discarded_target, &discarded, reason);
        }
    }

    fn record_wasted_stage(
        &self,
        discarded_target: &str,
        receipt: &PredictiveStageReceipt,
        reason: &'static str,
    ) {
        if receipt.skip_reason.is_some() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(poison);
        inner.wasted_stage_jobs = inner.wasted_stage_jobs.saturating_add(1);
        inner.wasted_stage_bytes = inner
            .wasted_stage_bytes
            .saturating_add(receipt.bytes_warmed);
        if let Some(phys) = receipt.physical_storage_read_bytes {
            inner.wasted_stage_physical_read_bytes =
                inner.wasted_stage_physical_read_bytes.saturating_add(phys);
        }
        eprintln!(
            "residency: discarded speculative stage for {discarded_target} (reason={reason}, bytes_warmed={}, physical_read_bytes={:?})",
            receipt.bytes_warmed, receipt.physical_storage_read_bytes
        );
    }

    /// Cancels and joins any active predictive-staging job.
    pub(crate) fn cancel_predictive_stage(&self) {
        let job = self.active_stage.lock().unwrap_or_else(poison).take();
        if let Some(job) = job {
            self.cancel_stage_job(job, "cancelled_before_use");
        }
    }

    pub(crate) fn initial_engine(&self) -> Option<&str> {
        self.policy.initial_engine.as_deref()
    }

    /// True with at least one managed engine configured.
    pub(crate) fn has_engines(&self) -> bool {
        !self.inner.lock().unwrap_or_else(poison).slots.is_empty()
    }

    /// Resolves `(x-engine, model)` against configured managed engines, matching the
    /// exact disambiguation rules of `WorkerSupervisor::find`.
    pub(crate) fn find_target(&self, engine: Option<&str>, model: Option<&str>) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(poison);
        let by_engine = engine.and_then(|id| inner.slots.iter().find(|s| s.spec.id == id));
        let by_model = model.and_then(|name| inner.slots.iter().find(|s| s.spec.model == name));
        match (by_engine, by_model) {
            (Some(a), Some(b)) => (a.spec.id == b.spec.id).then(|| a.spec.id.clone()),
            (Some(slot), None) | (None, Some(slot)) => Some(slot.spec.id.clone()),
            (None, None) => None,
        }
    }

    pub(crate) fn contains(&self, id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter()
            .any(|slot| slot.spec.id == id)
    }

    pub(crate) fn model_of(&self, id: &str) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter()
            .find(|slot| slot.spec.id == id)
            .map(|slot| slot.spec.model.clone())
    }

    pub(crate) fn snapshot(&self) -> (Vec<ManagedEngineRow>, ResidencySummary) {
        let inner = self.inner.lock().unwrap_or_else(poison);
        let mut resident_engines = Vec::new();
        let rows = inner
            .slots
            .iter()
            .map(|slot| {
                let (state, residency_state, resident, context_limit, error) = match &slot.phase {
                    SlotPhase::Dormant => {
                        ("stopped", "dormant", false, slot.spec.context_limit, None)
                    }
                    SlotPhase::Loading => {
                        ("loading", "loading", false, slot.spec.context_limit, None)
                    }
                    SlotPhase::Draining => {
                        ("busy", "draining", true, slot.spec.context_limit, None)
                    }
                    SlotPhase::Resident(worker) if worker.is_alive() => {
                        resident_engines.push(slot.spec.id.clone());
                        let state = if slot.inflight > 0 { "busy" } else { "ready" };
                        (
                            state,
                            "resident",
                            true,
                            worker.context_limit.or(slot.spec.context_limit),
                            None,
                        )
                    }
                    // A worker that ended on its own (a native failure of its engine) stays in
                    // this slot until a request replaces it; the row says so meanwhile.
                    SlotPhase::Resident(_) => (
                        "error",
                        "failed",
                        false,
                        slot.spec.context_limit,
                        Some("the worker process ended; the next request replaces it".to_string()),
                    ),
                    SlotPhase::Failed(msg) => (
                        "error",
                        "failed",
                        false,
                        slot.spec.context_limit,
                        Some(msg.clone()),
                    ),
                };
                ManagedEngineRow {
                    instance_id: match &slot.phase {
                        SlotPhase::Resident(worker) => worker.instance_id.clone(),
                        _ => None,
                    },
                    degradation: match &slot.phase {
                        SlotPhase::Resident(worker) => worker.degradation.clone(),
                        _ => None,
                    },
                    accounting: match &slot.phase {
                        SlotPhase::Resident(worker) => worker.accounting.clone(),
                        _ => None,
                    },
                    id: slot.spec.id.clone(),
                    model: slot.spec.model.clone(),
                    family: slot.spec.family.clone(),
                    model_dir: slot.spec.model_dir.clone(),
                    context_limit,
                    state,
                    residency_state,
                    resident,
                    load_count: slot.load_count,
                    error,
                }
            })
            .collect();
        let (retained_backing_models, retained_backing_bytes) = {
            let store = self.retained_backings.lock().unwrap_or_else(poison);
            store.summary()
        };
        let resident_engine = resident_engines.first().cloned();
        let summary = ResidencySummary {
            max_resident: self.policy.max_resident,
            drain_timeout_secs: self.policy.drain_timeout_secs,
            load_timeout_secs: self.policy.load_timeout_secs,
            vram_tolerance_mib: self.policy.vram_tolerance_mib,
            vram_baseline_mib: self.vram_baseline_mib,
            total_switches: inner.switch_seq,
            resident_engine,
            resident_engines,
            predictive_staging_enabled: self.predictive_staging_enabled,
            predictive_staging_selection_reason: self.predictive_staging_selection_reason,
            host_weight_backing_enabled: self.host_weight_backing_enabled,
            retained_backing_models,
            retained_backing_bytes,
            wasted_stage_jobs: inner.wasted_stage_jobs,
            wasted_stage_bytes: inner.wasted_stage_bytes,
            wasted_stage_physical_read_bytes: inner.wasted_stage_physical_read_bytes,
            switches: inner.switches.iter().cloned().collect(),
        };
        (rows, summary)
    }

    /// `/health`'s inference readiness: an alive worker set can hold a model that is not
    /// serviceable after a failed load. Ids and counts only. The route is public.
    pub(crate) fn readiness(&self) -> Value {
        let inner = self.inner.lock().unwrap_or_else(poison);
        let mut ready = 0;
        let mut not_serviceable = Vec::new();
        let mut other = 0;
        for slot in &inner.slots {
            match &slot.phase {
                SlotPhase::Resident(_) => ready += 1,
                SlotPhase::Failed(_) => not_serviceable.push(slot.spec.id.clone()),
                _ => other += 1,
            }
        }
        readiness_json(ready, not_serviceable, other)
    }

    /// Ensures `target_id` is resident and returns an RAII [`ResidentLease`].
    ///
    /// A needed residency switch runs its unload + load inside a detached coordinator task.
    /// Cancelling an incoming HTTP request thus never strands a half-stopped GPU worker.
    pub(crate) async fn ensure_resident(
        self: &Arc<Self>,
        target_id: &str,
    ) -> Result<ResidentLease, ResidencyRefusal> {
        if let Some(lease) = self.try_lease_resident(target_id) {
            return Ok(lease);
        }
        // Admission needs capacity, so residency refreshes what the resident peers have already
        // published and reconciles what it can. The observation and the transaction are both
        // residency's; nothing here runs on a decode path.
        let peers: Vec<String> = {
            let inner = self.inner.lock().unwrap_or_else(poison);
            inner
                .slots
                .iter()
                .filter(|slot| {
                    slot.spec.id != target_id && matches!(slot.phase, SlotPhase::Resident(_))
                })
                .map(|slot| slot.spec.id.clone())
                .collect()
        };
        if !peers.is_empty() {
            let refresher = Arc::clone(self);
            let _ = tokio::task::spawn_blocking(move || {
                for id in peers {
                    let outcome = refresher.refresh_and_reconcile(&id);
                    if outcome.released_bytes > 0 {
                        tracing::info!(
                            engine = %id,
                            released_bytes = outcome.released_bytes,
                            "residency released verified excess credit"
                        );
                    } else if let Some(reason) = outcome.withheld {
                        tracing::debug!(engine = %id, reason, "residency withheld reconciliation");
                    }
                }
            })
            .await;
        }
        // Waiting for a turn is still request-owned: dropping a queued request
        // removes it from the FIFO instead of evicting a resident for nobody.
        let switch = Arc::clone(&self.switch_lock).lock_owned().await;
        let manager = Arc::clone(self);
        let target = target_id.to_string();
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            if tx.is_closed() {
                return;
            }
            // Once switching begins, finish even if the requester disappears.
            let result = manager.switch_and_lease(&target, switch).await;
            let _ = tx.send(result);
        });
        rx.await
            .map_err(|_| "residency switch task aborted unexpectedly".to_string())
            .and_then(|switched| switched)
            .map_err(|message| self.failed_refusal(target_id, message))
    }

    /// A failed switch as the request's refusal: a slot in its cooldown says the time a retry can
    /// reload it.
    fn failed_refusal(&self, target_id: &str, message: String) -> ResidencyRefusal {
        let inner = self.inner.lock().unwrap_or_else(poison);
        let retry_after_secs = inner
            .slots
            .iter()
            .find(|s| s.spec.id == target_id)
            .filter(|s| matches!(s.phase, SlotPhase::Failed(_)))
            .and_then(|slot| slot.failed_at)
            .and_then(cooldown_left)
            .map(|left| left.as_secs().max(1));
        ResidencyRefusal {
            message,
            retry_after_secs,
        }
    }

    fn try_lease_resident(self: &Arc<Self>, target_id: &str) -> Option<ResidentLease> {
        let mut inner = self.inner.lock().unwrap_or_else(poison);
        inner.use_seq = inner.use_seq.saturating_add(1);
        let seq = inner.use_seq;
        let slot = inner.slots.iter_mut().find(|s| s.spec.id == target_id)?;
        let worker = match &slot.phase {
            SlotPhase::Resident(worker) if worker.is_alive() => Arc::clone(worker),
            _ => return None,
        };
        slot.inflight += 1;
        slot.last_used_seq = seq;
        Some(ResidentLease {
            manager: Arc::clone(self),
            engine_id: target_id.to_string(),
            worker,
        })
    }

    async fn probe_used_vram_mib(&self) -> Option<u64> {
        let probe = Arc::clone(&self.vram_probe);
        tokio::task::spawn_blocking(move || probe().map(|r| r.used_mib))
            .await
            .ok()
            .flatten()
    }

    async fn switch_and_lease(
        self: &Arc<Self>,
        target_id: &str,
        _switch_guard: tokio::sync::OwnedMutexGuard<()>,
    ) -> Result<ResidentLease, String> {
        // Another queued request may have already switched to `target_id`.
        if let Some(lease) = self.try_lease_resident(target_id) {
            return Ok(lease);
        }
        let total_began = Instant::now();
        // A failed slot is loaded again at most once per cooldown: the requests queued behind a
        // failed load get its failure instead of another worker start.
        if let Some(failure) = self.cooldown_failure(target_id) {
            return Err(failure);
        }
        // 1. Reap all crashed/exited resident slots first so their stale ledger allocations are
        //    reclaimed immediately; then select one live LRU victim only if live slots still fill
        //    `self.policy.max_resident`.
        let SwitchVictimPlan {
            target_model_dir,
            target_owner_id,
            target_engine,
            dead_victims,
            lru_victim,
            live_count_after_dead,
            remaining_live_residents,
        } = self.select_switch_victims(target_id)?;
        let _switching_guard = SwitchTargetGuard { inner: &self.inner };
        // Cancel and join any prior background PTE-promotion job off the Tokio worker thread
        // before probing page cache, starting predictive staging, or draining/reclaiming victims.
        self.cancel_backing_promote_async().await;

        let probe_before_dir = target_model_dir.clone();
        let target_page_cache_before =
            tokio::task::spawn_blocking(move || probe_model_page_cache(&probe_before_dir))
                .await
                .ok()
                .flatten();

        let has_victims = lru_victim.is_some() || !dead_victims.is_empty();
        let mut stage_job = self
            .start_or_adopt_stage_job(
                target_id,
                &target_model_dir,
                target_page_cache_before.as_ref(),
                has_victims,
            )
            .await;
        let overlap_began = Instant::now();

        let victim_meta = lru_victim
            .as_ref()
            .or_else(|| dead_victims.last())
            .map(|(id, dir, _)| (id.clone(), dir.clone()));
        let VictimDrainOutcome {
            from_engine,
            wait_inflight_ms,
            drain_and_unload_ms,
            vram_verify_ms,
            vram_before_unload_mib,
            vram_after_unload_mib,
            vram_released_mib,
            vram_within_baseline,
            drain_outcome,
            victim_page_cache,
        } = self
            .drain_victims_for_switch(
                target_id,
                &target_model_dir,
                target_page_cache_before.as_ref(),
                dead_victims,
                lru_victim,
                live_count_after_dead,
                remaining_live_residents,
                &mut stage_job,
            )
            .await?;

        let overlapped_with_drain_ms = if from_engine.is_some() {
            overlap_began.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        // 1b. Pre-spawn aggregate physical-memory admission and authoritative ResourceLedger /
        //     HostLedger reservation when adding a co-resident worker alongside local live workers,
        //     when operating against a shared cross-process coordination directory, or whenever
        //     sibling peers/quarantines exist on the same host/GPU.
        //     Refuses before spawn, keeping target Dormant and live/peer residents undisturbed.
        let shared_cross_process =
            self.ledger.has_cross_process_ledger() && self._owned_coord_dir.is_none();
        let has_cp_peers = self.ledger.has_cross_process_peers().map_err(|err| {
            format!(
                "memory_plan: host ledger peer check failed for {target_id}: {}",
                err.describe()
            )
        })?;
        let enforce_cp_admission = shared_cross_process || has_cp_peers;
        let mut co_res = CoResidentReservation::default();
        if remaining_live_residents > 0 || enforce_cp_admission {
            co_res = self
                .admit_and_reserve_co_resident(
                    target_id,
                    target_owner_id,
                    &target_engine,
                    remaining_live_residents,
                    &mut stage_job,
                )
                .await?;
        }

        let predictive_stage = self
            .finish_stage_job_receipt(stage_job, overlapped_with_drain_ms)
            .await;

        let host_weight_backing = self
            .reconcile_host_weight_backing(
                target_id,
                &target_model_dir,
                victim_meta,
                victim_page_cache.as_ref().map(|v| v.action),
            )
            .await;

        if co_res.planned_device_bytes.is_none()
            && (self.policy.max_resident > 1 || self.ledger.has_cross_process_ledger())
            && let Some((dev_b, host_b)) = self.probe_planned_memory_bytes(&target_engine).await
        {
            co_res.planned_device_bytes = Some(dev_b);
            co_res.planned_host_bytes = Some(host_b);
        }

        let before_load_mib = match co_res.step1b_vram_used_mib.or(vram_after_unload_mib) {
            Some(used) => Some(used),
            None => self.probe_used_vram_mib().await.or(self.vram_baseline_mib),
        };

        // 2. Mark target as Loading and spawn its worker process.
        let dev_domain = self.ledger.canonical_device_domain();
        let (worker, worker_io, load_profile, mut worker_grant, load_ms) = self
            .spawn_worker_for_switch(
                target_id,
                &target_engine,
                remaining_live_residents,
                dev_domain,
                &mut co_res,
                predictive_stage.as_ref(),
            )
            .await?;
        let vram_after_load_mib = self.probe_used_vram_mib().await;
        let vram_loaded_delta_mib = match (vram_after_load_mib, before_load_mib) {
            (Some(after), Some(base)) => Some(after as i64 - base as i64),
            _ => None,
        };
        let probe_after_dir = target_model_dir;
        let target_page_cache_after =
            tokio::task::spawn_blocking(move || probe_model_page_cache(&probe_after_dir))
                .await
                .ok()
                .flatten();
        let total_switch_ms = total_began.elapsed().as_secs_f64() * 1000.0;

        let promote_allowed = self
            .backing_promote_allowed(victim_page_cache.as_ref(), target_page_cache_after.as_ref())
            .await;

        // Reconcile this worker's incremental VRAM delta and persistent host reservation with
        // ResourceLedger before locking `inner` so `self.inner` and `self.ledger` never nest.
        let baseline = before_load_mib.unwrap_or(0);
        let measured_delta_bytes =
            vram_after_load_mib.map(|used| used.saturating_sub(baseline).saturating_mul(MIB_BYTES));
        let delta_bytes = measured_delta_bytes.unwrap_or(0);
        let fail_closed_overshoot =
            (remaining_live_residents > 0 && self.policy.max_resident > 1) || enforce_cp_admission;
        let resident_allocs = self
            .reconcile_post_load_allocs(
                target_id,
                target_owner_id,
                &target_engine,
                remaining_live_residents,
                dev_domain,
                co_res.dev_reservations,
                co_res.host_persistent_reservation.take(),
                co_res.planned_device_bytes,
                measured_delta_bytes,
                fail_closed_overshoot,
                &mut worker_grant,
                &worker,
                predictive_stage.as_ref(),
            )
            .await?;

        let (
            planned_receipt_bytes,
            observed_receipt_bytes,
            estimator_delta_bytes,
            estimator_outcome,
        ) = self.compute_estimator_outcome(co_res.planned_device_bytes, measured_delta_bytes);

        // 3. Install Resident worker, record receipt, and immediately acquire caller's lease.
        let (receipt, lease, resident_count) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            inner.use_seq = inner.use_seq.saturating_add(1);
            let use_seq = inner.use_seq;
            inner.switch_seq = inner.switch_seq.saturating_add(1);
            let switch_id = inner.switch_seq;
            let slot = inner
                .slots
                .iter_mut()
                .find(|s| s.spec.id == target_id)
                .ok_or_else(|| format!("unknown managed engine {target_id}"))?;
            slot.phase = SlotPhase::Resident(Arc::clone(&worker));
            slot.load_count = slot.load_count.saturating_add(1);
            slot.inflight += 1;
            slot.last_used_seq = use_seq;
            slot.resident_allocs = resident_allocs;
            // The plan is materialized and ownership is established, so the parent finalizes what
            // it actually requires per category. The provisional margin reserved at admission is
            // neither a finalized requirement nor an outstanding commitment to anyone.
            if let Some(grant) = worker_grant.as_ref() {
                for &(category, finalized) in &co_res.finalized_requirements {
                    grant.set_category_commitment(category, finalized, 0);
                }
            }
            slot.worker_grant = worker_grant.map(Arc::new);
            let resident_count = inner
                .slots
                .iter()
                .filter(|s| matches!(s.phase, SlotPhase::Resident(_)))
                .count();
            let receipt = SwitchReceipt {
                switch_id,
                from_engine,
                to_engine: target_id.to_string(),
                wait_inflight_ms: round2(wait_inflight_ms),
                drain_and_unload_ms: round2(drain_and_unload_ms),
                vram_verify_ms: round2(vram_verify_ms),
                load_ms: round2(load_ms),
                total_switch_ms: round2(total_switch_ms),
                vram_baseline_mib: self.vram_baseline_mib,
                vram_before_unload_mib,
                vram_after_unload_mib,
                vram_released_mib,
                vram_within_baseline,
                vram_after_load_mib,
                vram_loaded_delta_mib,
                drain_outcome,
                victim_page_cache,
                target_page_cache_before,
                target_page_cache_after,
                worker_io,
                load_profile,
                predictive_stage,
                host_weight_backing,
                planned_device_bytes: planned_receipt_bytes,
                observed_device_delta_bytes: observed_receipt_bytes,
                estimator_delta_bytes,
                estimator_outcome: estimator_outcome.clone(),
            };
            if inner.switches.len() >= SWITCH_HISTORY_CAP {
                inner.switches.pop_front();
            }
            inner.switches.push_back(receipt.clone());
            let lease = ResidentLease {
                manager: Arc::clone(self),
                engine_id: target_id.to_string(),
                worker,
            };
            (receipt, lease, resident_count)
        };
        Self::log_estimator_outcome(target_id, &target_engine, resident_count, &receipt);
        tracing::info!(
            operation = "residency_switch",
            engine = target_id,
            family = target_engine.family.as_str(),
            slots = resident_count,
            bytes = delta_bytes,
            outcome = "loaded",
            elapsed_ms = round2(total_switch_ms),
            "residency worker loaded"
        );
        if promote_allowed {
            self.start_backing_promote(target_id).await;
        }
        eprintln!("fifi: residency_switch {}", json!(receipt));
        Ok(lease)
    }

    async fn spawn_worker_for_switch(
        &self,
        target_id: &str,
        target_engine: &EngineConfig,
        remaining_live_residents: usize,
        dev_domain: PhysicalMemoryDomain,
        co_res: &mut CoResidentReservation,
        predictive_stage: Option<&PredictiveStageReceipt>,
    ) -> Result<
        (
            Arc<LiveWorker>,
            Option<WorkerIoReceipt>,
            Option<LoadProfileRecord>,
            Option<IssuedWorkerGrantGuard>,
            f64,
        ),
        String,
    > {
        let spec = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter_mut()
                .find(|s| s.spec.id == target_id)
                .ok_or_else(|| format!("unknown managed engine {target_id}"))?;
            slot.phase = SlotPhase::Loading;
            slot.spec.clone()
        };

        let headroom = self.headroom_input(dev_domain, 0);
        if headroom.capacity_bytes > 0 && headroom.available_with_reclaim_bytes() == 0 {
            eprintln!(
                "residency: WARNING loading {target_id} with 0 bytes free+reclaimable in {:?} \
                 (capacity={} committed={})",
                dev_domain, headroom.capacity_bytes, headroom.committed_physical_bytes
            );
        }
        let stage_guard = match StageGuard::acquire(&spec.engine) {
            Ok(guard) => guard,
            Err(error) => {
                co_res.clear_all();
                let msg = format!("target {target_id}: {error}");
                self.finish_failed_load(target_id, &msg, predictive_stage);
                return Err(msg);
            }
        };
        let stage_key = stage_guard.key().map(str::to_owned);
        let (mut worker_grant, worker_grant_env) =
            match self.issue_worker_grant_for_spawn(target_id, dev_domain, co_res) {
                Ok(pair) => pair,
                Err(msg) => {
                    drop(stage_guard);
                    co_res.clear_all();
                    self.finish_failed_load(target_id, &msg, predictive_stage);
                    return Err(msg);
                }
            };

        let load_began = Instant::now();
        let binary = self.binary.clone();
        let seq = SPAWN_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let load_timeout = Duration::from_secs(self.policy.load_timeout_secs);
        let spawn_result = tokio::task::spawn_blocking(move || {
            spawn_and_wait_ready(
                &spec,
                binary,
                seq,
                load_timeout,
                stage_key.as_deref(),
                worker_grant_env.as_deref(),
            )
        })
        .await;
        drop(stage_guard);
        drop(co_res.host_staging_reservation.take());
        let (worker, worker_io, load_profile) = match spawn_result {
            Ok(Ok((worker, worker_io, load_profile))) => {
                (Arc::new(worker), worker_io, load_profile)
            }
            Ok(Err(error)) => {
                co_res.clear_all();
                drop(worker_grant.take());
                tracing::warn!(
                    operation = "residency_switch",
                    engine = target_id,
                    family = target_engine.family.as_str(),
                    slots = remaining_live_residents,
                    outcome = "spawn_failed",
                    reason = "worker_startup_error",
                    "residency worker failed before reporting ready"
                );
                self.finish_failed_load(target_id, &error, predictive_stage);
                return Err(error);
            }
            Err(join_err) => {
                co_res.clear_all();
                drop(worker_grant.take());
                tracing::warn!(
                    operation = "residency_switch",
                    engine = target_id,
                    family = target_engine.family.as_str(),
                    slots = remaining_live_residents,
                    outcome = "spawn_failed",
                    reason = "spawn_task_panicked",
                    "residency spawn task failed"
                );
                let error = format!("target {target_id} spawn task failed: {join_err}");
                self.finish_failed_load(target_id, &error, predictive_stage);
                return Err(error);
            }
        };
        let load_ms = load_began.elapsed().as_secs_f64() * 1000.0;
        Ok((worker, worker_io, load_profile, worker_grant, load_ms))
    }

    #[allow(clippy::too_many_arguments)]
    async fn reconcile_post_load_allocs(
        &self,
        target_id: &str,
        target_owner_id: ResourceOwnerId,
        target_engine: &EngineConfig,
        remaining_live_residents: usize,
        dev_domain: PhysicalMemoryDomain,
        dev_reservations: Vec<(ResourceCategory, LedgerReservation)>,
        host_persistent_reservation: Option<LedgerReservation>,
        planned_device_bytes: Option<u64>,
        measured_delta_bytes: Option<u64>,
        fail_closed_overshoot: bool,
        worker_grant: &mut Option<IssuedWorkerGrantGuard>,
        worker: &Arc<LiveWorker>,
        predictive_stage: Option<&PredictiveStageReceipt>,
    ) -> Result<Vec<CommittedAllocation>, String> {
        let delta_bytes = measured_delta_bytes.unwrap_or(0);
        let mut resident_allocs = match reconcile_device_reservations(
            &self.ledger,
            target_owner_id,
            dev_domain,
            dev_reservations,
            measured_delta_bytes,
            target_id,
            fail_closed_overshoot,
            worker_grant.as_ref(),
        ) {
            Ok(allocs) => allocs,
            Err(err) => {
                drop(host_persistent_reservation);
                let stop_timeout = Duration::from_secs(self.policy.drain_timeout_secs);
                let spawned_worker = Arc::clone(worker);
                let _ =
                    tokio::task::spawn_blocking(move || spawned_worker.graceful_stop(stop_timeout))
                        .await;
                drop(worker_grant.take());
                tracing::warn!(
                    operation = "co_resident_admission",
                    engine = target_id,
                    family = target_engine.family.as_str(),
                    slots = remaining_live_residents,
                    bytes = delta_bytes,
                    outcome = "overshoot_refused",
                    reason = "post_load_overshoot_exceeded_headroom",
                    "post-load VRAM overshoot exceeded ledger headroom; worker stopped and rolled back"
                );
                self.finish_capacity_rollback(target_id, predictive_stage);
                return Err(err);
            }
        };
        if let Some(res) = host_persistent_reservation {
            resident_allocs.push(res.commit());
        }
        if let Some(ref grant) = *worker_grant {
            self.update_post_load_grant(target_id, grant, &resident_allocs, planned_device_bytes);
        }
        Ok(resident_allocs)
    }

    async fn finish_stage_job_receipt(
        &self,
        stage_job: Option<ActiveStageJob>,
        overlapped_with_drain_ms: f64,
    ) -> Option<PredictiveStageReceipt> {
        let job = stage_job?;
        let selection_reason = self.predictive_staging_selection_reason;
        tokio::task::spawn_blocking(move || {
            let mut receipt = job.finish_for_load(overlapped_with_drain_ms);
            receipt.selection_reason = Some(selection_reason);
            receipt
        })
        .await
        .ok()
    }

    async fn reconcile_host_weight_backing(
        &self,
        target_id: &str,
        target_model_dir: &Path,
        victim_meta: Option<(String, PathBuf)>,
        victim_action: Option<&'static str>,
    ) -> Option<HostWeightBackingReceipt> {
        if !self.host_weight_backing_enabled {
            return None;
        }
        let backings = Arc::clone(&self.retained_backings);
        let t_id = target_id.to_string();
        let t_dir = target_model_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            reconcile_retained_host_backing(&backings, &t_id, &t_dir, victim_meta, victim_action)
        })
        .await
        .ok()
    }

    fn cooldown_failure(&self, target_id: &str) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(poison);
        inner
            .slots
            .iter()
            .find(|s| s.spec.id == target_id)
            .and_then(|slot| match (&slot.phase, slot.failed_at) {
                (SlotPhase::Failed(message), Some(at)) => {
                    cooldown_left(at).map(|_| message.clone())
                }
                _ => None,
            })
    }

    fn select_switch_victims(&self, target_id: &str) -> Result<SwitchVictimPlan, String> {
        let mut inner = self.inner.lock().unwrap_or_else(poison);
        let Some((target_model_dir, target_owner_id, target_engine)) = inner
            .slots
            .iter()
            .find(|s| s.spec.id == target_id)
            .map(|s| (s.spec.model_dir.clone(), s.owner_id, s.spec.engine.clone()))
        else {
            return Err(format!("unknown managed engine {target_id}"));
        };
        // Even an exclusive slot without a HostLedger is a scalar launcher.
        admission::check_scalar_worker_device_set(&target_engine)?;
        inner.switching_target = Some(target_id.to_string());
        let mut dead_victims = Vec::new();
        for slot in &mut inner.slots {
            if matches!(&slot.phase, SlotPhase::Resident(w) if !w.is_alive()) {
                let old_phase = std::mem::replace(&mut slot.phase, SlotPhase::Draining);
                let worker = match old_phase {
                    SlotPhase::Resident(w) => w,
                    _ => unreachable!("filtered on Resident"),
                };
                dead_victims.push((slot.spec.id.clone(), slot.spec.model_dir.clone(), worker));
            }
        }
        let live_count_after_dead = inner
            .slots
            .iter()
            .filter(|s| matches!(&s.phase, SlotPhase::Resident(w) if w.is_alive()))
            .count();
        let lru_idx = if live_count_after_dead < self.policy.max_resident {
            None
        } else {
            // Prefer evicting an idle LRU resident worker (`inflight == 0`) over an actively
            // leased worker (`inflight > 0`) when co-resident slots are full.
            inner
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| matches!(&s.phase, SlotPhase::Resident(w) if w.is_alive()))
                .min_by_key(|(_, s)| (s.inflight > 0, s.last_used_seq))
                .map(|(i, _)| i)
        };
        let remaining_live_residents = if lru_idx.is_some() {
            live_count_after_dead.saturating_sub(1)
        } else {
            live_count_after_dead
        };
        let lru_victim = lru_idx.map(|idx| {
            let slot = &mut inner.slots[idx];
            let old_phase = std::mem::replace(&mut slot.phase, SlotPhase::Draining);
            let worker = match old_phase {
                SlotPhase::Resident(w) => w,
                _ => unreachable!("filtered on Resident"),
            };
            (slot.spec.id.clone(), slot.spec.model_dir.clone(), worker)
        });
        Ok(SwitchVictimPlan {
            target_model_dir,
            target_owner_id,
            target_engine,
            dead_victims,
            lru_victim,
            live_count_after_dead,
            remaining_live_residents,
        })
    }

    async fn start_or_adopt_stage_job(
        &self,
        target_id: &str,
        target_model_dir: &Path,
        target_page_cache_before: Option<&PageCacheResidency>,
        has_victims: bool,
    ) -> Option<ActiveStageJob> {
        // Adopt any matching proactive staging job, or launch drain-overlapped advisory warming
        // when predictive staging is opted in and at least one victim is about to drain.
        let taken_stage = self.active_stage.lock().unwrap_or_else(poison).take();
        let mut stage_job: Option<ActiveStageJob> = match taken_stage {
            Some(job) if job.target_id() == target_id => Some(job),
            Some(other) => {
                self.cancel_stage_job_async(other, "switch_requested_different_model")
                    .await;
                None
            }
            None => None,
        };
        if stage_job.is_none() && self.predictive_staging_enabled && has_victims {
            let stage_id = target_id.to_string();
            let stage_dir = target_model_dir.to_path_buf();
            let pre_probe = target_page_cache_before.cloned();
            stage_job = tokio::task::spawn_blocking(move || {
                ActiveStageJob::start_with_probe(
                    stage_id,
                    stage_dir,
                    "in_process_overlapped",
                    pre_probe.as_ref(),
                )
            })
            .await
            .ok();
        }
        stage_job
    }

    #[allow(clippy::too_many_arguments)]
    async fn drain_victims_for_switch(
        &self,
        target_id: &str,
        target_model_dir: &Path,
        target_page_cache_before: Option<&PageCacheResidency>,
        dead_victims: Vec<(String, PathBuf, Arc<LiveWorker>)>,
        lru_victim: Option<(String, PathBuf, Arc<LiveWorker>)>,
        live_count_after_dead: usize,
        remaining_live_residents: usize,
        stage_job: &mut Option<ActiveStageJob>,
    ) -> Result<VictimDrainOutcome, String> {
        let mut last_dead_outcome: Option<VictimDrainOutcome> = None;
        for dead in dead_victims {
            let remaining_for_dead = if lru_victim.is_some() {
                live_count_after_dead
            } else {
                remaining_live_residents
            };
            match self
                .drain_victim_phase(
                    target_id,
                    target_model_dir,
                    target_page_cache_before,
                    Some(dead),
                    remaining_for_dead,
                )
                .await
            {
                Ok(outcome) => last_dead_outcome = Some(outcome),
                Err(err) => {
                    if let Some(job) = stage_job.take() {
                        self.cancel_stage_job_async(job, "victim_drain_failed")
                            .await;
                    }
                    return Err(err);
                }
            }
        }
        match (lru_victim, last_dead_outcome) {
            (None, Some(dead_outcome)) => Ok(dead_outcome),
            (maybe_lru, _) => match self
                .drain_victim_phase(
                    target_id,
                    target_model_dir,
                    target_page_cache_before,
                    maybe_lru,
                    remaining_live_residents,
                )
                .await
            {
                Ok(outcome) => Ok(outcome),
                Err(err) => {
                    if let Some(job) = stage_job.take() {
                        self.cancel_stage_job_async(job, "victim_drain_failed")
                            .await;
                    }
                    Err(err)
                }
            },
        }
    }

    async fn admit_and_reserve_co_resident(
        &self,
        target_id: &str,
        target_owner_id: ResourceOwnerId,
        target_engine: &EngineConfig,
        remaining_live_residents: usize,
        stage_job: &mut Option<ActiveStageJob>,
    ) -> Result<CoResidentReservation, String> {
        let others_promised = match HostLedger::try_others_promised_bytes() {
            Ok(promised) => promised,
            Err(err) => {
                if let Some(job) = stage_job.take() {
                    self.cancel_stage_job_async(job, "co_resident_host_ledger_failed")
                        .await;
                }
                return Err(format!(
                    "memory_plan: co-resident admission refused for {target_id}: HostLedger check failed: {err:?}"
                ));
            }
        };
        self.ledger.record_host_ledger_promises(others_promised);

        let backend_domain = self.backend_domain;
        let dev_domain = self.ledger.canonical_device_domain();
        let dev_cap = self.ledger.domain_capacity(dev_domain);
        let ledger_headroom_bytes = (dev_cap > 0).then(|| self.ledger.domain_headroom(dev_domain));
        let outstanding_device_bytes = self
            .ledger
            .snapshot()
            .domain(dev_domain)
            .outstanding_credits;
        let host_domain = self.ledger.canonical_host_domain();
        let host_cap = self.ledger.domain_capacity(host_domain);
        let host_avail_mib = (backend_domain == PhysicalBackendDomain::DiscreteGpu && host_cap > 0)
            .then(|| self.ledger.domain_headroom(host_domain) / MIB_BYTES);
        let probe = Arc::clone(&self.vram_probe);
        let engine_for_plan = target_engine.clone();
        let id_for_plan = target_id.to_string();
        let admission = tokio::task::spawn_blocking(move || {
            let reading = probe();
            let demand = check_co_resident_physical_admission_with_budget(
                &id_for_plan,
                &engine_for_plan,
                reading,
                backend_domain,
                host_avail_mib,
                outstanding_device_bytes,
                ledger_headroom_bytes,
            )?;
            Ok::<(RuntimeMemoryDemand, Option<u64>), String>((demand, reading.map(|r| r.used_mib)))
        })
        .await
        .map_err(|e| format!("memory_plan: co-resident admission probe failed: {e}"))?;

        let (demand, probed_used_mib) = match admission {
            Ok(ok) => ok,
            Err(err) => {
                if let Some(job) = stage_job.take() {
                    self.cancel_stage_job_async(job, "co_resident_admission_refused")
                        .await;
                }
                tracing::warn!(
                    operation = "co_resident_admission",
                    engine = target_id,
                    family = target_engine.family.as_str(),
                    slots = remaining_live_residents,
                    outcome = "refused",
                    reason = "physical_vram_or_plan_refused",
                    "co-resident pre-spawn admission refused"
                );
                return Err(err);
            }
        };
        let mut co_res = CoResidentReservation {
            finalized_requirements: demand.device_finalized_requirements(),
            step1b_vram_used_mib: probed_used_mib,
            planned_device_bytes: Some(demand.total_device_bytes()),
            planned_host_bytes: Some(demand.total_host_bytes()),
            ..CoResidentReservation::default()
        };

        let reserve_result: Result<(), String> = (|| {
            if dev_cap > 0 {
                for (cat, bytes) in demand.device_ledger_requests() {
                    let res = self
                        .ledger
                        .try_reserve(target_owner_id, dev_domain, cat, bytes)
                        .map_err(|reserve_err| {
                            format!(
                                "memory_plan: co-resident admission refused for {target_id}: {} ({} bytes requested in {cat:?}, {} bytes headroom available)",
                                reserve_err.reason,
                                reserve_err.requested_bytes,
                                reserve_err.available_bytes,
                            )
                        })?;
                    co_res.dev_reservations.push((cat, res));
                }
            }
            if host_cap > 0 && backend_domain == PhysicalBackendDomain::DiscreteGpu {
                let (host_persistent, host_transient) = demand.split_host_bytes();
                if host_persistent > 0 {
                    let res = self
                        .ledger
                        .try_reserve(
                            target_owner_id,
                            host_domain,
                            ResourceCategory::ExpertWeights,
                            host_persistent,
                        )
                        .map_err(|reserve_err| {
                            format!(
                                "memory_plan: co-resident host-RAM admission refused for {target_id}: {} ({} bytes persistent requested, {} bytes headroom available)",
                                reserve_err.reason,
                                reserve_err.requested_bytes,
                                reserve_err.available_bytes,
                            )
                        })?;
                    co_res.host_persistent_reservation = Some(res);
                }
                if host_transient > 0 {
                    let res = self
                        .ledger
                        .try_reserve(
                            target_owner_id,
                            host_domain,
                            ResourceCategory::StagingBuffers,
                            host_transient,
                        )
                        .map_err(|reserve_err| {
                            format!(
                                "memory_plan: co-resident host-staging admission refused for {target_id}: {} ({} bytes staging requested, {} bytes headroom available)",
                                reserve_err.reason,
                                reserve_err.requested_bytes,
                                reserve_err.available_bytes,
                            )
                        })?;
                    co_res.host_staging_reservation = Some(res);
                }
            }
            Ok(())
        })();

        if let Err(err) = reserve_result {
            co_res.clear_all();
            if let Some(job) = stage_job.take() {
                self.cancel_stage_job_async(job, "co_resident_ledger_refused")
                    .await;
            }
            tracing::warn!(
                operation = "co_resident_admission",
                engine = target_id,
                family = target_engine.family.as_str(),
                slots = remaining_live_residents,
                bytes = demand.total_device_bytes(),
                outcome = "refused",
                reason = "ledger_headroom_exhausted",
                "co-resident ResourceLedger reservation refused"
            );
            return Err(err);
        }
        tracing::info!(
            operation = "co_resident_admission",
            engine = target_id,
            family = target_engine.family.as_str(),
            slots = remaining_live_residents,
            bytes = demand.total_device_bytes(),
            outcome = "admitted",
            "co-resident pre-spawn admission succeeded"
        );
        Ok(co_res)
    }

    fn plan_memory_demand_preserving_topology(
        engine: &EngineConfig,
        budget: admission::PhysicalAdmissionBudget,
    ) -> Option<(u64, u64)> {
        let unconstrained = admission::PhysicalAdmissionBudget {
            topology: budget.topology,
            ..Default::default()
        };
        admission::plan_runtime_memory_demand_for_budget(engine, budget)
            .or_else(|_| admission::plan_runtime_memory_demand_for_budget(engine, unconstrained))
            .ok()
            .map(|d| (d.total_device_bytes(), d.total_host_bytes()))
    }

    async fn probe_planned_memory_bytes(&self, target_engine: &EngineConfig) -> Option<(u64, u64)> {
        let backend_domain = self.backend_domain;
        let probe = Arc::clone(&self.vram_probe);
        let engine_for_plan = target_engine.clone();
        let host_domain = self.ledger.canonical_host_domain();
        let host_cap = self.ledger.domain_capacity(host_domain);
        let host_avail_bytes = (host_cap > 0).then(|| self.ledger.domain_headroom(host_domain));
        tokio::task::spawn_blocking(move || {
            let free_device_bytes = probe().map(|r| {
                r.total_mib
                    .saturating_sub(r.used_mib)
                    .saturating_mul(MIB_BYTES)
            });
            let budget = admission::PhysicalAdmissionBudget {
                free_device_bytes,
                outstanding_device_reservations_bytes: 0,
                host_available_bytes: host_avail_bytes,
                topology: match backend_domain {
                    PhysicalBackendDomain::DiscreteGpu => {
                        crate::family::step::expert_placement::PlacementTopology::Discrete
                    }
                    PhysicalBackendDomain::UnifiedMemory => {
                        crate::family::step::expert_placement::PlacementTopology::Unified {
                            working_set_ceiling_bytes: free_device_bytes,
                        }
                    }
                },
            };
            Self::plan_memory_demand_preserving_topology(&engine_for_plan, budget)
        })
        .await
        .ok()
        .flatten()
    }

    fn issue_worker_grant_for_spawn(
        &self,
        target_id: &str,
        dev_domain: PhysicalMemoryDomain,
        co_res: &CoResidentReservation,
    ) -> Result<(Option<IssuedWorkerGrantGuard>, Option<String>), String> {
        if !(self.ledger.has_cross_process_ledger() && HostLedger::env_override() != Some(false)) {
            return Ok((None, None));
        }
        let is_unified = self.ledger.topology().is_unified();
        let dev_slot = self.ledger.slot_domain(dev_domain).index();
        let host_domain = self.ledger.canonical_host_domain();
        let host_slot = self.ledger.slot_domain(host_domain).index();
        let dev_reserved: u64 = co_res
            .dev_reservations
            .iter()
            .map(|(_, r)| r.reserved_bytes())
            .fold(0u64, u64::saturating_add);
        let host_reserved = co_res
            .host_persistent_reservation
            .as_ref()
            .map_or(0, LedgerReservation::reserved_bytes)
            .saturating_add(
                co_res
                    .host_staging_reservation
                    .as_ref()
                    .map_or(0, LedgerReservation::reserved_bytes),
            );
        let mut parent_backed_bytes = [0u64; PHYSICAL_DOMAIN_COUNT];
        parent_backed_bytes[dev_slot] = parent_backed_bytes[dev_slot].saturating_add(dev_reserved);
        if host_reserved > 0 {
            parent_backed_bytes[host_slot] =
                parent_backed_bytes[host_slot].saturating_add(host_reserved);
        }
        let mut authorized_bytes = parent_backed_bytes;
        if let Some(dev_planned) = co_res.planned_device_bytes {
            if is_unified {
                let combined = dev_planned.max(co_res.planned_host_bytes.unwrap_or(0));
                authorized_bytes[dev_slot] = authorized_bytes[dev_slot].max(combined);
            } else {
                authorized_bytes[dev_slot] = authorized_bytes[dev_slot].max(dev_planned);
            }
        }
        if !is_unified && let Some(host_planned) = co_res.planned_host_bytes {
            authorized_bytes[host_slot] = authorized_bytes[host_slot].max(host_planned);
        }
        let unified_accel_parent_backed = co_res
            .dev_reservations
            .iter()
            .filter(|(_, r)| is_unified && r.domain() == PhysicalMemoryDomain::DiscreteDevice)
            .map(|(_, r)| r.reserved_bytes())
            .fold(0u64, u64::saturating_add);
        let unified_accel_authorized = if is_unified {
            unified_accel_parent_backed.max(co_res.planned_device_bytes.unwrap_or(0))
        } else {
            0
        };
        let category_commitments = grant_category_commitments(
            &co_res.dev_reservations,
            co_res.host_persistent_reservation.as_ref(),
        );
        let grant_res = self.ledger.issue_worker_grant(IssueWorkerGrantInput {
            device_key: self.device_key.clone(),
            strict_ceiling: self.strict_worker_grants,
            authorized_bytes,
            parent_backed_bytes,
            unified_accel_authorized,
            unified_accel_parent_backed,
            commitment_version: 1,
            category_commitments,
        });
        grant_res
            .and_then(|g| {
                let env_str = g.encoded_env()?;
                Ok((Some(g), Some(env_str)))
            })
            .map_err(|err| {
                format!(
                    "memory_plan: host ledger grant failed for {target_id}: {}",
                    err.describe()
                )
            })
    }

    async fn backing_promote_allowed(
        &self,
        victim_page_cache: Option<&VictimPageCacheReceipt>,
        target_page_cache_after: Option<&PageCacheResidency>,
    ) -> bool {
        let promote_candidate = self.host_weight_backing_enabled
            && !is_integrated_uma_host()
            && victim_page_cache.is_none_or(|v| !v.cgroup_bounded && v.action != "reclaimed")
            && target_page_cache_after
                .and_then(|pc| pc.resident_pct)
                .is_some_and(|pct| pct >= 90.0);
        // Live HostFacts verification prevents promoting `inactive_file -> active_file` inside a
        // bounded cgroup even on first load, same-model reload, or empty-victim transitions.
        if promote_candidate {
            tokio::task::spawn_blocking(uncapped_verified_host_allows_promotion)
                .await
                .unwrap_or(false)
        } else {
            false
        }
    }

    fn update_post_load_grant(
        &self,
        target_id: &str,
        grant: &IssuedWorkerGrantGuard,
        resident_allocs: &[CommittedAllocation],
        planned_device_bytes: Option<u64>,
    ) {
        let mut committed_by_dom = [0u64; PHYSICAL_DOMAIN_COUNT];
        let mut unified_accel_committed = 0u64;
        let is_unified = self.ledger.topology().is_unified();
        for alloc in resident_allocs {
            let slot_dom = self.ledger.slot_domain(alloc.domain());
            committed_by_dom[slot_dom.index()] =
                committed_by_dom[slot_dom.index()].saturating_add(alloc.backed_bytes());
            if is_unified && alloc.domain() == PhysicalMemoryDomain::DiscreteDevice {
                unified_accel_committed =
                    unified_accel_committed.saturating_add(alloc.backed_bytes());
            }
        }
        let next_authorized = if self.strict_worker_grants {
            let mut auth = grant.authorized_bytes();
            for i in 0..PHYSICAL_DOMAIN_COUNT {
                if auth[i] == 0 {
                    auth[i] = committed_by_dom[i];
                }
            }
            auth
        } else {
            committed_by_dom
        };
        let next_accel_auth =
            if self.strict_worker_grants && is_unified && planned_device_bytes.unwrap_or(0) > 0 {
                planned_device_bytes.unwrap_or(0)
            } else {
                unified_accel_committed
            };
        if let Err(err) = grant.update_budgets(
            next_authorized,
            committed_by_dom,
            next_accel_auth,
            unified_accel_committed,
        ) {
            eprintln!(
                "residency: warning: failed updating worker grant budgets for {target_id}: {}",
                err.describe()
            );
        }
    }

    fn compute_estimator_outcome(
        &self,
        planned_device_bytes: Option<u64>,
        measured_delta_bytes: Option<u64>,
    ) -> (Option<u64>, Option<u64>, Option<i64>, Option<String>) {
        if self.policy.max_resident <= 1 {
            return (None, None, None, None);
        }
        let delta = match (planned_device_bytes, measured_delta_bytes) {
            (Some(planned), Some(observed)) => i64::try_from(observed)
                .ok()
                .zip(i64::try_from(planned).ok())
                .map(|(obs, pln)| obs.saturating_sub(pln)),
            _ => None,
        };
        let outcome = match (planned_device_bytes, measured_delta_bytes) {
            (Some(planned), Some(observed)) if observed > planned => "overshoot_admitted",
            (Some(_), Some(_)) => "within_plan",
            (Some(_), None) => "probe_unavailable",
            (None, _) => "plan_unavailable",
        };
        (
            planned_device_bytes,
            measured_delta_bytes,
            delta,
            Some(outcome.to_string()),
        )
    }

    fn log_estimator_outcome(
        target_id: &str,
        target_engine: &EngineConfig,
        resident_count: usize,
        receipt: &SwitchReceipt,
    ) {
        let Some((outcome_label, planned, observed)) = receipt
            .estimator_outcome
            .as_deref()
            .zip(receipt.planned_device_bytes)
            .zip(receipt.observed_device_delta_bytes)
            .map(|((a, b), c)| (a, b, c))
        else {
            return;
        };
        if observed > planned {
            tracing::warn!(
                operation = "co_resident_admission",
                engine = target_id,
                family = target_engine.family.as_str(),
                slots = resident_count,
                bytes = observed.saturating_sub(planned),
                outcome = outcome_label,
                reason = "actual_vram_delta_exceeded_plan_within_headroom",
                "co-resident post-load VRAM delta exceeded pre-spawn plan within ledger headroom"
            );
        } else {
            tracing::info!(
                operation = "co_resident_admission",
                engine = target_id,
                family = target_engine.family.as_str(),
                slots = resident_count,
                bytes = planned.saturating_sub(observed),
                outcome = outcome_label,
                reason = "actual_vram_delta_within_plan",
                "co-resident post-load VRAM delta matched pre-spawn plan"
            );
        }
    }

    async fn drain_victim_phase(
        &self,
        target_id: &str,
        target_model_dir: &Path,
        target_page_cache_before: Option<&PageCacheResidency>,
        victim: Option<(String, PathBuf, Arc<LiveWorker>)>,
        remaining_live_residents: usize,
    ) -> Result<VictimDrainOutcome, String> {
        let mut out = VictimDrainOutcome {
            from_engine: None,
            wait_inflight_ms: 0.0,
            drain_and_unload_ms: 0.0,
            vram_verify_ms: 0.0,
            vram_before_unload_mib: None,
            vram_after_unload_mib: None,
            vram_released_mib: None,
            vram_within_baseline: None,
            drain_outcome: None,
            victim_page_cache: None,
        };
        let Some((victim_id, victim_model_dir, victim_worker)) = victim else {
            return Ok(out);
        };
        out.from_engine = Some(victim_id.clone());

        let wait_began = Instant::now();
        let inflight_budget =
            Duration::from_secs((self.policy.drain_timeout_secs / 2).clamp(1, 30));
        let wait_deadline = wait_began + inflight_budget;
        loop {
            let remaining = {
                let inner = self.inner.lock().unwrap_or_else(poison);
                inner
                    .slots
                    .iter()
                    .find(|s| s.spec.id == victim_id)
                    .map_or(0, |s| s.inflight)
            };
            if remaining == 0 {
                break;
            }
            let Some(left) = wait_deadline.checked_duration_since(Instant::now()) else {
                eprintln!(
                    "residency: victim {victim_id} still had {remaining} in-flight request(s) after {:.1}s; proceeding with graceful drain",
                    wait_began.elapsed().as_secs_f64()
                );
                break;
            };
            let _ = tokio::time::timeout(left, self.inflight_zero.notified()).await;
        }
        out.wait_inflight_ms = wait_began.elapsed().as_secs_f64() * 1000.0;

        let probe = Arc::clone(&self.vram_probe);
        out.vram_before_unload_mib =
            tokio::task::spawn_blocking(move || probe().map(|r| r.used_mib))
                .await
                .ok()
                .flatten();

        let victim_was_alive = victim_worker.is_alive();
        let drain_timeout = Duration::from_secs(self.policy.drain_timeout_secs);
        let drain_began = Instant::now();
        let outcome =
            tokio::task::spawn_blocking(move || victim_worker.graceful_stop(drain_timeout))
                .await
                .map_err(|err| format!("victim {victim_id} drain task failed: {err}"))?;
        out.drain_and_unload_ms = drain_began.elapsed().as_secs_f64() * 1000.0;

        if victim_id == target_id || victim_model_dir == target_model_dir {
            let bytes = target_page_cache_before.map_or(0, |pc| pc.total_bytes);
            out.victim_page_cache = Some(VictimPageCacheReceipt {
                action: "retained",
                reason: "same_model_reload",
                advisory_only: true,
                cgroup_bounded: false,
                files_advised: 0,
                victim_weight_bytes: bytes,
                target_weight_bytes: bytes,
                host_spare_bytes: None,
                cgroup_payload_room_bytes: None,
            });
        } else {
            let dir = victim_model_dir;
            let incoming_dir = target_model_dir.to_path_buf();
            let target_resident = target_page_cache_before.and_then(|pc| pc.resident_bytes);
            let id_for_log = victim_id.clone();
            if let Ok(pc_receipt) = tokio::task::spawn_blocking(move || {
                let receipt =
                    apply_victim_page_cache_policy(&dir, &incoming_dir, target_resident);
                if receipt.action == "reclaimed" {
                    if receipt.files_advised > 0 {
                        eprintln!(
                            "residency: reclaimed page cache for unloaded {id_for_log} ({} weight file(s), reason={})",
                            receipt.files_advised, receipt.reason
                        );
                    } else {
                        eprintln!(
                            "residency: requested page-cache reclaim for unloaded {id_for_log} with 0 files advised (reason={})",
                            receipt.reason
                        );
                    }
                } else if receipt.victim_weight_bytes > 0 {
                    eprintln!(
                        "residency: retained warm page cache for unloaded {id_for_log} (reason={}, host_spare={:?}, cgroup_room={:?})",
                        receipt.reason, receipt.host_spare_bytes, receipt.cgroup_payload_room_bytes
                    );
                }
                receipt
            })
            .await
            {
                out.victim_page_cache = Some(pc_receipt);
            }
        }

        if outcome.forced_kill || (outcome.observed && !outcome.complete) {
            eprintln!(
                "residency: WARNING victim {victim_id} incomplete drain: complete={} unwritten={} timed_out={} forced_kill={} exit_code={:?}",
                outcome.complete,
                outcome.unwritten,
                outcome.timed_out,
                outcome.forced_kill,
                outcome.exit_code
            );
        }
        out.drain_outcome = Some(outcome);

        // Verify GPU VRAM settled after unloading the victim. When `remaining_live_residents == 0`,
        // compare against startup baseline; when co-resident workers remain alive, verify release
        // relative to `vram_before_unload_mib`.
        let verify_began = Instant::now();
        let baseline = self.vram_baseline_mib;
        let tolerance = self.policy.vram_tolerance_mib;
        let before_mib = out.vram_before_unload_mib;
        let probe = Arc::clone(&self.vram_probe);
        let (after_mib, within) = tokio::task::spawn_blocking(move || {
            let deadline = Instant::now() + VRAM_SETTLE_TIMEOUT;
            let mut last = probe().map(|r| r.used_mib);
            if remaining_live_residents > 0 {
                if victim_was_alive {
                    while let (Some(used), Some(before)) = (last, before_mib) {
                        if used < before || Instant::now() >= deadline {
                            break;
                        }
                        std::thread::sleep(VRAM_SETTLE_POLL);
                        last = probe().map(|r| r.used_mib);
                    }
                }
                return (last, None);
            }
            while let (Some(used), Some(base)) = (last, baseline) {
                if used <= base.saturating_add(tolerance) {
                    return (Some(used), Some(true));
                }
                if Instant::now() >= deadline {
                    return (Some(used), Some(false));
                }
                std::thread::sleep(VRAM_SETTLE_POLL);
                last = probe().map(|r| r.used_mib);
            }
            let within = match (last, baseline) {
                (Some(used), Some(base)) => Some(used <= base.saturating_add(tolerance)),
                _ => None,
            };
            (last, within)
        })
        .await
        .unwrap_or((None, None));
        out.vram_verify_ms = verify_began.elapsed().as_secs_f64() * 1000.0;
        out.vram_after_unload_mib = after_mib;
        out.vram_within_baseline = within;
        if let (Some(before), Some(after)) = (out.vram_before_unload_mib, out.vram_after_unload_mib)
        {
            out.vram_released_mib = Some(before as i64 - after as i64);
        }
        if within == Some(false) {
            eprintln!(
                "residency: WARNING VRAM after unloading {victim_id} is {:?} MiB (baseline {:?} MiB + tolerance {} MiB)",
                out.vram_after_unload_mib, baseline, tolerance
            );
        }

        let (evicted_allocs, evicted_grant) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == victim_id) {
                slot.phase = SlotPhase::Dormant;
                (
                    std::mem::take(&mut slot.resident_allocs),
                    slot.worker_grant.take(),
                )
            } else {
                (Vec::new(), None)
            }
        };
        let released_alloc_bytes = evicted_allocs
            .iter()
            .map(CommittedAllocation::backed_bytes)
            .fold(0u64, u64::saturating_add);
        drop(evicted_allocs);
        drop(evicted_grant);
        tracing::info!(
            operation = "residency_evict",
            engine = %victim_id,
            slots = remaining_live_residents,
            bytes = released_alloc_bytes,
            outcome = if out.drain_outcome.as_ref().is_some_and(|d| d.forced_kill) {
                "forced_kill"
            } else {
                "drained"
            },
            elapsed_ms = round2(out.drain_and_unload_ms),
            "residency victim drained"
        );
        Ok(out)
    }

    /// Explicitly drains and unloads one resident worker cleanly inside the serialized residency
    /// lock, returning `Ok(true)` for an unloaded resident (or crashed) slot.
    #[cfg(test)]
    pub(crate) async fn unload_engine(&self, target_id: &str) -> Result<bool, String> {
        let _switch_guard = self.switch_lock.lock().await;
        let (victim, remaining_live_residents) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let Some(idx) = inner.slots.iter().position(|s| s.spec.id == target_id) else {
                return Err(format!("unknown managed engine {target_id}"));
            };
            let live_count = inner
                .slots
                .iter()
                .filter(|s| matches!(&s.phase, SlotPhase::Resident(w) if w.is_alive()))
                .count();
            if !matches!(inner.slots[idx].phase, SlotPhase::Resident(_)) {
                return Ok(false);
            }
            let old_phase = std::mem::replace(&mut inner.slots[idx].phase, SlotPhase::Draining);
            let worker = match old_phase {
                SlotPhase::Resident(w) => w,
                _ => unreachable!("checked Resident"),
            };
            let remaining = if worker.is_alive() {
                live_count.saturating_sub(1)
            } else {
                live_count
            };
            let slot = &inner.slots[idx];
            (
                (slot.spec.id.clone(), slot.spec.model_dir.clone(), worker),
                remaining,
            )
        };
        let victim_id = victim.0.clone();
        let victim_dir = victim.1.clone();
        self.drain_victim_phase(
            &victim_id,
            &victim_dir,
            None,
            Some(victim),
            remaining_live_residents,
        )
        .await?;
        Ok(true)
    }

    fn finish_slot_cleanup(
        &self,
        target_id: &str,
        predictive_stage: Option<&PredictiveStageReceipt>,
        wasted_reason: &'static str,
        finish: impl FnOnce(&mut ManagedSlot),
    ) {
        if let Some(stage) = predictive_stage {
            self.record_wasted_stage(target_id, stage, wasted_reason);
        }
        let failed_backing = self
            .retained_backings
            .lock()
            .unwrap_or_else(poison)
            .remove(target_id);
        if let Some(backing) = failed_backing {
            let _ = backing.reclaim_under_pressure();
        }
        let (released_allocs, released_grant) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == target_id) {
                finish(slot);
                (
                    std::mem::take(&mut slot.resident_allocs),
                    slot.worker_grant.take(),
                )
            } else {
                (Vec::new(), None)
            }
        };
        drop(released_allocs);
        drop(released_grant);
    }

    fn finish_failed_load(
        &self,
        target_id: &str,
        error: &str,
        predictive_stage: Option<&PredictiveStageReceipt>,
    ) {
        self.finish_slot_cleanup(target_id, predictive_stage, "target_spawn_failed", |slot| {
            slot.phase = SlotPhase::Failed(error.to_string());
            slot.failed_at = Some(Instant::now());
        });
    }

    fn finish_capacity_rollback(
        &self,
        target_id: &str,
        predictive_stage: Option<&PredictiveStageReceipt>,
    ) {
        self.finish_slot_cleanup(
            target_id,
            predictive_stage,
            "post_load_overshoot_rollback",
            |slot| {
                slot.phase = SlotPhase::Dormant;
                slot.failed_at = None;
            },
        );
    }

    /// Gracefully drains and stops every resident worker synchronously on coordinator shutdown.
    pub(crate) fn stop_all(&self) {
        self.cancel_predictive_stage();
        self.stop_backing_promote();
        let _ = reclaim_all_retained_backings(&self.retained_backings);
        type ShutdownStopBatch = (
            Vec<(String, Arc<LiveWorker>)>,
            Vec<CommittedAllocation>,
            Vec<Arc<IssuedWorkerGrantGuard>>,
        );
        let (residents, allocs, grants): ShutdownStopBatch = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let mut list = Vec::new();
            let mut allocs = Vec::new();
            let mut grants = Vec::new();
            for slot in &mut inner.slots {
                allocs.extend(std::mem::take(&mut slot.resident_allocs));
                if let Some(grant) = slot.worker_grant.take() {
                    grants.push(grant);
                }
                if matches!(slot.phase, SlotPhase::Resident(_)) {
                    let old = std::mem::replace(&mut slot.phase, SlotPhase::Dormant);
                    if let SlotPhase::Resident(worker) = old {
                        list.push((slot.spec.id.clone(), worker));
                    }
                }
            }
            (list, allocs, grants)
        };
        let timeout = Duration::from_secs(self.policy.drain_timeout_secs);
        for (id, worker) in residents {
            let outcome = worker.graceful_stop(timeout);
            eprintln!(
                "residency: shutdown drained {id} (complete={}, observed={}, unwritten={}, forced_kill={}, exit_code={:?})",
                outcome.complete,
                outcome.observed,
                outcome.unwritten,
                outcome.forced_kill,
                outcome.exit_code
            );
        }
        drop(allocs);
        drop(grants);
    }

    async fn cancel_backing_promote_async(&self) {
        let job = self
            .backing_promote
            .lock()
            .unwrap_or_else(poison)
            .active
            .take();
        if let Some(job) = job {
            let _ = tokio::task::spawn_blocking(move || drop(job)).await;
        }
    }

    fn stop_backing_promote(&self) {
        let job = {
            let mut state = self.backing_promote.lock().unwrap_or_else(poison);
            state.stopped = true;
            state.active.take()
        };
        drop(job);
    }

    async fn start_backing_promote(&self, target_id: &str) {
        self.cancel_backing_promote_async().await;
        let pending = {
            let store = self.retained_backings.lock().unwrap_or_else(poison);
            store
                .get(target_id)
                .filter(|b| !b.is_reclaimed() && !b.is_fully_promoted())
                .cloned()
        };
        let Some(backing) = pending else {
            return;
        };
        let mut state = self.backing_promote.lock().unwrap_or_else(poison);
        if state.stopped {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let thread_cancel = Arc::clone(&cancel);
        if let Ok(handle) = std::thread::Builder::new()
            .name("residency-backing-promote".to_string())
            .spawn(move || {
                promote_retained_backings(&[backing], &thread_cancel);
            })
        {
            state.active = Some(BackingPromoteJob {
                cancel,
                handle: Some(handle),
            });
        }
    }
}

#[derive(Default)]
struct BackingPromoteState {
    stopped: bool,
    active: Option<BackingPromoteJob>,
}

struct BackingPromoteJob {
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for BackingPromoteJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn uncapped_verified_host_allows_promotion() -> bool {
    let Ok(host) = HostFacts::read("residency backing promote", "residency") else {
        return false;
    };
    matches!(host.provenance(), Provenance::Verified) && host.cgroup_payload_room().is_none()
}

fn promote_retained_backings(backings: &[Arc<SharedHostWeightBacking>], cancel: &AtomicBool) {
    for backing in backings {
        if cancel.load(Ordering::Acquire) || backing.is_reclaimed() {
            break;
        }
        let mut completed_all = true;
        for shard_index in 0..backing.shard_count() {
            if cancel.load(Ordering::Acquire) || backing.is_reclaimed() {
                completed_all = false;
                break;
            }
            let Some(len) = backing.shard_len(shard_index) else {
                completed_all = false;
                break;
            };
            let extent =
                WeightRegionExtent::new(shard_index, 0, len, LogicalRegionKind::WholeCheckpoint);
            match backing.stage_region(extent, cancel) {
                Ok(outcome) if outcome.aborted_pressure || outcome.canceled => {
                    completed_all = false;
                    break;
                }
                Ok(_) => {}
                Err(_) => {
                    completed_all = false;
                    break;
                }
            }
        }
        if completed_all && !cancel.load(Ordering::Acquire) && !backing.is_reclaimed() {
            backing.mark_fully_promoted();
        }
    }
}

impl Drop for ResidencyManager {
    fn drop(&mut self) {
        self.cancel_predictive_stage();
        self.stop_backing_promote();
        let _ = reclaim_all_retained_backings(&self.retained_backings);
    }
}

#[derive(Default)]
struct RetainedBackingStore {
    next_seq: u64,
    entries: HashMap<String, (u64, Arc<SharedHostWeightBacking>)>,
}

impl RetainedBackingStore {
    fn summary(&self) -> (usize, u64) {
        let bytes = self
            .entries
            .values()
            .map(|(_, b)| b.total_bytes())
            .fold(0u64, u64::saturating_add);
        (self.entries.len(), bytes)
    }

    fn get(&self, id: &str) -> Option<&Arc<SharedHostWeightBacking>> {
        self.entries.get(id).map(|(_, b)| b)
    }

    fn touch_and_get(&mut self, id: &str) -> Option<Arc<SharedHostWeightBacking>> {
        let seq = self.next_seq.saturating_add(1);
        let entry = self.entries.get_mut(id)?;
        self.next_seq = seq;
        entry.0 = seq;
        Some(Arc::clone(&entry.1))
    }

    fn insert(&mut self, id: String, backing: Arc<SharedHostWeightBacking>) {
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        self.entries.insert(id, (seq, backing));
    }

    fn remove(&mut self, id: &str) -> Option<Arc<SharedHostWeightBacking>> {
        self.entries.remove(id).map(|(_, b)| b)
    }

    fn pop_oldest_except(&mut self, keep_id: &str) -> Option<Arc<SharedHostWeightBacking>> {
        let oldest_key = self
            .entries
            .iter()
            .filter(|(k, _)| k.as_str() != keep_id)
            .min_by_key(|(_, (seq, _))| *seq)
            .map(|(k, _)| k.clone())?;
        self.entries.remove(&oldest_key).map(|(_, b)| b)
    }

    fn drain_all(&mut self) -> Vec<Arc<SharedHostWeightBacking>> {
        self.entries.drain().map(|(_, (_, b))| b).collect()
    }
}

fn reclaim_all_retained_backings(backings: &Mutex<RetainedBackingStore>) -> u64 {
    let drained = backings.lock().unwrap_or_else(poison).drain_all();
    let mut reclaimed = 0u64;
    for backing in drained {
        reclaimed = reclaimed.saturating_add(backing.reclaim_under_pressure());
    }
    reclaimed
}

fn ensure_retained_backing(
    backings: &Mutex<RetainedBackingStore>,
    engine_id: &str,
    model_dir: &Path,
    integrated_host: bool,
) -> Result<(Arc<SharedHostWeightBacking>, u64), &'static str> {
    let mut stale_reclaimed = 0u64;
    {
        let mut store = backings.lock().unwrap_or_else(poison);
        if let Some(existing) = store.get(engine_id).cloned() {
            if !existing.is_reclaimed() && existing.verify_unchanged().is_ok() {
                let touched = store.touch_and_get(engine_id).expect("checked");
                return Ok((touched, 0));
            }
            if let Some(removed) = store.remove(engine_id) {
                stale_reclaimed = stale_reclaimed.saturating_add(removed.reclaim_under_pressure());
            }
        }
    }
    let files = local_model_weight_files(model_dir)?;
    if files.is_empty() {
        return Err("no_weight_files");
    }
    let (paths, lens): (Vec<PathBuf>, Vec<u64>) = files.into_iter().unzip();
    let mut evicted_bytes = stale_reclaimed;
    loop {
        let opened = SharedHostWeightBacking::open_admitted(&paths, &lens, integrated_host)
            .map_err(|_| "map_open_failed")?;
        match opened {
            Ok(backing) => {
                let mut store = backings.lock().unwrap_or_else(poison);
                store.insert(engine_id.to_string(), Arc::clone(&backing));
                return Ok((backing, evicted_bytes));
            }
            Err(reason)
                if matches!(
                    reason,
                    "host_spare_insufficient_for_backing"
                        | "host_spare_below_margin"
                        | "cgroup_room_insufficient"
                ) =>
            {
                let oldest = backings
                    .lock()
                    .unwrap_or_else(poison)
                    .pop_oldest_except(engine_id);
                let Some(victim) = oldest else {
                    return Err(reason);
                };
                evicted_bytes = evicted_bytes.saturating_add(victim.reclaim_under_pressure());
            }
            Err(reason) => return Err(reason),
        }
    }
}

fn reconcile_retained_host_backing(
    backings: &Mutex<RetainedBackingStore>,
    target_id: &str,
    target_dir: &Path,
    victim_meta: Option<(String, PathBuf)>,
    victim_action: Option<&'static str>,
) -> HostWeightBackingReceipt {
    reconcile_retained_host_backing_with_host(
        backings,
        target_id,
        target_dir,
        victim_meta,
        victim_action,
        is_integrated_uma_host(),
    )
}

fn reconcile_retained_host_backing_with_host(
    backings: &Mutex<RetainedBackingStore>,
    target_id: &str,
    target_dir: &Path,
    victim_meta: Option<(String, PathBuf)>,
    victim_action: Option<&'static str>,
    integrated_host: bool,
) -> HostWeightBackingReceipt {
    if integrated_host {
        let reclaimed_bytes = reclaim_all_retained_backings(backings);
        return HostWeightBackingReceipt {
            enabled: true,
            backing_class: HostBackingClass::ColdStorageFallback,
            reclaimable: true,
            logical_id_short: None,
            mapped_bytes: 0,
            retained_models: 0,
            retained_bytes: 0,
            reclaimed_bytes,
            regions_staged: 0,
            fallback_reason: Some("integrated_unified_memory_uses_cold_stream"),
        };
    }
    if victim_action == Some("reclaimed") {
        let reclaimed_bytes = reclaim_all_retained_backings(backings);
        if reclaimed_bytes > 0 {
            eprintln!(
                "residency: reclaimed retained shared host-weight backing ({reclaimed_bytes} bytes, reason=pressure_reclaimed)"
            );
        }
        return HostWeightBackingReceipt {
            enabled: true,
            backing_class: HostBackingClass::ColdStorageFallback,
            reclaimable: true,
            logical_id_short: None,
            mapped_bytes: 0,
            retained_models: 0,
            retained_bytes: 0,
            reclaimed_bytes,
            regions_staged: 0,
            fallback_reason: Some("pressure_reclaimed"),
        };
    }

    let mut reclaimed_bytes = 0u64;
    if let Some((victim_id, victim_dir)) = victim_meta
        && victim_action == Some("retained")
        && let Ok((_, evicted)) =
            ensure_retained_backing(backings, &victim_id, &victim_dir, integrated_host)
    {
        reclaimed_bytes = reclaimed_bytes.saturating_add(evicted);
    }

    let target_res = ensure_retained_backing(backings, target_id, target_dir, integrated_host);
    let (retained_models, retained_bytes) = {
        let store = backings.lock().unwrap_or_else(poison);
        store.summary()
    };
    match target_res {
        Ok((backing, evicted)) => HostWeightBackingReceipt {
            enabled: true,
            backing_class: backing.class(),
            reclaimable: true,
            logical_id_short: Some(backing.logical_id().short_hex()),
            mapped_bytes: backing.total_bytes(),
            retained_models,
            retained_bytes,
            reclaimed_bytes: reclaimed_bytes.saturating_add(evicted),
            regions_staged: backing.regions_staged(),
            fallback_reason: None,
        },
        Err(reason) => HostWeightBackingReceipt {
            enabled: true,
            backing_class: HostBackingClass::ColdStorageFallback,
            reclaimable: true,
            logical_id_short: None,
            mapped_bytes: 0,
            retained_models,
            retained_bytes,
            reclaimed_bytes,
            regions_staged: 0,
            fallback_reason: Some(reason),
        },
    }
}

fn poison<T>(error: PoisonError<T>) -> T {
    error.into_inner()
}

fn worker_key(id: &str, seq: u64) -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut first = std::collections::hash_map::RandomState::new().build_hasher();
    first.write(id.as_bytes());
    first.write_u64(seq);
    let mut second = std::collections::hash_map::RandomState::new().build_hasher();
    second.write_u64(std::process::id() as u64);
    second.write_u64(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    format!("{:016x}{:016x}", first.finish(), second.finish())
}

/// The rest of a failed slot's cooldown.
fn cooldown_left(failed_at: Instant) -> Option<Duration> {
    (failed_at + FAILED_COOLDOWN).checked_duration_since(Instant::now())
}

/// `/health`'s `inference` object: the engines by serviceability and the ids of the failed ones.
pub(crate) fn readiness_json(ready: usize, not_serviceable: Vec<String>, other: usize) -> Value {
    json!({"ready": ready, "not_serviceable": not_serviceable, "other": other})
}

/// Builds a standalone single-engine JSON config for a supervised residency worker,
/// preserving the original engine entry verbatim so `LoadIdentity` and every family option
/// (`kv_cache`, `qwen36`, `context_limit`, `slo`, etc.) match across every swap.
fn build_worker_config_json(
    config: &Config,
    engine: &EngineConfig,
    raw_engine: Option<&Value>,
) -> String {
    let entry = match raw_engine {
        Some(raw) => raw.clone(),
        None => {
            let mut obj = json!({
                "id": engine.id,
                "family": engine.family,
                "model_dir": engine.model_dir.display().to_string(),
                "tokenizer_dir": engine.tokenizer_dir.display().to_string(),
            });
            if let Some(model) = &engine.model {
                obj["model"] = json!(model);
            }
            if let Some(limit) = engine.context_limit {
                obj["context_limit"] = json!(limit);
            }
            if let Some(prefix_reuse) = engine.prefix_reuse {
                obj["prefix_reuse"] = json!(prefix_reuse);
            }
            obj
        }
    };
    let mut doc = json!({
        "listen": "127.0.0.1:0",
        "api_key_env": super::DEFAULT_API_KEY_ENV,
        "sample_trace": config.sample_trace,
        "engines": [entry],
    });
    if let Some(prefix_reuse) = config.prefix_reuse {
        doc["prefix_reuse"] = json!(prefix_reuse);
    }
    serde_json::to_string_pretty(&doc).expect("worker config JSON is valid")
}

fn push_tail(tail: &mut Vec<String>, line: String) {
    tail.push(line);
    let overflow = tail.len().saturating_sub(STDERR_TAIL_CAP);
    tail.drain(..overflow);
}

fn parse_drain_outcome_line(line: &str) -> Option<DrainOutcomeRecord> {
    let payload = line.strip_prefix(crate::family::kv_disk::DRAIN_OUTCOME_PREFIX)?;
    let mut record: DrainOutcomeRecord = serde_json::from_str(payload).ok()?;
    record.observed = true;
    Some(record)
}

fn parse_load_profile_line(line: &str) -> Option<LoadProfileRecord> {
    let (_, payload) = line.split_once("fifi: load_profile ")?;
    let value: Value = serde_json::from_str(payload).ok()?;
    if value.get("phase").and_then(Value::as_str) != Some("borrowed_loader") {
        return None;
    }
    serde_json::from_value(value).ok()
}

fn spawn_and_wait_ready(
    spec: &ManagedSpec,
    binary: Option<PathBuf>,
    seq: u64,
    load_timeout: Duration,
    stage_key: Option<&str>,
    worker_grant_env: Option<&str>,
) -> Result<
    (
        LiveWorker,
        Option<WorkerIoReceipt>,
        Option<LoadProfileRecord>,
    ),
    String,
> {
    let exe = match binary {
        Some(path) => path,
        None => std::env::current_exe()
            .map_err(|e| format!("residency worker needs current_exe path: {e}"))?,
    };
    let key = worker_key(&spec.id, seq);
    let config_path = std::env::temp_dir().join(format!(
        "fifi-residency-{}-{}-{seq}.json",
        std::process::id(),
        spec.id
    ));
    std::fs::write(&config_path, &spec.worker_config_json)
        .map_err(|e| format!("residency worker failed to write config: {e}"))?;

    let mut cmd = Command::new(&exe);
    cmd.arg("serve")
        .arg("--config")
        .arg(&config_path)
        .env(super::DEFAULT_API_KEY_ENV, &key)
        .env(super::supervisor::SUPERVISED_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(stage_key) = stage_key {
        cmd.env(HOST_LEDGER_STAGE_KEY_ENV, stage_key);
    }
    if let Some(grant_env) = worker_grant_env {
        cmd.env(HOST_LEDGER_WORKER_GRANT_ENV, grant_env);
        if HostLedger::enabled() {
            cmd.env(HOST_LEDGER_VAR, "1");
        }
    } else {
        cmd.env_remove(HOST_LEDGER_WORKER_GRANT_ENV);
    }
    let child_result = super::supervisor::spawn_with_parent_death_sigterm(cmd);
    let mut child = match child_result {
        Ok(child) => child,
        Err(error) => {
            let _ = std::fs::remove_file(&config_path);
            return Err(format!(
                "residency worker {} failed to spawn: {error}",
                spec.id
            ));
        }
    };

    let stdout = child.stdout.take().expect("stdout piped");
    let stderr = child.stderr.take().expect("stderr piped");
    let (addr_tx, addr_rx) = std::sync::mpsc::channel::<String>();
    let stderr_tail = Arc::new(Mutex::new(Vec::<String>::new()));
    let drain_outcome = Arc::new(Mutex::new(None::<DrainOutcomeRecord>));
    let load_profile = Arc::new(Mutex::new(None::<LoadProfileRecord>));

    let out_tail = Arc::clone(&stderr_tail);
    let out_id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("residency-{}-stdout", spec.id))
        .spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(addr) = line.strip_prefix(LISTEN_PREFIX) {
                    let _ = addr_tx.send(addr.trim().to_string());
                } else {
                    let mut tail = out_tail.lock().unwrap_or_else(poison);
                    push_tail(&mut tail, format!("[{out_id}] {line}"));
                }
            }
            let _ = addr_tx.send(String::new());
        })
        .map_err(|e| format!("residency stdout reader failed: {e}"))?;

    let err_tail = Arc::clone(&stderr_tail);
    let err_drain = Arc::clone(&drain_outcome);
    let err_profile = Arc::clone(&load_profile);
    let err_id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("residency-{}-stderr", spec.id))
        .spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(parsed) = parse_drain_outcome_line(&line) {
                    *err_drain.lock().unwrap_or_else(poison) = Some(parsed);
                }
                if let Some(parsed) = parse_load_profile_line(&line) {
                    *err_profile.lock().unwrap_or_else(poison) = Some(parsed);
                }
                eprintln!("[worker:{err_id}] {line}");
                let mut tail = err_tail.lock().unwrap_or_else(poison);
                push_tail(&mut tail, line);
            }
        })
        .map_err(|e| format!("residency stderr reader failed: {e}"))?;

    let deadline = Instant::now() + load_timeout;
    let addr = match addr_rx.recv_timeout(load_timeout) {
        Ok(addr) if !addr.is_empty() => addr,
        _ => {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(&config_path);
            let msg = last_tail(&stderr_tail);
            return Err(format!(
                "residency worker {} did not bind a listening address: {msg}",
                spec.id
            ));
        }
    };

    let url = format!("http://{addr}/v1/engines");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(5)))
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .into();

    let mut context_limit = spec.context_limit;
    let mut model = spec.model.clone();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let _ = std::fs::remove_file(&config_path);
            let msg = last_tail(&stderr_tail);
            return Err(format!(
                "residency worker {} exited before ready ({status}): {msg}",
                spec.id
            ));
        }
        if let Ok(resp) = agent
            .get(&url)
            .header("authorization", format!("Bearer {key}"))
            .call()
            && let Ok(body) = serde_json::from_reader::<_, Value>(resp.into_body().into_reader())
            && let Some(engine) = body["engines"][0].as_object()
        {
            if let Some(ctx) = engine.get("context_limit").and_then(Value::as_u64) {
                context_limit = Some(ctx as u32);
            }
            if let Some(m) = engine.get("model").and_then(Value::as_str)
                && !m.is_empty()
            {
                model = m.to_string();
            }
            match engine.get("state").and_then(Value::as_str) {
                Some("ready") | Some("busy") => {
                    let worker_io = probe_worker_io_and_rss(child.id());
                    let captured_profile = load_profile.lock().unwrap_or_else(poison).clone();
                    return Ok((
                        LiveWorker {
                            id: spec.id.clone(),
                            model,
                            addr,
                            key,
                            context_limit,
                            instance_id: engine
                                .get("instance_id")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                            degradation: engine
                                .get("degradation")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                            accounting: engine
                                .get("accounting")
                                .and_then(|value| serde_json::from_value(value.clone()).ok()),
                            process: Mutex::new(Some(WorkerProcess::resident(child))),
                            config_path,
                            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
                            paired_receipt: None,
                            drain_outcome,
                        },
                        worker_io,
                        captured_profile,
                    ));
                }
                Some("error") | Some("failed") | Some("native-failed") | Some("stopped") => {
                    let detail = engine
                        .get("error")
                        .and_then(Value::as_object)
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| last_tail(&stderr_tail));
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = std::fs::remove_file(&config_path);
                    return Err(format!(
                        "residency worker {} failed to load: {detail}",
                        spec.id
                    ));
                }
                _ => {}
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(&config_path);
            return Err(format!(
                "residency worker {} timed out after {}s waiting for ready",
                spec.id,
                load_timeout.as_secs()
            ));
        }
        std::thread::sleep(READY_POLL_INTERVAL);
    }
}

fn last_tail(tail: &Mutex<Vec<String>>) -> String {
    tail.lock()
        .unwrap_or_else(poison)
        .last()
        .cloned()
        .unwrap_or_else(|| "no output".to_string())
}

/// The `nvidia-smi` arguments that select the card a worker of this process gets: the first entry
/// of `CUDA_VISIBLE_DEVICES`, an index or a UUID, or the first card when it is unset. `None` when
/// it hides every card. CUDA may number the cards of one host in another order than `nvidia-smi`,
/// so only a UUID names the same card to both.
fn first_visible_card(visible: Option<&str>) -> Option<Vec<&str>> {
    let Some(visible) = visible else {
        return Some(Vec::new());
    };
    let card = visible.split(',').next().unwrap_or_default().trim();
    (!card.is_empty() && !card.starts_with('-')).then(|| vec!["-i", card])
}

/// One `--query-gpu` line of the card a worker gets. Never opens a CUDA context in the coordinator.
fn query_worker_gpu(fields: &str, format: &str) -> Option<String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let out = Command::new("nvidia-smi")
        .args(first_visible_card(visible.as_deref())?)
        .args([
            format!("--query-gpu={fields}"),
            format!("--format={format}"),
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.lines().next()?.trim().to_owned())
}

/// Safe subprocess VRAM probe of the card a worker gets.
pub(crate) fn probe_gpu_vram_mib() -> Option<VramReading> {
    parse_vram_csv_line(&query_worker_gpu(
        "memory.used,memory.total",
        "csv,noheader,nounits",
    )?)
}

fn parse_vram_csv_line(line: &str) -> Option<VramReading> {
    let mut parts = line.split(',').map(str::trim);
    let used_mib = parts.next()?.parse::<u64>().ok()?;
    let total_mib = parts.next()?.parse::<u64>().ok()?;
    Some(VramReading {
        used_mib,
        total_mib,
    })
}

/// Queries the canonical shared physical device key (normalized PCI bus ID on CUDA, or
/// `"unified"` on UMA hosts) without initializing a GPU runtime context.
pub(super) fn probe_gpu_device_key(backend_domain: PhysicalBackendDomain) -> String {
    if backend_domain == PhysicalBackendDomain::UnifiedMemory {
        return "unified".to_owned();
    }
    let bus_id = query_worker_gpu("pci.bus_id", "csv,noheader");
    canonical_gpu_device_key(bus_id.as_deref(), 0)
}

/// Strict domain-aware physical admission check before spawning an additional co-resident
/// worker. Explicitly branches on [`PhysicalBackendDomain`], failing closed on unified-memory
/// architectures (Apple Silicon / Jetson UMA) until unified co-resident probing is qualified, and
/// checking loader-derived device + host demand under live physical + reservation budgets on
/// discrete GPUs.
fn check_co_resident_physical_admission_with_budget(
    target_id: &str,
    engine: &EngineConfig,
    reading: Option<VramReading>,
    backend_domain: PhysicalBackendDomain,
    host_avail_mib: Option<u64>,
    outstanding_device_bytes: u64,
    ledger_headroom_bytes: Option<u64>,
) -> Result<RuntimeMemoryDemand, String> {
    if backend_domain == PhysicalBackendDomain::UnifiedMemory {
        return Err(format!(
            "memory_plan: co-resident admission refused for {target_id}: unified shared-memory co-resident probing and qualification are not yet supported (host RAM and accelerator share PhysicalMemoryDomain::UnifiedMemory; keep max_resident=1)"
        ));
    }
    let Some(vram) = reading else {
        return Err(format!(
            "memory_plan: co-resident admission refused for {target_id}: physical GPU VRAM telemetry is unavailable"
        ));
    };
    let free_mib = vram.total_mib.saturating_sub(vram.used_mib);
    let free_bytes = free_mib.saturating_mul(MIB_BYTES);
    let raw_effective_bytes = free_bytes.saturating_sub(outstanding_device_bytes);
    let effective_free_bytes = match ledger_headroom_bytes {
        Some(avail) => raw_effective_bytes.min(avail),
        None => raw_effective_bytes,
    };
    let effective_free_mib = effective_free_bytes / MIB_BYTES;
    let effective_budget_mib = effective_free_bytes / MIB_BYTES;
    let budget = admission::PhysicalAdmissionBudget {
        free_device_bytes: Some(effective_free_bytes.saturating_add(outstanding_device_bytes)),
        outstanding_device_reservations_bytes: outstanding_device_bytes,
        host_available_bytes: host_avail_mib.map(|m| m.saturating_mul(MIB_BYTES)),
        topology: crate::family::step::expert_placement::PlacementTopology::Discrete,
    };
    let demand = match admission::plan_runtime_memory_demand_for_budget(engine, budget) {
        Ok(demand) => demand,
        Err(budget_err) => {
            if let Ok(baseline) = admission::plan_runtime_memory_demand(engine) {
                let req = baseline.required_mib();
                if effective_free_mib < req {
                    return Err(format!(
                        "memory_plan: co-resident admission refused for {target_id}: requires at least {req} MiB free VRAM ({}; {budget_err}), GPU has {free_mib} MiB free ({}/{} MiB used), aggregate ledger headroom {effective_budget_mib} MiB",
                        baseline.describe_breakdown(),
                        vram.used_mib,
                        vram.total_mib
                    ));
                }
            }
            return Err(budget_err);
        }
    };
    let required_mib = demand.required_mib();
    if effective_free_mib < required_mib {
        return Err(format!(
            "memory_plan: co-resident admission refused for {target_id}: requires at least {required_mib} MiB free VRAM ({}), GPU has {free_mib} MiB free ({}/{} MiB used), aggregate ledger headroom {effective_budget_mib} MiB",
            demand.describe_breakdown(),
            vram.used_mib,
            vram.total_mib
        ));
    }
    let host_required_mib = demand.required_host_mib();
    if let Some(avail_mib) = host_avail_mib
        && host_required_mib > 0
        && avail_mib < host_required_mib
    {
        return Err(format!(
            "memory_plan: co-resident admission refused for {target_id}: requires {host_required_mib} MiB host RAM for pinned/spilled weights and staging ({}), only {avail_mib} MiB host headroom remains",
            demand.describe_breakdown(),
        ));
    }
    Ok(demand)
}

#[cfg(test)]
fn check_co_resident_physical_admission_for_domain(
    target_id: &str,
    engine: &EngineConfig,
    reading: Option<VramReading>,
    backend_domain: PhysicalBackendDomain,
    host_avail_mib: Option<u64>,
) -> Result<RuntimeMemoryDemand, String> {
    check_co_resident_physical_admission_with_budget(
        target_id,
        engine,
        reading,
        backend_domain,
        host_avail_mib,
        0,
        None,
    )
}

#[cfg(test)]
fn check_co_resident_physical_admission(
    target_id: &str,
    engine: &EngineConfig,
    reading: Option<VramReading>,
) -> Result<RuntimeMemoryDemand, String> {
    check_co_resident_physical_admission_for_domain(
        target_id,
        engine,
        reading,
        PhysicalBackendDomain::DiscreteGpu,
        None,
    )
}

/// The ledger clamps `occupied` and `live` to the backed figure. A caller that leans on that hides
/// its own accounting, so the order is checked before the commitment instead.
#[allow(
    dead_code,
    reason = "the authoritative worker-report seam; consumed once the engine row carries it"
)]
fn validate_commit_order(backed: u64, occupied: u64, live: u64) -> Result<(), String> {
    if occupied > backed || live > occupied {
        return Err(format!(
            "memory_plan: KV reconciliation refused: backed {backed} B, occupied {occupied} B, live {live} B must satisfy backed >= occupied >= live"
        ));
    }
    Ok(())
}

/// Shrinks a provisional component reservation to the credit the authoritative decision says must
/// stay, returning the excess to the domain exactly once.
///
/// `retained_credit_bytes` is what the authoritative allocation owner reports the reservation must
/// still cover: the VMM-rounded backing plus any outstanding commitment that is not backed yet. A
/// caller that releases against the backing alone can strand an outstanding promise, so the
/// retained figure is the caller's to compute and this function never lowers it.
///
/// Nothing here decides a representation: a caller without an authoritative decision keeps its
/// whole reservation. Zero retained credit cancels outright rather than committing zero bytes, and
/// an excess equal to the whole reservation cancels the reservation itself rather than leaving an
/// active zero-byte parent.
#[allow(
    dead_code,
    reason = "the bounded reconciliation fixture consumes it; the production caller arrives when               the parent binds a reservation identity to a worker report"
)]
fn release_resolved_excess(
    reservation: LedgerReservation,
    retained_credit_bytes: u64,
) -> Option<LedgerReservation> {
    let reserved = reservation.reserved_bytes();
    if retained_credit_bytes >= reserved {
        // At or above the plan: nothing is released here, and the commitment's own headroom check
        // decides whether the extra may be taken.
        return Some(reservation);
    }
    if retained_credit_bytes == 0 {
        reservation.cancel();
        return None;
    }
    let excess = reserved - retained_credit_bytes;
    let mut kept = reservation;
    match kept.split(excess) {
        Ok(released) => {
            released.cancel();
            Some(kept)
        }
        Err(err) => {
            // Nothing was released, so the whole reservation is still the caller's to settle.
            tracing::warn!(
                operation = "kv_reconciliation",
                excess = excess,
                reason = err.reason,
                outcome = "release_refused",
                "the excess of a resolved reservation could not be split off"
            );
            Some(kept)
        }
    }
}

/// Reconciles pre-spawn component [`LedgerReservation`] handles against the measured post-load
/// child VRAM delta inside the serialized admission lock, preventing double-charging of already
/// live slots while preserving category attribution.
///
/// When `fail_closed_overshoot` is set, an unbudgeted post-load overshoot that exceeds remaining
/// [`ResourceLedger`] domain headroom fails closed without committing partial allocations so the
/// caller can roll back reservations and terminate the worker cleanly.
#[allow(clippy::too_many_arguments)]
fn reconcile_device_reservations(
    ledger: &Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    dev_domain: PhysicalMemoryDomain,
    mut reservations: Vec<(ResourceCategory, LedgerReservation)>,
    measured_delta_bytes: Option<u64>,
    target_id: &str,
    fail_closed_overshoot: bool,
    worker_grant: Option<&IssuedWorkerGrantGuard>,
) -> Result<Vec<CommittedAllocation>, String> {
    if ledger.domain_capacity(dev_domain) == 0 {
        reservations.clear();
        return Ok(Vec::new());
    }
    if reservations.is_empty() {
        return match measured_delta_bytes {
            Some(bytes) if bytes > 0 => {
                if fail_closed_overshoot {
                    let alloc = match worker_grant {
                        Some(grant) => grant.record_committed_under_grant(
                            owner,
                            dev_domain,
                            ResourceCategory::DenseWeights,
                            bytes,
                            true,
                        ),
                        None => ledger
                            .try_reserve(owner, dev_domain, ResourceCategory::DenseWeights, bytes)
                            .map(LedgerReservation::commit),
                    }
                    .map_err(|err| {
                        format!(
                            "memory_plan: post-load VRAM overshoot rollback for {target_id}: measured delta {} MiB exceeds planned 0 MiB and exceeds ResourceLedger headroom ({}; requested {} B, {} B available)",
                            bytes / MIB_BYTES,
                            err.reason,
                            err.requested_bytes,
                            err.available_bytes,
                        )
                    })?;
                    Ok(vec![alloc])
                } else {
                    let alloc = match worker_grant {
                        Some(grant) => grant
                            .record_committed_under_grant(
                                owner,
                                dev_domain,
                                ResourceCategory::DenseWeights,
                                bytes,
                                false,
                            )
                            .unwrap_or_else(|_| {
                                ledger.record_committed(
                                    owner,
                                    dev_domain,
                                    ResourceCategory::DenseWeights,
                                    bytes,
                                )
                            }),
                        None => ledger.record_committed(
                            owner,
                            dev_domain,
                            ResourceCategory::DenseWeights,
                            bytes,
                        ),
                    };
                    Ok(vec![alloc])
                }
            }
            _ => Ok(Vec::new()),
        };
    }
    let Some(actual_delta) = measured_delta_bytes else {
        // Post-load probe momentarily failed after admission succeeded: retain full planned
        // commitments so live VRAM never drops below planned reservation.
        return Ok(reservations
            .into_iter()
            .map(|(_, res)| res.commit())
            .collect());
    };
    if actual_delta == 0 {
        reservations.clear();
        return Ok(Vec::new());
    }

    let planned_total: u64 = reservations
        .iter()
        .map(|(_, r)| r.reserved_bytes())
        .fold(0u64, u64::saturating_add);
    let commit_or_reconcile =
        |cat: ResourceCategory,
         res: LedgerReservation,
         portion: u64,
         committed: &mut Vec<CommittedAllocation>| {
            let attempt = match worker_grant {
                Some(grant) => grant.commit_reservation_bytes(res, portion, portion, portion),
                None => res.commit_bytes(portion, portion, portion),
            };
            match attempt {
                Ok(alloc) => committed.push(alloc),
                Err((res, err)) => {
                    tracing::warn!(
                        operation = "co_resident_admission",
                        engine = target_id,
                        bytes = portion,
                        reason = err.reason,
                        outcome = "commit_fallback",
                        "post-load VRAM reconciliation fallback applied directly to owner"
                    );
                    res.cancel();
                    committed.push(ledger.record_committed(owner, dev_domain, cat, portion));
                }
            }
        };

    let mut committed = Vec::with_capacity(reservations.len());
    if actual_delta <= planned_total {
        let mut remaining = actual_delta;
        for (cat, res) in reservations {
            if remaining == 0 {
                res.cancel();
                continue;
            }
            let portion = remaining.min(res.reserved_bytes());
            remaining = remaining.saturating_sub(portion);
            commit_or_reconcile(cat, res, portion, &mut committed);
        }
        return Ok(committed);
    }

    let overshoot = actual_delta - planned_total;
    let last_idx = reservations.len() - 1;
    let weights_idx = reservations
        .iter()
        .position(|(cat, _)| *cat == ResourceCategory::DenseWeights)
        .unwrap_or(last_idx);
    if fail_closed_overshoot {
        let (_w_cat, w_res) = reservations.swap_remove(weights_idx);
        let w_portion = w_res.reserved_bytes().saturating_add(overshoot);
        let attempt = match worker_grant {
            Some(grant) => grant.commit_reservation_bytes(w_res, w_portion, w_portion, w_portion),
            None => w_res.commit_bytes(w_portion, w_portion, w_portion),
        };
        match attempt {
            Ok(alloc) => {
                committed.push(alloc);
                for (_cat, res) in reservations {
                    committed.push(res.commit());
                }
                return Ok(committed);
            }
            Err((w_res, err)) => {
                drop(w_res);
                drop(reservations);
                return Err(format!(
                    "memory_plan: post-load VRAM overshoot rollback for {target_id}: measured delta {} MiB exceeds planned {} MiB (+{} MiB overshoot) and exceeds ResourceLedger headroom ({}; requested {} B, {} B available)",
                    actual_delta / MIB_BYTES,
                    planned_total / MIB_BYTES,
                    overshoot.div_ceil(MIB_BYTES),
                    err.reason,
                    err.requested_bytes,
                    err.available_bytes,
                ));
            }
        }
    }
    for (idx, (cat, res)) in reservations.into_iter().enumerate() {
        let portion = if idx == weights_idx {
            res.reserved_bytes().saturating_add(overshoot)
        } else {
            res.reserved_bytes()
        };
        commit_or_reconcile(cat, res, portion, &mut committed);
    }
    Ok(committed)
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) mod paired;
    use super::*;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use axum::http::StatusCode;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn the_probes_ask_for_the_card_a_worker_gets() {
        assert_eq!(first_visible_card(None), Some(vec![]));
        assert_eq!(first_visible_card(Some("2,0")), Some(vec!["-i", "2"]));
        assert_eq!(
            first_visible_card(Some(" GPU-282e266a , GPU-704fef60")),
            Some(vec!["-i", "GPU-282e266a"])
        );
        for hidden in ["", " ", "-1", ",1"] {
            assert_eq!(first_visible_card(Some(hidden)), None, "{hidden:?}");
        }
    }

    #[test]
    fn parses_vram_csv_and_drain_outcome_lines() {
        assert_eq!(
            parse_vram_csv_line("1665, 24576"),
            Some(VramReading {
                used_mib: 1665,
                total_mib: 24576
            })
        );
        assert_eq!(parse_vram_csv_line("not, numbers"), None);

        let line = format!(
            "{}{}",
            crate::family::kv_disk::DRAIN_OUTCOME_PREFIX,
            r#"{"label":"qwen36","complete":true,"persisted_entries":2,"persisted_bytes":1048576,"disk_entries":2,"unwritten":0,"dropped":0,"paused":false,"timed_out":false,"hurried":false,"failed":0,"elapsed_ms":145}"#
        );
        let parsed = parse_drain_outcome_line(&line).expect("parse drain outcome");
        assert!(parsed.observed);
        assert!(parsed.complete);
        assert_eq!(parsed.label, "qwen36");
        assert_eq!(parsed.persisted_entries, 2);
        assert_eq!(parsed.persisted_bytes, 1_048_576);
        assert_eq!(parsed.unwritten, 0);
        assert_eq!(parsed.elapsed_ms, 145);
        assert!(parse_drain_outcome_line("unrelated stderr line").is_none());

        let profile_line = r#"[worker:qwen36] fifi: load_profile {"phase":"borrowed_loader","read_threads":4,"total_tensors":410,"native_tensors":398,"native_bytes":19327352832,"native_chunks":612,"native_drains":1,"scan_ms":0.0,"ring_init_ms":1.2,"alloc_ms":42.5,"read_ms":7200.1,"wait_ms":15.3,"h2d_ms":750.4,"drain_ms":4.8,"raw_and_other_ms":12.0,"total_ms":8026.3}"#;
        let profile = parse_load_profile_line(profile_line).expect("parse load profile");
        assert_eq!(profile.native_bytes, 19_327_352_832);
        assert_eq!(profile.native_tensors, 398);
        assert_eq!(profile.native_chunks, 612);
        assert_eq!(profile.h2d_ms, 750.4);
        assert!(parse_load_profile_line("unrelated line").is_none());
    }

    #[test]
    fn the_engine_prefix_key_reaches_the_worker_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("residency.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "prefix_reuse": true,
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 30,
                "load_timeout_secs": 60,
                "initial_engine": "alpha",
                "vram_tolerance_mib": 128
              },
              "engines": [
                {
                  "id": "alpha",
                  "family": "fake",
                  "model": "model-alpha",
                  "model_dir": "/tmp/a",
                  "tokenizer_dir": "/tmp/t",
                  "context_limit": 2048
                },
                {
                  "id": "beta",
                  "family": "fake",
                  "model": "model-beta",
                  "model_dir": "/tmp/b",
                  "tokenizer_dir": "/tmp/t",
                  "context_limit": 4096,
                  "prefix_reuse": false
                }
              ]
            }"#,
        )
        .expect("write config");
        let config = Config::from_file(&cfg_path).expect("valid residency config");
        assert_eq!(config.engines[0].prefix_reuse, None);
        assert_eq!(config.engines[1].prefix_reuse, Some(false));
        // The shipped path copies the raw entry; the rebuilt path must keep the key too.
        for raw in [config.raw_engines.get(1), None] {
            let worker_json = build_worker_config_json(&config, &config.engines[1], raw);
            let parsed: Value = serde_json::from_str(&worker_json).expect("worker json");
            assert_eq!(parsed["prefix_reuse"], true, "the file flag still travels");
            assert_eq!(parsed["engines"][0]["prefix_reuse"], false);
        }
        let rebuilt = build_worker_config_json(&config, &config.engines[0], None);
        let parsed: Value = serde_json::from_str(&rebuilt).expect("worker json");
        assert!(parsed["engines"][0].get("prefix_reuse").is_none());
    }

    #[test]
    fn config_rejects_invalid_residency_and_preserves_raw_engine_options() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("residency.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "prefix_reuse": true,
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 30,
                "load_timeout_secs": 60,
                "initial_engine": "alpha",
                "vram_tolerance_mib": 128
              },
              "engines": [
                {
                  "id": "alpha",
                  "family": "fake",
                  "model": "model-alpha",
                  "model_dir": "/tmp/a",
                  "tokenizer_dir": "/tmp/t",
                  "context_limit": 2048
                },
                {
                  "id": "beta",
                  "family": "fake",
                  "model": "model-beta",
                  "model_dir": "/tmp/b",
                  "tokenizer_dir": "/tmp/t",
                  "context_limit": 4096
                }
              ]
            }"#,
        )
        .expect("write config");
        let config = Config::from_file(&cfg_path).expect("valid residency config");
        assert_eq!(config.raw_engines.len(), 2);
        let worker_json =
            build_worker_config_json(&config, &config.engines[1], config.raw_engines.get(1));
        let parsed: Value = serde_json::from_str(&worker_json).expect("worker json");
        assert_eq!(parsed["listen"], "127.0.0.1:0");
        assert_eq!(parsed["prefix_reuse"], true);
        assert!(parsed.get("residency").is_none());
        assert_eq!(parsed["engines"][0]["id"], "beta");
        assert_eq!(parsed["engines"][0]["context_limit"], 4096);

        let bad_path = dir.path().join("bad.json");
        std::fs::write(
            &bad_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 2 },
              "engines": [
                {"id": "alpha", "family": "fake", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write bad config");
        let err = Config::from_file(&bad_path).expect_err("max_resident=2 refused");
        assert!(err.to_string().contains("max_resident must be 1"), "{err}");
    }

    /// A resident whose worker process ended on its own (its engine failed natively and the
    /// supervised worker exited) is reported failed until a request replaces it, instead of
    /// `ready` from the slot phase alone.
    #[test]
    fn a_resident_whose_worker_ended_is_reported_failed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 1 },
              "engines": [
                {"id": "a", "family": "fake", "model": "a", "model_dir": "/tmp/a",
                 "tokenizer_dir": "/tmp/t", "context_limit": 1024}
              ]
            }"#,
        )
        .expect("write the coordinator config");
        let config = Config::from_file(&cfg_path).expect("load the coordinator config");
        let policy = config.residency.clone().expect("residency policy");
        let manager = ResidencyManager::from_config_with(&config, policy, None, Arc::new(|| None))
            .expect("create the residency manager");
        let mut child = Command::new("sh")
            .args(["-c", "exit 3"])
            .spawn()
            .expect("start the stand-in worker");
        let deadline = Instant::now() + Duration::from_secs(10);
        while child.try_wait().expect("try_wait").is_none() {
            assert!(
                Instant::now() < deadline,
                "the stand-in worker did not exit"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let worker = LiveWorker {
            id: "a".to_string(),
            model: "a".to_string(),
            addr: "127.0.0.1:9".to_string(),
            key: String::new(),
            context_limit: None,
            instance_id: None,
            degradation: None,
            accounting: None,
            process: Mutex::new(Some(WorkerProcess::resident(child))),
            config_path: PathBuf::new(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            paired_receipt: None,
            drain_outcome: Arc::new(Mutex::new(None)),
        };
        manager.inner.lock().unwrap_or_else(poison).slots[0].phase =
            SlotPhase::Resident(Arc::new(worker));

        let (rows, summary) = manager.snapshot();

        assert_eq!(
            (rows[0].state, rows[0].residency_state, rows[0].resident),
            ("error", "failed", false)
        );
        assert!(
            rows[0]
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("the worker process ended"),
            "{}",
            rows[0].error.as_deref().unwrap_or_default()
        );
        assert_eq!(summary.resident_engine, None);
    }

    fn python3_available() -> bool {
        Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    }

    /// A load that fails leaves the slot in its cooldown: the next request gets the same
    /// failure with `Retry-After`, and no second worker starts before the cooldown is over.
    #[tokio::test]
    async fn a_failed_load_is_not_repeated_inside_its_cooldown() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("exits-at-once.sh");
        std::fs::write(&script, "#!/bin/sh\nexit 3\n").expect("write failing worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );
        let cfg_path = dir.path().join("failing.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 1,
                "load_timeout_secs": 15,
                "vram_tolerance_mib": 100
              },
              "engines": [
                {"id": "failing", "family": "fake", "model": "failing", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe: VramProbeFn = Arc::new(|| {
            Some(VramReading {
                used_mib: 1000,
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );

        let first = manager
            .ensure_resident("failing")
            .await
            .err()
            .expect("the worker prints nothing and exits");
        assert!(
            first.message.contains("did not bind a listening address"),
            "{}",
            first.message
        );
        let retry_after = first
            .retry_after_secs
            .expect("a failed load asks for a retry later");

        let second = manager
            .ensure_resident("failing")
            .await
            .err()
            .expect("inside the cooldown");
        assert_eq!(second.message, first.message);
        assert!(second.retry_after_secs.unwrap() <= retry_after);

        let (rows, summary) = manager.snapshot();
        assert_eq!(summary.total_switches, 0);
        let row = rows.iter().find(|r| r.id == "failing").unwrap();
        assert_eq!((row.state, row.residency_state), ("error", "failed"));
        assert_eq!(
            manager.readiness(),
            json!({"ready": 0, "not_serviceable": ["failing"], "other": 0})
        );
    }

    /// Real child-process swap test: two mock workers stand in for Qwen3.6 and Inkling-2.
    /// Verifies exclusive residency, SIGTERM graceful drain + DrainOutcome inspection,
    /// VRAM baseline verification across 3 swaps (A -> B -> A -> B), and /v1/engines telemetry.
    /// The managed rows name the resident worker's own instance identity exactly when the
    /// front's switch is on; `swaps_supervised_workers_name_their_instances_with_the_switch_on`
    /// runs it again with the switch on.
    #[tokio::test]
    async fn swaps_supervised_workers_with_drain_outcome_and_vram_verification() {
        if !python3_available() {
            eprintln!(
                "SKIPPED swaps_supervised_workers_with_drain_outcome_and_vram_verification: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let vram_state = Arc::new(AtomicU64::new(1500));
        let drain_counter = Arc::new(AtomicUsize::new(0));

        // Spawn two real loopback fake Axum servers whose keys are passed via worker env.
        // Our mock worker script validates the worker key file and emits a structured
        // `fifi: drain_outcome` line when it receives SIGTERM!
        let on = crate::family::engine_identity::EngineIdentity::Enabled.on();
        let script = dir.path().join("mock-worker.sh");
        let instances = dir.path().join("mock-worker.sh.instances");
        let log_dir = dir.path().join("worker-events");
        std::fs::create_dir_all(&log_dir).expect("log dir");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, os, secrets, signal, socketserver, sys, threading

cfg_path = sys.argv[3]
cfg = json.load(open(cfg_path))
eng = cfg["engines"][0]
eid = eng["id"]
model = eng.get("model", eid)
key = os.environ["ENGINESRV_API_KEY"]
instance = secrets.token_hex(16)
open(os.path.abspath(sys.argv[0]) + ".instances", "a").write(f"{{eid}} {{instance}}\n")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        if self.path == "/v1/engines":
            body = json.dumps({{"engines": [{{"id": eid, "model": model, "state": "ready", "context_limit": eng.get("context_limit", 1024), "instance_id": instance}}]}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        n = int(self.headers.get("content-length", "0"))
        _ = self.rfile.read(n)
        body = json.dumps({{"choices": [{{"message": {{"content": f"reply-from-{{eid}}"}}}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    sys.stderr.write('{prefix}' + json.dumps({{
        "label": eid,
        "complete": True,
        "persisted_entries": 1,
        "persisted_bytes": 4096,
        "disk_entries": 1,
        "unwritten": 0,
        "dropped": 0,
        "paused": False,
        "timed_out": False,
        "hurried": False,
        "failed": 0,
        "elapsed_ms": 12
    }}) + '\n')
    sys.stderr.flush()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                prefix = crate::family::kv_disk::DRAIN_OUTCOME_PREFIX
            ),
        )
        .expect("write mock worker");
        let chmod = Command::new("chmod")
            .arg("+x")
            .arg(&script)
            .status()
            .expect("chmod");
        assert!(chmod.success());

        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 15,
                "load_timeout_secs": 30,
                "vram_tolerance_mib": 128
              },
              "engines": [
                {"id": "qwen36", "family": "fake", "model": "qwen36", "model_dir": "/tmp/q", "tokenizer_dir": "/tmp/t", "context_limit": 8192},
                {"id": "inkling2", "family": "fake", "model": "inkling2", "model_dir": "/tmp/i", "tokenizer_dir": "/tmp/t", "context_limit": 8192}
              ]
            }"#,
        )
        .expect("write coord cfg");
        let config = Config::from_file(&cfg_path).expect("load coord cfg");
        let policy = config.residency.clone().expect("residency policy");
        let vram_ref = Arc::clone(&vram_state);
        let probe: VramProbeFn = Arc::new(move || {
            Some(VramReading {
                used_mib: vram_ref.load(Ordering::SeqCst),
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script.clone()), probe)
                .expect("create residency manager"),
        );
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![]).with_residency(Arc::clone(&manager)));
        let app = router(Arc::clone(&state));

        // 1. Both models listed while dormant; /ready is 200.
        let (st, _, _) = testkit::send(&app, testkit::get("/ready", None)).await;
        assert_eq!(st, StatusCode::OK);
        let (st, _, bytes) =
            testkit::send(&app, testkit::get("/v1/models", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let models: Value = serde_json::from_slice(&bytes).expect("models json");
        assert_eq!(models["data"].as_array().expect("data array").len(), 2);

        // 2. Drive 3 switches: dormant->qwen36, qwen36->inkling2, inkling2->qwen36, qwen36->inkling2.
        let mut resident_ids: Vec<(String, String)> = Vec::new();
        for (model, expected) in [
            ("qwen36", "reply-from-qwen36"),
            ("inkling2", "reply-from-inkling2"),
            ("qwen36", "reply-from-qwen36"),
            ("inkling2", "reply-from-inkling2"),
        ] {
            let body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}]
            });
            let (status, _, bytes) =
                testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "body={}",
                String::from_utf8_lossy(&bytes)
            );
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains(expected), "{text}");
            drain_counter.fetch_add(1, Ordering::Relaxed);
            let (_, _, bytes) =
                testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
            let engines: Value = serde_json::from_slice(&bytes).expect("engines json");
            let row = engines["engines"]
                .as_array()
                .expect("engine rows")
                .iter()
                .find(|row| row["id"] == json!(model))
                .unwrap_or_else(|| panic!("no row for {model}: {engines}"));
            // The newest line is the worker this switch started: the manager starts it after
            // the previous one drained.
            let started = std::fs::read_to_string(&instances).expect("the workers' instance lines");
            let (eid, instance) = started
                .lines()
                .next_back()
                .and_then(|line| line.split_once(' '))
                .unwrap_or_else(|| panic!("{started}"));
            assert_eq!(eid, model, "{started}");
            if on {
                assert_eq!(
                    row.get("instance_id").and_then(Value::as_str),
                    Some(instance),
                    "{row}"
                );
            } else {
                assert!(row.get("instance_id").is_none(), "{row}");
            }
            resident_ids.push((model.to_string(), instance.to_string()));
        }
        // A later start of one configured id gets another: the first and the third switch both
        // load qwen36.
        assert_eq!(resident_ids.len(), 4);
        assert_eq!(resident_ids[0].0, "qwen36");
        assert_eq!(resident_ids[2].0, "qwen36");
        assert_ne!(resident_ids[0].1, resident_ids[2].1, "{resident_ids:?}");

        // 3. Inspect /v1/engines residency receipts: 4 transitions, 3 drains all complete + baseline OK.
        let (st, _, bytes) =
            testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let engines: Value = serde_json::from_slice(&bytes).expect("engines json");
        let summary = &engines["residency"];
        assert_eq!(summary["total_switches"], 4);
        assert_eq!(summary["resident_engine"], "inkling2");
        let switches = summary["switches"].as_array().expect("switches array");
        assert_eq!(switches.len(), 4);
        for sw in &switches[1..] {
            assert_eq!(sw["vram_within_baseline"], true, "{sw}");
            assert_eq!(sw["drain_outcome"]["observed"], true, "{sw}");
            assert_eq!(sw["drain_outcome"]["complete"], true, "{sw}");
            assert_eq!(sw["drain_outcome"]["unwritten"], 0, "{sw}");
            assert_eq!(sw["drain_outcome"]["forced_kill"], false, "{sw}");
        }

        manager.stop_all();
        let (_, after_stop) = manager.snapshot();
        assert_eq!(after_stop.resident_engine, None);
    }

    /// The same swaps with the front's switch on: every managed row names the resident worker's
    /// own instance identity.
    #[test]
    fn swaps_supervised_workers_name_their_instances_with_the_switch_on() {
        crate::family::engine_identity::run_test_with_the_switch_on(
            "server::residency::tests::swaps_supervised_workers_with_drain_outcome_and_vram_verification",
        );
    }

    /// Verifies that an unresponsive victim hits bounded drain timeout (`forced_kill=true`,
    /// `complete=false`, `timed_out=true`) and that VRAM drift above tolerance is explicitly
    /// reported (`vram_within_baseline=false`), while concurrent requests for the same dormant
    /// model coalesce into a single load.
    #[tokio::test]
    async fn reports_forced_kill_vram_drift_and_coalesces_concurrent_loads() {
        if !python3_available() {
            eprintln!(
                "SKIPPED reports_forced_kill_vram_drift_and_coalesces_concurrent_loads: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("mock-worker-stubborn.py");
        std::fs::write(
            &script,
            r#"#!/usr/bin/env python3
import http.server, json, os, signal, socketserver, sys

cfg = json.load(open(sys.argv[3]))
eng = cfg["engines"][0]
eid = eng["id"]
model = eng.get("model", eid)
key = os.environ["ENGINESRV_API_KEY"]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.headers.get("authorization") != f"Bearer {key}":
            self.send_response(401); self.end_headers(); return
        body = json.dumps({"engines": [{"id": eid, "model": model, "state": "ready", "context_limit": 1024}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.headers.get("authorization") != f"Bearer {key}":
            self.send_response(401); self.end_headers(); return
        n = int(self.headers.get("content-length", "0"))
        _ = self.rfile.read(n)
        body = json.dumps({"choices": [{"message": {"content": f"ok-{eid}"}}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if eid == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{port}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
        )
        .expect("write stubborn worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let cfg_path = dir.path().join("stubborn.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 1,
                "load_timeout_secs": 15,
                "vram_tolerance_mib": 100
              },
              "engines": [
                {"id": "stubborn", "family": "fake", "model": "stubborn", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                {"id": "clean", "family": "fake", "model": "clean", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let vram = Arc::new(AtomicU64::new(1000));
        let vram_ref = Arc::clone(&vram);
        let probe: VramProbeFn = Arc::new(move || {
            Some(VramReading {
                used_mib: vram_ref.load(Ordering::SeqCst),
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );

        // Concurrent requests for the same dormant engine coalesce into one single load.
        let (l1, l2) = tokio::join!(
            manager.ensure_resident("stubborn"),
            manager.ensure_resident("stubborn")
        );
        let (l1, l2) = (l1.expect("lease 1"), l2.expect("lease 2"));
        drop(l1);
        drop(l2);
        let (rows, summary) = manager.snapshot();
        assert_eq!(summary.total_switches, 1);
        assert_eq!(
            rows.iter().find(|r| r.id == "stubborn").unwrap().load_count,
            1
        );

        // Simulate 500 MiB residual VRAM drift (> 100 MiB tolerance) + stubborn SIGTERM ignore.
        vram.store(1500, Ordering::SeqCst);
        let lease = manager
            .ensure_resident("clean")
            .await
            .expect("switch to clean");
        drop(lease);
        let (_, summary) = manager.snapshot();
        let sw = summary.switches.last().expect("switch receipt");
        assert_eq!(sw.from_engine.as_deref(), Some("stubborn"));
        assert_eq!(sw.to_engine, "clean");
        assert_eq!(sw.vram_within_baseline, Some(false));
        let drain = sw.drain_outcome.as_ref().expect("drain outcome");
        assert!(drain.forced_kill);
        assert!(drain.timed_out);
        assert!(!drain.complete);

        manager.stop_all();
    }

    #[test]
    fn shipped_three_family_residency_example_parses_cleanly() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("config/residency-3090-qwen36-inkling2-raon1.json");
        let cfg = Config::from_file(&path).expect("shipped three-family residency config");
        let residency = cfg.residency.as_ref().expect("residency policy present");
        assert_eq!(residency.max_resident, 1);
        assert_eq!(cfg.prefix_reuse, Some(true));
        let ids: Vec<&str> = cfg.engines.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["qwen36", "inkling2", "raon1"]);
        assert_eq!(cfg.raw_engines.len(), 3);
    }

    #[test]
    fn reclaim_model_file_page_cache_handles_file_dir_and_missing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("model.gguf");
        let note = dir.path().join("README.md");
        std::fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");
        std::fs::write(&note, b"ignore me").expect("write note");
        #[cfg(target_os = "linux")]
        {
            assert_eq!(reclaim_model_file_page_cache(&gguf), 1);
            assert_eq!(reclaim_model_file_page_cache(dir.path()), 1);
        }
        assert_eq!(
            reclaim_model_file_page_cache(&dir.path().join("does-not-exist")),
            0
        );
    }

    #[tokio::test]
    async fn switch_records_adaptive_page_cache_retention_worker_io_and_overlapped_staging() {
        if !python3_available() {
            eprintln!(
                "SKIPPED switch_records_adaptive_page_cache_retention_worker_io_and_overlapped_staging: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let dir_a = dir.path().join("model-a");
        let dir_b = dir.path().join("model-b");
        std::fs::create_dir_all(&dir_a).expect("dir_a");
        std::fs::create_dir_all(&dir_b).expect("dir_b");
        let weight_a = dir_a.join("alpha.gguf");
        let weight_b = dir_b.join("beta.gguf");
        std::fs::write(&weight_a, vec![0x11u8; 2 * 1024 * 1024]).expect("write a");
        std::fs::write(&weight_b, vec![0x22u8; 2 * 1024 * 1024]).expect("write b");
        std::fs::File::open(&weight_b)
            .expect("open b")
            .sync_all()
            .expect("sync b");
        let _ = reclaim_model_file_page_cache(&dir_b);

        let script = dir.path().join("mock-worker-staging.py");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, os, signal, socketserver, sys, threading, time

cfg = json.load(open(sys.argv[3]))
eng = cfg["engines"][0]
eid = eng["id"]
model = eng.get("model", eid)
key = os.environ["ENGINESRV_API_KEY"]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        body = json.dumps({{"engines": [{{"id": eid, "model": model, "state": "ready", "context_limit": 1024}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    time.sleep(0.12)
    sys.stderr.write('{prefix}' + json.dumps({{
        "label": eid,
        "complete": True,
        "persisted_entries": 0,
        "persisted_bytes": 0,
        "disk_entries": 0,
        "unwritten": 0,
        "dropped": 0,
        "paused": False,
        "timed_out": False,
        "hurried": False,
        "failed": 0,
        "elapsed_ms": 120
    }}) + '\n')
    sys.stderr.flush()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                prefix = crate::family::kv_disk::DRAIN_OUTCOME_PREFIX
            ),
        )
        .expect("write worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let cfg_path = dir.path().join("residency-staging.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 1,
                    "drain_timeout_secs": 15,
                    "load_timeout_secs": 30,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": dir_a, "tokenizer_dir": dir.path()},
                    {"id": "beta", "family": "fake", "model": "beta", "model_dir": dir_b, "tokenizer_dir": dir.path()}
                ]
            })
            .to_string(),
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe: VramProbeFn = Arc::new(|| {
            Some(VramReading {
                used_mib: 1000,
                total_mib: 24576,
            })
        });

        // 1. Default-off rollback: predictive staging hint returns false and produces no stage receipt.
        let disabled_mgr = Arc::new(
            ResidencyManager::from_config_with(
                &config,
                policy.clone(),
                Some(script.clone()),
                Arc::clone(&probe),
            )
            .expect("disabled manager")
            .with_predictive_staging(false),
        );
        assert!(!disabled_mgr.start_predictive_stage("beta"));
        let lease_a = disabled_mgr
            .ensure_resident("alpha")
            .await
            .expect("load alpha");
        drop(lease_a);
        let lease_b = disabled_mgr
            .ensure_resident("beta")
            .await
            .expect("swap beta");
        drop(lease_b);
        let (_, disabled_summary) = disabled_mgr.snapshot();
        assert!(!disabled_summary.predictive_staging_enabled);
        assert_eq!(
            disabled_summary.predictive_staging_selection_reason,
            "test_override_off"
        );
        let sw_disabled = disabled_summary.switches.last().expect("switch");
        assert!(sw_disabled.predictive_stage.is_none());
        let pc_disabled = sw_disabled
            .victim_page_cache
            .as_ref()
            .expect("victim page cache receipt");
        assert!(pc_disabled.advisory_only);
        assert_eq!(pc_disabled.victim_weight_bytes, 2 * 1024 * 1024);
        disabled_mgr.stop_all();

        // 2. Opt-in predictive staging: overlapped drain staging + proactive prewarm hint.
        let _ = reclaim_model_file_page_cache(&dir_b);
        let enabled_mgr = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("enabled manager")
                .with_predictive_staging(true),
        );
        let lease_a = enabled_mgr
            .ensure_resident("alpha")
            .await
            .expect("load alpha");
        drop(lease_a);
        let lease_b = enabled_mgr
            .ensure_resident("beta")
            .await
            .expect("swap to beta");
        drop(lease_b);
        let (_, summary) = enabled_mgr.snapshot();
        assert!(summary.predictive_staging_enabled);
        assert_eq!(
            summary.predictive_staging_selection_reason,
            "test_override_on"
        );
        let sw = summary.switches.last().expect("beta switch");
        let stage = sw
            .predictive_stage
            .as_ref()
            .expect("predictive stage receipt");
        assert!(stage.enabled);
        assert_eq!(stage.selection_reason, Some("test_override_on"));
        assert!(stage.advisory_only);
        if stage.skip_reason.is_some() {
            assert_eq!(stage.overlapped_with_drain_ms, 0.0, "{stage:?}");
        } else {
            assert!(stage.overlapped_with_drain_ms > 0.0, "{stage:?}");
        }
        let before = sw
            .target_page_cache_before
            .as_ref()
            .expect("target page cache before");
        let after = sw
            .target_page_cache_after
            .as_ref()
            .expect("target page cache after");
        assert!(before.advisory_only && after.advisory_only);
        assert_eq!(before.total_bytes, 2 * 1024 * 1024);
        assert_eq!(after.total_bytes, 2 * 1024 * 1024);
        #[cfg(target_os = "linux")]
        {
            let io = sw.worker_io.as_ref().expect("linux worker io receipt");
            assert!(io.peak_rss_bytes.is_some(), "{io:?}");
            assert!(io.logical_read_bytes.is_some(), "{io:?}");
        }

        // Proactive hint while beta is resident warms alpha before the switch starts.
        assert!(!enabled_mgr.start_predictive_stage("beta"));
        assert!(enabled_mgr.start_predictive_stage("alpha"));
        std::thread::sleep(Duration::from_millis(40));
        let lease_a2 = enabled_mgr
            .ensure_resident("alpha")
            .await
            .expect("swap back to alpha");
        drop(lease_a2);
        let (_, summary2) = enabled_mgr.snapshot();
        let sw_back = summary2.switches.last().expect("alpha switch");
        let stage_back = sw_back
            .predictive_stage
            .as_ref()
            .expect("prewarmed stage receipt");
        assert!(stage_back.enabled && stage_back.advisory_only);
        assert!(
            stage_back.mode == "in_process_prewarmed"
                || stage_back.mode == "skipped_already_warm"
                || stage_back.mode == "skipped_pressure"
                || stage_back.skip_reason == Some("unverified_cgroup_provenance")
                || (!cfg!(target_os = "linux")
                    && stage_back.skip_reason == Some("host_facts_unavailable")),
            "{stage_back:?}"
        );
        assert_eq!(summary2.wasted_stage_jobs, 0);

        // Speculatively staging beta and then switching to a different hint / cancelling records
        // wasted speculative staging accurately.
        assert!(enabled_mgr.start_predictive_stage("beta"));
        std::thread::sleep(Duration::from_millis(25));
        enabled_mgr.stop_all();
        let (_, after_stop) = enabled_mgr.snapshot();
        assert!(after_stop.wasted_stage_jobs <= 1);
        // Skipped jobs with no warming executed never inflate wasted_stage_jobs; real
        // unskipped discarded work increments jobs, bytes, and physical reads accurately.
        let before_skipped = after_stop.wasted_stage_jobs;
        enabled_mgr.record_wasted_stage(
            "beta",
            &PredictiveStageReceipt {
                enabled: true,
                selection_reason: Some("test_override_on"),
                advisory_only: true,
                mode: "skipped_already_warm",
                target_weight_bytes: 4096,
                bytes_warmed: 0,
                files_touched: 0,
                elapsed_ms: 0.0,
                overlapped_with_drain_ms: 0.0,
                aborted_pressure: false,
                canceled_for_load: false,
                physical_storage_read_bytes: None,
                skip_reason: Some("already_warm"),
            },
            "skipped_noop",
        );
        enabled_mgr.record_wasted_stage(
            "beta",
            &PredictiveStageReceipt {
                enabled: true,
                selection_reason: Some("test_override_on"),
                advisory_only: true,
                mode: "in_process_prewarmed",
                target_weight_bytes: 4096,
                bytes_warmed: 4096,
                files_touched: 1,
                elapsed_ms: 1.0,
                overlapped_with_drain_ms: 0.0,
                aborted_pressure: false,
                canceled_for_load: true,
                physical_storage_read_bytes: Some(2048),
                skip_reason: None,
            },
            "synthetic_discard",
        );
        let (_, final_summary) = enabled_mgr.snapshot();
        assert_eq!(final_summary.wasted_stage_jobs, before_skipped + 1);
        assert!(final_summary.wasted_stage_bytes >= 4096);
        assert!(final_summary.wasted_stage_physical_read_bytes >= 2048);

        // Proactive staging must also refuse any hint while a switch is active or a slot is draining.
        enabled_mgr
            .inner
            .lock()
            .unwrap_or_else(poison)
            .switching_target = Some("alpha".to_string());
        assert!(!enabled_mgr.start_predictive_stage("alpha"));
        assert!(!enabled_mgr.start_predictive_stage("beta"));
        enabled_mgr
            .inner
            .lock()
            .unwrap_or_else(poison)
            .switching_target = None;
        enabled_mgr
            .inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter_mut()
            .find(|s| s.spec.id == "beta")
            .expect("beta slot")
            .phase = SlotPhase::Draining;
        assert!(!enabled_mgr.start_predictive_stage("beta"));
        enabled_mgr
            .inner
            .lock()
            .unwrap_or_else(poison)
            .slots
            .iter_mut()
            .find(|s| s.spec.id == "beta")
            .expect("beta slot")
            .phase = SlotPhase::Dormant;
    }

    #[tokio::test]
    async fn stage_route_enforces_operator_auth_validation_and_adopts_prewarmed_job() {
        let assert_no_store = |headers: &axum::http::HeaderMap| {
            assert_eq!(
                headers
                    .get(axum::http::header::CACHE_CONTROL)
                    .and_then(|v| v.to_str().ok()),
                Some("no-store")
            );
        };

        // 1. Residency disabled: 401 unauth, 403 tenant (even with proxy keys), 400 invalid id,
        //    400 residency disabled — all with Cache-Control: no-store.
        let plain_state = Arc::new(
            AppState::new(testkit::API_KEY, Vec::new())
                .with_tenant_keys(vec![("alpha".to_string(), "sk-tenant-alpha".to_string())]),
        );
        let plain_app = router(plain_state);

        let (status, headers, _) = testkit::send(
            &plain_app,
            testkit::request("POST", "/v1/engines/beta/stage", None),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_no_store(&headers);

        let (status, headers, _) = testkit::send(
            &plain_app,
            testkit::request("POST", "/v1/engines/beta/stage", Some("wrong-key")),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_no_store(&headers);

        let (status, headers, body) = testkit::send(
            &plain_app,
            testkit::post_bytes(
                "/v1/engines/beta/stage",
                Some("sk-tenant-alpha"),
                br#"{"x-engine":"alpha","model":"alpha"}"#.to_vec(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_no_store(&headers);
        assert_eq!(testkit::json_of(&body)["error"]["code"], "forbidden");

        let (status, headers, body) = testkit::send(
            &plain_app,
            testkit::request("POST", "/v1/engines/.bad/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_no_store(&headers);
        assert_eq!(testkit::json_of(&body)["error"]["code"], "bad_request");

        let (status, headers, body) = testkit::send(
            &plain_app,
            testkit::request("POST", "/v1/engines/beta/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_no_store(&headers);
        assert_eq!(testkit::json_of(&body)["error"]["code"], "bad_request");

        // 2. Residency enabled with predictive staging disabled: unknown id -> 404, known -> 200
        //    with started=false and predictive_staging_enabled=false.
        let dir = tempfile::tempdir().expect("tempdir");
        let dir_a = dir.path().join("model-a");
        let dir_b = dir.path().join("model-b");
        std::fs::create_dir_all(&dir_a).expect("dir_a");
        std::fs::create_dir_all(&dir_b).expect("dir_b");
        std::fs::write(dir_a.join("alpha.gguf"), vec![0x11u8; 2 * 1024 * 1024]).expect("write a");
        std::fs::write(dir_b.join("beta.gguf"), vec![0x22u8; 2 * 1024 * 1024]).expect("write b");

        let cfg_path = dir.path().join("residency-http-stage.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 1,
                    "drain_timeout_secs": 15,
                    "load_timeout_secs": 30,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": dir_a, "tokenizer_dir": dir.path()},
                    {"id": "beta", "family": "fake", "model": "beta", "model_dir": dir_b, "tokenizer_dir": dir.path()}
                ]
            })
            .to_string(),
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe: VramProbeFn = Arc::new(|| {
            Some(VramReading {
                used_mib: 1000,
                total_mib: 24576,
            })
        });

        let disabled_mgr = Arc::new(
            ResidencyManager::from_config_with(&config, policy.clone(), None, Arc::clone(&probe))
                .expect("disabled manager")
                .with_predictive_staging(false),
        );
        let disabled_app = router(Arc::new(
            AppState::new(testkit::API_KEY, Vec::new()).with_residency(disabled_mgr),
        ));

        let (status, headers, body) = testkit::send(
            &disabled_app,
            testkit::request("POST", "/v1/engines/missing/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_no_store(&headers);
        assert_eq!(testkit::json_of(&body)["error"]["code"], "not_found");

        let (status, headers, body) = testkit::send(
            &disabled_app,
            testkit::request("POST", "/v1/engines/beta/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_no_store(&headers);
        assert_eq!(
            testkit::json_of(&body),
            json!({
                "id": "beta",
                "started": false,
                "predictive_staging_enabled": false,
                "selection_reason": "test_override_off",
            })
        );

        // 3. Predictive staging enabled: dormant target -> started=true; resident target ->
        //    started=false; subsequent switch adopts the prewarmed stage job without waste.
        if !python3_available() {
            eprintln!("SKIPPED stage_route adoption sub-check: no python3 in PATH");
            return;
        }
        let script = dir.path().join("mock-worker-http-stage.py");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, os, signal, socketserver, sys, threading, time
cfg = json.load(open(sys.argv[3]))
eng = cfg["engines"][0]
eid = eng["id"]
model = eng.get("model", eid)
key = os.environ["ENGINESRV_API_KEY"]
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        body = json.dumps({{"engines": [{{"id": eid, "model": model, "state": "ready", "context_limit": 1024}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]
def on_term(signum, frame):
    time.sleep(0.05)
    sys.stderr.write('{prefix}' + json.dumps({{
        "label": eid, "complete": True, "persisted_entries": 0, "persisted_bytes": 0,
        "disk_entries": 0, "unwritten": 0, "dropped": 0, "paused": False,
        "timed_out": False, "hurried": False, "failed": 0, "elapsed_ms": 50
    }}) + '\n')
    sys.stderr.flush()
    threading.Thread(target=httpd.shutdown, daemon=True).start()
signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                prefix = crate::family::kv_disk::DRAIN_OUTCOME_PREFIX
            ),
        )
        .expect("write worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let enabled_mgr = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("enabled manager")
                .with_predictive_staging(true),
        );
        let enabled_app = router(Arc::new(
            AppState::new(testkit::API_KEY, Vec::new()).with_residency(Arc::clone(&enabled_mgr)),
        ));

        let lease_a = enabled_mgr
            .ensure_resident("alpha")
            .await
            .expect("load alpha");
        drop(lease_a);

        let (status, headers, body) = testkit::send(
            &enabled_app,
            testkit::request("POST", "/v1/engines/alpha/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_no_store(&headers);
        assert_eq!(
            testkit::json_of(&body),
            json!({
                "id": "alpha",
                "started": false,
                "predictive_staging_enabled": true,
                "selection_reason": "test_override_on",
            })
        );

        let (status, headers, body) = testkit::send(
            &enabled_app,
            testkit::request("POST", "/v1/engines/beta/stage", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_no_store(&headers);
        assert_eq!(
            testkit::json_of(&body),
            json!({
                "id": "beta",
                "started": true,
                "predictive_staging_enabled": true,
                "selection_reason": "test_override_on",
            })
        );

        tokio::time::sleep(Duration::from_millis(40)).await;
        let lease_b = enabled_mgr
            .ensure_resident("beta")
            .await
            .expect("swap to beta");
        drop(lease_b);
        let (_, summary) = enabled_mgr.snapshot();
        let sw = summary.switches.last().expect("beta switch");
        let stage = sw
            .predictive_stage
            .as_ref()
            .expect("adopted predictive stage receipt");
        assert!(stage.enabled && stage.advisory_only);
        assert!(
            stage.mode == "in_process_prewarmed"
                || stage.mode == "skipped_already_warm"
                || stage.mode == "skipped_pressure"
                || stage.skip_reason == Some("unverified_cgroup_provenance")
                || (!cfg!(target_os = "linux")
                    && stage.skip_reason == Some("host_facts_unavailable")),
            "{stage:?}"
        );
        assert_eq!(summary.wasted_stage_jobs, 0);
        enabled_mgr.stop_all();
    }

    #[test]
    fn parse_load_profile_line_keeps_borrowed_loader_and_ignores_other_phases() {
        let lines = [
            r#"fifi: load_profile {"phase":"borrowed_loader","native_tensors":120,"native_bytes":8024442304,"native_chunks":64,"scan_ms":12.5,"alloc_ms":45.0,"read_ms":650.2,"wait_ms":14.0,"h2d_ms":300.1,"drain_ms":5.0,"total_ms":1026.8}"#,
            r#"fifi: load_profile {"phase":"load_card_step","total_ms":1200.0}"#,
            r#"fifi: load_profile {"phase":"kv_disk_probe","entries":2}"#,
            r#"fifi: load_profile {"phase":"serve_ready","total_ms":1250.0}"#,
        ];
        let mut captured: Option<LoadProfileRecord> = None;
        for line in lines {
            if let Some(parsed) = parse_load_profile_line(line) {
                captured = Some(parsed);
            }
        }
        let rec = captured.expect("borrowed_loader record preserved");
        assert_eq!(rec.native_tensors, 120);
        assert_eq!(rec.native_bytes, 8_024_442_304);
        assert_eq!(rec.native_chunks, 64);
        assert_eq!(rec.read_ms, 650.2);
        assert_eq!(rec.h2d_ms, 300.1);
        assert_eq!(rec.total_ms, 1026.8);
    }

    #[test]
    fn retained_host_backing_persists_across_workers_promotes_and_reclaims_under_pressure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let alpha_dir = dir.path().join("alpha");
        let beta_dir = dir.path().join("beta");
        std::fs::create_dir_all(&alpha_dir).expect("alpha dir");
        std::fs::create_dir_all(&beta_dir).expect("beta dir");
        let alpha_bytes = vec![0x3au8; 64 * 1024];
        let beta_bytes = vec![0x5bu8; 96 * 1024];
        std::fs::write(alpha_dir.join("model.gguf"), &alpha_bytes).expect("alpha weights");
        std::fs::write(beta_dir.join("model.gguf"), &beta_bytes).expect("beta weights");

        let backings: Mutex<RetainedBackingStore> = Mutex::new(RetainedBackingStore::default());

        // Integrated unified-memory hosts always fall back to cold streaming and never retain.
        let uma_receipt = reconcile_retained_host_backing_with_host(
            &backings, "alpha", &alpha_dir, None, None, true,
        );
        assert_eq!(
            uma_receipt.backing_class,
            HostBackingClass::ColdStorageFallback
        );
        assert_eq!(
            uma_receipt.fallback_reason,
            Some("integrated_unified_memory_uses_cold_stream")
        );
        assert_eq!(uma_receipt.retained_models, 0);

        // First discrete load retains alpha under a stable logical identity (or fails closed
        // cleanly if host cgroup provenance is unverified / non-Linux).
        let first = reconcile_retained_host_backing_with_host(
            &backings, "alpha", &alpha_dir, None, None, false,
        );
        if first.backing_class == HostBackingClass::ColdStorageFallback {
            assert!(first.fallback_reason.is_some());
            return;
        }
        assert_eq!(first.backing_class, HostBackingClass::ReclaimableFileBacked);
        assert!(first.reclaimable);
        assert_eq!(first.mapped_bytes, alpha_bytes.len() as u64);
        assert_eq!(first.retained_models, 1);
        let alpha_id_first = first.logical_id_short.clone().expect("alpha logical id");

        // Promote retained alpha pages via the tracked promotion helper. Inside a bounded
        // cgroup (such as `fifi-build --caps standard`), active promotion must decline cleanly
        // so `inactive_file -> active_file` never shrinks `cgroup_payload_room`.
        let alpha_handle = Arc::clone(
            backings
                .lock()
                .unwrap_or_else(poison)
                .get("alpha")
                .expect("alpha retained"),
        );
        let cancel = AtomicBool::new(false);
        promote_retained_backings(&[Arc::clone(&alpha_handle)], &cancel);
        if uncapped_verified_host_allows_promotion() {
            assert!(alpha_handle.regions_staged() >= 1);
            assert!(alpha_handle.is_fully_promoted());
        } else {
            assert!(!alpha_handle.is_fully_promoted());
            let extent = crate::weights::host_backing::WeightRegionExtent::new(
                0,
                0,
                alpha_bytes.len() as u64,
                crate::weights::host_backing::LogicalRegionKind::WholeCheckpoint,
            );
            let outcome = alpha_handle
                .stage_region_with_pressure_check(extent, &cancel, 4096, 4096, |_| true)
                .expect("direct region stage");
            assert!(!outcome.aborted_pressure);
            assert_eq!(outcome.bytes_touched, alpha_bytes.len() as u64);
            assert!(alpha_handle.regions_staged() >= 1);
        }

        // Switching alpha -> beta with victim cache retained keeps both models backed.
        let second = reconcile_retained_host_backing_with_host(
            &backings,
            "beta",
            &beta_dir,
            Some(("alpha".to_string(), alpha_dir.clone())),
            Some("retained"),
            false,
        );
        assert_eq!(
            second.backing_class,
            HostBackingClass::ReclaimableFileBacked
        );
        assert_eq!(second.retained_models, 2);
        assert_eq!(
            second.retained_bytes,
            (alpha_bytes.len() + beta_bytes.len()) as u64
        );

        // Reloading alpha reuses the exact same retained SharedHostWeightBacking handle & ID.
        let third = reconcile_retained_host_backing_with_host(
            &backings,
            "alpha",
            &alpha_dir,
            Some(("beta".to_string(), beta_dir.clone())),
            Some("retained"),
            false,
        );
        assert_eq!(
            third.logical_id_short.as_deref(),
            Some(alpha_id_first.as_str())
        );
        assert!(third.regions_staged >= 1);

        // Under memory pressure (`victim_action == "reclaimed"`), all retained backings are
        // unmapped/dropped immediately and prior handles report `is_reclaimed() == true`.
        let reclaimed = reconcile_retained_host_backing_with_host(
            &backings,
            "beta",
            &beta_dir,
            Some(("alpha".to_string(), alpha_dir)),
            Some("reclaimed"),
            false,
        );
        assert_eq!(
            reclaimed.backing_class,
            HostBackingClass::ColdStorageFallback
        );
        assert_eq!(reclaimed.fallback_reason, Some("pressure_reclaimed"));
        assert_eq!(reclaimed.retained_models, 0);
        assert_eq!(reclaimed.retained_bytes, 0);
        assert_eq!(
            reclaimed.reclaimed_bytes,
            (alpha_bytes.len() + beta_bytes.len()) as u64
        );
        assert!(alpha_handle.is_reclaimed());
        assert_eq!(backings.lock().unwrap_or_else(poison).summary(), (0, 0));
    }

    #[tokio::test]
    async fn residency_manager_tracks_owner_allocations_across_load_eviction_and_shutdown() {
        if !crate::test_support::enter_without_host_ledger(
            "server::residency::tests::residency_manager_tracks_owner_allocations_across_load_eviction_and_shutdown",
        ) {
            return;
        }
        if !python3_available() {
            eprintln!(
                "SKIPPED residency_manager_tracks_owner_allocations_across_load_eviction_and_shutdown: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let marker = dir.path().join("resident-model");
        let script = dir.path().join("mock-vram-worker.sh");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, os, pathlib, signal, socketserver, sys, threading

cfg = json.load(open(sys.argv[3]))
eid = cfg["engines"][0]["id"]
marker = pathlib.Path({marker:?})
marker.write_text(eid)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        body = json.dumps({{"engines": [{{"id": eid, "model": eid, "state": "ready", "context_limit": 1024}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    if marker.exists():
        marker.unlink()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                marker = marker.to_string_lossy()
            ),
        )
        .expect("write script");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 10,
                "load_timeout_secs": 15,
                "vram_tolerance_mib": 128
              },
              "engines": [
                {"id": "qwen36", "family": "fake", "model": "qwen36", "model_dir": "/tmp/q", "tokenizer_dir": "/tmp/t"},
                {"id": "inkling2", "family": "fake", "model": "inkling2", "model_dir": "/tmp/i", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let marker_probe = marker.clone();
        let probe: VramProbeFn = Arc::new(move || {
            let delta = match std::fs::read_to_string(&marker_probe).as_deref() {
                Ok("qwen36") => 4000,
                Ok("inkling2") => 1500,
                _ => 0,
            };
            Some(VramReading {
                used_mib: 1000 + delta,
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );
        let ledger = manager.resource_ledger_arc();
        let dev = ledger.canonical_device_domain();
        let baseline_dev_committed = ledger.snapshot().domain(dev).committed_physical_bytes();
        if dev == crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice {
            assert_eq!(baseline_dev_committed, 1000 * MIB_BYTES);
        }

        let q_lease = manager
            .ensure_resident("qwen36")
            .await
            .expect("load qwen36");
        let q_snap = ledger.snapshot();
        assert_eq!(
            q_snap
                .category(dev, ResourceCategory::DenseWeights)
                .backed_bytes,
            4000 * MIB_BYTES
        );
        assert_eq!(
            q_snap.domain(dev).committed_physical_bytes(),
            baseline_dev_committed + 4000 * MIB_BYTES
        );
        drop(q_lease);

        let i_lease = manager
            .ensure_resident("inkling2")
            .await
            .expect("swap to inkling2");
        let i_snap = ledger.snapshot();
        assert_eq!(
            i_snap
                .category(dev, ResourceCategory::DenseWeights)
                .backed_bytes,
            1500 * MIB_BYTES
        );
        assert_eq!(
            i_snap.domain(dev).committed_physical_bytes(),
            baseline_dev_committed + 1500 * MIB_BYTES
        );
        drop(i_lease);

        manager.stop_all();
        let end_snap = ledger.snapshot();
        assert_eq!(
            end_snap
                .category(dev, ResourceCategory::DenseWeights)
                .backed_bytes,
            0
        );
        assert_eq!(
            end_snap.domain(dev).committed_physical_bytes(),
            baseline_dev_committed
        );
    }

    fn make_test_engine_config(id: &str, family: &str, model_dir: PathBuf) -> EngineConfig {
        EngineConfig {
            id: id.to_string(),
            model_dir,
            tokenizer_dir: PathBuf::from("/tmp/tok"),
            family: family.to_string(),
            backend: None,
            model: Some(id.to_string()),
            context_limit: Some(4096),
            fake: None,
            flash_next: None,
            qwen36: None,
            nemotron: None,
            gemma4: None,
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            prefix_reuse: None,
            kv_cache: None,
            slo: None,
        }
    }

    pub(super) fn write_test_flint_gguf(path: &Path, full_layers: usize, dense_cols: usize) {
        let mut out = b"GGUF".to_vec();
        let n_tensors = 1u64 + full_layers as u64;
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&n_tensors.to_le_bytes());
        let kv_count_at = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_count = 0u64;
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
            *cnt += 1;
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let push_kv_bools_false = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, len: usize| {
            push_str(buf, k);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.extend_from_slice(&(len as u64).to_le_bytes());
            buf.extend(std::iter::repeat_n(0u8, len));
            *cnt += 1;
        };
        push_kv_str(&mut out, &mut kv_count, "general.architecture", "flint");
        push_kv_u32(&mut out, &mut kv_count, "general.alignment", 32);
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.block_count",
            full_layers as u32,
        );
        push_kv_u32(&mut out, &mut kv_count, "flint.embedding_length", 256);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.head_count", 8);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.head_count_kv", 4);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.key_length", 128);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.value_length", 128);
        push_kv_f32(
            &mut out,
            &mut kv_count,
            "flint.attention.layer_norm_rms_epsilon",
            1e-6,
        );
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.attention.sliding_window",
            512,
        );
        push_kv_u32(&mut out, &mut kv_count, "flint.context_length", 32_768);
        push_kv_u32(&mut out, &mut kv_count, "flint.expert_count", 4);
        push_kv_u32(&mut out, &mut kv_count, "flint.expert_used_count", 1);
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.expert_feed_forward_length",
            256,
        );
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.expert_shared_feed_forward_length",
            256,
        );
        push_kv_bools_false(
            &mut out,
            &mut kv_count,
            "flint.attention.sliding_window_pattern",
            full_layers,
        );
        push_kv_bools_false(
            &mut out,
            &mut kv_count,
            "flint.attention.rope_pattern",
            full_layers,
        );
        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut out, "a");
        push_str(&mut out, "b");
        kv_count += 1;
        out[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());

        let mut off = 0u64;
        push_str(&mut out, "blk.0.attn_q.weight");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(dense_cols as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&crate::weights::GgufType::F16.id().to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        off = off
            .saturating_add((dense_cols * 2) as u64)
            .next_multiple_of(32);

        for i in 0..full_layers {
            push_str(&mut out, &format!("blk.{i}.ffn_gate_shexp.weight"));
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
            out.extend_from_slice(&crate::weights::GgufType::F16.id().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off = off.saturating_add(64).next_multiple_of(32);
        }

        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let header_len = out.len() as u64;
        std::fs::write(path, &out).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(header_len + off).unwrap();
    }

    fn write_test_sensenova_gguf(path: &Path, payload_elems: usize) {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "sensenova_loop");
        push_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        push_str(&mut out, "token_embd.weight");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(payload_elems as u64).to_le_bytes());
        out.extend_from_slice(&crate::weights::GgufType::F32.id().to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.resize(out.len() + payload_elems * 4, 0);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn stage_guard_measures_single_gguf_and_tracks_directory_bytes() {
        if !crate::test_support::enter_without_host_ledger(
            "server::residency::tests::stage_guard_measures_single_gguf_and_tracks_directory_bytes",
        ) {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("model.gguf");
        std::fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");
        assert_eq!(path_regular_file_bytes(&gguf), 4096);
        assert_eq!(path_regular_file_bytes(dir.path()), 4096);
        assert_eq!(path_regular_file_bytes(&dir.path().join("missing")), 0);

        let sense_dir = dir.path().join("sense");
        std::fs::create_dir_all(&sense_dir).expect("sense_dir");
        let valid_gguf = sense_dir.join("model.gguf");
        write_test_sensenova_gguf(&valid_gguf, 1024);
        let expected_len = std::fs::metadata(&valid_gguf).expect("len").len();
        let engine = make_test_engine_config("sense", "sensenova", sense_dir);
        assert_eq!(stage_bytes_for_engine(&engine), expected_len);

        // Without HOST_LEDGER enabled in test env, acquire returns an inactive guard cleanly.
        let g = StageGuard::acquire(&engine).expect("inactive guard when host ledger disabled");
        assert!(g.key().is_none());
    }

    #[test]
    fn co_resident_admission_enforces_opt_in_and_strict_physical_vram_bounds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let corrupt_gguf = dir.path().join("corrupt.gguf");
        std::fs::write(&corrupt_gguf, vec![0u8; 4 * 1024 * 1024]).expect("write zero gguf");
        let corrupt_engine = make_test_engine_config("bolt", "gemma4", corrupt_gguf);

        // 0. Corrupt / unresolvable checkpoint fails closed with memory_plan error.
        let corrupt_err = check_co_resident_physical_admission(
            "bolt",
            &corrupt_engine,
            Some(VramReading {
                used_mib: 0,
                total_mib: 24_576,
            }),
        )
        .expect_err("corrupt checkpoint must fail closed");
        assert!(corrupt_err.starts_with("memory_plan: "), "{corrupt_err}");

        let valid_dir = tempfile::tempdir().expect("valid dir");
        let valid_gguf = valid_dir.path().join("model.gguf");
        write_test_flint_gguf(&valid_gguf, 1, 256);
        let valid_engine =
            make_test_engine_config("flint-ok", "flint", valid_dir.path().to_path_buf());

        // 1. Missing physical VRAM probe refuses co-resident admission.
        let no_probe = check_co_resident_physical_admission("sense", &valid_engine, None)
            .expect_err("missing VRAM probe must refuse");
        assert!(no_probe.starts_with("memory_plan: "), "{no_probe}");

        // 2. Insufficient free VRAM refuses with full aggregate component breakdown.
        let tight = check_co_resident_physical_admission(
            "sense",
            &valid_engine,
            Some(VramReading {
                used_mib: 24_176,
                total_mib: 24_576,
            }),
        )
        .expect_err("insufficient VRAM must refuse");
        assert!(tight.contains("requires at least"), "{tight}");
        assert!(tight.contains("device weights"), "{tight}");
        assert!(tight.contains("kv/recurrent/qsa state"), "{tight}");
        assert!(tight.contains("host pinned/spilled"), "{tight}");

        // 2b. Unified-memory backend domain refuses explicitly instead of applying discrete
        //     `nvidia-smi` formulas on Apple Silicon / Jetson UMA architectures.
        let unified_err = check_co_resident_physical_admission_for_domain(
            "sense",
            &valid_engine,
            Some(VramReading {
                used_mib: 1_000,
                total_mib: 24_576,
            }),
            PhysicalBackendDomain::UnifiedMemory,
            None,
        )
        .expect_err("unified domain must fail closed when unimplemented");
        assert!(
            unified_err.starts_with("memory_plan: ") && unified_err.contains("unified"),
            "{unified_err}"
        );

        // 2c. Tight host RAM headroom (after HostLedger promises) refuses before spawn.
        let host_tight = check_co_resident_physical_admission_for_domain(
            "sense",
            &valid_engine,
            Some(VramReading {
                used_mib: 1_000,
                total_mib: 24_576,
            }),
            PhysicalBackendDomain::DiscreteGpu,
            Some(0),
        )
        .expect_err("zero host RAM headroom must refuse host staging demand");
        assert!(
            host_tight.starts_with("memory_plan: ") && host_tight.contains("host RAM"),
            "{host_tight}"
        );

        // 2d. Recording HostLedger promises reduces HostRam domain headroom identically.
        let discrete_ledger = Arc::new(ResourceLedger::discrete(
            24_576 * MIB_BYTES,
            4_096 * MIB_BYTES,
        ));
        let full_host_headroom = discrete_ledger.domain_headroom(PhysicalMemoryDomain::HostRam);
        assert_eq!(full_host_headroom, 4_096 * MIB_BYTES);
        discrete_ledger.record_host_ledger_promises(3_900 * MIB_BYTES);
        assert_eq!(
            discrete_ledger.domain_headroom(PhysicalMemoryDomain::HostRam),
            196 * MIB_BYTES
        );

        // 3. Sufficient free VRAM passes for both valid real checkpoint and fake engine.
        let demand = check_co_resident_physical_admission(
            "sense",
            &valid_engine,
            Some(VramReading {
                used_mib: 20_480,
                total_mib: 24_576,
            }),
        )
        .expect("sufficient VRAM admits valid checkpoint");
        assert!(demand.required_mib() >= 1024);

        let fake_engine = make_test_engine_config("mock", "fake", PathBuf::from("/tmp/fake"));
        let fake_demand = check_co_resident_physical_admission(
            "mock",
            &fake_engine,
            Some(VramReading {
                used_mib: 24_064,
                total_mib: 24_576,
            }),
        )
        .expect("sufficient VRAM admits fake engine reserve");
        assert_eq!(fake_demand.required_mib(), 512);

        // 4. Opt-in tri-state matrix: `qualified_default = false`, explicit `1/true/on`,
        //    `0/false/off/no` rollback, and invalid token error.
        use crate::server::config::resolve_co_resident_admission_allowed;
        assert_eq!(resolve_co_resident_admission_allowed(None, None), Ok(false));
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(true), None),
            Ok(true)
        );
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(true), Some("0")),
            Ok(false)
        );
        assert_eq!(
            resolve_co_resident_admission_allowed(Some(false), Some("1")),
            Ok(true)
        );
        assert!(resolve_co_resident_admission_allowed(None, Some("maybe")).is_err());

        // 5. Config accepts max_resident=2 when co_resident_admission=true, rejects unset or false.
        let ok_cfg = dir.path().join("ok_max2.json");
        std::fs::write(
            &ok_cfg,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 2, "co_resident_admission": true },
              "engines": [
                {"id": "a", "family": "fake", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                {"id": "b", "family": "fake", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write ok_max2");
        let parsed = Config::from_file(&ok_cfg).expect("max_resident=2 admitted when opted in");
        assert_eq!(parsed.residency.unwrap().max_resident, 2);

        let unset_cfg = dir.path().join("unset_max2.json");
        std::fs::write(
            &unset_cfg,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 2 },
              "engines": [
                {"id": "a", "family": "fake", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                {"id": "b", "family": "fake", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write unset_max2");
        assert!(Config::from_file(&unset_cfg).is_err());

        let rollback_cfg = dir.path().join("rollback_max2.json");
        std::fs::write(
            &rollback_cfg,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 2, "co_resident_admission": false },
              "engines": [
                {"id": "a", "family": "fake", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                {"id": "b", "family": "fake", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"}
              ]
            }"#,
        )
        .expect("write rollback_max2");
        assert!(Config::from_file(&rollback_cfg).is_err());
    }

    fn write_vram_tracked_mock_worker(
        dir: &Path,
        vram_dir: &Path,
        weights_json: &str,
        fail_id: Option<&str>,
        delays_json: Option<&str>,
    ) -> PathBuf {
        std::fs::create_dir_all(vram_dir).expect("vram_dir");
        let script = dir.join("mock-co-resident-worker.py");
        let fail_literal = fail_id.map_or_else(|| "None".to_string(), |id| format!("{id:?}"));
        let delays_literal = delays_json.unwrap_or("{}");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, os, pathlib, signal, socketserver, sys, threading, time

cfg = json.load(open(sys.argv[3]))
eid = cfg["engines"][0]["id"]
model = cfg["engines"][0].get("model", eid)
key = os.environ["ENGINESRV_API_KEY"]
fail_id = {fail_literal}
if fail_id is not None and eid == fail_id:
    sys.stderr.write("simulated co-resident startup failure\n")
    sys.stderr.flush()
    sys.exit(2)

delays = {delays_literal}
if eid in delays:
    time.sleep(delays[eid])

vram_dir = pathlib.Path({vram_dir:?})
weights = {weights_json}
vram_file = vram_dir / eid
vram_file.write_text(str(weights[eid]))

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        body = json.dumps({{"engines": [{{"id": eid, "model": model, "state": "ready", "context_limit": 1024}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.headers.get("authorization") != f"Bearer {{key}}":
            self.send_response(401); self.end_headers(); return
        n = int(self.headers.get("content-length", "0"))
        _ = self.rfile.read(n)
        body = json.dumps({{"choices": [{{"message": {{"content": f"reply-from-{{eid}}"}}}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    if vram_file.exists():
        vram_file.unlink()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#
            ),
        )
        .expect("write mock co-resident worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );
        script
    }

    fn make_vram_dir_probe(vram_dir: PathBuf, baseline_mib: u64, total_mib: u64) -> VramProbeFn {
        Arc::new(move || {
            let mut active = 0u64;
            if let Ok(entries) = std::fs::read_dir(&vram_dir) {
                for entry in entries.flatten() {
                    if let Ok(text) = std::fs::read_to_string(entry.path())
                        && let Ok(mib) = text.trim().parse::<u64>()
                    {
                        active = active.saturating_add(mib);
                    }
                }
            }
            Some(VramReading {
                used_mib: baseline_mib.saturating_add(active),
                total_mib,
            })
        })
    }

    #[tokio::test]
    async fn scalar_worker_refuses_multi_device_before_draining_the_resident() {
        if !python3_available() {
            eprintln!(
                "SKIPPED scalar_worker_refuses_multi_device_before_draining_the_resident: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let vram_dir = dir.path().join("vram");
        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"resident": 512}"#,
            None,
            None,
        );
        let path = dir.path().join("front.json");
        std::fs::write(
            &path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {"max_resident": 1},
                "engines": [
                    {"id": "queued", "family": "fake", "model_dir": dir.path(), "tokenizer_dir": dir.path()},
                    {"id": "resident", "family": "fake", "model_dir": dir.path(), "tokenizer_dir": dir.path()},
                    {
                        "id": "paired",
                        "family": "qwen3_6_35b_a3b",
                        "model_dir": dir.path().join("no-checkpoint"),
                        "tokenizer_dir": dir.path(),
                        "qwen36": {"cuda_devices": [0, 1], "capture": false}
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let config = Config::from_file(&path).unwrap();
        let manager = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &config,
                config.residency.clone().unwrap(),
                Some(script),
                make_vram_dir_probe(vram_dir, 1000, 24576),
                dir.path().join("ledger"),
            )
            .unwrap(),
        );
        let original = Arc::downgrade(&manager.ensure_resident("resident").await.unwrap().worker);
        let before = manager.resource_ledger_arc().snapshot();
        // The peer refresh may suspend before the switch lock is even requested.
        // Only lock_owned takes a second Arc here. On this current-thread runtime
        // we can cancel in that same poll, before the spawned coordinator runs.
        for queued in [true, false] {
            let hold = if queued {
                Some(manager.switch_lock.lock().await)
            } else {
                None
            };
            let owners = Arc::strong_count(&manager.switch_lock);
            {
                let mut request = Box::pin(manager.ensure_resident("queued"));
                tokio::time::timeout(
                    Duration::from_secs(10),
                    std::future::poll_fn(|cx| {
                        use std::task::Poll;
                        assert!(request.as_mut().poll(cx).is_pending());
                        if Arc::strong_count(&manager.switch_lock) == owners {
                            return Poll::Pending;
                        }
                        assert!(manager.switch_lock.try_lock().is_err());
                        Poll::Ready(())
                    }),
                )
                .await
                .expect("request did not reach the switch lock after peer refresh");
            }
            // A queued waiter was dropped with the request. After dispatch the
            // coordinator still owns the guard until it sees the closed receiver.
            assert_eq!(
                Arc::strong_count(&manager.switch_lock),
                owners + usize::from(!queued)
            );
            drop(hold);
            // FIFO barrier: if a detached task owns this turn, wait for it.
            tokio::task::yield_now().await;
            drop(manager.switch_lock.lock().await);
            let lease = manager
                .try_lease_resident("resident")
                .expect("cancelled request evicted the resident");
            assert!(original.ptr_eq(&Arc::downgrade(&lease.worker)));
        }
        let refusal = manager
            .ensure_resident("paired")
            .await
            .err()
            .expect("unsupported worker");
        let (_, status) = manager.snapshot();
        assert_eq!(status.resident_engines, ["resident"], "{refusal:?}");
        assert!(
            refusal
                .message
                .contains("requires per-device worker grants"),
            "{refusal:?}"
        );
        let after = manager.resource_ledger_arc().snapshot();
        assert_eq!(before.effective_physical, after.effective_physical);
        drop(manager.ensure_resident("resident").await.unwrap());
    }

    #[tokio::test]
    async fn co_resident_multi_worker_lifecycle_leases_lru_eviction_and_ledger_conservation() {
        if !crate::test_support::enter_without_host_ledger(
            "server::residency::tests::co_resident_multi_worker_lifecycle_leases_lru_eviction_and_ledger_conservation",
        ) {
            return;
        }
        if !python3_available() {
            eprintln!(
                "SKIPPED co_resident_multi_worker_lifecycle_leases_lru_eviction_and_ledger_conservation: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let vram_dir = dir.path().join("vram-live");
        let gamma_dir = dir.path().join("gamma-flint");
        let omega_dir = dir.path().join("omega-flint");
        std::fs::create_dir_all(&gamma_dir).expect("gamma_dir");
        std::fs::create_dir_all(&omega_dir).expect("omega_dir");
        // 1 full layer @ 512 ctx (~1 MiB KV + ~1474 MiB runtime/headroom = ~1476 MiB demand).
        write_test_flint_gguf(&gamma_dir.join("model.gguf"), 1, 256);
        // 16 full layers @ 32K ctx (~1024 MiB KV + ~1474 MiB runtime/headroom = ~2499 MiB demand).
        write_test_flint_gguf(&omega_dir.join("model.gguf"), 16, 256);

        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"alpha": 21500, "beta": 500, "gamma": 1400, "omega": 2600}"#,
            None,
            None,
        );

        let cfg_path = dir.path().join("co-resident.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 2,
                    "co_resident_admission": true,
                    "drain_timeout_secs": 10,
                    "load_timeout_secs": 15,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                    {"id": "beta", "family": "fake", "model": "beta", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"},
                    {"id": "gamma", "family": "flint", "model": "gamma", "model_dir": gamma_dir, "tokenizer_dir": gamma_dir, "context_limit": 512, "kv_cache": {"enabled": false}},
                    {
                        "id": "omega",
                        "family": "flint",
                        "model": "omega",
                        "model_dir": omega_dir,
                        "tokenizer_dir": "/tmp/t",
                        "context_limit": 32768,
                        "kv_cache": {"enabled": false}
                    }
                ]
            })
            .to_string(),
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse co-resident config");
        let policy = config.residency.clone().expect("policy");
        let probe = make_vram_dir_probe(vram_dir, 1000, 24576);

        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![]).with_residency(Arc::clone(&manager)));
        let app = router(state);
        let ledger = manager.resource_ledger_arc();
        let dev = ledger.canonical_device_domain();
        let baseline_dev_committed = ledger.snapshot().domain(dev).committed_physical_bytes();
        let alpha_owner = manager.slot_owner_id("alpha").expect("alpha owner");
        let beta_owner = manager.slot_owner_id("beta").expect("beta owner");
        let gamma_owner = manager.slot_owner_id("gamma").expect("gamma owner");

        // 1. Load alpha (21,500 MiB) via HTTP router: leaves 2,076 MiB free out of 24,576 MiB.
        let (st, _, body) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "alpha", "messages": [{"role": "user", "content": "hi"}]}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body).contains("reply-from-alpha"));
        let (_, snap_after_a) = manager.snapshot();
        assert_eq!(snap_after_a.resident_engines, vec!["alpha".to_string()]);
        assert_eq!(
            ledger.owner_snapshot(alpha_owner).unwrap().backed_bytes,
            21_500 * MIB_BYTES
        );

        // 2. Request omega (~2,498 MiB flint demand > 2,076 MiB free) over HTTP router while
        //    alpha is live: must return HTTP 409 (`error.code == "memory_plan"` with full
        //    component details, no Retry-After), leave omega Dormant, and let alpha keep serving.
        let (st, headers, bytes) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "omega", "messages": [{"role": "user", "content": "hi"}]}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::CONFLICT);
        assert!(!headers.contains_key("retry-after"));
        let err_json: Value = serde_json::from_slice(&bytes).expect("409 json");
        assert_eq!(err_json["error"]["code"], "memory_plan");
        let err_msg = err_json["error"]["message"]
            .as_str()
            .expect("error message");
        assert!(
            err_msg.contains("requires at least") && err_msg.contains("kv/recurrent/qsa state"),
            "{err_msg}"
        );

        // Alpha continues serving 200 OK cleanly after omega's 409 refusal.
        let (st_a, _, body_a) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "alpha", "messages": [{"role": "user", "content": "still up"}]}),
            ),
        )
        .await;
        assert_eq!(st_a, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body_a).contains("reply-from-alpha"));

        let (rows_after_refusal, sum_after_refusal) = manager.snapshot();
        assert_eq!(
            sum_after_refusal.resident_engines,
            vec!["alpha".to_string()]
        );
        let omega_row = rows_after_refusal
            .iter()
            .find(|r| r.id == "omega")
            .expect("omega row");
        assert_eq!(
            (omega_row.state, omega_row.residency_state),
            ("stopped", "dormant")
        );
        assert!(omega_row.error.is_none());
        assert_eq!(ledger.snapshot().domain(dev).outstanding_credits, 0);

        // 3. Load beta (fake: 512 MiB demand <= 2,076 MiB free, actual 500 MiB) concurrently while
        //    holding an active lease on alpha. Both answer concurrently and ResourceLedger shows
        //    zero double-counting across owners (leaving 1,576 MiB free).
        let lease_a = manager.ensure_resident("alpha").await.expect("lease alpha");
        let (st_b, _, body_b) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "beta", "messages": [{"role": "user", "content": "co-reside"}]}),
            ),
        )
        .await;
        assert_eq!(st_b, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body_b).contains("reply-from-beta"));
        let (_, sum_both) = manager.snapshot();
        assert_eq!(
            sum_both.resident_engines,
            vec!["alpha".to_string(), "beta".to_string()]
        );
        let ledger_both = ledger.snapshot();
        assert_eq!(ledger_both.domain(dev).outstanding_credits, 0);
        assert_eq!(
            ledger.owner_snapshot(alpha_owner).unwrap().backed_bytes,
            21_500 * MIB_BYTES
        );
        assert_eq!(
            ledger.owner_snapshot(beta_owner).unwrap().backed_bytes,
            500 * MIB_BYTES
        );
        assert_eq!(
            ledger_both.domain(dev).committed_physical_bytes(),
            baseline_dev_committed + (21_500 + 500) * MIB_BYTES
        );

        // 4. With lease_a STILL active (`alpha.inflight == 1`, older seq) and beta idle
        //    (`beta.inflight == 0`, newer seq), requesting gamma evicts idle beta instead of
        //    actively leased alpha, restoring free VRAM to 2,076 MiB >= 1,347 MiB demand so gamma
        //    (actual 1,400 MiB) loads cleanly beside alpha.
        let lease_c = manager
            .ensure_resident("gamma")
            .await
            .expect("evict idle beta while preserving actively-leased alpha");
        let (_, sum_ac) = manager.snapshot();
        assert_eq!(
            sum_ac.resident_engines,
            vec!["alpha".to_string(), "gamma".to_string()]
        );
        let gamma_sw = sum_ac.switches.last().expect("gamma switch receipt");
        assert_eq!(gamma_sw.from_engine.as_deref(), Some("beta"));
        assert_eq!(gamma_sw.vram_within_baseline, None);
        let gamma_planned = gamma_sw
            .planned_device_bytes
            .expect("gamma pre-spawn planned device bytes");
        assert!(gamma_planned >= 1_400 * MIB_BYTES, "{gamma_planned}");
        assert_eq!(
            gamma_sw.observed_device_delta_bytes,
            Some(1_400 * MIB_BYTES)
        );
        assert_eq!(
            gamma_sw.estimator_delta_bytes,
            Some(1_400 * MIB_BYTES as i64 - gamma_planned as i64)
        );
        assert_eq!(gamma_sw.estimator_outcome.as_deref(), Some("within_plan"));
        assert_eq!(ledger.owner_snapshot(beta_owner).unwrap().backed_bytes, 0);
        assert_eq!(
            ledger.owner_snapshot(alpha_owner).unwrap().backed_bytes,
            21_500 * MIB_BYTES
        );
        assert_eq!(
            ledger.owner_snapshot(gamma_owner).unwrap().backed_bytes,
            1_400 * MIB_BYTES
        );
        let ledger_ac = ledger.snapshot();
        assert_eq!(ledger_ac.domain(dev).outstanding_credits, 0);
        assert_eq!(
            ledger_ac.domain(dev).committed_physical_bytes(),
            baseline_dev_committed + (21_500 + 1_400) * MIB_BYTES
        );

        // 5. Explicit model removal (`unload_engine`) drains gamma and recovers its resources while
        //    alpha remains resident and continues serving.
        drop(lease_c);
        assert!(manager.unload_engine("gamma").await.expect("unload gamma"));
        assert!(
            !manager
                .unload_engine("gamma")
                .await
                .expect("idempotent unload")
        );
        assert_eq!(ledger.owner_snapshot(gamma_owner).unwrap().backed_bytes, 0);
        assert_eq!(
            ledger.snapshot().domain(dev).committed_physical_bytes(),
            baseline_dev_committed + 21_500 * MIB_BYTES
        );
        let (_, sum_only_a) = manager.snapshot();
        assert_eq!(sum_only_a.resident_engines, vec!["alpha".to_string()]);

        // 6. Shutdown drains remaining workers cleanly to baseline.
        drop(lease_a);
        manager.stop_all();
        let end_snap = ledger.snapshot();
        assert_eq!(end_snap.domain(dev).backed_bytes, 0);
        assert_eq!(
            end_snap.domain(dev).committed_physical_bytes(),
            baseline_dev_committed
        );
    }

    #[tokio::test]
    async fn concurrent_admission_race_and_same_target_coalescing() {
        if !crate::test_support::enter_without_host_ledger(
            "server::residency::tests::concurrent_admission_race_and_same_target_coalescing",
        ) {
            return;
        }
        if !python3_available() {
            eprintln!(
                "SKIPPED concurrent_admission_race_and_same_target_coalescing: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let vram_dir = dir.path().join("vram-race");
        let beta_dir = dir.path().join("beta-flint");
        let gamma_dir = dir.path().join("gamma-flint");
        std::fs::create_dir_all(&beta_dir).expect("beta_dir");
        std::fs::create_dir_all(&gamma_dir).expect("gamma_dir");
        write_test_flint_gguf(&beta_dir.join("model.gguf"), 1, 256);
        write_test_flint_gguf(&gamma_dir.join("model.gguf"), 1, 256);

        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"alpha": 21576, "beta": 1400, "gamma": 1400}"#,
            None,
            None,
        );
        let cfg_path = dir.path().join("race-co-res.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 3,
                    "co_resident_admission": true,
                    "drain_timeout_secs": 10,
                    "load_timeout_secs": 15,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                    {"id": "beta", "family": "flint", "model": "beta", "model_dir": beta_dir, "tokenizer_dir": beta_dir, "context_limit": 512, "kv_cache": {"enabled": false}},
                    {"id": "gamma", "family": "flint", "model": "gamma", "model_dir": gamma_dir, "tokenizer_dir": gamma_dir, "context_limit": 512, "kv_cache": {"enabled": false}}
                ]
            })
            .to_string(),
        )
        .expect("write race cfg");
        let config = Config::from_file(&cfg_path).expect("parse race cfg");
        let policy = config.residency.clone().expect("policy");
        let probe = make_vram_dir_probe(vram_dir, 1000, 24576);
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("race manager"),
        );
        let ledger = manager.resource_ledger_arc();
        let dev = ledger.canonical_device_domain();
        let baseline_dev_committed = ledger.snapshot().domain(dev).committed_physical_bytes();

        // Alpha uses 21,576 MiB out of 23,576 MiB available -> 2,000 MiB left (enough for AT MOST ONE
        // of beta or gamma, each needing ~1,347 MiB and taking 1,400 MiB).
        let lease_a = manager.ensure_resident("alpha").await.expect("load alpha");
        let (res_b, res_c) = tokio::join!(
            manager.ensure_resident("beta"),
            manager.ensure_resident("gamma")
        );
        let (winner_id, winner_lease, loser_refusal) = match (res_b, res_c) {
            (Ok(w), Err(l)) => ("beta", w, l),
            (Err(l), Ok(w)) => ("gamma", w, l),
            (Ok(_), Ok(_)) => panic!("racing admissions overcommitted remaining capacity!"),
            (Err(e1), Err(e2)) => panic!("both failed unexpectedly: {e1:?} vs {e2:?}"),
        };
        assert!(loser_refusal.message.starts_with("memory_plan: "));
        assert!(loser_refusal.retry_after_secs.is_none());
        let loser_id = if winner_id == "beta" { "gamma" } else { "beta" };

        let (rows, summary) = manager.snapshot();
        assert_eq!(summary.resident_engines.len(), 2);
        assert!(summary.resident_engines.contains(&"alpha".to_string()));
        assert!(summary.resident_engines.contains(&winner_id.to_string()));
        let loser_row = rows.iter().find(|r| r.id == loser_id).expect("loser row");
        assert_eq!(loser_row.residency_state, "dormant");

        // Same-target concurrent calls to the already-admitted winner coalesce cleanly (`load_count == 1`).
        drop(winner_lease);
        let (w1, w2) = tokio::join!(
            manager.ensure_resident(winner_id),
            manager.ensure_resident(winner_id)
        );
        drop(w1.expect("coalesced lease 1"));
        drop(w2.expect("coalesced lease 2"));
        let (rows_after, _) = manager.snapshot();
        let winner_row = rows_after
            .iter()
            .find(|r| r.id == winner_id)
            .expect("winner row");
        assert_eq!(winner_row.load_count, 1);

        let snap = ledger.snapshot();
        assert_eq!(snap.domain(dev).outstanding_credits, 0);
        assert_eq!(
            snap.domain(dev).committed_physical_bytes(),
            baseline_dev_committed + (21_576 + 1_400) * MIB_BYTES
        );

        drop(lease_a);
        manager.stop_all();
        assert_eq!(
            ledger.snapshot().domain(dev).committed_physical_bytes(),
            baseline_dev_committed
        );
    }

    #[tokio::test]
    async fn failed_co_resident_spawn_and_mid_load_cancellation_and_crash_recovery() {
        if !crate::test_support::enter_without_host_ledger(
            "server::residency::tests::failed_co_resident_spawn_and_mid_load_cancellation_and_crash_recovery",
        ) {
            return;
        }
        if !python3_available() {
            eprintln!(
                "SKIPPED failed_co_resident_spawn_and_mid_load_cancellation_and_crash_recovery: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let vram_dir = dir.path().join("vram-faults");
        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"alpha": 4000, "slow": 1000, "crasher": 2000}"#,
            Some("broken"),
            Some(r#"{"slow": 0.35}"#),
        );

        let cfg_path = dir.path().join("faults-co-res.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 3,
                    "co_resident_admission": true,
                    "drain_timeout_secs": 10,
                    "load_timeout_secs": 15,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                    {"id": "broken", "family": "fake", "model": "broken", "model_dir": "/tmp/b", "tokenizer_dir": "/tmp/t"},
                    {"id": "slow", "family": "fake", "model": "slow", "model_dir": "/tmp/s", "tokenizer_dir": "/tmp/t"},
                    {"id": "crasher", "family": "fake", "model": "crasher", "model_dir": "/tmp/c", "tokenizer_dir": "/tmp/t"}
                ]
            })
            .to_string(),
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe = make_vram_dir_probe(vram_dir.clone(), 1000, 24576);
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![]).with_residency(Arc::clone(&manager)));
        let app = router(state);
        let ledger = manager.resource_ledger_arc();
        let dev = ledger.canonical_device_domain();
        let baseline_dev_committed = ledger.snapshot().domain(dev).committed_physical_bytes();
        let alpha_owner = manager.slot_owner_id("alpha").expect("alpha owner");
        let broken_owner = manager.slot_owner_id("broken").expect("broken owner");
        let slow_owner = manager.slot_owner_id("slow").expect("slow owner");
        let crasher_owner = manager.slot_owner_id("crasher").expect("crasher owner");

        // A. Failed second-model load releases reservation atomically and leaves alpha serving.
        let lease_a = manager.ensure_resident("alpha").await.expect("load alpha");
        let refusal = match manager.ensure_resident("broken").await {
            Ok(_) => panic!("broken worker must fail startup"),
            Err(err) => err,
        };
        assert!(!refusal.message.starts_with("memory_plan: "));
        assert!(refusal.retry_after_secs.is_some());
        assert_eq!(ledger.snapshot().domain(dev).outstanding_credits, 0);
        assert_eq!(ledger.owner_snapshot(broken_owner).unwrap().backed_bytes, 0);
        assert_eq!(
            ledger.owner_snapshot(alpha_owner).unwrap().backed_bytes,
            4000 * MIB_BYTES
        );
        let (st_a, _, _) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "alpha", "messages": [{"role": "user", "content": "alive"}]}),
            ),
        )
        .await;
        assert_eq!(st_a, StatusCode::OK);

        // B. Caller cancellation mid-load: detached load finishes safely without leaking inflight
        //    leases or reservation credits.
        assert!(
            tokio::time::timeout(Duration::from_millis(120), manager.ensure_resident("slow"))
                .await
                .is_err(),
            "caller should cancel while slow worker is still sleeping"
        );
        let settle_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let settled = {
                let inner = manager.inner.lock().unwrap_or_else(poison);
                inner
                    .slots
                    .iter()
                    .find(|s| s.spec.id == "slow")
                    .is_some_and(|slow| {
                        matches!(slow.phase, SlotPhase::Resident(_)) && slow.inflight == 0
                    })
            };
            if settled {
                break;
            }
            assert!(
                Instant::now() < settle_deadline,
                "detached slow worker load did not settle cleanly without leaked inflight lease"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(ledger.snapshot().domain(dev).outstanding_credits, 0);
        assert_eq!(
            ledger.owner_snapshot(slow_owner).unwrap().backed_bytes,
            1000 * MIB_BYTES
        );

        // C. Unexpected crash (`SIGKILL`) of multiple resident co-resident workers is reported
        //    failed on `/v1/engines` while alpha keeps serving; next request reaps ALL dead
        //    workers in one pass, releases their old allocations cleanly without double counting,
        //    and reloads the requested target cleanly.
        drop(
            manager
                .ensure_resident("crasher")
                .await
                .expect("load crasher"),
        );
        assert_eq!(
            ledger.owner_snapshot(crasher_owner).unwrap().backed_bytes,
            2000 * MIB_BYTES
        );
        {
            let inner = manager.inner.lock().unwrap_or_else(poison);
            for dead_id in ["slow", "crasher"] {
                let slot = inner.slots.iter().find(|s| s.spec.id == dead_id).unwrap();
                if let SlotPhase::Resident(ref w) = slot.phase
                    && let Some(mut process) = w.process.lock().unwrap_or_else(poison).take()
                {
                    let _ = process.child.kill();
                    let _ = process.child.wait();
                }
            }
        }
        let _ = std::fs::remove_file(vram_dir.join("slow"));
        let _ = std::fs::remove_file(vram_dir.join("crasher"));
        let (rows_crashed, _) = manager.snapshot();
        for dead_id in ["slow", "crasher"] {
            let row = rows_crashed.iter().find(|r| r.id == dead_id).unwrap();
            assert_eq!((row.state, row.residency_state), ("error", "failed"));
        }

        let lease_reloaded = manager
            .ensure_resident("crasher")
            .await
            .expect("all dead workers are reaped in one pass and target reloads");
        let (rows_after_reap, _) = manager.snapshot();
        let slow_after_reap = rows_after_reap.iter().find(|r| r.id == "slow").unwrap();
        assert_eq!(
            (slow_after_reap.state, slow_after_reap.residency_state),
            ("stopped", "dormant")
        );
        assert_eq!(ledger.owner_snapshot(slow_owner).unwrap().backed_bytes, 0);
        assert_eq!(
            ledger.owner_snapshot(crasher_owner).unwrap().backed_bytes,
            2000 * MIB_BYTES
        );
        assert_eq!(
            ledger.snapshot().domain(dev).committed_physical_bytes(),
            baseline_dev_committed + (4000 + 2000) * MIB_BYTES
        );
        drop(lease_reloaded);

        // D. Unified-memory ResidencyManager fails closed on co-resident admission without touching
        //    discrete VRAM probes.
        let unified_mgr = Arc::new(
            ResidencyManager::from_config_with_domain(
                &config,
                config.residency.clone().unwrap(),
                Some(dir.path().join("mock-co-resident-worker.py")),
                Arc::new(|| {
                    Some(VramReading {
                        used_mib: 1000,
                        total_mib: 24576,
                    })
                }),
                PhysicalBackendDomain::UnifiedMemory,
                None,
            )
            .expect("unified test manager"),
        );
        let u_lease_a = unified_mgr
            .ensure_resident("alpha")
            .await
            .expect("first slot loads on unified manager");
        let u_err = match unified_mgr.ensure_resident("slow").await {
            Ok(_) => panic!("second slot must fail closed on unified topology"),
            Err(err) => err,
        };
        assert!(
            u_err.message.starts_with("memory_plan: ") && u_err.message.contains("unified"),
            "{:?}",
            u_err.message
        );
        drop(u_lease_a);
        unified_mgr.stop_all();

        drop(lease_a);
        manager.stop_all();
        assert_eq!(
            ledger.snapshot().domain(dev).committed_physical_bytes(),
            baseline_dev_committed
        );
    }

    #[tokio::test]
    async fn co_resident_estimator_receipts_and_overshoot_rollback() {
        if !python3_available() {
            eprintln!(
                "SKIPPED co_resident_estimator_receipts_and_overshoot_rollback: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let vram_dir = dir.path().join("vram-overshoot");
        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"alpha": 20000, "mild": 600, "runaway": 3200}"#,
            None,
            None,
        );
        let cfg_path = dir.path().join("overshoot-co-res.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 3,
                    "co_resident_admission": true,
                    "drain_timeout_secs": 10,
                    "load_timeout_secs": 15,
                    "vram_tolerance_mib": 128
                },
                "engines": [
                    {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                    {"id": "mild", "family": "fake", "model": "mild", "model_dir": "/tmp/m", "tokenizer_dir": "/tmp/t"},
                    {"id": "runaway", "family": "fake", "model": "runaway", "model_dir": "/tmp/r", "tokenizer_dir": "/tmp/t"}
                ]
            })
            .to_string(),
        )
        .expect("write overshoot cfg");
        let config = Config::from_file(&cfg_path).expect("parse overshoot cfg");
        let policy = config.residency.clone().expect("policy");
        // Total 24,576 MiB - 1,000 MiB baseline = 23,576 MiB domain capacity.
        let probe = make_vram_dir_probe(vram_dir.clone(), 1000, 24_576);
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("overshoot manager"),
        );
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![]).with_residency(Arc::clone(&manager)));
        let app = router(state);
        let ledger = manager.resource_ledger_arc();
        let dev = ledger.canonical_device_domain();
        let alpha_owner = manager.slot_owner_id("alpha").expect("alpha owner");
        let mild_owner = manager.slot_owner_id("mild").expect("mild owner");
        let runaway_owner = manager.slot_owner_id("runaway").expect("runaway owner");

        // 1. First load records best-effort planned/observed estimator telemetry (alpha fake:
        //    planned 512 MiB, observed 20,000 MiB -> leaves 3,576 MiB free).
        let lease_a = manager.ensure_resident("alpha").await.expect("load alpha");
        {
            let (_, snap) = manager.snapshot();
            let sw = snap.switches.last().expect("alpha receipt");
            assert_eq!(sw.planned_device_bytes, Some(512 * MIB_BYTES));
            assert_eq!(sw.observed_device_delta_bytes, Some(20_000 * MIB_BYTES));
            assert_eq!(
                sw.estimator_delta_bytes,
                Some((20_000 - 512) as i64 * MIB_BYTES as i64)
            );
            assert_eq!(sw.estimator_outcome.as_deref(), Some("overshoot_admitted"));
        }

        // 2. Mild co-resident overshoot within ResourceLedger headroom is admitted and reconciled
        //    accurately (`planned = 512 MiB`, `observed = 600 MiB`, leaving 2,976 MiB headroom).
        let lease_m = manager.ensure_resident("mild").await.expect("load mild");
        {
            let (_, snap) = manager.snapshot();
            let sw = snap.switches.last().expect("mild receipt");
            assert_eq!(sw.planned_device_bytes, Some(512 * MIB_BYTES));
            assert_eq!(sw.observed_device_delta_bytes, Some(600 * MIB_BYTES));
            assert_eq!(sw.estimator_delta_bytes, Some(88 * MIB_BYTES as i64));
            assert_eq!(sw.estimator_outcome.as_deref(), Some("overshoot_admitted"));
            assert_eq!(
                ledger.owner_snapshot(mild_owner).unwrap().backed_bytes,
                600 * MIB_BYTES
            );
        }

        // 3. Runaway co-resident overshoot (plans 512 MiB <= 2,976 MiB headroom, actually takes
        //    3,200 MiB -> +2,688 MiB overshoot exceeds 2,976 - 512 = 2,464 MiB remaining headroom):
        //    must fail closed with `memory_plan:`, kill runaway cleanly, zero `outstanding_credits`
        //    and `backed_bytes`, restore runaway to Dormant, and leave alpha/mild serving.
        let runaway_err = match manager.ensure_resident("runaway").await {
            Ok(_) => panic!("post-load overshoot exceeding ResourceLedger headroom must roll back"),
            Err(err) => err,
        };
        assert!(
            runaway_err.message.starts_with("memory_plan: ")
                && runaway_err.message.contains("overshoot"),
            "{:?}",
            runaway_err.message
        );
        assert!(runaway_err.retry_after_secs.is_none());
        assert!(
            !vram_dir.join("runaway").exists(),
            "runaway child stopped cleanly"
        );
        assert_eq!(ledger.snapshot().domain(dev).outstanding_credits, 0);
        assert_eq!(
            ledger.owner_snapshot(runaway_owner).unwrap().backed_bytes,
            0
        );
        assert_eq!(
            ledger.owner_snapshot(alpha_owner).unwrap().backed_bytes,
            20_000 * MIB_BYTES
        );
        assert_eq!(
            ledger.owner_snapshot(mild_owner).unwrap().backed_bytes,
            600 * MIB_BYTES
        );
        let (rows_after_rollback, sum_after_rollback) = manager.snapshot();
        assert_eq!(
            sum_after_rollback.resident_engines,
            vec!["alpha".to_string(), "mild".to_string()]
        );
        let runaway_row = rows_after_rollback
            .iter()
            .find(|r| r.id == "runaway")
            .expect("runaway row");
        assert_eq!(
            (runaway_row.state, runaway_row.residency_state),
            ("stopped", "dormant")
        );
        assert!(runaway_row.error.is_none());

        let (st_a, _, _) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "alpha", "messages": [{"role": "user", "content": "alive"}]}),
            ),
        )
        .await;
        assert_eq!(st_a, StatusCode::OK);

        // 4. Once alpha unloads and frees 20,000 MiB, dormant rollback allows runaway to retry and
        //    load immediately without cooldown blockage.
        drop(lease_a);
        assert!(manager.unload_engine("alpha").await.expect("unload alpha"));
        let lease_r = manager
            .ensure_resident("runaway")
            .await
            .expect("runaway loads cleanly once capacity is freed");
        assert_eq!(
            ledger.owner_snapshot(runaway_owner).unwrap().backed_bytes,
            3_200 * MIB_BYTES
        );
        drop(lease_m);
        drop(lease_r);
        manager.stop_all();
        assert_eq!(ledger.snapshot().domain(dev).backed_bytes, 0);
    }

    #[tokio::test]
    async fn cross_manager_host_ledger_conservation_grants_and_crash_quarantine() {
        if !python3_available() {
            eprintln!(
                "SKIPPED cross_manager_host_ledger_conservation_grants_and_crash_quarantine: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let host_ledger_dir = dir.path().join("host-ledger-cp");
        let vram_dir = dir.path().join("vram-cp");
        let grant_dir = dir.path().join("grants-cp");
        std::fs::create_dir_all(&host_ledger_dir).expect("host_ledger_dir");
        std::fs::create_dir_all(&grant_dir).expect("grant_dir");

        let omega_dir = dir.path().join("omega-cp-flint");
        let gamma_dir = dir.path().join("gamma-cp-flint");
        let delta_dir = dir.path().join("delta-cp-flint");
        for d in [&omega_dir, &gamma_dir, &delta_dir] {
            std::fs::create_dir_all(d).expect("flint dir");
        }
        write_test_flint_gguf(&omega_dir.join("model.gguf"), 32, 256);
        write_test_flint_gguf(&gamma_dir.join("model.gguf"), 1, 256);
        write_test_flint_gguf(&delta_dir.join("model.gguf"), 1, 256);

        let base_script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"alpha": 21000, "mid": 21500, "omega": 3200, "gamma": 1400, "delta": 1400, "strict": 400}"#,
            None,
            None,
        );
        let base_src = std::fs::read_to_string(&base_script).expect("read mock script");
        let patched_src = base_src.replace(
            "vram_dir = pathlib.Path(",
            &format!(
                concat!(
                    "grant_val = os.environ.get({env_name:?})\n",
                    "if grant_val is not None:\n",
                    "    (pathlib.Path({grant_dir:?}) / f\"{{eid}}.json\").write_text(grant_val)\n",
                    "vram_dir = pathlib.Path(",
                ),
                env_name = HOST_LEDGER_WORKER_GRANT_ENV,
                grant_dir = grant_dir,
            ),
        );
        let script = dir.path().join("mock-cp-worker.py");
        std::fs::write(&script, patched_src).expect("write mock-cp-worker");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let write_cfg = |name: &str, max_resident: usize, engines_json: Value| {
            let path = dir.path().join(name);
            std::fs::write(
                &path,
                json!({
                    "listen": "127.0.0.1:0",
                    "api_key_env": "ENGINESRV_KEY",
                    "residency": {
                        "max_resident": max_resident,
                        "co_resident_admission": true,
                        "drain_timeout_secs": 10,
                        "load_timeout_secs": 15,
                        "vram_tolerance_mib": 128
                    },
                    "engines": engines_json,
                })
                .to_string(),
            )
            .expect("write cfg");
            let cfg = Config::from_file(&path).expect("parse cfg");
            let policy = cfg.residency.clone().expect("policy");
            (cfg, policy)
        };

        let (cfg_a, pol_a) = write_cfg(
            "cfg-a.json",
            1,
            json!([
                {"id": "alpha", "family": "fake", "model": "alpha", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/t"},
                {"id": "mid", "family": "fake", "model": "mid", "model_dir": "/tmp/m", "tokenizer_dir": "/tmp/t"},
                {"id": "strict", "family": "fake", "model": "strict", "model_dir": "/tmp/s", "tokenizer_dir": "/tmp/t"}
            ]),
        );
        let (cfg_b, pol_b) = write_cfg(
            "cfg-b.json",
            2,
            json!([
                {"id": "omega", "family": "flint", "model": "omega", "model_dir": omega_dir, "tokenizer_dir": omega_dir, "context_limit": 32768, "kv_cache": {"enabled": false}},
                {"id": "gamma", "family": "flint", "model": "gamma", "model_dir": gamma_dir, "tokenizer_dir": gamma_dir, "context_limit": 512, "kv_cache": {"enabled": false}}
            ]),
        );
        let (cfg_c, pol_c) = write_cfg(
            "cfg-c.json",
            1,
            json!([
                {"id": "delta", "family": "flint", "model": "delta", "model_dir": delta_dir, "tokenizer_dir": delta_dir, "context_limit": 512, "kv_cache": {"enabled": false}}
            ]),
        );

        let probe = make_vram_dir_probe(vram_dir.clone(), 1_000, 24_576);
        let mgr_a = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_a,
                pol_a,
                Some(script.clone()),
                Arc::clone(&probe),
                host_ledger_dir.clone(),
            )
            .expect("mgr_a"),
        );
        let mgr_b = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_b,
                pol_b,
                Some(script.clone()),
                Arc::clone(&probe),
                host_ledger_dir.clone(),
            )
            .expect("mgr_b"),
        );
        let mgr_c = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_c,
                pol_c,
                Some(script.clone()),
                Arc::clone(&probe),
                host_ledger_dir.clone(),
            )
            .expect("mgr_c"),
        );

        let ledger_a = mgr_a.resource_ledger_arc();
        let ledger_b = mgr_b.resource_ledger_arc();
        let dev = ledger_a.canonical_device_domain();
        assert_eq!(ledger_a.domain_headroom(dev), 23_576 * MIB_BYTES);
        assert_eq!(ledger_b.domain_headroom(dev), 23_576 * MIB_BYTES);

        // 1. Manager A loads alpha (21,000 MiB): receives valid FIFI_HOST_LEDGER_WORKER_GRANT and
        //    reduces Manager B's cross-process aggregate headroom immediately to 2,576 MiB.
        let lease_alpha = mgr_a.ensure_resident("alpha").await.expect("load alpha");
        assert_eq!(ledger_b.domain_headroom(dev), 2_576 * MIB_BYTES);
        let alpha_grant_raw =
            std::fs::read_to_string(grant_dir.join("alpha.json")).expect("alpha grant env");
        let alpha_grant = crate::family::mem::decode_worker_grant_env(&alpha_grant_raw)
            .expect("decode alpha grant");
        assert_eq!(alpha_grant.directory, host_ledger_dir);
        assert_eq!(alpha_grant.parent_pid, std::process::id());
        assert_eq!(
            Some(alpha_grant.parent_instance_id),
            ledger_a.cross_process_instance_id()
        );
        assert!(!alpha_grant.strict_ceiling);

        // 2. Manager B refuses oversized omega (> 2,576 MiB) pre-spawn, leaving alpha undisturbed.
        let omega_err = match mgr_b.ensure_resident("omega").await {
            Ok(_) => panic!("cross-process admission should refuse oversized omega"),
            Err(err) => err,
        };
        assert!(
            omega_err.message.starts_with("memory_plan: "),
            "{omega_err:?}"
        );
        assert!(omega_err.retry_after_secs.is_none());
        assert_eq!(mgr_b.snapshot().1.resident_engines, Vec::<String>::new());

        // 3. Child claiming alpha's grant preserves conservation without double-counting, while an
        //    owner-independent VMM quarantine persisted in a real child survives child SIGKILL.
        let mut sleep_child = Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("spawn child pid");
        let child_pid = sleep_child.id();
        use crate::kernels::vmm_core::VmmAccountingHooks;
        let child_ledger = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            24_576 * MIB_BYTES,
            2_576 * MIB_BYTES,
            0,
            0,
        ));
        child_ledger
            .attach_host_ledger_for_pid(
                host_ledger_dir.clone(),
                child_pid,
                alpha_grant.device_key.clone(),
                Some(alpha_grant.clone()),
            )
            .expect("attach child ledger");
        let child_inst_id = child_ledger
            .cross_process_instance_id()
            .expect("child inst id");
        let child_owner = child_ledger.register_owner(ResourceOwnerKind::Engine, "alpha-child");
        let child_alloc = child_ledger
            .try_reserve(
                child_owner,
                dev,
                ResourceCategory::DenseWeights,
                18_000 * MIB_BYTES,
            )
            .expect("child backed reserve inside parent grant")
            .commit();
        // Zero double-counting: aggregate headroom stays 2,576 MiB because max(21_000, 18_000) == 21_000.
        assert_eq!(ledger_b.domain_headroom(dev), 2_576 * MIB_BYTES);

        let vmm_hooks = child_ledger.device_vmm_hooks(child_owner, ResourceCategory::GlobalKv);
        let q_credit = vmm_hooks
            .reserve_physical(600 * MIB_BYTES)
            .expect("reserve 600 MiB for VMM handle");
        let q_handle = vmm_hooks.commit_allocated(q_credit);
        vmm_hooks.mark_quarantined(&q_handle, "cuda_driver_unmap_failed");
        // Child's healthy_backed stays 18_000 (< 21_000), while 600 MiB quar reduces headroom to 1,976 MiB.
        assert_eq!(ledger_b.domain_headroom(dev), 1_976 * MIB_BYTES);

        // Kill child unexpectedly: `.phys.` record is reaped, while `quar.` survives cleanly.
        let _ = sleep_child.kill();
        let _ = sleep_child.wait();
        let reaped = HostLedger::reap_stale_in_dir(&host_ledger_dir).expect("reap dead child");
        assert!(
            reaped.peers.iter().all(|p| p.pid != child_pid),
            "dead child .phys. must be reaped"
        );
        assert_eq!(reaped.quarantines.len(), 1);
        assert_eq!(reaped.quarantines[0].bytes, 600 * MIB_BYTES);
        assert_eq!(ledger_b.domain_headroom(dev), 1_976 * MIB_BYTES);
        drop(child_alloc);
        drop(child_ledger);

        // Confirm explicit release recovers the quarantined 600 MiB and rejects double-release.
        let released = HostLedger::confirm_cross_process_quarantined_release(
            &host_ledger_dir,
            child_inst_id,
            q_handle.id,
            600 * MIB_BYTES,
        )
        .expect("confirm quarantine release");
        assert_eq!(released, 600 * MIB_BYTES);
        assert!(
            HostLedger::confirm_cross_process_quarantined_release(
                &host_ledger_dir,
                child_inst_id,
                q_handle.id,
                600 * MIB_BYTES,
            )
            .is_err()
        );
        assert_eq!(ledger_b.domain_headroom(dev), 2_576 * MIB_BYTES);

        // 4. Switch Manager A from alpha (21,000) to mid (21,500 -> leaves 2,076 MiB < 2 * 1,476 MiB).
        //    Concurrent race between Manager B (gamma) and Manager C (delta) must admit at most ONE.
        drop(lease_alpha);
        let lease_mid = mgr_a.ensure_resident("mid").await.expect("load mid");
        assert_eq!(ledger_b.domain_headroom(dev), 2_076 * MIB_BYTES);
        let (res_b, res_c) = tokio::join!(
            mgr_b.ensure_resident("gamma"),
            mgr_c.ensure_resident("delta")
        );
        let winner = match (res_b, res_c) {
            (Ok(l), Err(e)) => {
                assert!(e.message.starts_with("memory_plan: "), "{e:?}");
                l
            }
            (Err(e), Ok(l)) => {
                assert!(e.message.starts_with("memory_plan: "), "{e:?}");
                l
            }
            (Ok(_), Ok(_)) => panic!("cross-manager race overcommitted aggregate GPU VRAM!"),
            (Err(e1), Err(e2)) => panic!("both cross-manager races failed: {e1:?} vs {e2:?}"),
        };
        assert_eq!(ledger_a.domain_headroom(dev), 676 * MIB_BYTES);
        drop(winner);
        drop(lease_mid);
        mgr_b.stop_all();
        mgr_c.stop_all();
        mgr_a.stop_all();

        // 5. Strict worker grants propagate `strict_ceiling = true` and reject child overrun.
        let strict_mgr = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_a,
                cfg_a.residency.clone().unwrap(),
                Some(script),
                probe,
                host_ledger_dir.clone(),
            )
            .expect("strict_mgr")
            .with_strict_worker_grants(true),
        );
        let lease_s = strict_mgr
            .ensure_resident("strict")
            .await
            .expect("load strict");
        let strict_grant_raw =
            std::fs::read_to_string(grant_dir.join("strict.json")).expect("strict grant env");
        let strict_grant = crate::family::mem::decode_worker_grant_env(&strict_grant_raw)
            .expect("decode strict grant");
        assert!(strict_grant.strict_ceiling);
        let strict_child = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            24_576 * MIB_BYTES,
            24_576 * MIB_BYTES,
            0,
            0,
        ));
        strict_child
            .attach_host_ledger(
                host_ledger_dir.clone(),
                strict_grant.device_key.clone(),
                Some(strict_grant.clone()),
            )
            .expect("attach strict child");
        let s_inst = strict_child.cross_process_instance_id().expect("s_inst");
        let s_owner = strict_child.register_owner(ResourceOwnerKind::Engine, "strict-child");
        let ceil = strict_grant.authorized_bytes[dev.index()];
        assert!(
            strict_child
                .try_reserve(
                    s_owner,
                    dev,
                    ResourceCategory::DenseWeights,
                    ceil.saturating_add(MIB_BYTES),
                )
                .is_err(),
            "strict grant must cap child allocations even when global VRAM headroom remains"
        );
        // NB3: strict child's own quarantined handle reduces remaining strict grant headroom.
        let sq_hooks = strict_child.device_vmm_hooks(s_owner, ResourceCategory::GlobalKv);
        let sq_tok = sq_hooks.commit_allocated(sq_hooks.reserve_physical(200 * MIB_BYTES).unwrap());
        sq_hooks.mark_quarantined(&sq_tok, "strict_quar_cap_test");
        assert!(
            strict_child
                .try_reserve(
                    s_owner,
                    dev,
                    ResourceCategory::DenseWeights,
                    ceil.saturating_sub(180 * MIB_BYTES),
                )
                .is_err(),
            "strict grant ceiling must account for child's own quarantined bytes"
        );
        let sq_fit = strict_child
            .try_reserve(
                s_owner,
                dev,
                ResourceCategory::DenseWeights,
                ceil.saturating_sub(200 * MIB_BYTES),
            )
            .expect("remaining strict headroom after own quarantine succeeds");
        drop(sq_fit);
        drop(strict_child);
        HostLedger::confirm_cross_process_quarantined_release(
            &host_ledger_dir,
            s_inst,
            sq_tok.id,
            200 * MIB_BYTES,
        )
        .expect("cleanup strict quarantine");
        drop(lease_s);
        strict_mgr.stop_all();
    }

    #[tokio::test]
    async fn cross_manager_cold_start_concurrent_admission_race_prevents_overcommit() {
        if !python3_available() {
            eprintln!(
                "SKIPPED cross_manager_cold_start_concurrent_admission_race_prevents_overcommit: no python3 in PATH"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let host_ledger_dir = dir.path().join("cold-host-ledger");
        let vram_dir = dir.path().join("cold-vram");
        std::fs::create_dir_all(&host_ledger_dir).expect("cold-host-ledger");

        let cold_a_dir = dir.path().join("cold-a-flint");
        let cold_b_dir = dir.path().join("cold-b-flint");
        std::fs::create_dir_all(&cold_a_dir).expect("cold_a_dir");
        std::fs::create_dir_all(&cold_b_dir).expect("cold_b_dir");
        // Each flint model @ 32K ctx plans ~2,499 MiB (>= 1,500 MiB): fits individually on 3,000 MiB
        // free VRAM, but CANNOT both fit concurrently (`4,998 MiB > 3,000 MiB`).
        write_test_flint_gguf(&cold_a_dir.join("model.gguf"), 16, 256);
        write_test_flint_gguf(&cold_b_dir.join("model.gguf"), 16, 256);

        let script = write_vram_tracked_mock_worker(
            dir.path(),
            &vram_dir,
            r#"{"cold_a": 2200, "cold_b": 2200, "overshoot": 1200}"#,
            None,
            None,
        );

        let write_single_cfg = |name: &str, engine_json: Value| {
            let path = dir.path().join(name);
            std::fs::write(
                &path,
                json!({
                    "listen": "127.0.0.1:0",
                    "api_key_env": "ENGINESRV_KEY",
                    "residency": {
                        "max_resident": 1,
                        "drain_timeout_secs": 10,
                        "load_timeout_secs": 15,
                        "vram_tolerance_mib": 128
                    },
                    "engines": [engine_json],
                })
                .to_string(),
            )
            .expect("write cfg");
            let cfg = Config::from_file(&path).expect("parse cfg");
            let pol = cfg.residency.clone().expect("policy");
            (cfg, pol)
        };

        let (cfg_a, pol_a) = write_single_cfg(
            "cold-a.json",
            json!({"id": "cold_a", "family": "flint", "model": "cold_a", "model_dir": cold_a_dir, "tokenizer_dir": cold_a_dir, "context_limit": 32768, "kv_cache": {"enabled": false}}),
        );
        let (cfg_b, pol_b) = write_single_cfg(
            "cold-b.json",
            json!({"id": "cold_b", "family": "flint", "model": "cold_b", "model_dir": cold_b_dir, "tokenizer_dir": cold_b_dir, "context_limit": 32768, "kv_cache": {"enabled": false}}),
        );
        let (cfg_o, pol_o) = write_single_cfg(
            "cold-o.json",
            json!({"id": "overshoot", "family": "fake", "model": "overshoot", "model_dir": "/tmp/o", "tokenizer_dir": "/tmp/t"}),
        );

        // Card total 4,000 MiB - 1,000 MiB baseline = 3,000 MiB available.
        let probe = make_vram_dir_probe(vram_dir.clone(), 1_000, 4_000);
        let mgr_a = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_a,
                pol_a,
                Some(script.clone()),
                Arc::clone(&probe),
                host_ledger_dir.clone(),
            )
            .expect("mgr_a"),
        );
        let mgr_b = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_b,
                pol_b,
                Some(script.clone()),
                Arc::clone(&probe),
                host_ledger_dir.clone(),
            )
            .expect("mgr_b"),
        );
        let ledger_a = mgr_a.resource_ledger_arc();
        let ledger_b = mgr_b.resource_ledger_arc();
        let dev = ledger_a.canonical_device_domain();
        assert_eq!(ledger_a.domain_headroom(dev), 3_000 * MIB_BYTES);
        assert_eq!(ledger_b.domain_headroom(dev), 3_000 * MIB_BYTES);

        // Both managers are completely cold (`remaining_live_residents == 0`). Concurrent cold-start
        // loads must still serialize atomically under HostLedger Step 1b: strictly ONE admitted!
        let (res_a, res_b) = tokio::join!(
            mgr_a.ensure_resident("cold_a"),
            mgr_b.ensure_resident("cold_b")
        );
        let (winner_id, winner_lease, winner_mgr, loser_id, loser_mgr, loser_err) =
            match (res_a, res_b) {
                (Ok(la), Err(eb)) => ("cold_a", la, &mgr_a, "cold_b", &mgr_b, eb),
                (Err(ea), Ok(lb)) => ("cold_b", lb, &mgr_b, "cold_a", &mgr_a, ea),
                (Ok(_), Ok(_)) => panic!("cold-start two-manager race overcommitted GPU VRAM!"),
                (Err(e1), Err(e2)) => panic!("both cold-start races failed: {e1:?} vs {e2:?}"),
            };
        assert!(
            loser_err.message.starts_with("memory_plan: "),
            "{loser_err:?}"
        );
        assert!(loser_err.retry_after_secs.is_none());
        assert_eq!(
            winner_mgr.snapshot().1.resident_engines,
            vec![winner_id.to_string()]
        );
        assert!(loser_mgr.snapshot().1.resident_engines.is_empty());
        assert!(!vram_dir.join(loser_id).exists());
        assert_eq!(ledger_a.domain_headroom(dev), 800 * MIB_BYTES);
        assert_eq!(ledger_b.domain_headroom(dev), 800 * MIB_BYTES);

        // While 800 MiB headroom remains, a cold third manager whose post-load delta (1,200 MiB)
        // overshoots its 512 MiB pre-spawn plan fails closed, stops its child, and rolls back cleanly.
        let mgr_o = Arc::new(
            ResidencyManager::from_config_with_host_ledger_dir(
                &cfg_o,
                pol_o,
                Some(script),
                probe,
                host_ledger_dir,
            )
            .expect("mgr_o"),
        );
        let overshoot_err = match mgr_o.ensure_resident("overshoot").await {
            Ok(_) => {
                panic!("cold-start post-load overshoot past HostLedger headroom must roll back")
            }
            Err(err) => err,
        };
        assert!(
            overshoot_err.message.starts_with("memory_plan: ")
                && overshoot_err.message.contains("overshoot"),
            "{overshoot_err:?}"
        );
        assert!(!vram_dir.join("overshoot").exists());
        assert!(mgr_o.snapshot().1.resident_engines.is_empty());
        assert_eq!(ledger_a.domain_headroom(dev), 800 * MIB_BYTES);

        drop(winner_lease);
        mgr_o.stop_all();
        mgr_a.stop_all();
        mgr_b.stop_all();
        assert_eq!(ledger_a.domain_headroom(dev), 3_000 * MIB_BYTES);
    }
}

#[cfg(test)]
mod resolved_excess_tests {
    use super::*;
    use crate::family::mem::resource_ledger::{ResourceCategory, ResourceOwnerKind};

    fn ledger() -> Arc<ResourceLedger> {
        Arc::new(ResourceLedger::discrete(
            24_576 * MIB_BYTES,
            4_096 * MIB_BYTES,
        ))
    }

    fn kv_owner(ledger: &Arc<ResourceLedger>, name: &str) -> ResourceOwnerId {
        ledger.register_owner(ResourceOwnerKind::PagedKv, name)
    }

    #[test]
    fn the_excess_returns_to_the_domain_exactly_once() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let before = ledger.domain_headroom(domain);
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        assert_eq!(ledger.domain_headroom(domain), before - 100);

        let kept = release_resolved_excess(reservation, 40).expect("the shrunk reservation");
        assert_eq!(kept.reserved_bytes(), 40);
        assert_eq!(
            ledger.domain_headroom(domain),
            before - 40,
            "the excess is back, and only the excess"
        );

        kept.cancel();
        assert_eq!(
            ledger.domain_headroom(domain),
            before,
            "settling the shrunk reservation returns the rest exactly once"
        );
    }

    #[test]
    fn nothing_backed_cancels_rather_than_committing_zero_bytes() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let before = ledger.domain_headroom(domain);
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        assert!(release_resolved_excess(reservation, 0).is_none());
        assert_eq!(ledger.domain_headroom(domain), before);
    }

    #[test]
    fn a_fully_backed_reservation_is_left_alone() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let before = ledger.domain_headroom(domain);
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        let kept = release_resolved_excess(reservation, 100).expect("the whole reservation");
        assert_eq!(kept.reserved_bytes(), 100);
        assert_eq!(ledger.domain_headroom(domain), before - 100);
        kept.cancel();
    }

    #[test]
    fn a_backing_above_the_plan_is_left_for_the_commitment() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        let kept = release_resolved_excess(reservation, 160).expect("the whole reservation");
        assert_eq!(
            kept.reserved_bytes(),
            100,
            "the commitment's own headroom check decides whether the extra may be taken"
        );
        kept.cancel();
    }

    #[test]
    fn another_workload_can_take_the_released_capacity() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let peer = kv_owner(&ledger, "peer");
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        let kept = release_resolved_excess(reservation, 40).expect("the shrunk reservation");
        let taken = ledger
            .try_reserve(peer, domain, ResourceCategory::GlobalKv, 60)
            .expect("the released capacity is available to another workload");
        assert_eq!(taken.reserved_bytes(), 60);
        taken.cancel();
        kept.cancel();
    }

    #[test]
    fn a_fallback_after_the_release_needs_a_fresh_reservation() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");
        let kept = release_resolved_excess(reservation, 40).expect("the shrunk reservation");
        // The released credits may already be gone; a larger representation asks for its own.
        let fresh = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("a fresh reservation for the fallback");
        assert_eq!(fresh.reserved_bytes(), 100);
        fresh.cancel();
        kept.cancel();
    }

    #[test]
    fn an_outstanding_commitment_keeps_its_credit() {
        let ledger = ledger();
        let domain = ledger.canonical_device_domain();
        let who = kv_owner(&ledger, "kv");
        let before = ledger.domain_headroom(domain);
        let reservation = ledger
            .try_reserve(who, domain, ResourceCategory::GlobalKv, 100)
            .expect("the provisional reservation");

        // 40 B backed and a 20 B promise not backed yet: the promise keeps its credit.
        let kept = release_resolved_excess(reservation, 60).expect("the retained reservation");
        assert_eq!(kept.reserved_bytes(), 60);
        assert_eq!(ledger.domain_headroom(domain), before - 60);

        kept.cancel();
        assert_eq!(ledger.domain_headroom(domain), before);
    }

    #[test]
    fn the_commitment_order_is_checked_before_committing() {
        assert!(validate_commit_order(100, 80, 40).is_ok());
        assert!(validate_commit_order(100, 100, 100).is_ok());
        assert!(validate_commit_order(0, 0, 0).is_ok());
        assert!(validate_commit_order(80, 100, 40).is_err());
        assert!(validate_commit_order(100, 40, 80).is_err());
    }
}

/// What the parent holds for one reservation at report time. The parent stays the reservation
/// owner. A report only describes what the worker committed under this commitment.
///
/// This and the reconciliation below are the bounded qualification fixture. They are qualified
/// here. They become a production path after reservation identity reaches the worker and the owners
/// report occupancy, liveness and outstanding credit.
#[cfg(test)]
struct ParentCommitment {
    reservation_id: String,
    commitment_version: u64,
    worker_instance_id: Option<String>,
    /// What the planning contract finalized for this category, and the credit the admission owner
    /// still owes. Both are the parent's own; a report may state them but cannot change them.
    finalized_requirement_bytes: u64,
    outstanding_credit_bytes: u64,
}

/// What one reconciliation did.
#[cfg(test)]
enum Reconciliation {
    /// The report was authoritative and the relinquished credit was released exactly once.
    Released {
        released_bytes: u64,
        kept: Option<LedgerReservation>,
    },
    /// The report could not authorize anything; the reservation is unchanged and the reason says
    /// which requirement withheld it.
    Retained { reason: &'static str },
}

/// Reconciles one reservation against one authoritative report, inside the parent's transaction.
///
/// A report never releases by itself. What the admission owner explicitly relinquished bounds the
/// amount released. The credit that must stay for the finalized requirement and any outstanding
/// commitment bounds it as well. Anything the report does not establish withholds the release
/// and keeps the commitment. The report must establish each of worker identity, reservation
/// identity, commitment version, the lifecycle invariant, occupancy, liveness, the finalized
/// requirement and the outstanding credit.
#[cfg(test)]
fn reconcile_reservation_from_report(
    reservation: LedgerReservation,
    category: ResourceCategory,
    report: &crate::family::mem::accounting_report::AccountingReport,
    commitment: &ParentCommitment,
    relinquished_credit_bytes: u64,
    settled: &mut std::collections::BTreeSet<(String, u64)>,
) -> Reconciliation {
    let key = (
        commitment.reservation_id.clone(),
        commitment.commitment_version,
    );
    if settled.contains(&key) {
        return Reconciliation::Retained {
            reason: "already settled",
        };
    }
    let reserved = reservation.reserved_bytes();
    let verified = match report.verified_excess(
        commitment.worker_instance_id.as_deref(),
        &commitment.reservation_id,
        commitment.commitment_version,
        0,
        crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
        category,
        &crate::family::mem::resource_ledger::CategoryCommitment {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            category,
            requirement_bytes: commitment.finalized_requirement_bytes,
            outstanding_credit_bytes: commitment.outstanding_credit_bytes,
        },
        reserved,
    ) {
        Ok(verified) => verified,
        Err(reason) => return Reconciliation::Retained { reason },
    };
    let release = verified.bytes().min(relinquished_credit_bytes);
    let retained = reserved.saturating_sub(release);
    let kept = release_resolved_excess(reservation, retained);
    let released_bytes = match &kept {
        Some(kept) => reserved.saturating_sub(kept.reserved_bytes()),
        None => reserved,
    };
    settled.insert(key);
    Reconciliation::Released {
        released_bytes,
        kept,
    }
}

#[cfg(test)]
mod report_reconciliation_tests {
    use super::*;
    use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };

    const GIB: u64 = 1 << 30;
    const DEV: PhysicalMemoryDomain = PhysicalMemoryDomain::DiscreteDevice;

    fn row(
        backed: u64,
        occupied: Option<u64>,
        live: Option<u64>,
        finalized: Option<u64>,
        outstanding: Option<u64>,
    ) -> CategoryAccounting {
        CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            category: ResourceCategory::GlobalKv,
            finalized_requirement_bytes: finalized,
            backed_bytes: backed,
            occupied_bytes: occupied,
            live_bytes: live,
            retained_bytes: None,
            sidecar_bytes: None,
            outstanding_credit_bytes: outstanding,
        }
    }

    fn report(
        worker: &str,
        reservation: &str,
        version: u64,
        row: CategoryAccounting,
    ) -> AccountingReport {
        AccountingReport {
            worker_instance_id: worker.to_owned(),
            reservation_id: Some(reservation.to_owned()),
            commitment_version: version,
            allocation_generation: 1,
            snapshot_sequence: 1,
            categories: vec![row],
        }
    }

    fn commitment(version: u64) -> ParentCommitment {
        ParentCommitment {
            reservation_id: "r1".to_owned(),
            commitment_version: version,
            worker_instance_id: Some("w1".to_owned()),
            finalized_requirement_bytes: 2 * GIB,
            outstanding_credit_bytes: 0,
        }
    }

    fn reserve(ledger: &Arc<ResourceLedger>, name: &str, bytes: u64) -> LedgerReservation {
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, name);
        ledger
            .try_reserve(owner, DEV, ResourceCategory::GlobalKv, bytes)
            .expect("the reservation fits")
    }

    #[test]
    fn a_valid_report_releases_once_and_another_workload_admits() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let reservation = reserve(&ledger, "a", 8 * GIB);
        let mut settled = std::collections::BTreeSet::new();
        let out = reconcile_reservation_from_report(
            reservation,
            ResourceCategory::GlobalKv,
            &report(
                "w1",
                "r1",
                3,
                row(2 * GIB, Some(GIB + GIB / 2), Some(GIB), None, None),
            ),
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        match out {
            Reconciliation::Released {
                released_bytes,
                kept,
            } => {
                assert_eq!(
                    released_bytes,
                    4 * GIB,
                    "only the relinquished credit is released"
                );
                assert_eq!(
                    kept.expect("a shrunk reservation").reserved_bytes(),
                    4 * GIB
                );
            }
            Reconciliation::Retained { reason } => panic!("expected a release, got {reason}"),
        }
        // The reclaimed capacity is real: a second workload admits against it.
        let second = reserve(&ledger, "b", 4 * GIB);
        assert_eq!(second.reserved_bytes(), 4 * GIB);
    }

    #[test]
    fn a_duplicate_report_never_releases_twice() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let mut settled = std::collections::BTreeSet::new();
        let valid = report(
            "w1",
            "r1",
            3,
            row(2 * GIB, Some(GIB), Some(GIB / 2), Some(2 * GIB), Some(0)),
        );
        let first = reconcile_reservation_from_report(
            reserve(&ledger, "a", 8 * GIB),
            ResourceCategory::GlobalKv,
            &valid,
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        assert!(matches!(first, Reconciliation::Released { .. }));
        let second = reconcile_reservation_from_report(
            reserve(&ledger, "b", 8 * GIB),
            ResourceCategory::GlobalKv,
            &valid,
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        assert!(matches!(
            second,
            Reconciliation::Retained {
                reason: "already settled"
            }
        ));
    }

    #[test]
    fn a_stale_commitment_version_authorizes_nothing() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let mut settled = std::collections::BTreeSet::new();
        let out = reconcile_reservation_from_report(
            reserve(&ledger, "a", 8 * GIB),
            ResourceCategory::GlobalKv,
            &report(
                "w1",
                "r1",
                2,
                row(2 * GIB, Some(GIB), Some(GIB / 2), Some(2 * GIB), Some(0)),
            ),
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        assert!(matches!(
            out,
            Reconciliation::Retained {
                reason: "stale commitment"
            }
        ));
    }

    #[test]
    fn an_absent_figure_is_never_read_as_zero() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let mut settled = std::collections::BTreeSet::new();
        for (row, reason) in [
            (
                row(2 * GIB, None, Some(GIB), Some(2 * GIB), Some(0)),
                "occupancy or liveness absent",
            ),
            (
                row(2 * GIB, Some(GIB), None, Some(2 * GIB), Some(0)),
                "occupancy or liveness absent",
            ),
            (
                row(2 * GIB, Some(GIB), Some(GIB / 2), Some(3 * GIB), Some(0)),
                "finalized requirement disagrees",
            ),
            (
                row(2 * GIB, Some(GIB), Some(GIB / 2), Some(2 * GIB), Some(GIB)),
                "outstanding credit disagrees",
            ),
        ] {
            let out = reconcile_reservation_from_report(
                reserve(&ledger, "a", 8 * GIB),
                ResourceCategory::GlobalKv,
                &report("w1", "r1", 3, row),
                &commitment(3),
                4 * GIB,
                &mut settled,
            );
            assert!(
                matches!(out, Reconciliation::Retained { reason: r } if r == reason),
                "{reason}"
            );
        }
    }

    #[test]
    fn a_broken_invariant_and_a_foreign_worker_are_refused() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let mut settled = std::collections::BTreeSet::new();
        let broken = reconcile_reservation_from_report(
            reserve(&ledger, "a", 8 * GIB),
            ResourceCategory::GlobalKv,
            &report(
                "w1",
                "r1",
                3,
                row(2 * GIB, Some(3 * GIB), Some(GIB), Some(2 * GIB), Some(0)),
            ),
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        assert!(matches!(
            broken,
            Reconciliation::Retained {
                reason: "invariant"
            }
        ));
        let foreign = reconcile_reservation_from_report(
            reserve(&ledger, "b", 8 * GIB),
            ResourceCategory::GlobalKv,
            &report(
                "w2",
                "r1",
                3,
                row(2 * GIB, Some(GIB), Some(GIB / 2), Some(2 * GIB), Some(0)),
            ),
            &commitment(3),
            4 * GIB,
            &mut settled,
        );
        assert!(matches!(
            foreign,
            Reconciliation::Retained {
                reason: "worker identity"
            }
        ));
    }

    #[test]
    fn growth_beyond_the_remaining_credit_needs_fresh_admission() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 4 * GIB));
        let mut settled = std::collections::BTreeSet::new();
        let out = reconcile_reservation_from_report(
            reserve(&ledger, "a", 20 * GIB),
            ResourceCategory::GlobalKv,
            &report(
                "w1",
                "r1",
                3,
                row(2 * GIB, Some(GIB), Some(GIB / 2), Some(2 * GIB), Some(0)),
            ),
            &commitment(3),
            18 * GIB,
            &mut settled,
        );
        assert!(matches!(out, Reconciliation::Released { .. }));
        // 2 GiB stays reserved and 18 GiB came back. A workload that wants the reclaimed capacity
        // reserves it afresh, and holds the handle: dropping it would return the credit at once.
        let _second = reserve(&ledger, "b", 18 * GIB);
        assert_eq!(ledger.domain_headroom(DEV), 4 * GIB);
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "c");
        assert!(
            ledger
                .try_reserve(owner, DEV, ResourceCategory::GlobalKv, 8 * GIB)
                .is_err(),
            "growth beyond what the domain still holds is refused"
        );
    }
}

/// What one report-driven reconciliation did.
pub(crate) struct ReportReconciliation {
    /// Bytes released back to the ledger, summed over the categories that were eligible.
    pub(crate) released_bytes: u64,
    /// Why nothing was released, in a reconciliation that released nothing.
    pub(crate) withheld: Option<&'static str>,
}

impl ResidencyManager {
    /// Reads the worker identity and accounting snapshot a resident worker currently publishes
    /// from one engine row. Both facts come from the same observation so a report can never be
    /// bound to an identity read from another row or another time.
    fn fetch_worker_accounting(
        addr: &str,
        key: &str,
        id: &str,
    ) -> Option<(
        Option<String>,
        crate::family::mem::accounting_report::AccountingReport,
    )> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(5)))
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let resp = agent
            .get(&format!("http://{addr}/v1/engines"))
            .header("authorization", format!("Bearer {key}"))
            .call()
            .ok()?;
        let body = serde_json::from_reader::<_, Value>(resp.into_body().into_reader()).ok()?;
        // The row is selected by the engine's own identity, never by position: a worker's status
        // page may carry several rows, and a report read from the wrong one must not reach the
        // transaction. The grant identity is checked separately against the report itself.
        let row = body["engines"]
            .as_array()?
            .iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some(id))?;
        let instance_id = row
            .get("instance_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let report = row
            .get("accounting")
            .and_then(|value| serde_json::from_value(value.clone()).ok())?;
        Some((instance_id, report))
    }

    /// Refreshes one resident worker's observation and reconciles that observation, for an
    /// eligible worker.
    ///
    /// Residency owns the observation, the eligibility decision and the parent transaction. The
    /// report never releases capacity by itself: the parent supplies the requirement and the
    /// outstanding credit, and only what exceeds them is released, per category. A category the
    /// report cannot account for keeps its commitment.
    pub(crate) fn refresh_and_reconcile(&self, id: &str) -> ReportReconciliation {
        let withheld = |reason| ReportReconciliation {
            released_bytes: 0,
            withheld: Some(reason),
        };
        let (addr, key, grant, generation, worker_instance_id) = {
            let inner = self.inner.lock().unwrap_or_else(poison);
            let Some(slot) = inner.slots.iter().find(|slot| slot.spec.id == id) else {
                return withheld("no resident slot");
            };
            let SlotPhase::Resident(worker) = &slot.phase else {
                return withheld("not resident");
            };
            let Some(grant) = slot.worker_grant.clone() else {
                return withheld("no parent grant");
            };
            (
                worker.addr.clone(),
                worker.key.clone(),
                grant,
                slot.load_count,
                worker.instance_id.clone(),
            )
        };

        // Observe outside every lock.
        let Some((row_instance_id, report)) = Self::fetch_worker_accounting(&addr, &key, id) else {
            return withheld("no observation");
        };
        // The report must name the worker the parent observed in the same row and, when the
        // worker was named at spawn, the same instance the parent holds. An absent or
        // contradictory identity withholds instead of becoming a wildcard.
        let expected_worker = match (worker_instance_id.as_deref(), row_instance_id.as_deref()) {
            (Some(parent), Some(row)) if parent != row => return withheld("worker identity"),
            (Some(parent), _) => Some(parent.to_owned()),
            (None, Some(row)) => Some(row.to_owned()),
            (None, None) => None,
        };

        let (commitments, identity, commitment_version, version, mut allocs) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let Some(slot) = inner.slots.iter_mut().find(|slot| slot.spec.id == id) else {
                return withheld("no resident slot");
            };
            if slot.load_count != generation {
                return withheld("worker replaced");
            }
            let Some(current) = slot.worker_grant.as_ref() else {
                return withheld("no parent grant");
            };
            if !Arc::ptr_eq(current, &grant) {
                return withheld("grant replaced");
            }
            let (identity, commitment_version) = grant.commitment();
            if report.reservation_id.as_deref() != Some(identity.as_str()) {
                return withheld("reservation identity");
            }
            if report.commitment_version != commitment_version {
                return withheld("stale commitment");
            }
            if report.allocation_generation == 0
                || !grant.accepts_allocation_generation(report.allocation_generation)
            {
                return withheld("allocation generation");
            }
            if !report.invariant_holds() {
                return withheld("invariant");
            }
            // The sequence is settled only once this reconciliation completes, so an aborted
            // attempt leaves the same snapshot eligible for a later one. Taking the allocations
            // is what serializes concurrent attempts.
            if report.snapshot_sequence <= grant.settled_sequence() {
                return withheld("stale or duplicate snapshot");
            }
            // Taking the allocations means this transaction is the only one that can release them.
            (
                grant.category_commitments(),
                identity,
                commitment_version,
                grant.reservation_version(),
                std::mem::take(&mut slot.resident_allocs),
            )
        };

        let outcome = (|| -> Option<u64> {
            // Every category is decided against the commitment this transaction read, and
            // nothing is released until the commitment is still the one that was read.
            let mut plan = Vec::new();
            for alloc in allocs.iter() {
                let category = alloc.category();
                // A commitment is matched by domain as well as category: the same category can
                // be owed in more than one physical domain once residency is hierarchical, and a
                // device obligation must never be satisfied by another domain's commitment.
                let Some(commitment) = commitments
                    .iter()
                    .find(|c| c.category == category && c.domain == alloc.domain())
                else {
                    continue;
                };
                // The report gate checks the worker identity, commitment version, allocation
                // generation, lifecycle invariant, row completeness and parent-agreed figures,
                // and computes only the excess above the obligation and reported backing.
                match report.verified_excess(
                    expected_worker.as_deref(),
                    &identity,
                    commitment_version,
                    grant.settled_allocation_generation(),
                    alloc.domain(),
                    category,
                    commitment,
                    alloc.backed_bytes(),
                ) {
                    Ok(excess) if excess.bytes() > 0 => plan.push(excess),
                    Ok(_) => {}
                    Err(_) => continue,
                }
            }
            #[cfg(test)]
            if let Some(hook) = BEFORE_RELEASE_HOOK.lock().unwrap_or_else(poison).as_ref() {
                hook(id);
            }
            // An eligibility decision taken against an earlier commitment or allocation
            // generation releases nothing at all, not even the categories already decided.
            if grant.reservation_version() != version
                || !grant.accepts_allocation_generation(report.allocation_generation)
            {
                return None;
            }
            let mut released = 0u64;
            for excess in plan {
                let Some(alloc) = allocs.iter_mut().find(|alloc| {
                    alloc.domain() == excess.domain() && alloc.category() == excess.category()
                }) else {
                    continue;
                };
                released = released.saturating_add(alloc.release_backed(excess));
            }
            Some(released)
        })();

        // The allocations go back to the slot that owns them; if that slot is gone, dropping them
        // returns the credit exactly once.
        let mut inner = self.inner.lock().unwrap_or_else(poison);
        if let Some(slot) = inner.slots.iter_mut().find(|slot| slot.spec.id == id)
            && slot.load_count == generation
        {
            slot.resident_allocs = allocs;
        }
        drop(inner);

        match outcome {
            Some(released) => {
                let _ = grant.claim_sequence(report.snapshot_sequence);
                let _ = grant.claim_allocation_generation(report.allocation_generation);
                if released > 0 {
                    grant.bump_reservation_version();
                }
                ReportReconciliation {
                    released_bytes: released,
                    withheld: None,
                }
            }
            None => withheld("commitment changed"),
        }
    }
}

/// Builds the category commitments carried by a worker grant. The commitments cover every device
/// reservation, plus any host persistent reservation the parent made, stated under
/// `ExpertWeights` on its own physical domain. So a host report can be reconciled against the
/// promise the parent owes.
fn grant_category_commitments(
    dev_reservations: &[(ResourceCategory, LedgerReservation)],
    host_persistent_reservation: Option<&LedgerReservation>,
) -> Vec<crate::family::mem::resource_ledger::CategoryCommitment> {
    let mut commitments: Vec<crate::family::mem::resource_ledger::CategoryCommitment> =
        dev_reservations
            .iter()
            .map(
                |(cat, res)| crate::family::mem::resource_ledger::CategoryCommitment {
                    domain: res.domain(),
                    category: *cat,
                    requirement_bytes: res.reserved_bytes(),
                    outstanding_credit_bytes: 0,
                },
            )
            .collect();
    if let Some(host_reservation) = host_persistent_reservation {
        commitments.push(crate::family::mem::resource_ledger::CategoryCommitment {
            domain: host_reservation.domain(),
            category: ResourceCategory::ExpertWeights,
            requirement_bytes: host_reservation.reserved_bytes(),
            outstanding_credit_bytes: 0,
        });
    }
    commitments
}

#[cfg(test)]
mod production_reclamation_tests {
    use super::*;
    use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
    use crate::family::mem::resource_ledger::{
        CategoryCommitment, ResourceCategory, ResourceOwnerKind,
    };
    use std::io::{Read, Write};
    use std::net::TcpListener;

    const GIB: u64 = 1024 * 1024 * 1024;
    const DEV: PhysicalMemoryDomain = PhysicalMemoryDomain::DiscreteDevice;

    /// Serves one engine row to every request, as a worker's `/v1/engines` does.
    fn serve(body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the observation port");
        let addr = listener
            .local_addr()
            .expect("observation address")
            .to_string();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut request = [0u8; 2048];
                let _ = stream.read(&mut request);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        addr
    }

    fn row_in(
        domain: PhysicalMemoryDomain,
        backed: u64,
        occupied: u64,
        live: u64,
    ) -> CategoryAccounting {
        CategoryAccounting {
            domain,
            category: ResourceCategory::GlobalKv,
            finalized_requirement_bytes: None,
            backed_bytes: backed,
            occupied_bytes: Some(occupied),
            live_bytes: Some(live),
            retained_bytes: None,
            sidecar_bytes: None,
            outstanding_credit_bytes: None,
        }
    }

    fn row(backed: u64, occupied: u64, live: u64) -> CategoryAccounting {
        row_in(DEV, backed, occupied, live)
    }

    /// The production caller reconciles a real observation against real committed capacity: it
    /// releases only what exceeds the parent's own requirement, a second workload then admits
    /// against the reclaimed capacity, growth keeps its credit, and cancellation releases nothing.
    #[test]
    fn the_production_caller_releases_verified_excess_and_a_second_workload_admits() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 1 },
              "engines": [
                {"id": "a", "family": "fake", "model": "a", "model_dir": "/tmp/a",
                 "tokenizer_dir": "/tmp/t", "context_limit": 1024}
              ]
            }"#,
        )
        .expect("write the coordinator config");
        let config = Config::from_file(&cfg_path).expect("load the coordinator config");
        let policy = config.residency.clone().expect("residency policy");
        let manager = ResidencyManager::from_config_with(
            &config,
            policy,
            None,
            Arc::new(|| {
                Some(VramReading {
                    used_mib: 0,
                    total_mib: 24 * 1024,
                })
            }),
        )
        .expect("create the residency manager");
        let ledger = Arc::clone(manager.resource_ledger_arc());
        // A parent grant is a cross-process promise, so the ledger needs its shared directory.
        ledger
            .attach_host_ledger(
                dir.path().join("host-ledger"),
                manager.device_key.clone(),
                None,
            )
            .expect("attach the host ledger");

        // The parent reserved conservatively and committed it, then finalized a smaller
        // requirement for the category once the worker's compact form was known.
        let first = ledger.register_owner(ResourceOwnerKind::Engine, "a");
        let allocation = ledger
            .try_reserve(first, DEV, ResourceCategory::GlobalKv, 8 * GIB)
            .expect("the conservative reservation fits")
            .commit();
        ledger.set_local_nvme_capacity(Some(16 * GIB));
        let host_allocation = ledger
            .try_reserve(
                first,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
                4 * GIB,
            )
            .expect("the host reservation fits")
            .commit();
        let nvme_allocation = ledger
            .try_reserve(
                first,
                PhysicalMemoryDomain::LocalNvme,
                ResourceCategory::GlobalKv,
                4 * GIB,
            )
            .expect("the local NVMe reservation fits")
            .commit();
        let grant = ledger
            .issue_worker_grant(IssueWorkerGrantInput {
                device_key: manager.device_key.clone(),
                strict_ceiling: false,
                authorized_bytes: [0; PhysicalMemoryDomain::COUNT],
                parent_backed_bytes: [0; PhysicalMemoryDomain::COUNT],
                unified_accel_authorized: 0,
                unified_accel_parent_backed: 0,
                commitment_version: 1,
                category_commitments: vec![
                    CategoryCommitment {
                        domain: DEV,
                        category: ResourceCategory::GlobalKv,
                        requirement_bytes: 2 * GIB,
                        outstanding_credit_bytes: 0,
                    },
                    CategoryCommitment {
                        domain: PhysicalMemoryDomain::HostRam,
                        category: ResourceCategory::GlobalKv,
                        requirement_bytes: GIB,
                        outstanding_credit_bytes: 0,
                    },
                    CategoryCommitment {
                        domain: PhysicalMemoryDomain::LocalNvme,
                        category: ResourceCategory::GlobalKv,
                        requirement_bytes: GIB,
                        outstanding_credit_bytes: 0,
                    },
                ],
            })
            .expect("issue the grant");

        // Fill the device so a second workload can only admit against reclaimed capacity.
        let capacity = ledger.domain_capacity(DEV);
        let filler_owner = ledger.register_owner(ResourceOwnerKind::Engine, "filler");
        let _filler = ledger
            .try_reserve(
                filler_owner,
                DEV,
                ResourceCategory::DenseWeights,
                capacity.saturating_sub(8 * GIB),
            )
            .expect("the rest of the device is reserved");
        let second = ledger.register_owner(ResourceOwnerKind::Engine, "b");
        assert!(
            ledger
                .try_reserve(second, DEV, ResourceCategory::GlobalKv, 6 * GIB)
                .is_err(),
            "a second workload cannot admit before the excess is released"
        );

        let (identity, version) = grant.commitment();
        let report = AccountingReport {
            worker_instance_id: "w1".to_owned(),
            reservation_id: Some(identity),
            commitment_version: version,
            allocation_generation: 1,
            snapshot_sequence: 1,
            categories: vec![
                row(2 * GIB, 2 * GIB, 2 * GIB),
                row_in(PhysicalMemoryDomain::HostRam, GIB, GIB, GIB),
                row_in(PhysicalMemoryDomain::LocalNvme, GIB, GIB, GIB),
            ],
        };
        // The other engine's row comes first on purpose: positional selection would read its report
        // and the transaction would withhold on the reservation identity.
        let mut other_engine_report = report.clone();
        other_engine_report.reservation_id = Some("another-reservation".to_owned());
        let addr = serve(
            serde_json::json!({
                "engines": [
                    { "id": "b", "instance_id": "w2", "accounting": other_engine_report },
                    { "id": "a", "instance_id": "w1", "accounting": report },
                ]
            })
            .to_string(),
        );

        {
            let mut inner = manager.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter_mut()
                .find(|slot| slot.spec.id == "a")
                .expect("the configured slot");
            slot.phase = SlotPhase::Resident(Arc::new(LiveWorker {
                id: "a".to_owned(),
                model: "a".to_owned(),
                addr,
                key: "k".to_owned(),
                context_limit: None,
                instance_id: Some("w1".to_owned()),
                degradation: None,
                accounting: None,
                process: Mutex::new(None),
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                paired_receipt: None,
                config_path: dir.path().join("worker.json"),
                drain_outcome: Arc::new(Mutex::new(None)),
            }));
            slot.resident_allocs = vec![allocation, host_allocation, nvme_allocation];
            slot.worker_grant = Some(Arc::new(grant));
        }

        let host_before = ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::HostRam)
            .backed_bytes;
        let nvme_before = ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::LocalNvme)
            .backed_bytes;
        let outcome = manager.refresh_and_reconcile("a");
        assert_eq!(
            outcome.released_bytes,
            12 * GIB,
            "each tier releases only what exceeds its own parent requirement"
        );
        let snapshot = ledger.snapshot();
        assert_eq!(
            snapshot.domain(PhysicalMemoryDomain::HostRam).backed_bytes,
            host_before - 3 * GIB,
            "host RAM releases only its verified excess"
        );
        assert_eq!(
            snapshot
                .domain(PhysicalMemoryDomain::LocalNvme)
                .backed_bytes,
            nvme_before - 3 * GIB,
            "local NVMe releases only its verified excess"
        );

        // A second real workload now admits against the reclaimed capacity.
        let admitted = ledger
            .try_reserve(second, DEV, ResourceCategory::GlobalKv, 6 * GIB)
            .expect("the second workload admits against reclaimed capacity");
        assert_eq!(admitted.reserved_bytes(), 6 * GIB);

        // Growth keeps its credit: the parent raised the requirement, so nothing further releases,
        // and the delivered snapshot is settled so it cannot be replayed.
        let grant = {
            let inner = manager.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter()
                .find(|slot| slot.spec.id == "a")
                .expect("slot");
            Arc::clone(slot.worker_grant.as_ref().expect("grant"))
        };
        grant.set_category_commitment(ResourceCategory::GlobalKv, 8 * GIB, 0);
        let again = manager.refresh_and_reconcile("a");
        assert_eq!(
            again.released_bytes, 0,
            "a replayed snapshot releases nothing"
        );

        // Cancellation releases nothing: the worker is gone, so there is nothing to reconcile.
        {
            let mut inner = manager.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter_mut()
                .find(|slot| slot.spec.id == "a")
                .expect("slot");
            slot.phase = SlotPhase::Dormant;
        }
        let cancelled = manager.refresh_and_reconcile("a");
        assert_eq!(cancelled.released_bytes, 0);
        assert!(
            cancelled.withheld.is_some(),
            "a cancelled worker authorizes nothing"
        );
    }

    /// The production load finalizes what the parent actually requires per category once the plan
    /// is materialized: the provisional admission headroom is neither a finalized requirement nor
    /// an outstanding commitment, and nothing is released at load.
    /// The observation a running worker publishes about itself.
    #[derive(Clone, Copy, Debug)]
    enum ObservationCase {
        /// A snapshot that does not advance the parent's settled sequence.
        OutOfOrder,
        /// A snapshot produced against a superseded commitment version.
        StaleCommitmentVersion,
        /// A snapshot bound to another reservation.
        ForeignReservation,
        /// A row that cannot account for its own occupancy.
        IncompleteRow,
        /// A row that contradicts the lifecycle invariant.
        ContradictoryRow,
        /// No report was published at all.
        AbsentReport,
        /// A snapshot that names no parent reservation.
        UnboundReservation,
        /// A snapshot whose allocation generation is absent.
        AbsentAllocationGeneration,
        /// A snapshot bound to another worker instance.
        ForeignWorkerInstance,
        /// A snapshot the parent can act on.
        Matching,
        /// A matching snapshot, then the same one again.
        RepeatedObservation,
        /// A matching snapshot, then a fresh one carrying the same figures.
        FreshObservation,
        /// A matching snapshot whose commitment is invalidated between the category decisions
        /// and the release, then the same observation against the commitment the parent holds.
        InvalidatedBeforeRelease,
    }

    struct ObservationOutcome {
        /// The backing after the first refresh, when the case runs more than one.
        after_first: Option<Vec<(ResourceCategory, u64)>>,
        resident: bool,
        before: Vec<(ResourceCategory, u64)>,
        after: Vec<(ResourceCategory, u64)>,
        commitments: Vec<CategoryCommitment>,
        obligations_unchanged: bool,
        outstanding_before: u64,
        outstanding_after: u64,
    }

    /// Loads a real-plan engine whose worker publishes an accounting row from a file, then
    /// reconciles it through the production `ensure_resident` peer refresh of a co-resident load.
    async fn run_observation_case(case: ObservationCase, engine_id: &str) -> ObservationOutcome {
        let dir = tempfile::tempdir().expect("tempdir");
        let accounting_path = dir.path().join(format!("accounting-{engine_id}.json"));
        let script = dir.path().join("mock-accounting-worker.py");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, pathlib, signal, socketserver, sys, threading

cfg = json.load(open(sys.argv[3]))
eid = cfg["engines"][0]["id"]
accounting_path = pathlib.Path({acct:?})
marker = pathlib.Path({root:?}).joinpath("resident-" + eid)
marker.write_text(eid)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        row = {{"id": eid, "instance_id": "mock-worker", "model": eid, "state": "ready", "context_limit": 32768}}
        try:
            row["accounting"] = json.loads(accounting_path.read_text())
        except Exception:
            pass
        body = json.dumps({{"engines": [row]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    if marker.exists():
        marker.unlink()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                acct = accounting_path.to_string_lossy(),
                root = dir.path().to_string_lossy()
            ),
        )
        .expect("write script");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let model_dir = dir.path().join("a-flint");
        std::fs::create_dir_all(&model_dir).expect("model dir");
        super::tests::write_test_flint_gguf(&model_dir.join("model.gguf"), 1, 256);

        let mut engines = vec![json!({
            "id": engine_id,
            "family": "flint",
            "model": "a",
            "model_dir": model_dir.to_string_lossy(),
            "tokenizer_dir": "/tmp/t",
            "context_limit": 32768,
            "kv_cache": {"enabled": false}
        })];
        for id in ["z", "b", "c"] {
            engines.push(json!({
                "id": id,
                "family": "fake",
                "model": id,
                "model_dir": format!("/tmp/{id}"),
                "tokenizer_dir": "/tmp/t",
                "context_limit": 32768
            }));
        }
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            json!({
                "listen": "127.0.0.1:0",
                "api_key_env": "ENGINESRV_KEY",
                "residency": {
                    "max_resident": 4,
                    "co_resident_admission": true,
                    "drain_timeout_secs": 10,
                    "load_timeout_secs": 15,
                    "vram_tolerance_mib": 128
                },
                "engines": engines
            })
            .to_string(),
        )
        .expect("write cfg");

        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe_root = dir.path().to_path_buf();
        let probe: VramProbeFn = Arc::new(move || {
            let mut delta = 0u64;
            if let Ok(entries) = std::fs::read_dir(&probe_root) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.strip_prefix("resident-").is_some() {
                        delta += 2000;
                    }
                }
            }
            Some(VramReading {
                used_mib: 1000 + delta,
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );
        let ledger = manager.resource_ledger_arc();
        ledger
            .attach_host_ledger(
                dir.path().join("host-ledger"),
                manager.device_key.clone(),
                None,
            )
            .expect("attach the host ledger");
        let dev = ledger.canonical_device_domain();

        type ObservedState = (
            bool,
            Vec<(ResourceCategory, u64)>,
            Vec<CategoryCommitment>,
            (String, u64),
            u64,
        );

        fn state_of(manager: &ResidencyManager, id: &str) -> ObservedState {
            let inner = manager.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter()
                .find(|slot| slot.spec.id == id)
                .expect("the engine under test has a slot");
            let resident = matches!(slot.phase, SlotPhase::Resident(_));
            let allocs = slot
                .resident_allocs
                .iter()
                .map(|alloc| (alloc.category(), alloc.backed_bytes()))
                .collect::<Vec<_>>();
            let grant = slot.worker_grant.as_ref().expect("parent grant");
            (
                resident,
                allocs,
                grant.category_commitments(),
                grant.commitment(),
                grant.settled_sequence(),
            )
        }

        // A resident peer makes this a co-resident load, which is the path that reserves and
        // finalizes per category.
        let _lease_z = manager.ensure_resident("z").await.expect("load z");
        let _lease_a = manager
            .ensure_resident(engine_id)
            .await
            .expect("load the engine under test");
        let (_, before, commitments, (identity, version), settled) = state_of(&manager, engine_id);
        assert!(
            !before.is_empty() && !commitments.is_empty(),
            "a real plan reserves and finalizes per category (allocs={before:?})"
        );

        // The worker states per-category backing; a whole-card figure is never the attribution.
        let honest =
            |_: ResourceCategory, backed: u64| (backed / 2, Some(backed / 4), Some(backed / 8));
        let rows_of = |row: &dyn Fn(ResourceCategory, u64) -> (u64, Option<u64>, Option<u64>)| {
            before
                .iter()
                .map(|(category, backed)| {
                    let (reported_backed, occupied, live) = row(*category, *backed);
                    CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
                        category: *category,
                        finalized_requirement_bytes: commitments
                            .iter()
                            .find(|commitment| commitment.category == *category)
                            .map(|commitment| commitment.requirement_bytes),
                        backed_bytes: reported_backed,
                        occupied_bytes: occupied,
                        live_bytes: live,
                        retained_bytes: None,
                        sidecar_bytes: None,
                        outstanding_credit_bytes: Some(0),
                    }
                })
                .collect::<Vec<_>>()
        };
        let publish_as = |worker: &str,
                          allocation_generation: u64,
                          sequence: u64,
                          reservation_id: Option<String>,
                          commitment_version: u64,
                          categories: Vec<CategoryAccounting>| {
            let report = AccountingReport {
                worker_instance_id: worker.to_owned(),
                reservation_id,
                commitment_version,
                allocation_generation,
                snapshot_sequence: sequence,
                categories,
            };
            std::fs::write(
                &accounting_path,
                serde_json::to_string(&report).expect("serialize report"),
            )
            .expect("publish report");
        };
        let publish = |sequence: u64,
                       reservation_id: Option<String>,
                       commitment_version: u64,
                       categories: Vec<CategoryAccounting>| {
            publish_as(
                "mock-worker",
                1,
                sequence,
                reservation_id,
                commitment_version,
                categories,
            );
        };

        let outstanding_before = ledger.snapshot().domain(dev).outstanding_credits;
        let mut after_first: Option<Vec<(ResourceCategory, u64)>> = None;
        let mut triggers = ["b", "c"].into_iter();
        macro_rules! trigger {
            () => {{
                let id = triggers
                    .next()
                    .expect("a co-resident load to refresh the peer");
                let _lease = manager
                    .ensure_resident(id)
                    .await
                    .expect("the co-resident load succeeds");
            }};
        }

        match case {
            ObservationCase::OutOfOrder => {
                publish(settled, Some(identity), version, rows_of(&honest));
                trigger!();
            }
            ObservationCase::StaleCommitmentVersion => {
                publish(
                    settled + 1,
                    Some(identity),
                    version.saturating_sub(1),
                    rows_of(&honest),
                );
                trigger!();
            }
            ObservationCase::ForeignReservation => {
                publish(
                    settled + 1,
                    Some("another-reservation".to_owned()),
                    version,
                    rows_of(&honest),
                );
                trigger!();
            }
            ObservationCase::IncompleteRow => {
                publish(
                    settled + 1,
                    Some(identity),
                    version,
                    rows_of(&|_, backed| (backed / 2, None, None)),
                );
                trigger!();
            }
            ObservationCase::ContradictoryRow => {
                publish(
                    settled + 1,
                    Some(identity),
                    version,
                    rows_of(&|_, backed| (backed / 2, Some(backed / 8), Some(backed / 2))),
                );
                trigger!();
            }
            ObservationCase::AbsentReport => {
                trigger!();
            }
            ObservationCase::UnboundReservation => {
                publish(settled + 1, None, version, rows_of(&honest));
                trigger!();
            }
            ObservationCase::AbsentAllocationGeneration => {
                publish_as(
                    "mock-worker",
                    0,
                    settled + 1,
                    Some(identity),
                    version,
                    rows_of(&honest),
                );
                trigger!();
            }
            ObservationCase::ForeignWorkerInstance => {
                publish_as(
                    "intruder-worker",
                    1,
                    settled + 1,
                    Some(identity),
                    version,
                    rows_of(&honest),
                );
                trigger!();
            }
            ObservationCase::Matching => {
                publish(settled + 1, Some(identity), version, rows_of(&honest));
                trigger!();
            }
            ObservationCase::InvalidatedBeforeRelease => {
                publish(
                    settled + 1,
                    Some(identity.clone()),
                    version,
                    rows_of(&honest),
                );
                let grant = {
                    let inner = manager.inner.lock().unwrap_or_else(poison);
                    inner
                        .slots
                        .iter()
                        .find(|slot| slot.spec.id == engine_id)
                        .and_then(|slot| slot.worker_grant.clone())
                        .expect("parent grant")
                };
                let target = engine_id.to_owned();
                *BEFORE_RELEASE_HOOK.lock().unwrap_or_else(poison) =
                    Some(Box::new(move |id: &str| {
                        if id == target {
                            grant.bump_reservation_version();
                        }
                    }));
                trigger!();
                *BEFORE_RELEASE_HOOK.lock().unwrap_or_else(poison) = None;
                after_first = Some(state_of(&manager, engine_id).1);
                // The snapshot was never settled, so against the commitment the parent now holds
                // the same observation releases what the invalidated attempt could not.
                let (_, _, _, (_, current_version), _) = state_of(&manager, engine_id);
                publish(
                    settled + 1,
                    Some(identity),
                    current_version,
                    rows_of(&honest),
                );
                trigger!();
            }
            ObservationCase::RepeatedObservation => {
                publish(
                    settled + 1,
                    Some(identity.clone()),
                    version,
                    rows_of(&honest),
                );
                trigger!();
                publish(settled + 1, Some(identity), version, rows_of(&honest));
                trigger!();
            }
            ObservationCase::FreshObservation => {
                publish(
                    settled + 1,
                    Some(identity.clone()),
                    version,
                    rows_of(&honest),
                );
                trigger!();
                publish(settled + 2, Some(identity), version, rows_of(&honest));
                trigger!();
            }
        }

        let (resident, after, obligations_after, _, _) = state_of(&manager, engine_id);
        ObservationOutcome {
            after_first,
            resident,
            before,
            after,
            obligations_unchanged: obligations_after == commitments,
            commitments,
            outstanding_before,
            outstanding_after: ledger.snapshot().domain(dev).outstanding_credits,
        }
    }

    /// The original defect: a reconciliation whose commitment moved on could already have
    /// returned backing for earlier categories while reporting itself withheld. The commitment
    /// is invalidated at exactly that point, so nothing may be released and the observation must
    /// stay eligible for the commitment the parent now holds.
    #[tokio::test]
    async fn a_commitment_invalidated_before_release_releases_nothing() {
        if Command::new("python3").arg("--version").output().is_err() {
            eprintln!(
                "SKIPPED a_commitment_invalidated_before_release_releases_nothing: no python3"
            );
            return;
        }
        let outcome = run_observation_case(ObservationCase::InvalidatedBeforeRelease, "r").await;
        let requirement_of = |category: ResourceCategory| {
            outcome
                .commitments
                .iter()
                .find(|commitment| commitment.category == category)
                .map(|commitment| commitment.requirement_bytes)
                .unwrap_or(0)
        };
        let reclaimable = outcome
            .before
            .iter()
            .filter(|(category, backed)| requirement_of(*category) < *backed)
            .count();
        assert!(
            reclaimable >= 2,
            "the fixture must make a partial release possible (before={:?})",
            outcome.before
        );
        assert!(outcome.resident, "the worker stays resident");
        assert_eq!(
            outcome.after_first.as_ref().expect("the first refresh ran"),
            &outcome.before,
            "an invalidated commitment releases nothing at all, not even the categories already decided"
        );
        let expected = outcome
            .before
            .iter()
            .map(|(category, backed)| (*category, requirement_of(*category).max(backed / 2)))
            .collect::<Vec<_>>();
        assert_eq!(
            outcome.after, expected,
            "the observation stayed eligible and released only the excess on the retry"
        );
        assert!(
            outcome.obligations_unchanged,
            "the parent's obligations are untouched"
        );
    }

    /// A running worker that publishes its own accounting row reconciles through the production
    /// `ensure_resident` peer refresh: every observation the parent cannot trust withholds, a
    /// matching one releases only what the parent no longer owes and the worker no longer backs,
    /// and repeating an observation cannot release twice.
    #[tokio::test]
    async fn a_running_worker_releases_only_bounded_excess_through_ensure_resident() {
        if Command::new("python3").arg("--version").output().is_err() {
            eprintln!(
                "SKIPPED a_running_worker_releases_only_bounded_excess_through_ensure_resident: no python3"
            );
            return;
        }

        for case in [
            ObservationCase::OutOfOrder,
            ObservationCase::StaleCommitmentVersion,
            ObservationCase::ForeignReservation,
            ObservationCase::IncompleteRow,
            ObservationCase::ContradictoryRow,
            ObservationCase::AbsentReport,
            ObservationCase::UnboundReservation,
            ObservationCase::AbsentAllocationGeneration,
            ObservationCase::ForeignWorkerInstance,
        ] {
            let outcome = run_observation_case(case, "a").await;
            assert!(outcome.resident, "{case:?}: the worker stays resident");
            assert_eq!(
                outcome.after, outcome.before,
                "{case:?}: an observation the parent cannot trust releases nothing"
            );
            assert!(
                outcome.obligations_unchanged,
                "{case:?}: the parent's obligations are untouched"
            );
        }

        let outcome = run_observation_case(ObservationCase::Matching, "a").await;
        assert!(
            outcome.resident,
            "the worker is still running after the release"
        );
        let requirement_of = |category: ResourceCategory| {
            outcome
                .commitments
                .iter()
                .find(|commitment| commitment.category == category)
                .map(|commitment| commitment.requirement_bytes)
                .unwrap_or(0)
        };
        let mut released_total = 0u64;
        for (category, backed) in &outcome.before {
            let keep = requirement_of(*category).max(backed / 2);
            let excess = backed.saturating_sub(keep);
            released_total = released_total.saturating_add(excess);
            let kept = outcome
                .after
                .iter()
                .find(|(after_category, _)| after_category == category)
                .map(|(_, after_backed)| *after_backed)
                .expect("the category is still accounted for");
            assert_eq!(
                kept, keep,
                "category {category:?} keeps its obligation and the worker's reported backing"
            );
        }
        assert!(
            released_total > 0,
            "the fixture leaves reclaimable excess (before={:?})",
            outcome.before
        );
        assert!(
            outcome.obligations_unchanged,
            "releasing backing never rewrites the parent's own obligations"
        );
        assert_eq!(
            outcome.outstanding_after, outcome.outstanding_before,
            "reclaiming physical backing does not reclaim admission credit"
        );

        let repeated = run_observation_case(ObservationCase::RepeatedObservation, "a").await;
        assert!(repeated.resident, "the worker is still running");
        assert_eq!(
            repeated.after, outcome.after,
            "repeating the same observation cannot release twice"
        );

        let fresh = run_observation_case(ObservationCase::FreshObservation, "a").await;
        assert!(fresh.resident, "the worker is still running");
        assert_eq!(
            fresh.after, outcome.after,
            "a fresh observation of the same figures has nothing left to reclaim"
        );
    }

    #[tokio::test]
    async fn the_production_load_binds_its_commitments_and_releases_nothing() {
        if Command::new("python3").arg("--version").output().is_err() {
            eprintln!(
                "SKIPPED the_production_load_binds_its_commitments_and_releases_nothing: no python3"
            );
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("mock-finalization-worker.sh");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import http.server, json, pathlib, signal, socketserver, sys, threading

cfg = json.load(open(sys.argv[3]))
eid = cfg["engines"][0]["id"]
marker = pathlib.Path({root:?}).joinpath("resident-" + eid)
marker.write_text(eid)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        body = json.dumps({{"engines": [{{"id": eid, "model": eid, "state": "ready", "context_limit": 1024}}]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]

def on_term(signum, frame):
    if marker.exists():
        marker.unlink()
    threading.Thread(target=httpd.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, on_term)
sys.stdout.write(f"fifisrv listening on 127.0.0.1:{{port}}\n")
sys.stdout.flush()
httpd.serve_forever()
"#,
                root = dir.path().to_string_lossy()
            ),
        )
        .expect("write script");
        assert!(
            Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );

        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": {
                "max_resident": 1,
                "drain_timeout_secs": 10,
                "load_timeout_secs": 15,
                "vram_tolerance_mib": 128
              },
              "engines": [
                {"id": "a", "family": "fake", "model": "a", "model_dir": "/tmp/a", "tokenizer_dir": "/tmp/a"}
              ]
            }"#,
        )
        .expect("write cfg");
        let config = Config::from_file(&cfg_path).expect("parse cfg");
        let policy = config.residency.clone().expect("policy");
        let probe_root = dir.path().to_path_buf();
        let probe: VramProbeFn = Arc::new(move || {
            let mut delta = 0u64;
            if let Ok(entries) = std::fs::read_dir(&probe_root) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.strip_prefix("resident-").is_some() {
                        delta += 4000;
                    }
                }
            }
            Some(VramReading {
                used_mib: 1000 + delta,
                total_mib: 24576,
            })
        });
        let manager = Arc::new(
            ResidencyManager::from_config_with(&config, policy, Some(script), probe)
                .expect("manager"),
        );
        let ledger = manager.resource_ledger_arc();
        ledger
            .attach_host_ledger(
                dir.path().join("host-ledger"),
                manager.device_key.clone(),
                None,
            )
            .expect("attach the host ledger");
        let dev = ledger.canonical_device_domain();

        let _lease = manager.ensure_resident("a").await.expect("load a");

        let (commitments, allocs) = {
            let inner = manager.inner.lock().unwrap_or_else(poison);
            let slot = inner
                .slots
                .iter()
                .find(|slot| slot.spec.id == "a")
                .expect("the loaded engine has a slot");
            let grant = slot
                .worker_grant
                .as_ref()
                .expect("the production load issues a parent grant");
            (
                grant.category_commitments(),
                slot.resident_allocs
                    .iter()
                    .map(|alloc| (alloc.category(), alloc.backed_bytes()))
                    .collect::<Vec<_>>(),
            )
        };
        assert!(
            !commitments.is_empty(),
            "the load finalizes a requirement for every category it reserved (allocs={allocs:?})"
        );
        for commitment in &commitments {
            assert_eq!(
                commitment.outstanding_credit_bytes, 0,
                "finalization leaves no outstanding credit behind"
            );
            if let Some((_, backed)) = allocs
                .iter()
                .find(|(category, _)| *category == commitment.category)
            {
                assert!(
                    commitment.requirement_bytes <= *backed,
                    "the parent's requirement never exceeds what it still backs"
                );
            }
        }
        // Nothing was released at load: a report alone never authorizes a release, and no
        // observation exists yet.
        let snapshot = ledger.snapshot();
        assert!(
            snapshot.domain(dev).backed_bytes > 0,
            "the parent's device backing is still held"
        );
        manager.stop_all();
    }

    /// A slow real-engine load is named before its execution owner installs the accounting slot.
    /// The installed slot must bind the already-minted worker identity deterministically: the
    /// published report reaches the production `/v1/engines` row and the parent's production
    /// reconciliation releases only the bounded excess above its commitment.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_delayed_load_binds_the_slot_after_naming_and_reconciles_its_worker_row() {
        use crate::exec_fake::FakeExecutor;
        use crate::family::mem::accounting_report::AccountingSlot;
        use crate::family::mem::resource_ledger::IssueWorkerGrantInput;
        use crate::sched::worker::{EngineState, spawn_engine};
        use std::sync::mpsc;

        let slot = AccountingSlot::new();
        let make_slot = slot.clone();
        let (loaded, wait_for_load) = mpsc::channel::<()>();
        let engine = spawn_engine(512, move |_| {
            let _ = wait_for_load.recv();
            let mut executor = FakeExecutor::new(Vec::new(), &[9], 100);
            executor.with_accounting_slot(make_slot);
            Ok((executor, Default::default()))
        })
        .expect("spawn engine");
        // The server names the engine as soon as the starter returns, while this delayed load has
        // not installed its execution owner's accounting slot yet.
        let named = engine.handle().name_instance("a");
        assert!(slot.latest().is_none(), "the load is still gated");
        loaded.send(()).expect("release the delayed load");
        crate::server::testkit::wait_for_state(&engine.handle(), EngineState::Ready);

        // Serve the real engine through the production router, which attaches the engine's own
        // accounting snapshot to its `/v1/engines` row.
        let entry = crate::server::testkit::entry("a", "a", &engine, 1024);
        let state = Arc::new(super::super::state::AppState::new("k", vec![entry]));
        let app = super::super::router::router(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 1 },
              "engines": [
                {"id": "a", "family": "fake", "model": "a", "model_dir": "/tmp/a",
                 "tokenizer_dir": "/tmp/t", "context_limit": 1024}
              ]
            }"#,
        )
        .expect("write coordinator config");
        let config = Config::from_file(&cfg_path).expect("load coordinator config");
        let policy = config.residency.clone().expect("residency policy");
        let manager = ResidencyManager::from_config_with(
            &config,
            policy,
            None,
            Arc::new(|| {
                Some(VramReading {
                    used_mib: 0,
                    total_mib: 24 * 1024,
                })
            }),
        )
        .expect("create the residency manager");
        let ledger = Arc::clone(manager.resource_ledger_arc());
        ledger
            .attach_host_ledger(
                dir.path().join("host-ledger"),
                manager.device_key.clone(),
                None,
            )
            .expect("attach the host ledger");
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "a");
        let allocation = ledger
            .try_reserve(owner, DEV, ResourceCategory::GlobalKv, 8 * GIB)
            .expect("the parent reserves conservatively")
            .commit();
        let grant = ledger
            .issue_worker_grant(IssueWorkerGrantInput {
                device_key: manager.device_key.clone(),
                strict_ceiling: false,
                authorized_bytes: [0; PhysicalMemoryDomain::COUNT],
                parent_backed_bytes: [0; PhysicalMemoryDomain::COUNT],
                unified_accel_authorized: 0,
                unified_accel_parent_backed: 0,
                commitment_version: 1,
                category_commitments: vec![CategoryCommitment {
                    domain: DEV,
                    category: ResourceCategory::GlobalKv,
                    requirement_bytes: 2 * GIB,
                    outstanding_credit_bytes: 0,
                }],
            })
            .expect("issue the parent grant");
        let (identity, version) = grant.commitment();

        // Bind the reservation the parent issued, then publish through the slot the worker
        // installed after naming. The slot stamps both the worker identity and the reservation.
        slot.set_reservation(&identity, version);
        let report = AccountingReport {
            worker_instance_id: String::new(),
            reservation_id: None,
            commitment_version: 0,
            allocation_generation: 1,
            snapshot_sequence: 0,
            categories: vec![CategoryAccounting {
                domain: DEV,
                category: ResourceCategory::GlobalKv,
                finalized_requirement_bytes: Some(2 * GIB),
                backed_bytes: 2 * GIB,
                occupied_bytes: Some(2 * GIB),
                live_bytes: Some(2 * GIB),
                retained_bytes: None,
                sidecar_bytes: None,
                outstanding_credit_bytes: Some(0),
            }],
        };
        assert!(
            slot.publish(report),
            "the installed slot must be named before it publishes"
        );
        let published = engine.handle().accounting().expect("worker accounting");
        assert_eq!(
            published.worker_instance_id, named.instance_id,
            "slot installation binds the identity minted when naming ran first"
        );

        // The real router's `/v1/engines` row carries the identity-bound snapshot.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let response = agent
            .get(&format!("http://{addr}/v1/engines"))
            .header("authorization", "Bearer k")
            .call()
            .expect("read the worker row");
        let body: Value =
            serde_json::from_reader(response.into_body().into_reader()).expect("engines json");
        let row = &body["engines"][0];
        assert_eq!(row["id"].as_str(), Some("a"));
        assert_eq!(
            row["accounting"]["worker_instance_id"].as_str(),
            Some(named.instance_id.as_str())
        );
        assert_eq!(
            row["accounting"]["categories"][0]["live_bytes"].as_u64(),
            Some(2 * GIB)
        );

        // Make the real worker row resident for the parent. The parent observes the slot's
        // published report and releases only what exceeds its own requirement.
        {
            let mut inner = manager.inner.lock().unwrap_or_else(poison);
            let worker = inner
                .slots
                .iter_mut()
                .find(|slot| slot.spec.id == "a")
                .expect("configured slot");
            worker.phase = SlotPhase::Resident(Arc::new(LiveWorker {
                id: "a".to_owned(),
                model: "a".to_owned(),
                addr,
                key: "k".to_owned(),
                context_limit: None,
                instance_id: Some(named.instance_id.clone()),
                degradation: None,
                accounting: None,
                process: Mutex::new(None),
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                paired_receipt: None,
                config_path: dir.path().join("worker.json"),
                drain_outcome: Arc::new(Mutex::new(None)),
            }));
            worker.resident_allocs = vec![allocation];
            worker.worker_grant = Some(Arc::new(grant));
        }
        let outcome = manager.refresh_and_reconcile("a");
        assert_eq!(outcome.withheld, None);
        assert_eq!(
            outcome.released_bytes,
            6 * GIB,
            "the parent keeps its 2 GiB commitment and releases the remaining 6 GiB"
        );
        engine.shutdown();
    }

    /// The real served Qwen engine, named before its slow load installs the accounting slot,
    /// publishes complete live rows at the turn boundary; the identity-bound snapshot reaches
    /// `/v1/engines`, binds the parent grant and releases only the bounded excess above the
    /// parent's final requirement. The pure gate test beside it checks that each sharing state
    /// still withholds liveness.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_served_qwen_engine_publishes_complete_rows_and_reconciles_bounded_excess() {
        use crate::family::executor::KEPT_LIMITS;
        use crate::family::session::StoreLimits;
        use crate::family::step::loop_step::serve::start_with_sessions;
        use crate::family::step::prefill_geometry::PrefillGeometry;
        use crate::sched::worker::EngineState;
        use crate::server::router::router;
        use crate::server::state::AppState;
        use crate::server::testkit;
        use crate::weights::GgufLimits;
        use axum::http::StatusCode;
        use serde_json::json;

        if !crate::kernels::cuda::device_present("served Qwen accounting") {
            return;
        }
        let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
            eprintln!("skipped: set LINEAGE_STEP_GGUF to the receipted Qwen3.6 checkpoint");
            return;
        };
        let bundle = testkit::bundle();
        let (engine, _advertised) = start_with_sessions(
            PathBuf::from(&path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
            bundle.eos_token_ids().to_vec(),
            bundle.vocab_size() as usize,
            512,
            Some(512),
            Some(8),
            true,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            Some(KEPT_LIMITS),
            None,
            PrefillGeometry::default(),
            crate::family::qwen::recipe::ROUTED_EXPERTS,
            crate::family::qwen::recipe::model_of,
        )
        .expect("the served Qwen engine starts");
        // The server names immediately after the starter returns; the slow load installs the
        // slot after naming.
        let named = engine.handle().name_instance("qwen-e2e");
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            match engine.handle().state() {
                EngineState::Ready => break,
                EngineState::Error | EngineState::NativeFailed => {
                    panic!(
                        "the served Qwen load failed in {:?}: {:?}",
                        engine.handle().state(),
                        engine.handle().failure_info()
                    )
                }
                _ => {}
            }
            assert!(
                Instant::now() < deadline,
                "the served Qwen load stayed in {:?}",
                engine.handle().state()
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        let entry = testkit::entry("qwen-e2e", "qwen-a", &engine, 512);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        let server_app = router(Arc::clone(&state));
        tokio::spawn(async move {
            let _ = axum::serve(listener, server_app).await;
        });

        // The real turn boundary publishes through the served planned step.
        let completion =
            json!({"model": "qwen-a", "prompt": "a", "max_tokens": 1, "temperature": 0});
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/completions", &completion)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let first = engine
            .handle()
            .accounting()
            .expect("the turn boundary publishes the served step");
        assert_eq!(first.worker_instance_id, named.instance_id);
        let global = first
            .row(DEV, ResourceCategory::GlobalKv)
            .expect("the served GlobalKv row");
        assert!(
            global.is_complete(),
            "the served planned step must publish occupied and live GlobalKv bytes: {global:?}"
        );
        let occupied = global.occupied_bytes.expect("occupied bytes");
        assert_eq!(
            global.live_bytes,
            Some(occupied),
            "materialized active rows are live: {global:?}"
        );
        assert!(global.backed_bytes >= occupied, "{global:?}");
        let sliding = first
            .row(DEV, ResourceCategory::SlidingWindowKv)
            .expect("the served SlidingWindowKv row");
        assert!(sliding.is_complete(), "{sliding:?}");

        // The production `/v1/engines` row carries the same identity-bound snapshot.
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_slice(&bytes).expect("engines json");
        let row = body["engines"]
            .as_array()
            .expect("engines array")
            .iter()
            .find(|row| row["id"] == "qwen-e2e")
            .expect("the served Qwen row");
        assert_eq!(
            row["accounting"]["worker_instance_id"].as_str(),
            Some(named.instance_id.as_str())
        );
        let categories = row["accounting"]["categories"]
            .as_array()
            .expect("accounting categories");
        let json_global = categories
            .iter()
            .find(|row| row["domain"] == "discrete_device" && row["category"] == "global_kv")
            .expect("the served GlobalKv row");
        assert_eq!(json_global["live_bytes"].as_u64(), Some(occupied));
        assert_eq!(json_global["occupied_bytes"].as_u64(), Some(occupied));

        // Bind a real parent grant to the installed slot, then republish at the next turn
        // boundary so the report carries the parent reservation identity and version.
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 1 },
              "engines": [
                {"id": "qwen-e2e", "family": "fake", "model": "qwen-a", "model_dir": "/tmp/q",
                 "tokenizer_dir": "/tmp/t", "context_limit": 512}
              ]
            }"#,
        )
        .expect("write coordinator config");
        let config = Config::from_file(&cfg_path).expect("load coordinator config");
        let policy = config.residency.clone().expect("residency policy");
        let manager = ResidencyManager::from_config_with(
            &config,
            policy,
            None,
            Arc::new(|| {
                Some(VramReading {
                    used_mib: 0,
                    total_mib: 24 * 1024,
                })
            }),
        )
        .expect("create the residency manager");
        let ledger = Arc::clone(manager.resource_ledger_arc());
        ledger
            .attach_host_ledger(
                dir.path().join("host-ledger"),
                manager.device_key.clone(),
                None,
            )
            .expect("attach the host ledger");
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "qwen-e2e");
        let reserved_bytes = global
            .backed_bytes
            .checked_add(6 * GIB)
            .expect("the conservative parent reservation fits");
        let allocation = ledger
            .try_reserve(owner, DEV, ResourceCategory::GlobalKv, reserved_bytes)
            .expect("the parent reserves conservatively")
            .commit();
        let grant = ledger
            .issue_worker_grant(IssueWorkerGrantInput {
                device_key: manager.device_key.clone(),
                strict_ceiling: false,
                authorized_bytes: [0; PhysicalMemoryDomain::COUNT],
                parent_backed_bytes: [0; PhysicalMemoryDomain::COUNT],
                unified_accel_authorized: 0,
                unified_accel_parent_backed: 0,
                commitment_version: 1,
                category_commitments: vec![CategoryCommitment {
                    domain: DEV,
                    category: ResourceCategory::GlobalKv,
                    requirement_bytes: global.backed_bytes,
                    outstanding_credit_bytes: 0,
                }],
            })
            .expect("issue the parent grant");
        let (identity, version) = grant.commitment();
        let slot = engine
            .handle()
            .accounting_slot()
            .expect("the worker installed its accounting slot");
        slot.set_reservation(&identity, version);
        let next = json!({"model": "qwen-a", "prompt": "b", "max_tokens": 1, "temperature": 0});
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/completions", &next)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let bound = engine
            .handle()
            .accounting()
            .expect("the next turn boundary republishes with the grant identity");
        assert_eq!(bound.reservation_id.as_deref(), Some(identity.as_str()));
        assert_eq!(bound.commitment_version, version);
        assert!(
            bound.authorizes(DEV, ResourceCategory::GlobalKv),
            "the real served report must authorize its complete GlobalKv row"
        );

        {
            let mut inner = manager.inner.lock().unwrap_or_else(poison);
            let worker = inner
                .slots
                .iter_mut()
                .find(|slot| slot.spec.id == "qwen-e2e")
                .expect("configured slot");
            worker.phase = SlotPhase::Resident(Arc::new(LiveWorker {
                id: "qwen-e2e".to_owned(),
                model: "qwen-a".to_owned(),
                addr,
                key: testkit::API_KEY.to_owned(),
                context_limit: Some(512),
                instance_id: Some(named.instance_id.clone()),
                degradation: None,
                accounting: None,
                process: Mutex::new(None),
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                paired_receipt: None,
                config_path: dir.path().join("worker.json"),
                drain_outcome: Arc::new(Mutex::new(None)),
            }));
            worker.resident_allocs = vec![allocation];
            worker.worker_grant = Some(Arc::new(grant));
        }
        let outcome = manager.refresh_and_reconcile("qwen-e2e");
        assert_eq!(outcome.withheld, None);
        assert_eq!(
            outcome.released_bytes,
            6 * GIB,
            "the parent keeps the complete backing the worker reports and releases only its bounded excess"
        );
        engine.shutdown();
    }
    #[test]
    fn grant_category_commitments_state_the_host_persistent_reservation() {
        let ledger = Arc::new(ResourceLedger::from_current_host(16 << 30, 16 << 30, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "host-grant-test");
        let dev = ledger
            .try_reserve(owner, DEV, ResourceCategory::GlobalKv, 64 << 20)
            .expect("device reservation");
        let host = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
                32 << 20,
            )
            .expect("host reservation");
        let commitments =
            grant_category_commitments(&[(ResourceCategory::GlobalKv, dev)], Some(&host));
        assert_eq!(commitments.len(), 2);
        let device = commitments
            .iter()
            .find(|c| c.domain == DEV)
            .expect("device commitment");
        assert_eq!(device.category, ResourceCategory::GlobalKv);
        assert_eq!(device.requirement_bytes, 64 << 20);
        let host_commitment = commitments
            .iter()
            .find(|c| c.domain == PhysicalMemoryDomain::HostRam)
            .expect("host commitment");
        assert_eq!(host_commitment.category, ResourceCategory::ExpertWeights);
        assert_eq!(host_commitment.requirement_bytes, 32 << 20);
        assert_eq!(host_commitment.outstanding_credit_bytes, 0);
    }

    #[test]
    fn construction_host_facts_is_the_fixed_ample_snapshot_under_test() {
        let facts =
            ResidencyManager::construction_host_facts().expect("the test host snapshot parses");
        // Equality with the fixture's parse, not only its two figures: a live read of a 128 GiB
        // host would also pass a total and a spare check.
        let parsed = HostFacts::from_meminfo("residency test", TEST_HOST_MEMINFO, None)
            .expect("the fixture parses");
        assert_eq!(facts, parsed);
        assert_eq!(facts.total(), 128 * 1024 * MIB_BYTES);
        assert!(
            facts.spare() >= 64 * 1024 * MIB_BYTES,
            "the tests plan against at least 64 GiB of spare host memory, got {} bytes",
            facts.spare()
        );
    }

    /// A manager built under test plans against the fixed snapshot: its ledger's host domain is
    /// the one the fixture builds, whatever the host's free memory is.
    #[test]
    fn a_manager_under_test_plans_against_the_fixed_host_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("coord.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "listen": "127.0.0.1:0",
              "api_key_env": "ENGINESRV_KEY",
              "residency": { "max_resident": 1 },
              "engines": [
                {"id": "a", "family": "fake", "model": "a", "model_dir": "/tmp/a",
                 "tokenizer_dir": "/tmp/t", "context_limit": 1024}
              ]
            }"#,
        )
        .expect("write the coordinator config");
        let config = Config::from_file(&cfg_path).expect("load the coordinator config");
        let policy = config.residency.clone().expect("residency policy");
        let manager = ResidencyManager::from_config_with(&config, policy, None, Arc::new(|| None))
            .expect("create the residency manager");
        let parsed = HostFacts::from_meminfo("residency test", TEST_HOST_MEMINFO, None)
            .expect("the fixture parses");
        let expected = ResourceLedger::from_host_facts(&parsed, 0, 0, 0);
        assert_eq!(
            manager
                .ledger
                .domain_capacity(PhysicalMemoryDomain::HostRam),
            expected.domain_capacity(PhysicalMemoryDomain::HostRam)
        );
    }
}
