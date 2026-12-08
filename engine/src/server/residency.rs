//! Opt-in single-GPU dynamic model residency manager.
//!
//! When `residency` is configured, each configured engine runs inside a supervised
//! `enginesrv serve --config` worker process with at most `max_resident` models loaded
//! simultaneously. On a switch to a dormant model, the manager waits for in-flight
//! requests on the resident victim, triggers a bounded graceful durability drain
//! (`SIGTERM`), inspects the worker's structured `DrainOutcome` telemetry, reaps the
//! process, verifies GPU VRAM returned to baseline, and then loads the target worker
//! with its exact original configuration (`LoadIdentity` preserved).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;

use super::config::{Config, EngineConfig, ResidencyOptions, StartupError};
#[cfg(test)]
use super::residency_staging::reclaim_model_file_page_cache;
use super::residency_staging::{
    ActiveStageJob, PageCacheResidency, PredictiveStageReceipt, VictimPageCacheReceipt,
    WorkerIoReceipt, apply_victim_page_cache_policy, is_integrated_uma_host,
    local_model_weight_files, predictive_stage_selection, probe_model_page_cache,
    probe_worker_io_and_rss, round2,
};
use super::supervisor::WorkerView;
use crate::family::mem::resource_cost::MemoryHeadroomInput;
use crate::family::mem::resource_ledger::{
    CommittedAllocation, PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerId,
    ResourceOwnerKind,
};
use crate::family::mem::{HOST_LEDGER_STAGE_KEY_ENV, HostFacts, HostLedger, Provenance};
use crate::weights::host_backing::{
    HostBackingClass, HostWeightBackingReceipt, LogicalRegionKind, SharedHostWeightBacking,
    WeightRegionExtent, host_weight_backing_enabled,
};

static STAGE_KEY_SEQ: AtomicU64 = AtomicU64::new(0);

struct StageGuard {
    key: Option<String>,
}

impl StageGuard {
    fn acquire(model_dir: &Path) -> Result<Self, String> {
        if !HostLedger::enabled() {
            return Ok(Self { key: None });
        }
        let staged_bytes = path_regular_file_bytes(model_dir);
        if staged_bytes == 0 {
            return Ok(Self { key: None });
        }
        let seq = STAGE_KEY_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let key = format!(
            "pid={}:seq={seq}:{}",
            std::process::id(),
            model_dir.display()
        );
        if HostLedger::try_stage(&key, staged_bytes) {
            Ok(Self { key: Some(key) })
        } else {
            Err(format!(
                "host ledger failed to record {staged_bytes} B stage reservation for {}",
                model_dir.display()
            ))
        }
    }

    fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }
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

const WORKER_KEY_ENV: &str = "ENGINESRV_API_KEY";
const LISTEN_PREFIX: &str = "enginesrv listening on ";
const SWITCH_HISTORY_CAP: usize = 64;
const STDERR_TAIL_CAP: usize = 24;
const READY_POLL_INTERVAL: Duration = Duration::from_millis(100);
const VRAM_SETTLE_TIMEOUT: Duration = Duration::from_secs(3);
const VRAM_SETTLE_POLL: Duration = Duration::from_millis(100);
/// How long a failed slot answers its failure before a request may load it again. A failed load
/// costs a worker start and the model's recovery window; a client that retries a 503 at once
/// would repeat it for every request, so the requests inside the cooldown get the failure with
/// `Retry-After`.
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

/// Worker-side GGUF upload telemetry captured from `fifi: load_profile` when `FIFI_LOAD_PROFILE=1`.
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
}

/// Why a request could not reach its managed engine. A failed load leaves the engine not
/// serviceable until a later request reloads it; the answer carries the rest of the cooldown as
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
    child: Mutex<Option<Child>>,
    config_path: PathBuf,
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

    fn is_alive(&self) -> bool {
        let mut guard = self.child.lock().unwrap_or_else(poison);
        match guard.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// Sends SIGTERM and waits synchronously up to `timeout` for graceful durability drain
    /// and exit, returning the observed `DrainOutcomeRecord`. Only uses SIGKILL if `timeout`
    /// expires.
    fn graceful_stop(&self, timeout: Duration) -> DrainOutcomeRecord {
        let mut child_opt = self.child.lock().unwrap_or_else(poison).take();
        let mut forced_kill = false;
        let mut exit_code = None;
        if let Some(child) = child_opt.as_mut() {
            let pid = child.id();
            let _ = Command::new("kill")
                .arg("-TERM")
                .arg(pid.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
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
        if let Some(child) = self.child.lock().unwrap_or_else(poison).as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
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
    /// When the phase became `Failed`; the cooldown starts there.
    failed_at: Option<Instant>,
    owner_id: ResourceOwnerId,
    resident_alloc: Option<CommittedAllocation>,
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

pub(crate) struct ResidencyManager {
    policy: ResidencyOptions,
    binary: Option<PathBuf>,
    vram_probe: VramProbeFn,
    vram_baseline_mib: Option<u64>,
    predictive_staging_enabled: bool,
    predictive_staging_selection_reason: &'static str,
    host_weight_backing_enabled: bool,
    retained_backings: Arc<Mutex<RetainedBackingStore>>,
    backing_promote: Mutex<BackingPromoteState>,
    inner: Mutex<ResidencyInner>,
    active_stage: Mutex<Option<ActiveStageJob>>,
    ledger: Arc<ResourceLedger>,
    switch_lock: Arc<tokio::sync::Mutex<()>>,
    inflight_zero: Notify,
    spawn_seq: AtomicU64,
}

impl ResidencyManager {
    pub(crate) fn from_config(config: &Config) -> Result<Self, StartupError> {
        let policy = config
            .residency
            .clone()
            .ok_or_else(|| StartupError("residency policy is absent".into()))?;
        let probe: VramProbeFn = Arc::new(probe_gpu_vram_mib);
        Self::from_config_with(config, policy, None, probe)
    }

    fn from_config_with(
        config: &Config,
        policy: ResidencyOptions,
        binary: Option<PathBuf>,
        vram_probe: VramProbeFn,
    ) -> Result<Self, StartupError> {
        let initial_reading = vram_probe();
        let (dev_total, dev_free) = initial_reading.map_or((0, 0), |reading| {
            let total = reading.total_mib.saturating_mul(MIB_BYTES);
            let used = reading.used_mib.saturating_mul(MIB_BYTES);
            (total, total.saturating_sub(used))
        });
        let ledger = Arc::new(ResourceLedger::from_current_host(dev_total, dev_free, 0));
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
                },
                phase: SlotPhase::Dormant,
                inflight: 0,
                load_count: 0,
                failed_at: None,
                last_used_seq: 0,
                owner_id,
                resident_alloc: None,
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
            binary,
            vram_probe,
            vram_baseline_mib,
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
            switch_lock: Arc::new(tokio::sync::Mutex::new(())),
            inflight_zero: Notify::new(),
            spawn_seq: AtomicU64::new(0),
        })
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

    /// Starts opt-in advisory in-process page-cache warming for a dormant managed engine ahead of
    /// an expected model switch. Returns `false` when predictive staging is disabled, the target
    /// is unknown, or the target is already resident.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "proactive caller hint surface paired with automatic drain-overlapped staging"
        )
    )]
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

    /// True when at least one managed engine is configured.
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
        let mut resident_engine = None;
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
                        resident_engine = Some(slot.spec.id.clone());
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
        let summary = ResidencySummary {
            max_resident: self.policy.max_resident,
            drain_timeout_secs: self.policy.drain_timeout_secs,
            load_timeout_secs: self.policy.load_timeout_secs,
            vram_tolerance_mib: self.policy.vram_tolerance_mib,
            vram_baseline_mib: self.vram_baseline_mib,
            total_switches: inner.switch_seq,
            resident_engine,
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
    /// serviceable after a failed load. Ids and counts only; the route is public.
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
    /// If a residency switch is needed, the unload + load runs inside a detached
    /// coordinator task so cancelling an incoming HTTP request never strands a half-stopped
    /// GPU worker.
    pub(crate) async fn ensure_resident(
        self: &Arc<Self>,
        target_id: &str,
    ) -> Result<ResidentLease, ResidencyRefusal> {
        if let Some(lease) = self.try_lease_resident(target_id) {
            return Ok(lease);
        }
        let manager = Arc::clone(self);
        let target = target_id.to_string();
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let result = manager.switch_and_lease(&target).await;
            let _ = tx.send(result);
        });
        rx.await
            .map_err(|_| "residency switch task aborted unexpectedly".to_string())
            .and_then(|switched| switched)
            .map_err(|message| self.failed_refusal(target_id, message))
    }

    /// A failed switch as the request's refusal: a slot in its cooldown says when a retry can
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

    async fn switch_and_lease(self: &Arc<Self>, target_id: &str) -> Result<ResidentLease, String> {
        let _switch_guard = self.switch_lock.lock().await;
        // Another queued request may have already switched to `target_id`.
        if let Some(lease) = self.try_lease_resident(target_id) {
            return Ok(lease);
        }
        let total_began = Instant::now();
        // A failed slot is loaded again at most once per cooldown: the requests queued behind a
        // failed load get its failure instead of another worker start.
        let in_cooldown = {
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
        };
        if let Some(failure) = in_cooldown {
            return Err(failure);
        }
        // 1. Resolve target model directory, mark active switch target, and identify victim(s).
        let (target_model_dir, victim) = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let Some(target_dir) = inner
                .slots
                .iter()
                .find(|s| s.spec.id == target_id)
                .map(|s| s.spec.model_dir.clone())
            else {
                return Err(format!("unknown managed engine {target_id}"));
            };
            inner.switching_target = Some(target_id.to_string());
            let victim_idx = inner
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| matches!(s.phase, SlotPhase::Resident(_)))
                .min_by_key(|(_, s)| s.last_used_seq)
                .map(|(i, _)| i);
            let victim = victim_idx.map(|idx| {
                let slot = &mut inner.slots[idx];
                let old_phase = std::mem::replace(&mut slot.phase, SlotPhase::Draining);
                let worker = match old_phase {
                    SlotPhase::Resident(w) => w,
                    _ => unreachable!("filtered on Resident"),
                };
                (slot.spec.id.clone(), slot.spec.model_dir.clone(), worker)
            });
            (target_dir, victim)
        };
        let _switching_guard = SwitchTargetGuard { inner: &self.inner };
        // Cancel and join any prior background PTE-promotion job off the Tokio worker thread
        // before probing page cache, starting predictive staging, or draining/reclaiming the victim.
        self.cancel_backing_promote_async().await;

        let probe_before_dir = target_model_dir.clone();
        let target_page_cache_before =
            tokio::task::spawn_blocking(move || probe_model_page_cache(&probe_before_dir))
                .await
                .ok()
                .flatten();

        // Adopt any matching proactive staging job, or launch drain-overlapped advisory warming
        // when predictive staging is opted in and a victim is about to drain.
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
        if stage_job.is_none() && self.predictive_staging_enabled && victim.is_some() {
            let stage_id = target_id.to_string();
            let stage_dir = target_model_dir.clone();
            let pre_probe = target_page_cache_before.clone();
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
        let overlap_began = Instant::now();

        let victim_meta = victim
            .as_ref()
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
        } = match self
            .drain_victim_phase(
                target_id,
                &target_model_dir,
                target_page_cache_before.as_ref(),
                victim,
            )
            .await
        {
            Ok(outcome) => outcome,
            Err(err) => {
                if let Some(job) = stage_job.take() {
                    self.cancel_stage_job_async(job, "victim_drain_failed")
                        .await;
                }
                return Err(err);
            }
        };

        let overlapped_with_drain_ms = if from_engine.is_some() {
            overlap_began.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let predictive_stage = match stage_job {
            Some(job) => {
                let selection_reason = self.predictive_staging_selection_reason;
                tokio::task::spawn_blocking(move || {
                    let mut receipt = job.finish_for_load(overlapped_with_drain_ms);
                    receipt.selection_reason = Some(selection_reason);
                    receipt
                })
                .await
                .ok()
            }
            None => None,
        };

        let host_weight_backing = if self.host_weight_backing_enabled {
            let backings = Arc::clone(&self.retained_backings);
            let t_id = target_id.to_string();
            let t_dir = target_model_dir.clone();
            let v_meta = victim_meta;
            let victim_action = victim_page_cache.as_ref().map(|v| v.action);
            tokio::task::spawn_blocking(move || {
                reconcile_retained_host_backing(&backings, &t_id, &t_dir, v_meta, victim_action)
            })
            .await
            .ok()
        } else {
            None
        };

        // 2. Mark target as Loading and spawn its worker process.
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

        let dev_domain = self.ledger.canonical_device_domain();
        let headroom = self.headroom_input(dev_domain, 0);
        if headroom.capacity_bytes > 0 && headroom.available_with_reclaim_bytes() == 0 {
            eprintln!(
                "residency: WARNING loading {target_id} with 0 bytes free+reclaimable in {:?} \
                 (capacity={} committed={})",
                dev_domain, headroom.capacity_bytes, headroom.committed_physical_bytes
            );
        }
        let stage_guard = match StageGuard::acquire(&spec.model_dir) {
            Ok(guard) => guard,
            Err(error) => {
                let msg = format!("target {target_id}: {error}");
                self.finish_failed_load(target_id, &msg, predictive_stage.as_ref());
                return Err(msg);
            }
        };
        let stage_key = stage_guard.key().map(str::to_owned);

        let load_began = Instant::now();
        let binary = self.binary.clone();
        let seq = self.spawn_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let load_timeout = Duration::from_secs(self.policy.load_timeout_secs);
        let spawn_result = tokio::task::spawn_blocking(move || {
            spawn_and_wait_ready(&spec, binary, seq, load_timeout, stage_key.as_deref())
        })
        .await;
        drop(stage_guard);
        let (worker, worker_io, load_profile) = match spawn_result {
            Ok(Ok((worker, worker_io, load_profile))) => {
                (Arc::new(worker), worker_io, load_profile)
            }
            Ok(Err(error)) => {
                self.finish_failed_load(target_id, &error, predictive_stage.as_ref());
                return Err(error);
            }
            Err(join_err) => {
                let error = format!("target {target_id} spawn task failed: {join_err}");
                self.finish_failed_load(target_id, &error, predictive_stage.as_ref());
                return Err(error);
            }
        };
        let load_ms = load_began.elapsed().as_secs_f64() * 1000.0;
        let vram_after_load_mib = self.probe_used_vram_mib().await;
        let vram_loaded_delta_mib = match (
            vram_after_load_mib,
            vram_after_unload_mib.or(self.vram_baseline_mib),
        ) {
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
        let post_load_mib = self.probe_used_vram_mib().await;

        let promote_candidate = self.host_weight_backing_enabled
            && !is_integrated_uma_host()
            && victim_page_cache
                .as_ref()
                .is_none_or(|v| !v.cgroup_bounded && v.action != "reclaimed")
            && target_page_cache_after
                .as_ref()
                .and_then(|pc| pc.resident_pct)
                .is_some_and(|pct| pct >= 90.0);
        // Live HostFacts verification prevents promoting `inactive_file -> active_file` inside a
        // bounded cgroup even on first load, same-model reload, or empty-victim transitions.
        let promote_allowed = if promote_candidate {
            tokio::task::spawn_blocking(uncapped_verified_host_allows_promotion)
                .await
                .unwrap_or(false)
        } else {
            false
        };

        // 3. Install Resident worker, record receipt, and immediately acquire caller's lease.
        let (receipt, lease) = {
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
            let baseline = self.vram_baseline_mib.unwrap_or(0);
            let dev = self.ledger.canonical_device_domain();
            slot.resident_alloc = post_load_mib.and_then(|used| {
                let delta = used.saturating_sub(baseline).saturating_mul(MIB_BYTES);
                (delta > 0 && self.ledger.domain_capacity(dev) > 0).then(|| {
                    self.ledger.record_committed(
                        slot.owner_id,
                        dev,
                        ResourceCategory::DenseWeights,
                        delta,
                    )
                })
            });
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
            (receipt, lease)
        };
        if promote_allowed {
            self.start_backing_promote(target_id).await;
        }
        eprintln!("fifi: residency_switch {}", json!(receipt));
        Ok(lease)
    }

    async fn drain_victim_phase(
        &self,
        target_id: &str,
        target_model_dir: &Path,
        target_page_cache_before: Option<&PageCacheResidency>,
        victim: Option<(String, PathBuf, Arc<LiveWorker>)>,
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

        let verify_began = Instant::now();
        let baseline = self.vram_baseline_mib;
        let tolerance = self.policy.vram_tolerance_mib;
        let probe = Arc::clone(&self.vram_probe);
        let (after_mib, within) = tokio::task::spawn_blocking(move || {
            let deadline = Instant::now() + VRAM_SETTLE_TIMEOUT;
            let mut last = probe().map(|r| r.used_mib);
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

        let mut inner = self.inner.lock().unwrap_or_else(poison);
        if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == victim_id) {
            slot.phase = SlotPhase::Dormant;
            slot.resident_alloc = None;
        }
        Ok(out)
    }

    fn finish_failed_load(
        &self,
        target_id: &str,
        error: &str,
        predictive_stage: Option<&PredictiveStageReceipt>,
    ) {
        if let Some(stage) = predictive_stage {
            self.record_wasted_stage(target_id, stage, "target_spawn_failed");
        }
        let failed_backing = self
            .retained_backings
            .lock()
            .unwrap_or_else(poison)
            .remove(target_id);
        if let Some(backing) = failed_backing {
            let _ = backing.reclaim_under_pressure();
        }
        let mut inner = self.inner.lock().unwrap_or_else(poison);
        if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == target_id) {
            slot.phase = SlotPhase::Failed(error.to_string());
            slot.failed_at = Some(Instant::now());
            slot.resident_alloc = None;
        }
    }

    /// Gracefully drains and stops every resident worker synchronously on coordinator shutdown.
    pub(crate) fn stop_all(&self) {
        self.cancel_predictive_stage();
        self.stop_backing_promote();
        let _ = reclaim_all_retained_backings(&self.retained_backings);
        let residents: Vec<(String, Arc<LiveWorker>)> = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let mut list = Vec::new();
            for slot in &mut inner.slots {
                if matches!(slot.phase, SlotPhase::Resident(_)) {
                    let old = std::mem::replace(&mut slot.phase, SlotPhase::Dormant);
                    slot.resident_alloc = None;
                    if let SlotPhase::Resident(worker) = old {
                        list.push((slot.spec.id.clone(), worker));
                    }
                }
            }
            list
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
        "api_key_env": WORKER_KEY_ENV,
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
        .env(WORKER_KEY_ENV, &key)
        .env(super::supervisor::SUPERVISED_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(stage_key) = stage_key {
        cmd.env(HOST_LEDGER_STAGE_KEY_ENV, stage_key);
    }
    let child_result = cmd.spawn();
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
                            child: Mutex::new(Some(child)),
                            config_path,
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

/// Safe subprocess GPU VRAM probe (GPU 0). Never opens a CUDA context in the coordinator.
pub(crate) fn probe_gpu_vram_mib() -> Option<VramReading> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_vram_csv_line(text.lines().next()?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use axum::http::StatusCode;
    use std::sync::atomic::AtomicUsize;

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
            child: Mutex::new(Some(child)),
            config_path: PathBuf::new(),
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
sys.stdout.write(f"enginesrv listening on 127.0.0.1:{{port}}\n")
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
sys.stdout.write(f"enginesrv listening on 127.0.0.1:{port}\n")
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
sys.stdout.write(f"enginesrv listening on 127.0.0.1:{{port}}\n")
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
sys.stdout.write(f"enginesrv listening on 127.0.0.1:{{port}}\n")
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

    #[test]
    fn stage_guard_measures_single_gguf_and_tracks_directory_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("model.gguf");
        std::fs::write(&gguf, vec![0u8; 4096]).expect("write gguf");
        assert_eq!(path_regular_file_bytes(&gguf), 4096);
        assert_eq!(path_regular_file_bytes(dir.path()), 4096);
        assert_eq!(path_regular_file_bytes(&dir.path().join("missing")), 0);
        // Without HOST_LEDGER enabled in test env, acquire returns an inactive guard cleanly.
        let g = StageGuard::acquire(&gguf).expect("inactive guard when host ledger disabled");
        assert!(g.key().is_none());
    }
}
