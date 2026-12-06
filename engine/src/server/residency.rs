//! Opt-in single-GPU dynamic model residency manager.
//!
//! When `residency` is configured, each configured engine runs inside a supervised
//! `enginesrv serve --config` worker process with at most `max_resident` models loaded
//! simultaneously. On a switch to a dormant model, the manager waits for in-flight
//! requests on the resident victim, triggers a bounded graceful durability drain
//! (`SIGTERM`), inspects the worker's structured `DrainOutcome` telemetry, reaps the
//! process, verifies GPU VRAM returned to baseline, and then loads the target worker
//! with its exact original configuration (`LoadIdentity` preserved).

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;

use super::config::{Config, EngineConfig, ResidencyOptions, StartupError};
use super::supervisor::WorkerView;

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
    pub(crate) drain_outcome: Option<DrainOutcomeRecord>,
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
}

struct ResidencyInner {
    slots: Vec<ManagedSlot>,
    use_seq: u64,
    switch_seq: u64,
    switches: VecDeque<SwitchReceipt>,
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
    inner: Mutex<ResidencyInner>,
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
        let mut slots = Vec::with_capacity(config.engines.len());
        for (idx, engine) in config.engines.iter().enumerate() {
            let raw = config.raw_engines.get(idx);
            let worker_config_json = build_worker_config_json(config, engine, raw);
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
            });
        }
        let vram_baseline_mib = vram_probe().map(|reading| reading.used_mib);
        if let Some(baseline) = vram_baseline_mib {
            eprintln!(
                "residency: enabled (max_resident={}, drain_timeout={}s, vram_baseline={} MiB, tolerance={} MiB, engines={})",
                policy.max_resident,
                policy.drain_timeout_secs,
                baseline,
                policy.vram_tolerance_mib,
                slots
                    .iter()
                    .map(|s| s.spec.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        } else {
            eprintln!(
                "residency: enabled (max_resident={}, drain_timeout={}s, vram_probe=unavailable, engines={})",
                policy.max_resident,
                policy.drain_timeout_secs,
                slots
                    .iter()
                    .map(|s| s.spec.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        Ok(Self {
            policy,
            binary,
            vram_probe,
            vram_baseline_mib,
            inner: Mutex::new(ResidencyInner {
                slots,
                use_seq: 0,
                switch_seq: 0,
                switches: VecDeque::new(),
            }),
            switch_lock: Arc::new(tokio::sync::Mutex::new(())),
            inflight_zero: Notify::new(),
            spawn_seq: AtomicU64::new(0),
        })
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
        let summary = ResidencySummary {
            max_resident: self.policy.max_resident,
            drain_timeout_secs: self.policy.drain_timeout_secs,
            load_timeout_secs: self.policy.load_timeout_secs,
            vram_tolerance_mib: self.policy.vram_tolerance_mib,
            vram_baseline_mib: self.vram_baseline_mib,
            total_switches: inner.switch_seq,
            resident_engine,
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
        // 1. Identify any resident victim(s) to unload (including dead resident workers).
        let victim = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            if !inner.slots.iter().any(|s| s.spec.id == target_id) {
                return Err(format!("unknown managed engine {target_id}"));
            }
            let victim_idx = inner
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| matches!(s.phase, SlotPhase::Resident(_)))
                .min_by_key(|(_, s)| s.last_used_seq)
                .map(|(i, _)| i);
            victim_idx.map(|idx| {
                let slot = &mut inner.slots[idx];
                let old_phase = std::mem::replace(&mut slot.phase, SlotPhase::Draining);
                let worker = match old_phase {
                    SlotPhase::Resident(w) => w,
                    _ => unreachable!("filtered on Resident"),
                };
                (slot.spec.id.clone(), slot.spec.model_dir.clone(), worker)
            })
        };

        let mut from_engine = None;
        let mut wait_inflight_ms = 0.0;
        let mut drain_and_unload_ms = 0.0;
        let mut vram_verify_ms = 0.0;
        let mut vram_before_unload_mib = None;
        let mut vram_after_unload_mib = None;
        let mut vram_released_mib = None;
        let mut vram_within_baseline = None;
        let mut drain_outcome = None;

        if let Some((victim_id, victim_model_dir, victim_worker)) = victim {
            from_engine = Some(victim_id.clone());
            // Wait for any in-flight proxied requests to finish before stopping the victim.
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
            wait_inflight_ms = wait_began.elapsed().as_secs_f64() * 1000.0;

            let probe = Arc::clone(&self.vram_probe);
            vram_before_unload_mib =
                tokio::task::spawn_blocking(move || probe().map(|r| r.used_mib))
                    .await
                    .ok()
                    .flatten();

            let drain_timeout = Duration::from_secs(self.policy.drain_timeout_secs);
            let drain_began = Instant::now();
            let outcome =
                tokio::task::spawn_blocking(move || victim_worker.graceful_stop(drain_timeout))
                    .await
                    .map_err(|e| format!("victim {victim_id} drain task failed: {e}"))?;
            drain_and_unload_ms = drain_began.elapsed().as_secs_f64() * 1000.0;

            // Inside a memory-bounded cgroup, drop the unloaded model's weight page cache so
            // stale `active_file` pages from the dead worker do not starve the next worker's
            // cgroup host-memory budget. Uncapped hosts keep warm weight pages intact.
            if cgroup_is_memory_bounded() {
                let dir = victim_model_dir.clone();
                let id_for_log = victim_id.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let files = reclaim_model_file_page_cache(&dir);
                    if files > 0 {
                        eprintln!(
                            "residency: reclaimed cgroup page cache for unloaded {id_for_log} ({files} weight file(s))"
                        );
                    }
                })
                .await;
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
            drain_outcome = Some(outcome);

            // Verify GPU VRAM returned to baseline before launching the next model.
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
            vram_verify_ms = verify_began.elapsed().as_secs_f64() * 1000.0;
            vram_after_unload_mib = after_mib;
            vram_within_baseline = within;
            if let (Some(before), Some(after)) = (vram_before_unload_mib, vram_after_unload_mib) {
                vram_released_mib = Some(before as i64 - after as i64);
            }
            if within == Some(false) {
                eprintln!(
                    "residency: WARNING VRAM after unloading {victim_id} is {:?} MiB (baseline {:?} MiB + tolerance {} MiB)",
                    vram_after_unload_mib, baseline, tolerance
                );
            }

            let mut inner = self.inner.lock().unwrap_or_else(poison);
            if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == victim_id) {
                slot.phase = SlotPhase::Dormant;
            }
        }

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

        let load_began = Instant::now();
        let binary = self.binary.clone();
        let seq = self.spawn_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let load_timeout = Duration::from_secs(self.policy.load_timeout_secs);
        let spawned = tokio::task::spawn_blocking(move || {
            spawn_and_wait_ready(&spec, binary, seq, load_timeout)
        })
        .await
        .map_err(|e| format!("target {target_id} spawn task failed: {e}"))?;

        let worker = match spawned {
            Ok(worker) => Arc::new(worker),
            Err(error) => {
                let mut inner = self.inner.lock().unwrap_or_else(poison);
                if let Some(slot) = inner.slots.iter_mut().find(|s| s.spec.id == target_id) {
                    slot.phase = SlotPhase::Failed(error.clone());
                    slot.failed_at = Some(Instant::now());
                }
                return Err(error);
            }
        };
        let load_ms = load_began.elapsed().as_secs_f64() * 1000.0;
        let total_switch_ms = total_began.elapsed().as_secs_f64() * 1000.0;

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
                drain_outcome,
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
        eprintln!("fifi: residency_switch {}", json!(receipt));
        Ok(lease)
    }

    /// Gracefully drains and stops every resident worker synchronously on coordinator shutdown.
    pub(crate) fn stop_all(&self) {
        let residents: Vec<(String, Arc<LiveWorker>)> = {
            let mut inner = self.inner.lock().unwrap_or_else(poison);
            let mut list = Vec::new();
            for slot in &mut inner.slots {
                if matches!(slot.phase, SlotPhase::Resident(_)) {
                    let old = std::mem::replace(&mut slot.phase, SlotPhase::Dormant);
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
}

fn round2(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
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

fn spawn_and_wait_ready(
    spec: &ManagedSpec,
    binary: Option<PathBuf>,
    seq: u64,
    load_timeout: Duration,
) -> Result<LiveWorker, String> {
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

    let child_result = Command::new(&exe)
        .arg("serve")
        .arg("--config")
        .arg(&config_path)
        .env(WORKER_KEY_ENV, &key)
        .env(super::supervisor::SUPERVISED_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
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
    let err_id = spec.id.clone();
    std::thread::Builder::new()
        .name(format!("residency-{}-stderr", spec.id))
        .spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(parsed) = parse_drain_outcome_line(&line) {
                    *err_drain.lock().unwrap_or_else(poison) = Some(parsed);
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
                    return Ok(LiveWorker {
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
                    });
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

/// Returns whether this process is constrained by a numeric Linux cgroup v2 `memory.max` limit.
/// The host facts read the cgroup tree: a payload room is `Some` only where a limit binds.
#[cfg(target_os = "linux")]
fn cgroup_is_memory_bounded() -> bool {
    crate::family::mem::HostFacts::read("the residency manager", "residency")
        .is_ok_and(|host| host.cgroup_payload_room().is_some())
}

#[cfg(not(target_os = "linux"))]
fn cgroup_is_memory_bounded() -> bool {
    false
}

/// Advises the kernel to evict clean file page cache for the unloaded model's weight file(s).
/// Returns the number of files advised.
#[cfg(target_os = "linux")]
fn reclaim_model_file_page_cache(model_path: &Path) -> usize {
    use std::fs::File;
    let advise_one = |p: &Path| -> bool {
        let Ok(file) = File::open(p) else {
            return false;
        };
        rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed).is_ok()
    };
    if model_path.is_file() {
        return usize::from(advise_one(model_path));
    }
    let Ok(entries) = std::fs::read_dir(model_path) else {
        return 0;
    };
    let mut count = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_weight = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("gguf")
                    || ext.eq_ignore_ascii_case("safetensors")
                    || ext.eq_ignore_ascii_case("bin")
            });
        if is_weight && advise_one(&path) {
            count += 1;
        }
    }
    count
}

#[cfg(not(target_os = "linux"))]
fn reclaim_model_file_page_cache(_model_path: &Path) -> usize {
    0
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
}
